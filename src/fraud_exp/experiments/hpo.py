"""Optuna hyperparameter optimization. Sees train and validation data only.

Budget semantics: hpo.n_trials is the TOTAL number of complete and pruned trials in the study.
A failed trial does not use the budget, so it is replaced by a new one. The study stops with an
error when hpo.max_fail (default 5) trials have failed. Re-running a study resumes it.

Re-ranking: one seed makes the best trial partly luck. After the study, the hpo.rerank_n best
complete trials are trained again with each seed in hpo.rerank_seeds. These seeds are not used by
the search. The trial with the highest mean validation AP gives the final parameters. The table
goes to <study>_rerank.json and is reused when the study is run again.
Objective: validation average precision of the best iteration or epoch.
Pruning: MLP and ResNet attention report validation AP per epoch. LightGBM reports validation AP
and XGBoost reports validation aucpr every `report_every` iterations. Pruner compares like with
like because every trial reports the same metric at the same step.

Files: the study database, the trial table and the summary go to <results>/tier1_seed_<seed>/hpo/
(see experiments/layout.py). The MLflow runs follow OUT_ROOT and RUN_SUFFIX like the other stages.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import mlflow
import optuna
import yaml
from optuna.trial import TrialState

from fraud_exp.evaluation.metrics import evaluate
from fraud_exp.experiments import layout, tracking
from fraud_exp.experiments.runner import fit_preprocessor
from fraud_exp.models.base import build_model
from fraud_exp.seeding import seed_everything
from fraud_exp.training.callbacks import Callback

log = logging.getLogger(__name__)
FINISHED = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)
COUNTED = (TrialState.COMPLETE, TrialState.PRUNED)   # a failed trial does not use the budget


def suggest(trial: optuna.Trial, space: dict) -> dict:
    """Turn a search-space spec into concrete parameters."""
    out = {}
    for name, spec in space.items():
        kind, lg = spec["type"], spec.get("log", False)
        if kind == "float":
            out[name] = trial.suggest_float(name, spec["low"], spec["high"], log=lg)
        elif kind == "int":
            out[name] = trial.suggest_int(name, spec["low"], spec["high"], log=lg)
        elif kind == "categorical":
            out[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"unknown space type {kind} for {name}")
    return decode_params(out)


def decode_params(params: dict) -> dict:
    """Turn stored trial parameters into model parameters, for example "256x128" to [256, 128]."""
    out = dict(params)
    if isinstance(out.get("hidden_dims"), str):
        out["hidden_dims"] = [int(h) for h in out["hidden_dims"].split("x")]
    return out


def apply_params(base: dict, params: dict) -> dict:
    """Merge suggested parameters into the model parameters.

    `plr_d` is the PLR width per numeric feature. It goes into the nested plr dict (k and sigma stay
    as configured), so a search can shrink the embedding without redefining the whole plr block.
    """
    merged = {**base, **{k: v for k, v in params.items() if k != "plr_d"}}
    if "plr_d" in params:
        if not base.get("plr"):
            raise ValueError("plr_d is in the search space but the model has no plr block")
        merged["plr"] = {**base["plr"], "d": params["plr_d"]}
    return merged


class OptunaEpochPruner(Callback):
    def __init__(self, trial: optuna.Trial):
        self.trial = trial

    def on_epoch_end(self, epoch, metrics, model) -> bool:
        self.trial.report(metrics["val_average_precision"], epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()
        return False


def lgbm_pruning_callback(trial: optuna.Trial, every: int):
    def cb(env):
        it = env.iteration + 1
        if it % every == 0:
            value = next(v for _, name, v, _ in env.evaluation_result_list
                         if name == "average_precision")
            trial.report(value, it)
            if trial.should_prune():
                raise optuna.TrialPruned()
    cb.order = 40
    return cb


def xgb_pruning_callback(trial: optuna.Trial, every: int):
    import xgboost as xgb

    class _Cb(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            it = epoch + 1
            if it % every == 0:
                trial.report(evals_log["validation_0"]["aucpr"][-1], it)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return False

    return _Cb()


class CatBoostPruner:
    """CatBoost callback. Stops training when the trial should be pruned, then finish() raises.

    CatBoost cannot propagate an exception out of its callback, so the stop is a return value.
    """

    def __init__(self, trial: optuna.Trial, every: int):
        self.trial, self.every, self.pruned = trial, every, False

    def after_iteration(self, info) -> bool:
        it = info.iteration + 1
        vals = info.metrics.get("validation", {}).get("PRAUC")
        if it % self.every == 0 and vals:
            self.trial.report(float(vals[-1]), it)
            if self.trial.should_prune():
                self.pruned = True
                return False
        return True

    def finish(self) -> None:
        if self.pruned:
            raise optuna.TrialPruned()


def attach_pruner(model, trial: optuna.Trial, every: int) -> None:
    if model.name in ("mlp", "resnet_attn", "logreg_embed"):
        model.callbacks = [OptunaEpochPruner(trial)]
    elif model.name == "logreg":
        return   # one fit per trial, nothing to prune
    elif model.name == "lightgbm":
        model.callbacks = [lgbm_pruning_callback(trial, every)]
    elif model.name == "xgboost":
        model.callbacks = [xgb_pruning_callback(trial, every)]
    elif model.name == "catboost":
        model.callbacks = [CatBoostPruner(trial, every)]
    else:
        raise ValueError(f"Pruning not supported for {model.name}")


def study_name(cfg: dict, hpo: dict) -> str:
    """The key `study` of the hpo config is a template, for example tier1_lightgbm_s{seed}."""
    if hpo.get("study"):
        return hpo["study"].format(seed=cfg["seed"])
    return f"{cfg['experiment']}_{cfg['model']['name']}_{cfg['variant']}_s{cfg['seed']}"


def make_study(cfg: dict, hpo: dict, optuna_dir: Path) -> optuna.Study:
    name = study_name(cfg, hpo)
    sampler = optuna.samplers.TPESampler(seed=hpo["sampler_seed"])
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=hpo.get("pruner_startup", 5),
                                          n_warmup_steps=hpo.get("pruner_warmup", 2))
              if hpo.get("prune", True) else optuna.pruners.NopPruner())
    study = optuna.create_study(study_name=name, storage=f"sqlite:///{optuna_dir / (name + '.db')}",
                                direction="maximize", sampler=sampler, pruner=pruner,
                                load_if_exists=True)
    if hpo.get("baseline_trial") and not study.trials:   # trial 0 is the untuned baseline
        study.enqueue_trial(hpo["baseline_trial"])
    return study


def rerank(study: optuna.Study, cfg: dict, hpo: dict, train, val, out: Path, sname: str) -> dict:
    """Train the best complete trials again on fresh seeds and rank them by the mean val AP.

    The rows are saved to <study>_rerank_partial.json after each trial. A run that was cut off
    reuses them, so it loses at most the trial in progress. Each fit sets its own seed, so the
    result is the same as in one uninterrupted run.
    """
    path = out / f"{sname}_rerank.json"
    if path.exists():
        return json.loads(path.read_text())
    part = out / f"{sname}_rerank_partial.json"
    seeds = hpo["rerank_seeds"]
    top = sorted((t for t in study.trials if t.state == TrialState.COMPLETE),
                 key=lambda t: t.value, reverse=True)[:hpo["rerank_n"]]
    done = {}
    if part.exists():
        saved = json.loads(part.read_text())
        if saved["seeds"] == seeds:
            done = {r["trial"]: r for r in saved["rows"]}
    rows = []
    for t in top:
        if t.number in done:
            rows.append(done[t.number])
            log.info("rerank trial %d: reused from %s", t.number, part.name)
            continue
        params = decode_params(t.params)
        aps = []
        for sd in seeds:
            seed_everything(sd, cfg.get("deterministic", True))
            mcfg = {**cfg["model"], "params": apply_params(cfg["model"].get("params", {}), params)}
            model = build_model(mcfg, sd)
            model.fit(train, val, cfg)
            aps.append(evaluate(val.y, model.predict_proba(val.X))["average_precision"])
            log.info("rerank trial %d seed %d: val AP %.4f", t.number, sd, aps[-1])
        rows.append({"trial": t.number, "search_ap": t.value, "rerank_aps": aps,
                     "rerank_mean": sum(aps) / len(aps), "params": t.params})
        part.write_text(json.dumps({"seeds": seeds, "rows": rows}, indent=2))
    rows.sort(key=lambda r: r["rerank_mean"], reverse=True)
    res = {"seeds": seeds, "n": len(rows), "ranking": rows}
    path.write_text(json.dumps(res, indent=2))
    part.unlink(missing_ok=True)
    return res


def run_hpo(cfg: dict, hpo: dict, train_frame, val_frame) -> dict:
    """Run or resume a study. There is deliberately no test data argument."""
    seed_everything(cfg["seed"], cfg.get("deterministic", True))
    out = layout.hpo_dir(cfg["seed"], cfg.get("out_root"), cfg.get("run_suffix"))
    tracking_uri = cfg.get("tracking_uri") or layout.mlflow_uri(cfg.get("out_root"),
                                                                 cfg.get("run_suffix"))
    artifact_root = (cfg.get("artifact_root")
                     or layout.mlflow_artifact_root(cfg.get("out_root"), cfg.get("run_suffix")))
    study = make_study(cfg, hpo, out)
    pre = fit_preprocessor(cfg, train_frame)
    train, val = pre.transform(train_frame, "train"), pre.transform(val_frame, "val")
    sname = study_name(cfg, hpo)
    tags = {"stage": "hpo", "model": cfg["model"]["name"], "variant": cfg["variant"],
            "seed": cfg["seed"], "study": sname}

    with tracking.start_run(tracking_uri, cfg["experiment"], f"hpo/{sname}", tags,
                            artifact_root=artifact_root) as parent:
        tracking.log_params({"hpo": {k: v for k, v in hpo.items() if k != "space"},
                             "space": hpo["space"], "model": cfg["model"]})

        def objective(trial: optuna.Trial) -> float:
            # same start for every trial
            seed_everything(cfg["seed"], cfg.get("deterministic", True))
            params = suggest(trial, hpo["space"])
            mcfg = {**cfg["model"], "params": apply_params(cfg["model"].get("params", {}), params)}
            model = build_model(mcfg, cfg["seed"])
            attach_pruner(model, trial, hpo.get("report_every", 25))
            name = f"hpo/{sname}/trial{trial.number:03d}"
            with tracking.start_run(tracking_uri, cfg["experiment"], name,
                                    {**tags, "trial": trial.number}, nested=True,
                                    artifact_root=artifact_root):
                tracking.log_params({"trial_params": params})
                try:
                    fit = model.fit(train, val, cfg)
                    ap = evaluate(val.y, model.predict_proba(val.X))["average_precision"]
                except optuna.TrialPruned:
                    mlflow.set_tag("trial_state", "PRUNED")
                    raise
                except Exception as e:
                    log.exception("trial %d failed", trial.number)
                    mlflow.set_tag("trial_state", "FAIL")
                    mlflow.set_tag("error", f"{type(e).__name__}: {e}"[:250])
                    raise
                mlflow.set_tag("trial_state", "COMPLETE")
                tracking.log_metrics({"val_average_precision": ap, "n_params": fit.n_params or 0,
                                      "train_seconds": fit.train_seconds,
                                      "best_iteration": fit.best_iteration or 0})
                return ap

        def n_state(states) -> int:
            return sum(t.state in states for t in study.trials)

        max_fail = hpo.get("max_fail", 5)
        log.info("study %s: %d counted, %d failed", sname, n_state(COUNTED),
                 n_state((TrialState.FAIL,)))
        while n_state(COUNTED) < hpo["n_trials"]:
            if n_state((TrialState.FAIL,)) >= max_fail:
                raise RuntimeError(f"Study {sname}: {max_fail} trials failed, see the log")
            study.optimize(objective, n_trials=hpo["n_trials"] - n_state(COUNTED),
                           timeout=hpo.get("timeout"), catch=(Exception,))
            if hpo.get("timeout"):
                break   # the time limit is for the whole call

        counts = {s.name.lower(): sum(t.state == s for t in study.trials) for s in FINISHED}
        if counts["complete"] == 0:
            raise RuntimeError(f"Study {sname} has no completed trials: {counts}")
        rr = rerank(study, cfg, hpo, train, val, out, sname) if hpo.get("rerank_n") else None
        best = rr["ranking"][0] if rr else None
        summary = {"study": sname, "model": cfg["model"]["name"], "variant": cfg["variant"],
                   "seed": cfg["seed"], "budget_n_trials": hpo["n_trials"],
                   "timeout": hpo.get("timeout"), "sampler_seed": hpo["sampler_seed"],
                   "pruner": "median" if hpo.get("prune", True) else "none",
                   **{f"n_{k}": v for k, v in counts.items()},
                   "best_value": best["rerank_mean"] if rr else study.best_value,
                   "best_trial": best["trial"] if rr else study.best_trial.number,
                   "best_params": best["params"] if rr else study.best_params,
                   "search_best_trial": study.best_trial.number,
                   "rerank_seeds": rr["seeds"] if rr else None,
                   "objective": "val_average_precision",
                   "mlflow_run_id": parent.info.run_id}
        (out / f"{sname}_summary.json").write_text(json.dumps(summary, indent=2))
        (out / f"{sname}_tuned.yaml").write_text(tuned_yaml(summary))
        study.trials_dataframe().to_csv(out / f"{sname}_trials.csv", index=False)
        mlflow.log_dict(summary, "hpo_summary.json")
        mlflow.log_artifact(str(out / f"{sname}_trials.csv"))
        tracking.log_metrics({"best_val_average_precision": summary["best_value"],
                              **{f"n_{k}": v for k, v in counts.items()}})
        return summary


def tuned_yaml(summary: dict) -> str:
    """Best parameters as a file for configs/tuned/<dataset>/<model>.yaml (package model)."""
    p = decode_params(summary["best_params"])
    if "plr_d" in p:
        p["plr"] = {"d": p.pop("plr_d")}
    body = yaml.safe_dump({"params": p}, sort_keys=False, default_flow_style=None)
    head = (f"# @package model\n# Study {summary['study']} (seed {summary['seed']}), best trial "
            f"{summary['best_trial']}, mean val AP {summary['best_value']:.4f} on seeds "
            f"{summary['rerank_seeds']}.\n")
    return head + body


def override_string(summary: dict) -> str:
    """Hydra overrides that reproduce the best configuration in a dev run."""
    parts = []
    for k, v in summary["best_params"].items():
        if k == "hidden_dims" and isinstance(v, str):
            v = "[" + ",".join(v.split("x")) + "]"
        if v is None:
            v = "null"
        parts.append(f"model.params.{'plr.d' if k == 'plr_d' else k}={v}")
    return " ".join(parts)
