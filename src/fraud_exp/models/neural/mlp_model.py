"""ResearchModel wrapper for the plain MLP trained with the native PyTorch trainer."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np

from fraud_exp.models.base import FitResult
from fraud_exp.models.neural.blocks import BlockNet
from fraud_exp.models.neural.embed import EmbedNet, LinearHead
from fraud_exp.models.neural.mlp import MLP, count_params
from fraud_exp.training import torch_trainer as tt
from fraud_exp.training.checkpointing import load_checkpoint, save_checkpoint

ARCH_KEYS = ("arch", "hidden_dims", "dropout", "batch_norm", "width", "depth", "attention",
             "residual", "n_tokens", "heads", "emb_max_dim", "plr")
BLOCK_KEYS = ("width", "depth", "dropout", "attention", "residual", "n_tokens", "heads")


def build_net(arch: dict, in_dim: int):
    """arch = "mlp" (hidden_dims), "blocks" (width/depth with attention/residual switches) or
    "linear" (logistic regression). With arch["cards"] the first len(cards) input columns are
    category codes that go through embeddings and in_dim counts all input columns."""
    kind = arch.get("arch", "mlp")

    def body(d_in: int):
        if kind == "mlp":
            return MLP(d_in, arch["hidden_dims"], arch["dropout"], arch["batch_norm"])
        if kind == "blocks":
            return BlockNet(d_in, **{k: arch[k] for k in BLOCK_KEYS if k in arch})
        if kind == "linear":
            return LinearHead(d_in)
        raise ValueError(f"unknown arch {kind}")

    cards, plr, n_ind = arch.get("cards") or [], arch.get("plr"), arch.get("n_ind", 0)
    if not cards and not plr:
        return body(in_dim)
    return EmbedNet(cards, in_dim - len(cards) - n_ind, body, arch.get("emb_max_dim", 32),
                    n_ind, plr)


class MLPModel:
    name = "mlp"
    default_arch: dict = {"arch": "mlp", "hidden_dims": [256, 128], "dropout": 0.1,
                          "batch_norm": True}

    def __init__(self, params: dict, seed: int):
        self.arch = dict(self.default_arch)
        self.arch.update({k: params[k] for k in ARCH_KEYS if k in params})
        names = {f.name for f in fields(tt.TrainerConfig)} - {"extra"}
        unknown = set(params) - names - set(ARCH_KEYS)
        if unknown:
            raise ValueError(f"Unknown MLP params: {sorted(unknown)}")
        self.tcfg = tt.TrainerConfig(**{k: v for k, v in params.items() if k in names}, seed=seed)
        self.net = None
        self.device = None
        self.callbacks: list = []   # e.g. an Optuna pruning callback
        self.ckpt_path: Path | None = None
        self.resume = False
        self.ckpt_meta: dict = {}

    @property
    def inference_device(self) -> str:
        """Device used by predict_proba, logged as latency_device."""
        return self.device.type if self.device is not None else "cpu"

    def set_checkpoint(self, path: Path, resume: bool, meta: dict) -> None:
        """Enable per epoch checkpoints. meta ties a checkpoint to one config and dataset."""
        self.ckpt_path, self.resume, self.ckpt_meta = Path(path), resume, meta

    def fit(self, train, val, cfg: dict) -> FitResult:
        Xtr = train.X.to_numpy(dtype=np.float32)
        Xva = val.X.to_numpy(dtype=np.float32)
        self.in_dim = Xtr.shape[1]
        cards = getattr(train, "cat_cardinalities", None)
        if cards:
            self.arch["cards"] = list(cards)
        self.arch["n_ind"] = int(getattr(train, "n_indicators", 0))
        self.net = build_net(self.arch, self.in_dim)
        res = tt.fit(self.net, Xtr, train.y, Xva, val.y, self.tcfg, self.callbacks,
                     self.ckpt_path, self.resume, self.ckpt_meta)
        self.device = tt.resolve_device(self.tcfg.device)
        return FitResult(best_iteration=res.best_epoch + 1, n_params=count_params(self.net),
                         train_seconds=res.train_seconds, device=res.device,
                         history=res.history, extra={"epochs_run": res.epochs_run,
                                "resumed_from_epoch": res.resumed_from_epoch})

    def predict_proba(self, X) -> np.ndarray:
        X = X.to_numpy(dtype=np.float32) if hasattr(X, "to_numpy") else X.astype(np.float32)
        return tt.predict_proba(self.net, X, self.device)

    def save(self, path: Path) -> None:
        self.net.to("cpu")
        save_checkpoint(path / "model.pt", self.net, {**self.arch, "in_dim": self.in_dim})
        self.net.to(self.device)

    def load(self, path: Path) -> None:
        ck = load_checkpoint(path / "model.pt")
        arch = dict(ck["arch"])
        in_dim = arch.pop("in_dim")
        self.in_dim = in_dim
        self.arch = arch
        self.net = build_net(arch, in_dim)
        self.net.load_state_dict(ck["state_dict"])
        self.device = tt.resolve_device(self.tcfg.device)
        self.net.to(self.device)


class ResNetAttnModel(MLPModel):
    """Residual blocks with token self attention. Same trainer and I/O as the MLP.

    Defaults to BlockNet with attention and residual both on. Any ARCH_KEYS can be overridden.
    """

    name = "resnet_attn"
    default_arch = {"arch": "blocks", "width": 128, "depth": 3, "dropout": 0.1,
                    "attention": True, "residual": True, "n_tokens": 8, "heads": 4}


class LogRegEmbedModel(MLPModel):
    """Logistic regression on [category embeddings, numerics], trained with the MLP trainer."""

    name = "logreg_embed"
    default_arch = {"arch": "linear"}
