"""Native PyTorch training loop. Knows nothing about MLflow, Optuna or the model zoo.

Experiment tracking and pruning attach through callbacks and the returned history.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fraud_exp.evaluation.metrics import average_precision_score_safe
from fraud_exp.seeding import worker_init_fn
from fraud_exp.training.callbacks import Callback, EarlyStopping
from fraud_exp.training.checkpointing import (
    capture_rng,
    load_training_state,
    restore_rng,
    save_training_state,
)

log = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    max_epochs: int = 30
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 1e-5
    optimizer: str = "adamw"       # adamw, adam, sgd
    scheduler: str = "none"        # none, cosine, plateau, step
    grad_clip: float | None = 1.0
    loss: str = "bce"              # bce, focal
    pos_weight: float | str | None = "auto"   # "auto" = n_neg / n_pos, or a number, or null
    focal_gamma: float = 2.0
    patience: int = 5
    amp: bool = False
    device: str = "auto"           # auto, cpu, cuda
    num_workers: int = 0
    seed: int = 0
    extra: dict = field(default_factory=dict)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but CUDA is not available")
    return torch.device(name)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma, self.pos_weight = gamma, pos_weight

    def forward(self, logits, target):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, target, reduction="none", pos_weight=self.pos_weight)
        p_t = torch.exp(-nn.functional.binary_cross_entropy_with_logits(
            logits, target, reduction="none"))
        return ((1 - p_t) ** self.gamma * bce).mean()


def make_loss(cfg: TrainerConfig, y: np.ndarray, device) -> nn.Module:
    pw = cfg.pos_weight
    if pw == "auto":
        pw = float((y == 0).sum() / max((y == 1).sum(), 1))
    pos_weight = None if pw is None else torch.tensor(float(pw), device=device)
    if cfg.loss == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if cfg.loss == "focal":
        return FocalLoss(cfg.focal_gamma, pos_weight)
    raise ValueError(f"unknown loss {cfg.loss}")


def make_optimizer(model, cfg: TrainerConfig):
    kw = {"lr": cfg.lr, "weight_decay": cfg.weight_decay}
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), **kw)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), **kw)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=0.9, **kw)
    raise ValueError(f"unknown optimizer {cfg.optimizer}")


def make_scheduler(opt, cfg: TrainerConfig):
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=2, factor=0.5)
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=max(cfg.max_epochs // 3, 1))
    raise ValueError(f"unknown scheduler {cfg.scheduler}")


@torch.no_grad()
def predict_proba(model, X: np.ndarray, device, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.array(X[i:i + batch_size])).to(device)
        out.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    return np.concatenate(out)


@dataclass
class TrainResult:
    history: dict[str, list[float]]
    best_epoch: int
    best_val_ap: float
    train_seconds: float
    device: str
    epochs_run: int
    resumed_from_epoch: int | None = None


def fit(model, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
        cfg: TrainerConfig, callbacks: list[Callback] | None = None,
        ckpt_path: Path | None = None, resume: bool = False,
        ckpt_meta: dict | None = None) -> TrainResult:
    """Train, early stop on validation AP, then restore the best weights.

    With ckpt_path set, the full training state is saved atomically after every epoch.
    With resume=True and a compatible checkpoint (same ckpt_meta), training continues from the
    next epoch. A checkpoint marked done only restores the best weights and returns.
    Callbacks passed in by the caller (for example pruners) are not restored.
    """
    device = resolve_device(cfg.device)
    model.to(device)
    loss_fn = make_loss(cfg, ytr, device)
    opt = make_optimizer(model, cfg)
    sched = make_scheduler(opt, cfg)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    g = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.array(Xtr)), torch.from_numpy(ytr.astype(np.float32))),
        batch_size=cfg.batch_size, shuffle=True, generator=g, drop_last=True,
        num_workers=cfg.num_workers, worker_init_fn=worker_init_fn,
        pin_memory=device.type == "cuda")
    stopper = EarlyStopping("val_average_precision", cfg.patience)
    cbs = [stopper, *(callbacks or [])]
    history: dict[str, list[float]] = {"train_loss": [], "val_average_precision": [], "lr": []}
    t0 = time.perf_counter()
    epoch, start, done, prior_seconds, resumed_from = -1, 0, False, 0.0, None
    if resume and ckpt_path is not None and Path(ckpt_path).exists():
        st = load_training_state(Path(ckpt_path))
        if st["meta"] != (ckpt_meta or {}):
            log.warning("Ignoring checkpoint %s: it was made for a different run (%s vs %s)",
                        ckpt_path, st["meta"], ckpt_meta)
        else:
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            if sched is not None:
                sched.load_state_dict(st["sched"])
            scaler.load_state_dict(st["scaler"])
            stopper.load_state_dict(st["stopper"])
            history = st["history"]
            restore_rng(st["rng"], g)
            epoch = start = st["epoch"]
            start += 1
            done, prior_seconds, resumed_from = st["done"], st["seconds"], st["epoch"] + 1
            log.info("Resumed from %s after epoch %d%s", ckpt_path, st["epoch"] + 1,
                     " (already finished)" if done else "")
    for epoch in range(start, 0 if done else cfg.max_epochs):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model(xb).float(), yb)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach()) * len(xb)
            n += len(xb)
        p_val = predict_proba(model, Xva, device)
        val_ap = average_precision_score_safe(yva, p_val)
        history["train_loss"].append(total / max(n, 1))
        history["val_average_precision"].append(val_ap)
        history["lr"].append(opt.param_groups[0]["lr"])
        if sched is not None:
            sched.step(val_ap) if cfg.scheduler == "plateau" else sched.step()
        metrics = {"val_average_precision": val_ap, "train_loss": history["train_loss"][-1]}
        stop = any([cb.on_epoch_end(epoch, metrics, model) for cb in cbs])
        if ckpt_path is not None:
            finished = stop or epoch + 1 == cfg.max_epochs
            save_training_state(Path(ckpt_path), {
                "meta": ckpt_meta or {}, "epoch": epoch, "done": finished,
                "model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict() if sched is not None else None,
                "scaler": scaler.state_dict(), "stopper": stopper.state_dict(),
                "history": history, "rng": capture_rng(g),
                "seconds": prior_seconds + time.perf_counter() - t0})
        if stop:
            break
    stopper.restore(model)
    return TrainResult(history, stopper.best_epoch, stopper.best,
                       prior_seconds + time.perf_counter() - t0, str(device), epoch + 1,
                       resumed_from)
