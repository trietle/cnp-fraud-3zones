"""Logistic regression on [category embeddings, numerics], trained with the native torch trainer."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np

from fraud_exp.models.base import FitResult
from fraud_exp.models.neural.embed import EmbedNet, LinearHead
from fraud_exp.training import torch_trainer as tt
from fraud_exp.training.checkpointing import load_checkpoint, save_checkpoint


def count_params(net) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def build_net(arch: dict, in_dim: int):
    """With arch["cards"] the first len(cards) input columns are category codes that go through
    embeddings and in_dim counts all input columns. The body is a single linear layer."""
    cards, n_ind = arch.get("cards") or [], arch.get("n_ind", 0)
    if not cards:
        return LinearHead(in_dim)
    return EmbedNet(cards, in_dim - len(cards) - n_ind, LinearHead,
                    arch.get("emb_max_dim", 32), n_ind, None)


class LogRegEmbedModel:
    name = "logreg_embed"

    def __init__(self, params: dict, seed: int):
        self.arch: dict = {}
        names = {f.name for f in fields(tt.TrainerConfig)} - {"extra"}
        unknown = set(params) - names - {"emb_max_dim"}
        if unknown:
            raise ValueError(f"Unknown logreg_embed params: {sorted(unknown)}")
        if "emb_max_dim" in params:
            self.arch["emb_max_dim"] = params["emb_max_dim"]
        self.tcfg = tt.TrainerConfig(**{k: v for k, v in params.items() if k in names}, seed=seed)
        self.net = None
        self.device = None
        self.callbacks: list = []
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
        self.in_dim = arch.pop("in_dim")
        self.arch = arch
        self.net = build_net(arch, self.in_dim)
        self.net.load_state_dict(ck["state_dict"])
        self.device = tt.resolve_device(self.tcfg.device)
        self.net.to(self.device)
