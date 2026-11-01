"""Trainer callbacks. They never import MLflow or Optuna so the trainer stays portable."""

from __future__ import annotations

import copy


class Callback:
    def on_epoch_end(self, epoch: int, metrics: dict, model) -> bool:
        """Return True to stop training. May raise (e.g. Optuna TrialPruned)."""
        return False


class EarlyStopping(Callback):
    """Stops when the monitored metric (higher is better) has not improved for `patience` epochs.

    Keeps a copy of the best weights so they can be restored.
    """

    def __init__(self, monitor: str, patience: int, min_delta: float = 0.0):
        self.monitor, self.patience, self.min_delta = monitor, patience, min_delta
        self.best = float("-inf")
        self.best_epoch = -1
        self.best_state: dict | None = None

    def on_epoch_end(self, epoch, metrics, model) -> bool:
        score = metrics[self.monitor]
        if score > self.best + self.min_delta:
            self.best, self.best_epoch = score, epoch
            self.best_state = copy.deepcopy(model.state_dict())
        return epoch - self.best_epoch >= self.patience

    def restore(self, model) -> None:
        if self.best_state is None:
            raise RuntimeError("No best state recorded. Was on_epoch_end ever called?")
        model.load_state_dict(self.best_state)

    def state_dict(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch, "best_state": self.best_state}

    def load_state_dict(self, state: dict) -> None:
        self.best, self.best_epoch, self.best_state = (
            state["best"], state["best_epoch"], state["best_state"])
