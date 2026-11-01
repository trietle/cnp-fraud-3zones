from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(path: Path, model, arch: dict, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": arch, "extra": extra or {}}, path)


def load_checkpoint(path: Path, map_location: str = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=True)


# ---- resumable training state -------------------------------------------------------

def capture_rng(generator: torch.Generator) -> dict:
    import random

    import numpy as np

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generator": generator.get_state(),
    }


def restore_rng(state: dict, generator: torch.Generator) -> None:
    import random

    import numpy as np

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader_generator"])


def save_training_state(path: Path, state: dict) -> None:
    """Atomic write: a crash mid-save leaves the previous checkpoint intact."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_training_state(path: Path, map_location: str = "cpu") -> dict:
    # weights_only=False because the file holds RNG states. Only load files this code wrote.
    return torch.load(path, map_location=map_location, weights_only=False)
