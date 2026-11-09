"""Disk cache of the fitted preprocessor and its transformed arrays.

The preprocessing depends on the data and on the preprocessing settings, not on the training
seed. It is therefore computed once and shared by all seeds and by all runs of a model, the same
idea as the prep_tier1 cache of the Colab notebook. It sits next to the split, in
<data root>/<dataset>/processed/prep, so it is shared by every machine and every results folder.

Folder <split folder>/prep/<encoding>-<numeric_transform>/
    meta.json      the inputs of the key, the feature names and the row ids hash of each split
    pre.pkl        the fitted Preprocessor
    X_<split>.npy  transformed features of train, val and test

All three arrays are written once by scripts/prepare_data.py, so every run and every machine
uses the same preprocessed data. The test array holds features only. The labels and the scores of
test are still read only after the test gate opens. meta.json keeps the shape and the sha256 of
each array. Training, HPO and XAI only read the cache and check both. They stop when an array is
missing, has another shape or another hash, for example a stale file left on Drive. The key
changes when the dataset id, a preprocessing setting, PREP_VERSION or a library version changes.
Increase PREP_VERSION by hand when the code of the preprocessor changes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_exp.data.loading import ID_COL, Dataset
from fraud_exp.data.preprocessing import Preprocessor

log = logging.getLogger(__name__)
PREP_VERSION = "1"
SPLITS = ("train", "val", "test")


def cache_key(pre: Preprocessor, dataset_id: str) -> tuple[str, dict]:
    """Hash of everything that changes the preprocessing result of an unfitted preprocessor."""
    import sklearn

    prep = dataclasses.asdict(pre)
    if prep.get("d_gaps", True):   # the default is left out, so caches built before it stay valid
        prep.pop("d_gaps", None)
    parts = {"version": PREP_VERSION, "dataset_id": dataset_id,
             "preprocessor": prep,
             "libs": [sklearn.__version__, np.__version__, pd.__version__]}
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16], parts


def _ids_hash(ids: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest()[:16]


def _write_atomic(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _save_npy(path: Path, arr: np.ndarray) -> None:
    """np.save adds .npy to a path that lacks it, so it writes through a file handle."""
    with open(path, "wb") as f:
        np.save(f, arr)


class CachedPreprocessor:
    """Same interface as Preprocessor. Attributes are passed through to the fitted preprocessor."""

    def __init__(self, pre: Preprocessor, folder: Path, key: str, build: bool = False):
        self._pre, self._dir, self._key, self._build = pre, folder, key, build

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._pre, name)

    def _meta(self) -> dict:
        return json.loads((self._dir / "meta.json").read_text())

    def transform(self, df: pd.DataFrame, name: str = "") -> Dataset:
        if name not in SPLITS:
            return self._pre.transform(df, name)
        ids = df[ID_COL].to_numpy()
        meta = self._meta()
        path = self._dir / f"X_{name}.npy"
        want = {"rows": len(df), "ids": _ids_hash(ids), "cols": len(self._pre.feature_names)}
        saved = meta["splits"].get(name, {})
        problem = None
        if not path.exists():
            problem = "file missing"
        elif {k: saved.get(k) for k in want} != want:
            problem = "rows, ids or columns differ from meta.json"
        elif _file_hash(path) != saved.get("sha256"):
            problem = "file hash differs from meta.json"
        if problem is None:
            t0 = time.perf_counter()
            X = pd.DataFrame(np.load(path), columns=self._pre.feature_names, index=df.index)
            log.info("preprocessing: read %s from the cache (%.0f s)", name,
                     time.perf_counter() - t0)
            return self._pre.dataset(X, df, name)
        if not self._build:
            raise FileNotFoundError(f"Preprocessing cache {path}: {problem}. Run "
                                    "scripts/prepare_data.py and upload the prep folder again.")
        ds = self._pre.transform(df, name)
        arr = ds.X.to_numpy()
        if arr.dtype != np.float32:
            raise TypeError(f"preprocessing: {name} is {arr.dtype}, not float32")
        _write_atomic(path, lambda p: _save_npy(p, arr))
        meta = self._meta()
        meta["splits"][name] = {**want, "sha256": _file_hash(path)}
        _write_atomic(self._dir / "meta.json", lambda p: p.write_text(json.dumps(meta, indent=2)))
        log.info("preprocessing: wrote %s to the cache %s", name, self._dir)
        return ds
        _write_atomic(path, lambda p: _save_npy(p, arr))
        meta = self._meta()   # read again, another run may have added a split
        meta["splits"][name] = want
        _write_atomic(self._dir / "meta.json", lambda p: p.write_text(json.dumps(meta, indent=2)))
        log.info("preprocessing: wrote %s to the cache %s", name, self._dir)
        return ds


def prepare(pre: Preprocessor, train_frame: pd.DataFrame, root: Path | None, dataset_id: str,
            force: bool = False, build: bool = False) -> Preprocessor | CachedPreprocessor:
    """Return a fitted preprocessor. It is read from the cache when the key matches.

    Only build=True (scripts/prepare_data.py) may make a new cache. Training stops if it is missing.
    """
    if root is None or dataset_id in ("", "unknown"):
        log.info("preprocessing: cache off, fitting on train")
        return pre.fit(train_frame)
    key, parts = cache_key(pre, dataset_id)
    folder = root / f"{pre.encoding}-{pre.numeric_transform}"   # the full key is in meta.json
    if folder.exists() and force:
        shutil.rmtree(folder)
    if (folder / "meta.json").exists():
        try:
            meta = json.loads((folder / "meta.json").read_text())
            if meta["key"] == key:
                with open(folder / "pre.pkl", "rb") as f:
                    fitted = pickle.load(f)
                if fitted.fitted:
                    log.info("preprocessing: cache hit %s", folder)
                    return CachedPreprocessor(fitted, folder, key, build)
        except Exception as e:   # a broken cache is rebuilt, never trusted
            log.warning("preprocessing: cannot read the cache (%s: %s), fitting again",
                        type(e).__name__, e)
            shutil.rmtree(folder, ignore_errors=True)
    if not build:
        raise FileNotFoundError(f"No preprocessing cache {folder}. Run scripts/prepare_data.py.")
    pre.fit(train_frame)
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(folder / "pre.pkl", lambda p: p.write_bytes(pickle.dumps(pre)))
    meta = {"key": key, "inputs": parts, "feature_names": pre.feature_names, "splits": {},
            "written_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _write_atomic(folder / "meta.json", lambda p: p.write_text(json.dumps(meta, indent=2,
                                                                          default=str)))
    log.info("preprocessing: fitted on train and started the cache %s", folder)
    return CachedPreprocessor(pre, folder, key, build)
