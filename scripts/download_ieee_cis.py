#!/usr/bin/env python3
"""Download IEEE-CIS Fraud Detection (Kaggle) into datasets/ieee-cis/.

Competition: https://www.kaggle.com/c/ieee-fraud-detection

Prerequisites
-------------
1. Kaggle account; accept the competition rules on the website.
2. Auth (any one):
   - ``~/.kaggle/access_token`` (recommended; Generate New Token on Kaggle settings)
   - ``KAGGLE_API_TOKEN`` env var
   - legacy ``~/.kaggle/kaggle.json`` or ``KAGGLE_USERNAME`` + ``KAGGLE_KEY``
3. ``pip install kaggle`` (or ``conda install -c conda-forge kaggle``).

Usage
-----
    python scripts/download_ieee_cis.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "ieee-fraud-detection"
REQUIRED = ("train_transaction.csv",)
OPTIONAL = (
    "train_identity.csv",
    "test_transaction.csv",
    "test_identity.csv",
    "sample_submission.csv",
)

from fraud_exp.data.loading import resolve_data_root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = resolve_data_root() / "ieee-cis"
ACCESS_TOKEN_PATHS = (
    Path.home() / ".kaggle" / "access_token",
    Path.home() / ".config" / "kaggle" / "access_token",
)
LEGACY_JSON_PATHS = (
    Path.home() / ".kaggle" / "kaggle.json",
    Path.home() / ".config" / "kaggle" / "kaggle.json",
)


def _have_kaggle_creds() -> bool:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    for p in ACCESS_TOKEN_PATHS + LEGACY_JSON_PATHS:
        if p.is_file() and p.stat().st_size > 0:
            return True
    return False


def _ensure_api_token_env() -> None:
    """Export KAGGLE_API_TOKEN from ~/.kaggle/access_token if unset."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return
    for p in ACCESS_TOKEN_PATHS:
        if p.is_file():
            token = p.read_text().strip()
            if token:
                os.environ["KAGGLE_API_TOKEN"] = token
                return


def _kaggle_cli() -> str | None:
    return shutil.which("kaggle")


def _explain_download_failure(exc: BaseException) -> None:
    msg = str(exc)
    if "403" in msg or "Forbidden" in msg:
        raise SystemExit(
            "Kaggle returned 403 Forbidden — auth works, but data access is denied.\n"
            "Fix (in a browser, signed into the same account as the API token):\n"
            f"  1. Open https://www.kaggle.com/competitions/{COMPETITION}/rules\n"
            "  2. Click Join Competition / Late Submission / I Understand and Accept.\n"
            "  3. If prompted, verify phone number on your Kaggle account.\n"
            "  4. Confirm the Data tab shows Download All (not a rules wall).\n"
            "Then re-run: python scripts/download_ieee_cis.py"
        ) from exc
    raise SystemExit(f"Download failed: {exc}") from exc


def _download_via_cli(out: Path) -> None:
    _ensure_api_token_env()
    cmd = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        COMPETITION,
        "-p",
        str(out),
    ]
    print("+", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        _explain_download_failure(e)


def _download_via_api(out: Path) -> None:
    _ensure_api_token_env()
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as e:
        raise SystemExit(
            "Neither the `kaggle` CLI nor the `kaggle` Python package was found.\n"
            "Install with:  pip install kaggle\n"
            "Then re-run this script."
        ) from e
    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {COMPETITION} -> {out}", flush=True)
    api.competition_download_files(COMPETITION, path=str(out), quiet=False)


def _download_via_kagglehub(out: Path) -> bool:
    """Optional path used by newer tokens; returns False if kagglehub missing."""
    _ensure_api_token_env()
    try:
        import kagglehub
    except ImportError:
        return False
    print(f"Downloading via kagglehub: {COMPETITION} -> {out}", flush=True)
    cached = Path(
        kagglehub.competition_download(COMPETITION, force_download=False)
    )
    out.mkdir(parents=True, exist_ok=True)
    if cached.is_dir():
        for src in cached.iterdir():
            dest = out / src.name
            if src.is_file():
                shutil.copy2(src, dest)
            elif src.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(src, dest)
    elif cached.is_file():
        shutil.copy2(cached, out / cached.name)
    else:
        raise SystemExit(f"kagglehub returned unexpected path: {cached}")
    return True


def _unzip_all(out: Path) -> None:
    for zpath in sorted(out.glob("*.zip")):
        print(f"Extracting {zpath.name}", flush=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(out)
        zpath.unlink()


def _verify(out: Path) -> None:
    missing = [name for name in REQUIRED if not (out / name).is_file()]
    if missing:
        raise SystemExit(
            f"Download finished but required file(s) missing under {out}: {missing}\n"
            "Accept the competition rules at:\n"
            f"  https://www.kaggle.com/c/{COMPETITION}/rules\n"
            "then re-run."
        )
    present_opt = [n for n in OPTIONAL if (out / n).is_file()]
    print(f"OK: required {list(REQUIRED)} present under {out}")
    if present_opt:
        print(f"Also present: {present_opt}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Destination directory (default: {DEFAULT_OUT})",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if train_transaction.csv already exists",
    )
    args = ap.parse_args()
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    tx = out / "train_transaction.csv"
    if tx.is_file() and not args.force:
        print(f"Already present: {tx} (use --force to re-download)")
        _verify(out)
        return 0

    if not _have_kaggle_creds():
        raise SystemExit(
            "Kaggle credentials not found.\n"
            "1. Create an API token: https://www.kaggle.com/settings\n"
            "2. Place it at ~/.kaggle/access_token (chmod 600), or set\n"
            "   KAGGLE_API_TOKEN, or use legacy ~/.kaggle/kaggle.json.\n"
            "3. Accept the competition rules:\n"
            f"   https://www.kaggle.com/c/{COMPETITION}/rules"
        )

    # Prefer CLI / API; fall back to kagglehub for access_token-only setups.
    if _kaggle_cli():
        _download_via_cli(out)
    else:
        try:
            _download_via_api(out)
        except SystemExit:
            if not _download_via_kagglehub(out):
                raise
        except Exception:
            if not _download_via_kagglehub(out):
                raise

    _unzip_all(out)
    _verify(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
