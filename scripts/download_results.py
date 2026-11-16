"""Download the T4 results of the paper from Google Drive and unzip them into the repository root.

Two zip files are shared on Drive. Each holds one results folder <OUT_ROOT>_<RUN_SUFFIX>:
    fraud_baselines_from_github_tuned_t4   IEEE-CIS, 5 seeds, 6 models
    sparkov_from_github_tuned_t4           Sparkov, 5 seeds, 6 models
After the download, paper/REPRODUCE.md (level 1) rebuilds every number, table and figure.

An existing results folder is kept and the download is skipped. With --force the old folder is
renamed to <folder>.old-<time> (never deleted) and the new one takes its place. The zip is removed
after a successful unzip, unless --keep-zip is given.

Needs gdown, in the dev group of pyproject.toml (uv sync installs it):
    uv run python scripts/download_results.py
    uv run python scripts/download_results.py --only sparkov
    uv run python scripts/download_results.py --force --keep-zip
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# results folder -> Google Drive file id of its zip
RESULTS = {
    "ieee-cis": ("fraud_baselines_from_github_tuned_t4", "1qzv3KI9FSx8PJbvC3w-luURMlMxfJGm9"),
    "sparkov": ("sparkov_from_github_tuned_t4", "14J4-GRYmX09wBUrWpkz0sTO_VDG6042Z"),
}
# a results folder is complete when these exist (see src/fraud_exp/experiments/layout.py)
REQUIRED = ["runs_log.csv", "tier1_multiseed"] + [f"tier1_seed_{s}/preds" for s in range(95, 100)]

ap = argparse.ArgumentParser()
ap.add_argument("--only", choices=sorted(RESULTS), nargs="+", default=sorted(RESULTS),
                help="which results to download (default: both)")
ap.add_argument("--dest", default=str(ROOT), help="folder that receives the results folders")
ap.add_argument("--force", action="store_true",
                help="replace an existing results folder (the old one is renamed, not deleted)")
ap.add_argument("--keep-zip", action="store_true", help="keep the zip file after the unzip")
a = ap.parse_args()

try:
    import gdown
except ImportError:
    raise SystemExit("[ERROR] gdown is not installed. Run: "
                     "uv sync (gdown is in the dev group)") from None

dest = Path(a.dest).resolve()
dest.mkdir(parents=True, exist_ok=True)


def safe_members(zf: zipfile.ZipFile, into: Path) -> list[zipfile.ZipInfo]:
    """Refuse members that would be written outside the target folder (zip slip)."""
    for m in zf.infolist():
        target = (into / m.filename).resolve()
        if not target.is_relative_to(into):
            raise SystemExit(f"[ERROR] unsafe path in the zip: {m.filename}")
    return zf.infolist()


def unzip(zip_path: Path, name: str) -> Path:
    """Unzip into a temporary folder next to the target, then return the results folder in it.

    The zip may hold the folder itself (<name>/...) or only its content. Both are accepted.
    """
    tmp = dest / f".{name}.unzip"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp, members=safe_members(zf, tmp.resolve()))
    inner = tmp / name
    return inner if inner.is_dir() else tmp


for key in a.only:
    name, file_id = RESULTS[key]
    target = dest / name
    print(f"\n== {key}: {name}")
    if target.exists() and not a.force:
        print(f"[SKIP] {target} exists. Use --force to replace it.")
        continue

    zip_path = dest / f"{name}.zip"
    if zip_path.exists():
        print(f"[INFO] using the zip already downloaded: {zip_path}")
    else:
        out = gdown.download(id=file_id, output=str(zip_path), quiet=False)
        if out is None or not zip_path.exists():
            raise SystemExit(f"[ERROR] download failed for {key}. Check that the file is shared "
                             "with 'Anyone with the link'.")
    if not zipfile.is_zipfile(zip_path):
        raise SystemExit(f"[ERROR] {zip_path} is not a zip file. Drive may have returned an "
                         "HTML page (quota or permission). Delete it and try again later.")

    src = unzip(zip_path, name)
    missing = [r for r in REQUIRED if not (src / r).exists()]
    if missing:
        raise SystemExit(f"[ERROR] the zip of {key} misses {missing}. Nothing was replaced. "
                         f"The unzipped files are in {src}")

    if target.exists():
        backup = target.with_name(f"{name}.old-{dt.datetime.now():%Y%m%d-%H%M%S}")
        target.rename(backup)
        print(f"[INFO] old folder kept as {backup}")
    shutil.move(str(src), str(target))
    tmp = dest / f".{name}.unzip"
    if tmp.exists():
        shutil.rmtree(tmp)
    if not a.keep_zip:
        zip_path.unlink()
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1e9
    print(f"[OK] {target} ({size:.1f} GB)")

print("\nNext: rebuild the numbers, tables and figures with paper/REPRODUCE.md (level 1). "
      "git status shows any file that differs from the committed results.")
