"""Download the Sparkov credit card fraud data from Kaggle into <OUT_ROOT>/datasets/sparkov/.

Use a separate OUT_ROOT for Sparkov so that nothing of IEEE-CIS is touched, for example
    OUT_ROOT=./sparkov_out uv run python scripts/download_sparkov.py

Needs the kaggle command and a Kaggle token (see scripts/download_ieee_cis.py). The dataset
slug is an argument. The default is kartik2112/fraud-detection. Check that it is the data you
want before you use it.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess

from fraud_exp.data.loading import resolve_data_root

ap = argparse.ArgumentParser()
ap.add_argument("--slug", default="kartik2112/fraud-detection")
ap.add_argument("--data-root", default=None)
a = ap.parse_args()

out = resolve_data_root(a.data_root) / "sparkov"
out.mkdir(parents=True, exist_ok=True)
if shutil.which("kaggle") is None:
    raise SystemExit("[ERROR] The kaggle command was not found. Run: pip install kaggle")
subprocess.run(["kaggle", "datasets", "download", "-d", a.slug, "-p", str(out), "--unzip"],
               check=True)
files = sorted(out.glob("*.csv"))
if not files:
    raise SystemExit(f"[ERROR] No csv file in {out}")
for f in files:
    print(f"{f.name}  {f.stat().st_size / 1e6:.1f} MB")
print(f"[OK] Files in {out}")
