"""Brain-MRI extension: train + every paper experiment in one Kaggle job.

Kaggle notebook (GPU, Internet on), input: Brain Tumor MRI Dataset
(masoudnickparvar/brain-tumor-mri-dataset):

    !git clone -q -b optimise-full-data https://github.com/vanshvj01/RadiScan-AI.git /kaggle/working/repo
    !cd /kaggle/working/repo && python paper/kaggle_mri_run.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("KAGGLE_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def find_root() -> Path:
    cands = [INPUT / "datasets" / "masoudnickparvar" / "brain-tumor-mri-dataset", INPUT / "brain-tumor-mri-dataset"]
    for c in cands:
        for r in (c, *(c.iterdir() if c.is_dir() else [])):
            if (r / "Training").is_dir() and (r / "Testing").is_dir():
                return r
    for d1 in INPUT.iterdir():  # shallow search, at most 4 levels
        for p in [d1, *d1.glob("*"), *d1.glob("*/*"), *d1.glob("*/*/*")]:
            if p.is_dir() and (p / "Training").is_dir() and (p / "Testing").is_dir():
                return p
    raise SystemExit("Brain Tumor MRI dataset not attached")


def sh(cmd):
    log("$", cmd)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=f"{REPO / 'src'}:{REPO}")
    return subprocess.run(cmd, shell=True, cwd=REPO, env=env).returncode


def main():
    root = find_root()
    log("data root", root)
    run = WORK / "mri_run"
    epochs = os.environ.get("MRI_EPOCHS", "15")
    rc = sh(f"python -m radiscan.mri.train --data-root {root} --out {run} --epochs {epochs} --workers {os.environ.get('MRI_WORKERS', '4')} {os.environ.get('MRI_EXTRA', '')}")
    assert rc == 0, "training failed"
    rc = sh(f"python -m paper.mri_experiments --run {run} --out {run / 'results'} --s-max 50")
    b = WORK / "mri_bundle"
    b.mkdir(exist_ok=True)
    for f in [*run.glob("*.json"), *(run / "results").glob("*")]:
        if f.is_file():
            shutil.copy(f, b / f.name)
    shutil.copy(run / "mri_model.pth", b / "mri_model.pth")
    shutil.make_archive(str(WORK / "mri_bundle"), "zip", b)
    log("done rc", rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
