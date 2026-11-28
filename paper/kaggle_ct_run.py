"""CD-player extension (chest CT): train + every paper experiment in one Kaggle job.

Kaggle notebook (GPU, Internet on), input: Chest CT-Scan images
(mohamedhanyyy/chest-ctscan-images):

    !git clone -q -b optimise-full-data https://github.com/vanshvj01/RadiScan-AI.git /kaggle/working/repo
    !cd /kaggle/working/repo && python paper/kaggle_ct_run.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src")]
WORK = Path(os.environ.get("KAGGLE_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def sh(cmd):
    log("$", cmd)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=f"{REPO / 'src'}:{REPO}")
    return subprocess.run(cmd, shell=True, cwd=REPO, env=env).returncode


def main():
    from radiscan.series import PROFILES
    from radiscan.series.data import find_root

    root = None
    for cand in (INPUT / "datasets" / "mohamedhanyyy" / "chest-ctscan-images", INPUT / "chest-ctscan-images", INPUT):
        try:
            root = find_root(cand, PROFILES["chest_ct"]["classes"])
            break
        except (FileNotFoundError, OSError):
            continue
    if root is None:
        raise SystemExit("Chest CT-Scan images dataset not attached")
    log("data root", root)
    run = WORK / "ct_run"
    epochs = os.environ.get("CT_EPOCHS", "40")
    rc = sh(f"python -m radiscan.series.train --data-root {root} --out {run} --epochs {epochs} --patience 8 --batch 16 "
            f"--workers {os.environ.get('CT_WORKERS', '4')} {os.environ.get('CT_EXTRA', '')}")
    assert rc == 0, "training failed"
    rc = sh(f"python -m paper.series_experiments --run {run} --out {run / 'results'} --s-max 50")
    b = WORK / "ct_bundle"
    b.mkdir(exist_ok=True)
    for f in [*run.glob("*.json"), *(run / "results").glob("*")]:
        if f.is_file():
            shutil.copy(f, b / f.name)
    shutil.copy(run / "slice_model.pth", b / "slice_model.pth")
    shutil.make_archive(str(WORK / "ct_bundle"), "zip", b)
    log("done rc", rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
