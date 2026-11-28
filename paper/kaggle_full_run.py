"""Full-data CheXpert training + every paper experiment, in one Kaggle job.

Kaggle notebook (GPU on, Internet on), inputs: CheXpert-v1.0-small
(ashery/chexpert) and the output of radiscan-chexpert-training (for the
original validation/test split files):

    !git clone -q -b optimise-full-data https://github.com/vanshvj01/RadiScan-AI.git /kaggle/working/repo
    !cd /kaggle/working/repo && PYTHONUNBUFFERED=1 python paper/kaggle_full_run.py

Stages (each writes its outputs immediately, so a timeout keeps what is done):
1. Build splits: the original validation and test partitions (4,000 images
   each, unchanged), and a training partition of *all* remaining frontal
   images of patients not in them (~1.8 lakh images).
2. Cache every image once to local disk (cropped, CLAHE, 320 px).
3. Train (stabilised schedule, fp32 losses), calibrate, tune thresholds and
   the deferral tolerance on validation.
4. paper.reviewer_experiments on the new checkpoint (test split).
5. paper.run_ablations under a fixed reduced budget, time permitting.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
WORK = Path(os.environ.get("KAGGLE_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("KAGGLE_TMP", "/kaggle/tmp" if Path("/kaggle/tmp").exists() else "/tmp"))
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
T0 = time.time()
BUDGET_H = float(os.environ.get("BUDGET_HOURS", "11.0"))
EPOCHS = int(os.environ.get("EPOCHS", "5"))


def log(*a):
    print(f"[{(time.time() - T0) / 3600:5.2f} h]", *a, flush=True)


def sh(cmd: str, check=True) -> int:
    log("$", cmd)
    env = dict(os.environ, PYTHONUNBUFFERED="1",
               PYTHONPATH=f"{REPO / 'src'}:{REPO}:" + os.environ.get("PYTHONPATH", ""))
    return subprocess.run(cmd, shell=True, check=check, cwd=REPO, env=env).returncode


def first_existing(cands):
    for c in cands:
        if c.exists():
            return c
    return None


def locate():
    """Known Kaggle mount points only -- never walk the 224k-image tree."""
    ds_roots = [INPUT / "datasets" / "ashery" / "chexpert", INPUT / "chexpert"]
    ds = first_existing(ds_roots)
    assert ds, f"CheXpert not attached (looked in {ds_roots})"
    train_csv = first_existing([ds / "train.csv", ds / "CheXpert-v1.0-small" / "train.csv"])
    assert train_csv, f"train.csv not found under {ds}"
    nb = first_existing([INPUT / "notebooks" / "vanshvijayvargiya" / "radiscan-chexpert-training",
                         INPUT / "radiscan-chexpert-training"])
    assert nb, "attach the output of radiscan-chexpert-training"
    splits = nb / "data" / "splits"
    assert (splits / "test.csv").exists(), f"original splits missing in {splits}"
    rel = str(pd.read_csv(train_csv, nrows=1)["Path"].iloc[0])
    for root in (train_csv.parent, train_csv.parent.parent):
        if (root / rel).exists():
            return root, train_csv, splits, nb, False
        if (root / rel.split("/", 1)[-1]).exists():
            return root, train_csv, splits, nb, True
    raise SystemExit(f"cannot resolve image path {rel}")


def pid(p: str) -> str:
    import re
    m = re.search(r"(patient\d+)", p)
    return m.group(1) if m else p


def build_splits(train_csv, splits, strip) -> Path:
    out = WORK / "data" / "splits_full"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train.csv").exists():
        return out
    df = pd.read_csv(train_csv)
    if strip:
        df["Path"] = df["Path"].str.split("/", n=1).str[-1]
    df = df[df["Frontal/Lateral"].astype(str).str.lower().str.startswith("frontal")]
    val = pd.read_csv(splits / "val.csv")
    test = pd.read_csv(splits / "test.csv")
    held = set(val["Path"].map(pid)) | set(test["Path"].map(pid))
    train = df[~df["Path"].map(pid).isin(held)]
    assert not (set(train["Path"].map(pid)) & held), "patient leakage"
    assert not (set(val["Path"].map(pid)) & set(test["Path"].map(pid))), "val/test leakage"
    train.to_csv(out / "train.csv", index=False)
    val.to_csv(out / "val.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    log(f"splits: train {len(train)} imgs / {train['Path'].map(pid).nunique()} patients; "
        f"val {len(val)}; test {len(test)}; patient overlap 0 (asserted)")
    return out


def write_cfg(path: Path, data_dir: Path, splits: Path, epochs: int, ckpt: Path, logs: Path):
    path.write_text(f"""data:
  dataset: chexpert
  data_dir: {data_dir}
  train_csv: {splits}/train.cached.csv
  val_csv: {splits}/val.cached.csv
  test_csv: {splits}/test.cached.csv
  image_size: 320
  uncertain_policy: lsr
  lsr_low: 0.05
  lsr_high: 0.85
  num_workers: {os.environ.get("NUM_WORKERS", "4")}
  balanced_sampling: true
  frontal_only: true
  auto_crop: true
  preprocessed: true
model:
  backbone: densenet121
  pretrained: {os.environ.get("PRETRAINED", "true")}
  dropout: 0.2
  fracture_head: true
  confidence_head: true
loss:
  kind: asl
train:
  epochs: {epochs}
  batch_size: {os.environ.get("BATCH", "64")}
  lr: 0.0001
  head_lr_mult: 3.0
  weight_decay: 0.0001
  warmup_epochs: 1
  scheduler: cosine
  amp: true
  ema_decay: 0.999
  grad_clip: 5.0
  early_stopping_patience: 2
  freeze_backbone_epochs: 0
  mixup_alpha: 0.2
  seed: 42
  checkpoint_dir: {ckpt}
  log_dir: {logs}
  monitor: val_mean_auc
inference:
  mc_dropout_samples: 20
  tta_hflip: true
""")


def bundle():
    b = WORK / "final_bundle"
    b.mkdir(exist_ok=True)
    for src in [WORK / "reviewer", WORK / "ablation", WORK / "logs"]:
        if src.exists():
            for f in src.glob("*"):
                if f.is_file() and f.suffix in (".json", ".csv", ".png", ".txt", ".yaml"):
                    shutil.copy(f, b / (f"{src.name}_{f.name}" if src.name == "logs" else f.name))
    for f in (WORK / "full.yaml", WORK / "timing.json"):
        if f.exists():
            shutil.copy(f, b / f.name)
    shutil.make_archive(str(WORK / "final_bundle"), "zip", b)


def main() -> int:
    timing = {}
    root, train_csv, splits_orig, nb, strip = locate()
    log("data root", root, "| strip", strip, "| original splits", splits_orig)
    splits = build_splits(train_csv, splits_orig, strip)

    cache = TMP / "chexpert320"
    t = time.time()
    if not (splits / "test.cached.csv").exists():
        TMP.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(TMP).free / 1e9
        log(f"caching images to {cache} (free {free:.0f} GB)")
        sh(f"python -m radiscan.cli.cache_images --data-dir {root} --out-dir {cache} "
           f"--csv {splits}/val.csv {splits}/test.csv {splits}/train.csv --size 320 --workers 32")
    timing["cache_minutes"] = (time.time() - t) / 60

    cfg = WORK / "full.yaml"
    write_cfg(cfg, cache, splits, EPOCHS, WORK / "checkpoints", WORK / "logs")
    ckpt = WORK / "checkpoints" / "best_model.pth"
    t = time.time()
    if not ckpt.exists() or not (WORK / "logs" / "final_summary.json").exists():
        sh(f"python -m radiscan.cli.train --config {cfg} --no-verify")
    timing["train_minutes"] = (time.time() - t) / 60
    (WORK / "timing.json").write_text(json.dumps(timing, indent=2))
    bundle()

    t = time.time()
    if not (WORK / "reviewer" / "results.json").exists():
        sh(f"python -m paper.reviewer_experiments --config {cfg} --checkpoint {ckpt} "
           f"--out {WORK / 'reviewer'} --s-max 50 --batch-size 64 --workers 4"
           + (" --skip-bench" if os.environ.get("SKIP_BENCH") == "1" else ""), check=False)
    timing["experiments_minutes"] = (time.time() - t) / 60
    (WORK / "timing.json").write_text(json.dumps(timing, indent=2))
    bundle()

    # ablations: one arm at a time while the budget allows (~25 min per arm)
    from paper.run_ablations import ARMS
    t = time.time()
    arms = os.environ.get("ARMS", " ".join(ARMS)).split()
    for arm in arms:
        if (time.time() - T0) / 3600 > BUDGET_H - 0.6:
            log("budget reached; skipping remaining ablation arms")
            break
        sh(f"python -m paper.run_ablations --config {cfg} --out {WORK / 'ablation'} "
           f"--train-images {os.environ.get('ABL_IMAGES', '20000')} --epochs {os.environ.get('ABL_EPOCHS', '8')} --arms {arm}", check=False)
        bundle()
    timing["ablation_minutes"] = (time.time() - t) / 60
    try:
        import torch
        timing["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    timing["total_hours"] = (time.time() - T0) / 3600
    (WORK / "timing.json").write_text(json.dumps(timing, indent=2))
    bundle()
    log("done", json.dumps(timing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
