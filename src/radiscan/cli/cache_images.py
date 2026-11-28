"""Pre-process a dataset once into a local, model-ready image cache.

    python -m radiscan.cli.cache_images --data-dir <root> --out-dir /kaggle/tmp/cache \
        --csv train.csv val.csv test.csv --size 320 --workers 8

Each image is read once, auto-cropped, contrast-enhanced (CLAHE) and resized to
``size x size``, then written as a high-quality JPEG on local disk. Training
then reads small local files instead of re-decoding and re-processing every
original on every epoch -- on Kaggle, where /kaggle/input is a network mount,
the original pipeline spent most of each epoch waiting on I/O and CPU
pre-processing (~40 images/s).

For every input CSV a sibling ``<name>.cached.csv`` is written whose path
column points into the cache; set ``data.preprocessed: true`` so the loader
does not crop or apply CLAHE a second time. Inference is unchanged: the
predictor still crops and applies CLAHE to raw uploads, exactly as here.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

from radiscan.data.enhance import enhance
from radiscan.data.loader import load_image
from radiscan.data.transforms import apply_clahe


def _resolve(data_dir: Path, rel: str) -> Path:
    p = data_dir / rel
    if p.exists():
        return p
    parts = Path(rel).parts
    return data_dir / Path(*parts[1:]) if len(parts) > 1 else p


def _process(args):
    src, dst, size, auto_crop = args
    if dst.exists():
        return True
    try:
        img, _ = load_image(src)
    except Exception:
        return False
    if auto_crop:
        img = enhance(img, reduce_noise=False, max_side=None).image
    img = apply_clahe(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return bool(cv2.imwrite(str(dst), gray, [cv2.IMWRITE_JPEG_QUALITY, 95]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--workers", type=int, default=max(os.cpu_count() or 2, 2) * 2)
    ap.add_argument("--no-auto-crop", action="store_true")
    args = ap.parse_args(argv)

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for csv in args.csv:
        df = pd.read_csv(csv)
        col = next(c for c in ("Path", "path", "image_path", "Image Index") if c in df.columns)
        rels = df[col].astype(str).tolist()
        jobs = [
            (_resolve(data_dir, r), out_dir / Path(r).with_suffix(".jpg"), args.size, not args.no_auto_crop)
            for r in rels
        ]
        ok = 0
        # I/O-bound on network mounts: threads overlap the reads; OpenCV
        # releases the GIL during decode and the image operations.
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, good in enumerate(ex.map(_process, jobs, chunksize=64), 1):
                ok += bool(good)
                if i % 5000 == 0:
                    print(f"  {csv}: {i}/{len(jobs)}", flush=True)
        if ok != len(jobs):
            raise SystemExit(f"{csv}: {len(jobs) - ok} images failed to cache -- refusing to continue")
        df[col] = [str(Path(r).with_suffix(".jpg")) for r in rels]
        out_csv = Path(csv).with_suffix(".cached.csv")
        df.to_csv(out_csv, index=False)
        print(f"cached {ok} images from {csv} -> {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
