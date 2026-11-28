"""Brain Tumor MRI dataset (Training/ and Testing/ folders, one sub-folder per class).

The public release merges three sources and contains exact and near duplicates,
some across its Training/Testing boundary, and no patient identifiers. We
therefore (i) group images by a 64-bit difference hash, (ii) drop every test
image whose hash group also occurs in training, and (iii) split validation
from training by hash group, so no near-identical slice sits on both sides of
any split. This removes duplicate leakage but cannot guarantee that different
slices of one patient never straddle a split; the paper states this.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from radiscan.mri import MRI_CLASSES

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def dhash(img_gray: np.ndarray, size: int = 8) -> int:
    small = cv2.resize(img_gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def read_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"unreadable image: {path}")
    return img


def crop_brain(gray: np.ndarray, margin: int = 4) -> np.ndarray:
    """Crop the black background around the head (largest bright component)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return gray
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if w * h < 0.05 * gray.size:
        return gray
    y0, x0 = max(y - margin, 0), max(x - margin, 0)
    return gray[y0 : y + h + margin, x0 : x + w + margin]


def preprocess(gray: np.ndarray, size: int = 256) -> np.ndarray:
    """Crop, resize, CLAHE -> uint8 (size, size)."""
    g = crop_brain(gray)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def to_tensor(g: np.ndarray) -> torch.Tensor:
    x = np.repeat((g.astype(np.float32) / 255.0)[..., None], 3, axis=2)
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def scan_folder(root: Path) -> pd.DataFrame:
    rows = []
    for split in ("Training", "Testing"):
        for ci, c in enumerate(MRI_CLASSES):
            d = root / split / c
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in EXTS:
                    rows.append({"path": str(p), "source_split": split, "label": ci})
    if not rows:
        raise FileNotFoundError(f"no Training/<class> images under {root}")
    return pd.DataFrame(rows)


def build_splits(root: Path, val_frac: float = 0.15, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    df = scan_folder(root)
    df["hash"] = [dhash(cv2.resize(read_gray(p), (256, 256))) for p in df["path"]]
    tr_hashes = set(df.loc[df.source_split == "Training", "hash"])
    test = df[df.source_split == "Testing"]
    leak = test["hash"].isin(tr_hashes)
    # conflicting labels inside a hash group are dropped everywhere
    lab_n = df.groupby("hash")["label"].nunique()
    conflict = set(lab_n[lab_n > 1].index)
    stats = {
        "images_total": int(len(df)),
        "test_dropped_duplicate_of_train": int(leak.sum()),
        "dropped_label_conflict": int(df["hash"].isin(conflict).sum()),
        "duplicate_groups_within_training": int((df[df.source_split == "Training"].groupby("hash").size() > 1).sum()),
    }
    df = df[~df["hash"].isin(conflict)]
    test = df[(df.source_split == "Testing") & ~df["hash"].isin(tr_hashes)].copy()
    test["split"] = "test"
    tr = df[df.source_split == "Training"].copy()
    # group-wise stratified validation split
    rng = random.Random(seed)
    groups = defaultdict(list)
    for h, lab in tr.groupby("hash")["label"].first().items():
        groups[lab].append(h)
    val_h = set()
    for lab, hs in groups.items():
        rng.shuffle(hs)
        val_h.update(hs[: int(round(val_frac * len(hs)))])
    tr["split"] = np.where(tr["hash"].isin(val_h), "val", "train")
    out = pd.concat([tr, test], ignore_index=True)
    for s in ("train", "val", "test"):
        sub = out[out.split == s]
        stats[s] = {"images": int(len(sub)), **{c: int((sub.label == i).sum()) for i, c in enumerate(MRI_CLASSES)}}
    hs = {s: set(out.loc[out.split == s, "hash"]) for s in ("train", "val", "test")}
    stats["hash_overlap"] = {"train-val": len(hs["train"] & hs["val"]), "train-test": len(hs["train"] & hs["test"]), "val-test": len(hs["val"] & hs["test"])}
    assert all(v == 0 for v in stats["hash_overlap"].values()), stats["hash_overlap"]
    return out, stats


class MRIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, size: int = 256, train: bool = False, cache: dict | None = None):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.size, self.train = size, train
        self.cache = cache if cache is not None else {}

    def __len__(self):
        return len(self.paths)

    def _img(self, i):
        p = self.paths[i]
        if p not in self.cache:
            self.cache[p] = preprocess(read_gray(p), self.size)
        return self.cache[p]

    def __getitem__(self, i):
        g = self._img(i)
        if self.train:
            g = augment(g)
        return {"image": to_tensor(g), "label": torch.tensor(self.labels[i])}


def augment(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    if random.random() < 0.5:
        g = g[:, ::-1]
    ang, sc = random.uniform(-15, 15), random.uniform(0.9, 1.1)
    tx, ty = random.uniform(-0.06, 0.06) * w, random.uniform(-0.06, 0.06) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += (tx, ty)
    g = cv2.warpAffine(np.ascontiguousarray(g), M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if random.random() < 0.8:
        a, b = random.uniform(0.85, 1.15), random.uniform(-15, 15)
        g = np.clip(g.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return g
