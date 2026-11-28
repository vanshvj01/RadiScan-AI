"""Slice datasets laid out as ``<split>/<class folder>/<image>``.

Supported layouts: ``train/ valid/ test/`` (the Kaggle Chest CT-Scan images
release, whose class folders carry staging suffixes such as
``adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib``; a folder is mapped to the class
whose name it starts with) and ``Training/ Testing/``.

Public slice collections contain duplicates and no patient identifiers. We
group images by a 64-bit difference hash and remove every validation or test
image whose hash also occurs in an earlier split (train < val < test), and drop
hash groups with conflicting labels. This removes duplicate leakage but cannot
guarantee that different slices of one patient never straddle a split.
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

from radiscan.series import DEFAULT_PROFILE, PROFILES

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


def crop_body(gray: np.ndarray, margin: int = 4) -> np.ndarray:
    """Crop the black background around the body or head (largest bright component)."""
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
    g = crop_body(gray)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def to_tensor(g: np.ndarray) -> torch.Tensor:
    x = np.repeat((g.astype(np.float32) / 255.0)[..., None], 3, axis=2)
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


SPLIT_NAMES = {"train": "train", "training": "train", "valid": "val", "val": "val", "validation": "val", "test": "test", "testing": "test"}


def _class_of(folder: str, classes) -> int | None:
    f = folder.lower().replace(" ", ".").replace("_", ".")
    for i, c in enumerate(sorted(classes, key=len, reverse=True)):
        if f.startswith(c.lower()):
            return list(classes).index(c)
    return None


def scan_folder(root: Path, classes) -> pd.DataFrame:
    rows = []
    for sd in sorted(p for p in root.iterdir() if p.is_dir()):
        split = SPLIT_NAMES.get(sd.name.lower())
        if split is None:
            continue
        for cd in sorted(p for p in sd.iterdir() if p.is_dir()):
            ci = _class_of(cd.name, classes)
            if ci is None:
                continue
            for p in sorted(cd.rglob("*")):
                if p.suffix.lower() in EXTS:
                    rows.append({"path": str(p), "source_split": split, "label": ci, "folder": cd.name})
    if not rows:
        raise FileNotFoundError(f"no <split>/<class>/ images under {root}")
    return pd.DataFrame(rows)


def find_root(base: Path, classes, depth: int = 4) -> Path:
    """The directory under ``base`` whose children include a train and a test split."""
    frontier = [base]
    for _ in range(depth + 1):
        nxt = []
        for d in frontier:
            kids = {p.name.lower(): p for p in d.iterdir() if p.is_dir()} if d.is_dir() else {}
            if {"train", "training"} & set(kids) and {"test", "testing"} & set(kids):
                return d
            nxt.extend(kids.values())
        frontier = nxt
    raise FileNotFoundError(f"no train/test split folders under {base}")


def build_splits(root: Path, classes=None, val_frac: float = 0.15, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    classes = tuple(classes or PROFILES[DEFAULT_PROFILE]["classes"])
    df = scan_folder(root, classes)
    df["hash"] = [dhash(cv2.resize(read_gray(p), (256, 256))) for p in df["path"]]
    lab_n = df.groupby("hash")["label"].nunique()
    conflict = set(lab_n[lab_n > 1].index)
    stats = {"images_total": int(len(df)), "dropped_label_conflict": int(df["hash"].isin(conflict).sum()),
             "source_splits": {k: int(v) for k, v in df["source_split"].value_counts().items()}}
    df = df[~df["hash"].isin(conflict)].copy()
    if not (df.source_split == "val").any():  # carve validation from train by hash group
        rng = random.Random(seed)
        groups = defaultdict(list)
        for h, lab in df[df.source_split == "train"].groupby("hash")["label"].first().items():
            groups[lab].append(h)
        val_h = set()
        for hs in groups.values():
            rng.shuffle(hs)
            val_h.update(hs[: int(round(val_frac * len(hs)))])
        df.loc[(df.source_split == "train") & df["hash"].isin(val_h), "source_split"] = "val"
    df["split"] = df["source_split"]
    seen: set = set()
    keep = np.ones(len(df), bool)
    for s in ("train", "val", "test"):
        m = (df["split"] == s).to_numpy()
        dup = m & df["hash"].isin(seen).to_numpy()
        stats[f"{s}_dropped_duplicate_of_earlier_split"] = int(dup.sum())
        keep &= ~dup
        seen |= set(df.loc[m & ~dup, "hash"])
    out = df[keep].reset_index(drop=True)
    for s in ("train", "val", "test"):
        sub = out[out.split == s]
        stats[s] = {"images": int(len(sub)), **{c: int((sub.label == i).sum()) for i, c in enumerate(classes)}}
    hs = {s: set(out.loc[out.split == s, "hash"]) for s in ("train", "val", "test")}
    stats["hash_overlap"] = {"train-val": len(hs["train"] & hs["val"]), "train-test": len(hs["train"] & hs["test"]), "val-test": len(hs["val"] & hs["test"])}
    assert all(v == 0 for v in stats["hash_overlap"].values()), stats["hash_overlap"]
    stats["classes"] = list(classes)
    return out, stats


class SliceDataset(Dataset):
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
