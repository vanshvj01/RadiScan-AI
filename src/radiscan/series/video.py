"""The "CD player": frames from a video or a DICOM series -> study-level result.

Patients often receive their CT or MRI on a CD/DVD holding a DICOM series and a
viewer; a screen recording or phone video of the series being scrolled is also
common. ``load_frames`` accepts either:

* a video file (mp4, avi, mov, webm, mkv),
* a zip archive or folder of DICOM files (sorted by InstanceNumber, then
  SliceLocation), or of ordinary images.

Each kept frame is classified with MC Dropout. The study-level decision uses the
frames that look most abnormal, because a tumour is visible on a minority of
slices: ``p_abnormal(frame) = 1 - p(normal)``, the study abnormality score is the mean
over the top-k frames, the finding is the argmax of the summed abnormal-class
probabilities over those frames, and the study is deferred when the score lies
in an indeterminate band, when the top frames disagree on the finding, or when the
key frame's MC spread exceeds the validation-selected tolerance.
"""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from radiscan.series.data import dhash, preprocess, to_tensor
from radiscan.series.model import mc_predict

VIDEO_EXT = {".mp4", ".avi", ".mov", ".webm", ".mkv", ".m4v", ".mpg", ".mpeg"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _video_frames(path: Path, every_s: float = 0.25, max_frames: int = 400):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("could not open the video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(fps * every_s)), 1)
    out, i = [], 0
    while len(out) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append((i / fps, cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))
        i += 1
    cap.release()
    return out, {"fps": fps, "decoded_frames": i}


def _dicom_to_gray(ds) -> np.ndarray:
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = arr[..., :3].mean(-1)
    slope, inter = float(getattr(ds, "RescaleSlope", 1) or 1), float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + inter
    wc, ww = getattr(ds, "WindowCenter", None), getattr(ds, "WindowWidth", None)
    if wc is not None and ww is not None:
        wc = float(wc[0] if hasattr(wc, "__len__") and not isinstance(wc, str) else wc)
        ww = float(ww[0] if hasattr(ww, "__len__") and not isinstance(ww, str) else ww)
        lo, hi = wc - ww / 2, wc + ww / 2
    else:
        lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = 1 - arr
    return (arr * 255).astype(np.uint8)


def _series_frames(files: list[tuple[str, bytes]]):
    import pydicom

    dicoms, images = [], []
    for name, data in files:
        low = name.lower()
        if any(low.endswith(e) for e in IMG_EXT):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                images.append((name, img))
            continue
        try:
            ds = pydicom.dcmread(io.BytesIO(data), force=True)
            if "PixelData" not in ds:
                continue
            if getattr(ds, "NumberOfFrames", 1) and int(getattr(ds, "NumberOfFrames", 1)) > 1:
                arr = ds.pixel_array
                for k in range(arr.shape[0]):
                    dicoms.append((int(getattr(ds, "InstanceNumber", 0) or 0), k, name, _norm(arr[k])))
            else:
                dicoms.append((int(getattr(ds, "InstanceNumber", 0) or 0), float(getattr(ds, "SliceLocation", 0) or 0), name, _dicom_to_gray(ds)))
        except Exception:
            continue
    if dicoms:
        dicoms.sort(key=lambda t: (t[0], t[1], t[2]))
        return [(float(i), g) for i, (_, _, _, g) in enumerate(dicoms)], {"source": "dicom", "slices": len(dicoms)}
    images.sort(key=lambda t: t[0])
    return [(float(i), g) for i, (_, g) in enumerate(images)], {"source": "images", "slices": len(images)}


def _norm(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.5])
    return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def load_frames(source: str | Path | bytes, filename: str | None = None, every_s: float = 0.25):
    """Return ``[(t, gray_uint8), ...]`` and metadata for a video, zip or folder."""
    name = (filename or (str(source) if not isinstance(source, bytes) else "upload")).lower()
    suffix = Path(name).suffix
    if isinstance(source, (str, Path)) and Path(source).is_dir():
        files = [(str(p), p.read_bytes()) for p in sorted(Path(source).rglob("*")) if p.is_file()]
        return _series_frames(files)
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if suffix in VIDEO_EXT:
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            frames, meta = _video_frames(Path(tmp.name), every_s=every_s)
        return frames, {"source": "video", **meta}
    if suffix == ".zip" or data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            files = [(n, zf.read(n)) for n in zf.namelist() if not n.endswith("/")]
        return _series_frames(files)
    return _series_frames([(name, data)])  # a single DICOM or image


def select_frames(frames, min_body_frac: float = 0.08, dedup_bits: int = 3, max_keep: int = 160):
    """Drop blank/menu frames and near-duplicates (a paused video repeats frames)."""
    kept, last = [], None
    for t, g in frames:
        if g.ndim != 2 or g.size == 0:
            continue
        _, th = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if (th > 0).mean() < min_body_frac or g.std() < 8:
            continue
        h = dhash(cv2.resize(g, (256, 256)))
        if last is not None and _hamming(h, last) <= dedup_bits:
            continue
        kept.append((t, g))
        last = h
    if len(kept) > max_keep:
        idx = np.linspace(0, len(kept) - 1, max_keep).round().astype(int)
        kept = [kept[i] for i in idx]
    return kept


@torch.no_grad()
def analyse_study(model, frames, device="cpu", n_samples: int = 20, top_k: int = 5, tau: float | None = None,
                  band: tuple[float, float] = (0.35, 0.65), batch: int = 32, size: int = 256) -> dict:
    """Per-frame MC predictions and the aggregated study-level decision."""
    if not frames:
        raise ValueError("no usable frames found (blank, menu or unreadable input)")
    proc = [preprocess(g, size) for _, g in frames]
    means, stds, mis = [], [], []
    for i in range(0, len(proc), batch):
        x = torch.stack([to_tensor(g) for g in proc[i : i + batch]]).to(device)
        r = mc_predict(model, x, n_samples=n_samples)
        means.append(r["mean"]), stds.append(r["std"]), mis.append(r["mutual_information"])
    mu, sd, mi = np.concatenate(means), np.concatenate(stds), np.concatenate(mis)
    classes = list(model.classes)
    nt = classes.index(model.normal_class)
    disp = model.display
    tumour_idx = [i for i in range(len(classes)) if i != nt]
    p_t = 1.0 - mu[:, nt]
    k = min(top_k, len(frames))
    top = np.argsort(-p_t)[:k]
    score = float(p_t[top].mean())
    type_mass = mu[top][:, tumour_idx].sum(0)
    t_type = classes[tumour_idx[int(type_mass.argmax())]]
    frame_types = [classes[tumour_idx[int(mu[i, tumour_idx].argmax())]] for i in top]
    agree = float(np.mean([ft == t_type for ft in frame_types]))
    key = int(top[0])
    key_sd = float(sd[key, int(mu[key].argmax())])
    reasons = []
    if band[0] <= score <= band[1]:
        reasons.append(f"abnormality score {score:.2f} lies in the indeterminate band {band[0]:.2f}-{band[1]:.2f}")
    if score > band[1] and agree < 0.6:
        reasons.append(f"top frames disagree on the finding ({agree:.0%} agreement)")
    if tau is not None and np.isfinite(tau) and key_sd >= tau:
        reasons.append(f"MC spread on the key frame {key_sd:.3f} exceeds tolerance {tau:.3f}")
    if score > band[1]:
        label = t_type
    elif score < band[0]:
        label = model.normal_class
    else:
        label = None
    return {
        "decision": "deferred" if reasons else "reported",
        "label": label,
        "label_display": disp.get(label, label) if label else "Indeterminate",
        "abnormal_score": score,
        "modality": model.title,
        "normal_class": model.normal_class,
        "display": disp,
        "type_probabilities": {classes[i]: float(type_mass[j] / max(type_mass.sum(), 1e-8)) for j, i in enumerate(tumour_idx)},
        "type_agreement": agree,
        "deferral_reasons": reasons,
        "key_frame": key,
        "key_frame_time": float(frames[key][0]),
        "frames": [
            {"index": i, "t": float(frames[i][0]), "p_abnormal": float(p_t[i]), "top_class": classes[int(mu[i].argmax())],
             "probs": {c: float(mu[i, j]) for j, c in enumerate(classes)}, "std_top": float(sd[i, int(mu[i].argmax())]), "mutual_information": float(mi[i])}
            for i in range(len(frames))
        ],
        "n_frames": len(frames),
        "disclaimer": "Research prototype trained on 2-D slices of a small public dataset; not a medical device. All outputs require review by a radiologist.",
    }
