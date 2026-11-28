"""MRI "CD player": upload a video of a scrolled MRI series, or a zip/folder of
DICOM files from a patient CD, and receive per-frame and study-level results.

The MRI model is separate from the chest X-ray model and is loaded lazily from
``settings.mri_checkpoint_path``; until it exists the endpoint answers 503 with
a clear message instead of returning made-up output.
"""

from __future__ import annotations

import base64
import logging
import threading

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from radiscan.modules.explainability import GradCAM, overlay_heatmap
from radiscan.mri.data import preprocess, to_tensor
from radiscan.mri.model import load_mri_model
from radiscan.mri.video import analyse_study, load_frames, select_frames
from services.api.core.security import current_user
from services.api.core.settings import get_settings
from services.api.db.models import User

log = logging.getLogger(__name__)
router = APIRouter(prefix="/mri", tags=["mri"])
_lock = threading.Lock()
_model = None
_meta: dict = {}


def _device() -> str:
    import torch

    dev = get_settings().device
    return ("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev


def get_mri_model():
    global _model, _meta
    if _model is None:
        with _lock:
            if _model is None:
                path = get_settings().mri_checkpoint_path
                if not path.exists():
                    raise HTTPException(503, f"MRI model not installed (expected {path}).")
                _model, _meta = load_mri_model(path, _device())
    return _model, _meta


def _png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img)
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


@router.get("/status")
def status():
    path = get_settings().mri_checkpoint_path
    return {"installed": path.exists(), "classes": ["glioma", "meningioma", "notumor", "pituitary"]}


@router.post("/analyze")
def analyze(file: UploadFile = File(...), user: User = Depends(current_user)):
    settings = get_settings()
    data = file.file.read(settings.mri_max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.mri_max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"upload exceeds {settings.mri_max_upload_mb} MB")
    model, meta = get_mri_model()
    try:
        frames, src = load_frames(data, file.filename)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"could not read the upload: {exc}") from exc
    kept = select_frames(frames)
    if not kept:
        raise HTTPException(422, "no usable MRI frames found (blank, menu or unreadable input)")
    size = int(meta.get("size", 256))
    tau = meta.get("deferral_tau")
    result = analyse_study(model, kept, _device(), n_samples=settings.mc_dropout_samples, tau=tau, size=size)
    # thumbnails for the player strip and a Grad-CAM overlay on the key frame
    thumbs = [_png_b64(cv2.resize(preprocess(g, size), (96, 96))) for _, g in kept]
    k = result["key_frame"]
    g = preprocess(kept[k][1], size)
    cls = result["label"] if result["label"] else max(result["frames"][k]["probs"], key=result["frames"][k]["probs"].get)
    with GradCAM(model) as cam:
        hm = cam.generate(to_tensor(g)[None].to(_device()), [list(model.classes).index(cls)])
    overlay = overlay_heatmap(np.repeat(g[..., None], 3, 2), next(iter(hm.values())), 0.4)
    log.info("MRI study by %s: %s frames, decision=%s label=%s", user.username, len(kept), result["decision"], result["label"])
    return {**result, "source": src, "thumbnails": thumbs, "key_frame_png": _png_b64(np.repeat(g[..., None], 3, 2)), "key_frame_gradcam_png": _png_b64(overlay),
            "gradcam_class": cls, "model_epoch": meta.get("epoch")}
