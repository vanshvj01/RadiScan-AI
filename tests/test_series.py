"""CD player: frame loading (video, DICOM zip), frame selection and study aggregation."""

from __future__ import annotations

import io
import zipfile

import cv2
import numpy as np
import pytest
import torch

from radiscan.series.model import SliceNet, mc_predict
from radiscan.series.video import analyse_study, load_frames, select_frames


def _slice(i):
    img = np.zeros((200, 200), np.uint8)
    cv2.ellipse(img, (100, 100), (70, 85), 0, 0, 360, 110, -1)
    cv2.circle(img, (70 + 3 * i, 100), 12, 220, -1)
    return img


def test_video_roundtrip(tmp_path):
    p = tmp_path / "s.mp4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 8, (200, 200))
    for i in range(16):
        vw.write(cv2.cvtColor(_slice(i), cv2.COLOR_GRAY2BGR))
        if i == 8:
            vw.write(cv2.cvtColor(np.zeros((200, 200), np.uint8), cv2.COLOR_GRAY2BGR))
    vw.release()
    frames, meta = load_frames(p.read_bytes(), "s.mp4", every_s=0.125)
    assert meta["source"] == "video" and len(frames) >= 10
    kept = select_frames(frames)
    assert 0 < len(kept) <= len(frames)
    assert all(g.std() >= 8 for _, g in kept)  # blank frame removed


def test_dicom_zip_is_sorted_by_instance():
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for inst in (3, 1, 2):
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
            meta.MediaStorageSOPInstanceUID = generate_uid()
            ds = FileDataset(f"{inst}.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
            arr = (_slice(inst).astype(np.uint16) * 4)
            ds.Rows, ds.Columns = arr.shape
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
            ds.InstanceNumber = inst
            ds.PixelData = arr.tobytes()
            b = io.BytesIO()
            pydicom.dcmwrite(b, ds, enforce_file_format=True)
            zf.writestr(f"DICOM/IM{inst}", b.getvalue())
    frames, meta = load_frames(buf.getvalue(), "cd.zip")
    assert meta == {"source": "dicom", "slices": 3}
    # circle moves right with the instance number -> sorted order has increasing centroid x
    xs = [np.argwhere(g > 0.9 * g.max())[:, 1].mean() for _, g in frames]
    assert xs == sorted(xs)


def test_study_aggregation_shapes():
    torch.manual_seed(0)
    m = SliceNet(pretrained=False)
    frames = [(float(i), _slice(i)) for i in range(6)]
    r = analyse_study(m, frames, n_samples=3, size=64)
    assert r["n_frames"] == 6 and len(r["frames"]) == 6
    assert r["decision"] in ("reported", "deferred")
    assert abs(sum(r["type_probabilities"].values()) - 1) < 1e-5
    out = mc_predict(m, torch.randn(2, 3, 64, 64), 4)
    assert np.allclose(out["mean"].sum(1), 1, atol=1e-5)


def test_split_builder_maps_staged_folder_names(tmp_path):
    from radiscan.series import PROFILES
    from radiscan.series.data import build_splits, find_root

    cls = PROFILES["chest_ct"]["classes"]
    names = {"train": ["adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib", "large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa", "normal", "squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa"],
             "valid": ["adenocarcinoma_x", "large.cell.carcinoma_x", "normal", "squamous.cell.carcinoma_x"],
             "test": ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]}
    rng = np.random.default_rng(1)
    dup = None
    for split, fs in names.items():
        for f in fs:
            d = tmp_path / "Data" / split / f
            d.mkdir(parents=True)
            for i in range(3):
                img = rng.integers(0, 255, (64, 64), dtype=np.uint8)
                if split == "train" and f == "normal" and i == 0:
                    dup = img
                cv2.imwrite(str(d / f"{i}.png"), img)
    cv2.imwrite(str(tmp_path / "Data" / "test" / "normal" / "dup.png"), dup)  # leak of a train image
    root = find_root(tmp_path, cls)
    df, st = build_splits(root, cls)
    assert st["test_dropped_duplicate_of_earlier_split"] == 1
    assert st["train"]["images"] == 12 and st["val"]["images"] == 12 and st["test"]["images"] == 12
    assert sorted(df[df.split == "train"].label.unique()) == [0, 1, 2, 3]
