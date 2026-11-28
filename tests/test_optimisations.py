"""Tests for the full-data optimisations: cached MC inference, class-wise
calibration, backward-compatible checkpoints, fp32 losses and the image cache."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from radiscan.models.losses import MultiTaskLoss
from radiscan.models.network import RadiScanNet, load_model
from radiscan.modules.uncertainty import enable_mc_dropout, predict_with_uncertainty
from radiscan.training.calibration import calibrate_model


def _full_forward_mc(model, x, n):
    """Reference estimator: the full network re-run on every pass."""
    model.eval()
    enable_mc_dropout(model)
    views = [x, torch.flip(x, dims=[3])]
    samples = []
    with torch.no_grad():
        for _ in range(n):
            samples.append(torch.stack([model(v, calibrated=True)["disease_probs"] for v in views]).mean(0))
    model.eval()
    return torch.stack(samples)


def test_cached_mc_matches_full_forward(model, batch):
    torch.manual_seed(3)
    ref = _full_forward_mc(model, batch, 8)
    torch.manual_seed(3)
    out = predict_with_uncertainty(model, batch, n_samples=8, tta_hflip=True)
    # identical RNG stream + identical stochastic modules => identical samples
    assert np.allclose(out["mean"], ref.mean(0).numpy(), atol=1e-5)
    assert np.allclose(out["std"], ref.std(0, unbiased=False).numpy(), atol=1e-5)


def test_trunk_has_no_stochastic_layers(model, batch):
    enable_mc_dropout(model)
    with torch.no_grad():
        a, b = model.trunk_features(batch), model.trunk_features(batch)
    model.eval()
    assert torch.equal(a, b)


def test_platt_calibration_preserves_ranking_and_is_stored(labels):
    rng = np.random.default_rng(0)
    n, c = 600, len(labels)
    y = (rng.random((n, c)) < 0.2).astype(np.float32)
    logits = (rng.normal(size=(n, c)) + 2.0 * y + 1.5).astype(np.float32)  # offset, like ASL
    m = RadiScanNet(labels, pretrained=False, image_size=64)
    info = calibrate_model(m, logits, y)
    assert info["method"] in ("platt", "temperature")
    assert info["ece_after"] <= info["ece_before"] + 1e-9
    z = torch.tensor(logits)
    cal = m.calibrate_logits(z).numpy()
    for k in range(c):  # monotone per class => same ordering
        assert np.array_equal(np.argsort(z[:, k].numpy(), kind="stable"), np.argsort(cal[:, k], kind="stable"))
    if info["method"] == "platt":
        assert float(m.cal_platt) == 1.0


def test_old_checkpoint_without_calibration_buffers_loads(tmp_path, labels):
    m = RadiScanNet(labels, pretrained=False, image_size=64)
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("cal_")}
    path = tmp_path / "old.pth"
    torch.save({"state_dict": sd, "labels": list(labels), "backbone": "densenet121", "image_size": 64, "temperature": 2.0}, path)
    loaded, _ = load_model(path)
    assert float(loaded.temperature) == 2.0 and float(loaded.cal_platt) == 0.0


def test_loss_is_finite_for_extreme_fp16_logits(labels):
    crit = MultiTaskLoss(kind="asl")
    c = len(labels)
    logits = torch.full((4, c), -30.0, dtype=torch.float16)  # sigmoid underflows in fp16
    out = {"disease_logits": logits, "confidence": torch.full((4, c), 0.5, dtype=torch.float16)}
    batch = {"labels": torch.zeros(4, c), "label_mask": torch.ones(4, c)}
    loss, _ = crit(out, batch)
    assert torch.isfinite(loss)


def test_image_cache_roundtrip(synthetic_dataset, tmp_path):
    from radiscan.cli import cache_images
    from radiscan.config import Config
    from radiscan.data.datasets import build_dataloaders

    out = tmp_path / "cache"
    csv = synthetic_dataset["csv"]
    assert cache_images.main(["--data-dir", str(synthetic_dataset["root"]), "--out-dir", str(out), "--csv", str(csv), "--size", "64", "--workers", "2"]) == 0
    cached = csv.with_suffix(".cached.csv")
    df = pd.read_csv(cached)
    assert all((out / p).exists() for p in df["Path"])
    cfg = Config()
    cfg.data.data_dir, cfg.data.train_csv, cfg.data.val_csv = str(out), str(cached), str(cached)
    cfg.data.image_size, cfg.data.num_workers, cfg.data.preprocessed = 64, 0, True
    cfg.train.batch_size = 4
    loaders = build_dataloaders(cfg, verify=False)
    b = next(iter(loaders["val"]))
    assert b["image"].shape[1:] == (3, 64, 64)
