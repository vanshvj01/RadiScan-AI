"""Slice classifier (chest CT by default) with MC Dropout, temperature scaling and Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from radiscan.models.backbone import Backbone
from radiscan.series import DEFAULT_PROFILE, PROFILES


class SliceNet(nn.Module):
    def __init__(self, backbone: str = "densenet121", pretrained: bool = True, dropout: float = 0.3, profile: str = DEFAULT_PROFILE, classes=None, display=None, normal=None):
        super().__init__()
        prof = PROFILES.get(profile, {})
        self.profile = profile
        self.classes = list(classes or prof["classes"])
        self.display = dict(display or prof.get("display", {c: c for c in self.classes}))
        self.normal_class = normal or prof.get("normal", self.classes[0])
        self.title = prof.get("title", profile)
        self.backbone_name = backbone
        self.cnn = Backbone(backbone, pretrained=pretrained)
        d = self.cnn.out_features
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, len(self.classes)))
        self.register_buffer("temperature", torch.ones(1))

    def trunk_features(self, x):
        return self.cnn(x)

    def head_logits(self, feats):
        return self.head(feats)

    def forward(self, x):
        z = self.head_logits(self.trunk_features(x))
        return {"disease_logits": z, "probs": F.softmax(z / self.temperature, dim=1)}

    def save(self, path: Path, **meta):
        torch.save({"state_dict": self.state_dict(), "classes": self.classes, "display": self.display, "normal": self.normal_class, "profile": self.profile, "backbone": self.backbone_name, **meta}, path)


def load_slice_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SliceNet(ck.get("backbone", "densenet121"), pretrained=False, profile=ck.get("profile", DEFAULT_PROFILE), classes=ck.get("classes"), display=ck.get("display"), normal=ck.get("normal"))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


def enable_dropout(model):
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()


@torch.no_grad()
def mc_predict(model, x: torch.Tensor, n_samples: int = 20, tta: bool = True) -> dict:
    """MC Dropout with the trunk computed once per view (dropout is head-only).

    Returns per-image posterior mean probabilities (B, K), their std, the
    predictive entropy and the mutual information (epistemic part)."""
    model.eval()
    views = [x, torch.flip(x, dims=[3])] if tta else [x]
    feats = [model.trunk_features(v) for v in views]
    enable_dropout(model)
    T = model.temperature
    ps = []
    for _ in range(n_samples):
        ps.append(torch.stack([F.softmax(model.head_logits(f) / T, dim=1) for f in feats]).mean(0))
    model.eval()
    P = torch.stack(ps).float().cpu().numpy()  # (S, B, K)
    mu = P.mean(0)
    eps = 1e-8
    ent = -(mu * np.log(mu + eps)).sum(1)
    exp_ent = (-(P * np.log(P + eps)).sum(2)).mean(0)
    return {"mean": mu, "std": P.std(0), "entropy": ent, "mutual_information": np.clip(ent - exp_ent, 0, None), "samples": P}


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    z = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    logt = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / logt.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(logt.exp().item())
