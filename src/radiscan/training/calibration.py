"""Post-hoc calibration.

Deep networks are systematically overconfident (Guo et al., ICML 2017). For a
system whose entire premise is "trust the number and the uncertainty around it",
shipping an uncalibrated model is a contradiction. Temperature scaling fixes it
with a single scalar, fitted on the validation set, that never changes the
ranking -- so AUC is untouched while ECE typically drops by 3-5x.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F

from radiscan.evaluation.metrics import expected_calibration_error

log = logging.getLogger(__name__)


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    max_iter: int = 200,
    lr: float = 0.01,
) -> float:
    """Fit a single temperature T minimising BCE on held-out validation logits."""
    z = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor((targets >= 0.5).astype(np.float32))
    m = torch.tensor(mask.astype(np.float32)) if mask is not None else torch.ones_like(y)

    log_t = torch.zeros(1, requires_grad=True)  # optimise log T for positivity
    optimizer = torch.optim.LBFGS([log_t], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z / log_t.exp(), y, reduction="none")
        loss = (loss * m).sum() / m.sum().clamp(min=1.0)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_t.exp().item())
    return max(min(temperature, 10.0), 0.1)


def fit_platt(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class slope and intercept minimising BCE on validation logits."""
    z = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor((targets >= 0.5).astype(np.float32))
    m = torch.tensor(mask.astype(np.float32)) if mask is not None else torch.ones_like(y)
    a = torch.ones(z.shape[1], requires_grad=True)
    b = torch.zeros(z.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z * a + b, y, reduction="none")
        loss = (loss * m).sum() / m.sum().clamp(min=1.0)
        loss.backward()
        return loss

    opt.step(closure)
    a_np, b_np = a.detach().numpy().copy(), b.detach().numpy().copy()
    # A class whose (masked) labels are all one value has no finite optimum;
    # fall back to the identity mapping there rather than ship inf/NaN.
    yb, mb = y.numpy(), m.numpy()
    for k in range(z.shape[1]):
        pos = float((yb[:, k] * mb[:, k]).sum())
        neg = float(((1 - yb[:, k]) * mb[:, k]).sum())
        if pos == 0 or neg == 0 or not np.isfinite(a_np[k]) or not np.isfinite(b_np[k]):
            a_np[k], b_np[k] = np.nan, np.nan  # resolved by the caller
    return a_np, b_np


def _masked(targets, probs, mask):
    if mask is None:
        return targets.ravel(), probs.ravel()
    keep = mask.ravel() > 0
    return targets.ravel()[keep], probs.ravel()[keep]


def _nll(targets, probs, mask) -> float:
    y, p = _masked((targets >= 0.5).astype(float), np.clip(probs, 1e-7, 1 - 1e-7), mask)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibrate_model(
    model,
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """Fit temperature and class-wise Platt scaling; keep whichever fits better.

    Both are monotonic per class, so ranking (AUROC) is unchanged either way.
    The choice is made on validation negative log-likelihood only.
    """
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    yb = (targets >= 0.5).astype(float)
    p0 = sig(logits)
    before_ece, _ = expected_calibration_error(*_masked(yb, p0, mask))
    temperature = fit_temperature(logits, targets, mask)
    p_t = sig(logits / temperature)
    a, b = fit_platt(logits, targets, mask)
    bad = ~np.isfinite(a) | ~np.isfinite(b)
    a[bad], b[bad] = 1.0 / temperature, 0.0  # degenerate classes use the temperature
    p_p = sig(logits * a + b)
    ece_t, _ = expected_calibration_error(*_masked(yb, p_t, mask))
    ece_p, _ = expected_calibration_error(*_masked(yb, p_p, mask))
    nll_t, nll_p = _nll(targets, p_t, mask), _nll(targets, p_p, mask)
    use_platt = nll_p < nll_t

    model.temperature.fill_(temperature)
    if hasattr(model, "cal_scale"):
        model.cal_scale.copy_(torch.tensor(a))
        model.cal_bias.copy_(torch.tensor(b))
        model.cal_platt.fill_(1.0 if use_platt else 0.0)
    after = ece_p if use_platt else ece_t
    log.info(
        "Calibration: T=%.3f (ECE %.4f) | Platt (ECE %.4f) | using %s | ECE %.4f -> %.4f",
        temperature, ece_t, ece_p, "platt" if use_platt else "temperature", before_ece, after,
    )
    return {
        "temperature": temperature,
        "method": "platt" if use_platt else "temperature",
        "ece_before": before_ece,
        "ece_after": after,
        "ece_temperature": ece_t,
        "ece_platt": ece_p,
        "nll_temperature": nll_t,
        "nll_platt": nll_p,
    }


@torch.no_grad()
def collect_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the validation set once and return raw logits, targets, mask."""
    model.eval().to(device)
    logits, targets, masks = [], [], []
    for batch in loader:
        out = model(batch["image"].to(device))
        logits.append(out["disease_logits"].float().cpu().numpy())
        targets.append(batch["labels"].numpy())
        masks.append(batch["label_mask"].numpy())
    return np.concatenate(logits), np.concatenate(targets), np.concatenate(masks)
