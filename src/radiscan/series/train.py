"""Train the slice classifier of the CD player (chest CT by default).

    python -m radiscan.series.train --data-root <folder containing train/ valid/ test/> --out runs/ct
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from radiscan.series import DEFAULT_PROFILE, PROFILES
from radiscan.series.data import SliceDataset, build_splits, find_root
from radiscan.series.model import SliceNet, fit_temperature

log = logging.getLogger("radiscan.series.train")


@torch.no_grad()
def logits_of(model, loader, device):
    model.eval()
    zs, ys = [], []
    for b in loader:
        x = b["image"].to(device)
        z = (model.head_logits(model.trunk_features(x)) + model.head_logits(model.trunk_features(torch.flip(x, dims=[3])))) / 2
        zs.append(z.float().cpu()), ys.append(b["label"])
    return torch.cat(zs).numpy(), torch.cat(ys).numpy()


def macro_auc(z, y):
    p = torch.softmax(torch.tensor(z), 1).numpy()
    return float(np.mean([roc_auc_score(y == k, p[:, k]) for k in range(p.shape[1])]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="densenet121")
    ap.add_argument("--profile", default=DEFAULT_PROFILE, choices=sorted(PROFILES))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    torch.manual_seed(42), np.random.seed(42)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    root = find_root(Path(args.data_root), PROFILES[args.profile]["classes"])
    df, stats = build_splits(root, PROFILES[args.profile]["classes"])
    df.to_csv(out / "splits.csv", index=False)
    (out / "split_stats.json").write_text(json.dumps(stats, indent=2))
    log.info("splits %s (%.0fs)", json.dumps(stats), time.time() - t0)

    cache: dict = {}
    mk = lambda s, train: SliceDataset(df[df.split == s], args.size, train=train, cache=cache)  # noqa: E731
    tr_dl = DataLoader(mk("train", True), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    va_dl = DataLoader(mk("val", False), batch_size=64, num_workers=args.workers)

    model = SliceNet(args.backbone, pretrained=not args.no_pretrained, profile=args.profile).to(device)
    params = [{"params": model.cnn.parameters(), "lr": args.lr / 3}, {"params": model.head.parameters(), "lr": args.lr}]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    steps = args.epochs * len(tr_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr / 3, args.lr], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, best_ep, bad, hist = -1.0, 0, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t = time.time()
        tot = 0.0
        for b in tr_dl:
            x, y = b["image"].to(device, non_blocking=True), b["label"].to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z = model.head_logits(model.trunk_features(x))
            loss = F.cross_entropy(z.float(), y, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt), scaler.update(), sched.step()
            tot += float(loss.detach()) * len(y)
        zv, yv = logits_of(model, va_dl, device)
        auc = macro_auc(zv, yv)
        acc = float((zv.argmax(1) == yv).mean())
        vloss = float(F.cross_entropy(torch.tensor(zv), torch.tensor(yv)))
        hist.append({"epoch": ep, "train_loss": tot / len(tr_dl.dataset), "val_loss": vloss, "val_macro_auc": auc, "val_acc": acc, "seconds": time.time() - t})
        log.info("epoch %d | train %.4f | val %.4f | acc %.4f | mAUC %.4f | %.0fs", ep, hist[-1]["train_loss"], vloss, acc, auc, hist[-1]["seconds"])
        score = acc + auc
        if score > best:
            best, best_ep, bad = score, ep, 0
            model.save(out / "slice_model.pth", epoch=ep, size=args.size)
        else:
            bad += 1
            if bad >= args.patience:
                log.info("early stop after epoch %d", ep)
                break
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    ck = torch.load(out / "slice_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    zv, yv = logits_of(model, va_dl, device)
    T = fit_temperature(zv, yv)
    model.temperature.fill_(T)
    model.save(out / "slice_model.pth", epoch=best_ep, size=args.size, temperature=T, history=hist, split_stats=stats)
    log.info("best epoch %d | T=%.3f | total %.1f min", best_ep, T, (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
