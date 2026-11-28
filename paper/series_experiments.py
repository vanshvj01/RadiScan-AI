"""All CD-player (chest CT) numbers and figures for the paper.

    python -m paper.series_experiments --run runs/ct --out runs/ct/results
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import tempfile
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score  # noqa: E402

from radiscan.modules.explainability import GradCAM, overlay_heatmap  # noqa: E402
from radiscan.series.data import SliceDataset, preprocess, read_gray, to_tensor  # noqa: E402
from radiscan.series.model import enable_dropout, load_slice_model  # noqa: E402
from radiscan.series.video import analyse_study, load_frames, select_frames  # noqa: E402

log = logging.getLogger("series_experiments")
CLASSES: list = []
DISPLAY: dict = {}
NORMAL = "normal"
EPS = 1e-8


@torch.no_grad()
def collect(model, ds, device, s_max=50, batch=64):
    """Per-pass head logits (S, N, K) averaged over the flip view in prob space later."""
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=4)
    L, D, Y = [], [], []
    for b in dl:
        x = b["image"].to(device)
        model.eval()
        feats = [model.trunk_features(v) for v in (x, torch.flip(x, dims=[3]))]
        D.append(torch.stack([model.head_logits(f) for f in feats]).float().cpu())
        enable_dropout(model)
        L.append(torch.stack([torch.stack([model.head_logits(f) for f in feats]) for _ in range(s_max)]).float().cpu())
        model.eval()
        Y.append(b["label"])
    return {"mc": torch.cat(L, 2).numpy(), "det": torch.cat(D, 1).numpy(), "y": torch.cat(Y).numpy()}  # mc (S,V,N,K)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def post(mc, T, S=None):
    z = mc if S is None else mc[:S]
    P = softmax(z / T).mean(1)  # (S, N, K)
    mu = P.mean(0)
    ent = -(mu * np.log(mu + EPS)).sum(1)
    mi = np.clip(ent - (-(P * np.log(P + EPS)).sum(2)).mean(0), 0, None)
    top = mu.argmax(1)
    sd_top = P.std(0)[np.arange(len(top)), top]
    return {"mu": mu, "entropy": ent, "mi": mi, "sd_top": sd_top, "P": P}


def ece_top(mu, y, bins=15):
    conf, pred = mu.max(1), mu.argmax(1)
    acc = (pred == y).astype(float)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def cal_metrics(mu, y):
    oh = np.eye(mu.shape[1])[y]
    return {"ece": ece_top(mu, y), "brier": float(((mu - oh) ** 2).sum(1).mean()), "nll": float(-np.log(mu[np.arange(len(y)), y] + EPS).mean()),
            "accuracy": float((mu.argmax(1) == y).mean())}


def cls_metrics(mu, y):
    pred = mu.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0)
    aucs = [roc_auc_score(y == k, mu[:, k]) for k in range(len(CLASSES))]
    per = [{"class": DISPLAY[c], "support": int(s[k]), "precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]), "auroc": float(aucs[k])} for k, c in enumerate(CLASSES)]
    nt = CLASSES.index(NORMAL)
    tum_true, tum_score = (y != nt), 1 - mu[:, nt]
    tum_pred = pred != nt
    return {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(np.mean(r)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "macro_auroc": float(np.mean(aucs)),
        "abnormal_vs_normal": {"auroc": float(roc_auc_score(tum_true, tum_score)), "sensitivity": float((tum_pred & tum_true).sum() / tum_true.sum()),
                            "specificity": float((~tum_pred & ~tum_true).sum() / (~tum_true).sum())},
        "per_class": per,
        "confusion": confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist(),
    }


def err_auroc(score, err):
    return float(roc_auc_score(err, score)) if 0 < err.sum() < len(err) else float("nan")


def coverage_rows(mu_t, y_t, s_t, s_v, targets=(1.0, 0.95, 0.9, 0.8, 0.7)):
    rows = []
    for c in targets:
        thr = np.inf if c >= 1 else float(np.quantile(s_v, c))
        keep = s_t <= thr if np.isfinite(thr) else np.ones_like(s_t, bool)
        pred = mu_t.argmax(1)
        rows.append({"target_coverage": c, "threshold_from_val": thr, "test_coverage": float(keep.mean()), "accuracy": float((pred[keep] == y_t[keep]).mean()),
                     "macro_f1": float(f1_score(y_t[keep], pred[keep], average="macro")), "errors_deferred_pct": float(100 * ((pred != y_t) & ~keep).sum() / max((pred != y_t).sum(), 1))})
    return rows


def reliability_fig(mu_u, mu_t, y, path):
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for ax, mu, title in ((axs[0], mu_u, "Uncalibrated"), (axs[1], mu_t, "Temperature-scaled")):
        conf, acc = mu.max(1), (mu.argmax(1) == y)
        edges = np.linspace(0, 1, 11)
        xs, ys, ns = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 5:
                xs.append(conf[m].mean()), ys.append(acc[m].mean()), ns.append(m.sum())
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        ax.plot(xs, ys, "o-", color="#1f5fa8", ms=4)
        ax.set_title(f"{title} (ECE {ece_top(mu, y):.3f})", fontsize=9)
        ax.set_xlabel("confidence", fontsize=8), ax.set_ylabel("accuracy", fontsize=8)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1.02), ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def confusion_fig(cm, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    names = [DISPLAY[c].replace(" carcinoma", " ca.") for c in CLASSES]
    ax.set_xticks(range(len(names)), names, fontsize=7, rotation=30), ax.set_yticks(range(len(names)), names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.5 * cm[i].sum() else "black")
    ax.set_xlabel("predicted", fontsize=8), ax.set_ylabel("true", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def gradcam_fig(model, df_test, mu, y, ent, device, path, size):
    pred = mu.argmax(1)
    picks = []
    for k, c in enumerate(CLASSES):  # most confident correct case per class
        idx = np.where((y == k) & (pred == k))[0]
        if len(idx):
            picks.append(("correct", int(idx[np.argmax(mu[idx, k])])))
    wrong = np.where(pred != y)[0]
    for i in wrong[np.argsort(-mu[wrong].max(1))][:2]:  # most confident errors
        picks.append(("error", int(i)))
    for i in np.argsort(-ent)[:2]:  # most uncertain (deferred first)
        picks.append(("deferred", int(i)))
    n = len(picks)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(7.0, 1.95 * rows))
    axs = np.atleast_2d(axs)
    sel = []
    with GradCAM(model) as cam:
        for a, (kind, i) in zip(axs.flat, picks):
            g = preprocess(read_gray(df_test.iloc[i]["path"]), size)
            hm = cam.generate(to_tensor(g)[None].to(device), [int(pred[i])])[int(pred[i])]
            a.imshow(overlay_heatmap(np.repeat(g[..., None], 3, 2), hm, 0.4))
            a.set_title(f"{kind}: true {DISPLAY[CLASSES[y[i]]]}\npred {DISPLAY[CLASSES[pred[i]]]} p={mu[i].max():.2f} H={ent[i]:.2f}", fontsize=6)
            a.axis("off")
            sel.append({"kind": kind, "index": i, "path": df_test.iloc[i]["path"], "true": CLASSES[y[i]], "pred": CLASSES[pred[i]], "p": float(mu[i].max()), "entropy": float(ent[i])})
    for a in list(axs.flat)[n:]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return sel


def risk_fig(mu, y, scores, path):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    err = (mu.argmax(1) != y).astype(float)
    for name, s in scores.items():
        o = np.argsort(s)
        cov = np.arange(1, len(o) + 1) / len(o)
        ax.plot(cov, np.cumsum(err[o]) / np.arange(1, len(o) + 1), label=name, lw=1.2)
    ax.set_xlabel("coverage", fontsize=8), ax.set_ylabel("error rate on retained", fontsize=8)
    ax.legend(fontsize=6), ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def bench(model, ckpt_path, df_test, size, out):
    res = {}
    imgs = [read_gray(p) for p in df_test["path"].iloc[:64]]
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        m, _ = load_slice_model(ckpt_path, dev)
        from radiscan.series.model import mc_predict

        ts = []
        for i in range(12):
            t = time.perf_counter()
            x = to_tensor(preprocess(imgs[i], size))[None].to(dev)
            mc_predict(m, x, 20)
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        r = {"per_slice_ms_S20": 1000 * float(np.median(ts[2:]))}
        # synthetic "CD" video: up to 60 test slices at 4 fps, 2 s pause frames -> throughput only
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "series.mp4"
            vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 8, (512, 512))
            for g in imgs[:60]:
                fr = cv2.cvtColor(cv2.resize(g, (512, 512)), cv2.COLOR_GRAY2BGR)
                vw.write(fr), vw.write(fr)
            vw.release()
            t = time.perf_counter()
            frames, meta = load_frames(vp.read_bytes(), "series.mp4")
            kept = select_frames(frames)
            t_dec = time.perf_counter() - t
            study = analyse_study(m, kept, dev, n_samples=20)
            if dev == "cuda":
                torch.cuda.synchronize()
            r.update({"video_seconds": meta["decoded_frames"] / meta["fps"], "frames_sampled": len(frames), "frames_kept": len(kept),
                      "decode_select_s": t_dec, "study_total_s": time.perf_counter() - t, "decision": study["decision"]})
        res[dev] = r
    res["hardware"] = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
    res["parameters_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    res["checkpoint_mb"] = Path(ckpt_path).stat().st_size / 1e6
    (out / "ct_benchmark.json").write_text(json.dumps(res, indent=2))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s-max", type=int, default=50)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    global CLASSES, DISPLAY, NORMAL
    ckpt = run / "slice_model.pth"
    model, ck = load_slice_model(ckpt, device)
    CLASSES, DISPLAY, NORMAL = list(model.classes), dict(model.display), model.normal_class
    size = int(ck.get("size", 256))
    T = float(ck.get("temperature", 1.0))
    df = pd.read_csv(run / "splits.csv")
    dv, dt = df[df.split == "val"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    cache: dict = {}
    V = collect(model, SliceDataset(dv, size, cache=cache), device, args.s_max)
    Te = collect(model, SliceDataset(dt, size, cache=cache), device, args.s_max)
    y_v, y_t = V["y"], Te["y"]
    pv, pt, pt_u = post(V["mc"], T, 20), post(Te["mc"], T, 20), post(Te["mc"], 1.0, 20)
    det_t = softmax(Te["det"] / T).mean(0)
    det_u = softmax(Te["det"]).mean(0)
    R = {"profile": ck.get("profile"), "classes": CLASSES, "display": DISPLAY, "normal": NORMAL, "temperature": T, "best_epoch": ck.get("epoch"), "split_stats": ck.get("split_stats"), "history": ck.get("history")}
    R["test"] = cls_metrics(pt["mu"], y_t)
    R["test_deterministic"] = {k: v for k, v in cls_metrics(det_t, y_t).items() if k in ("accuracy", "macro_f1", "macro_auroc")}
    R["val"] = {k: v for k, v in cls_metrics(pv["mu"], y_v).items() if k in ("accuracy", "macro_f1", "macro_auroc")}
    R["calibration"] = {"single_uncal": cal_metrics(det_u, y_t), "single_T": cal_metrics(det_t, y_t), "mc20_uncal": cal_metrics(pt_u["mu"], y_t), "mc20_T": cal_metrics(pt["mu"], y_t)}
    err = (pt["mu"].argmax(1) != y_t).astype(int)
    scores_t = {"1 - max prob": 1 - pt["mu"].max(1), "predictive entropy": pt["entropy"], "mutual information": pt["mi"], "MC std (top class)": pt["sd_top"]}
    R["error_detection"] = {k: err_auroc(v, err) for k, v in scores_t.items()}
    R["n_test_errors"] = int(err.sum())
    R["coverage_entropy"] = coverage_rows(pt["mu"], y_t, pt["entropy"], pv["entropy"])
    R["coverage_mi"] = coverage_rows(pt["mu"], y_t, pt["mi"], pv["mi"])
    sweep = []
    ref = post(Te["mc"], T, args.s_max)
    for S in (1, 2, 5, 10, 20, 30, 50):
        if S > args.s_max:
            continue
        p = post(Te["mc"], T, S)
        sweep.append({"S": S, "accuracy": float((p["mu"].argmax(1) == y_t).mean()), "ece": ece_top(p["mu"], y_t),
                      "mi_error_auroc": err_auroc(p["mi"], err) if S > 1 else float("nan"),
                      "mi_rank_corr_vs_Smax": float(spearmanr(p["mi"], ref["mi"])[0]) if S > 1 else float("nan")})
    R["mc_sweep"] = sweep
    reliability_fig(pt_u["mu"], pt["mu"], y_t, out / "fig_ct_reliability.png")
    confusion_fig(R["test"]["confusion"], out / "fig_ct_confusion.png")
    risk_fig(pt["mu"], y_t, {"entropy": pt["entropy"], "mutual information": pt["mi"], "1 - max prob": 1 - pt["mu"].max(1)}, out / "fig_ct_risk_coverage.png")
    R["gradcam"] = gradcam_fig(model, dt, pt["mu"], y_t, pt["entropy"], device, out / "fig_ct_gradcam.png", size)
    (out / "ct_results.json").write_text(json.dumps(R, indent=2, default=float))
    try:
        R["benchmark"] = bench(model, ckpt, dt, size, out)
    except Exception as e:  # noqa: BLE001
        log.exception("benchmark failed: %s", e)
    (out / "ct_results.json").write_text(json.dumps(R, indent=2, default=float))
    log.info("CT test: %s", json.dumps({k: R["test"][k] for k in ("accuracy", "macro_f1", "macro_auroc")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
