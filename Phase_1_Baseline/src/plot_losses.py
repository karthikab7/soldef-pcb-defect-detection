"""Phase 1D figures -- per-term loss curves.

    python Phase_1_Baseline/src/plot_losses.py --experiment P1_E01_position_reproduction

Raw per-iteration values are always drawn. Where a smoothed curve is added it is
an explicitly labelled overlay on the raw series, never a replacement: the point
of these plots is to show the real behaviour, including its noise.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.visualization.style import NEUTRAL, apply, save  # noqa: E402

PHASE = Path(__file__).resolve().parents[1]
TERMS = [
    ("loss_classifier", "classification_loss", "RoI classification"),
    ("loss_box_reg", "box_regression_loss", "RoI box regression"),
    ("loss_mask", "mask_loss", "mask"),
    ("loss_objectness", "rpn_objectness_loss", "RPN objectness"),
    ("loss_rpn_box_reg", "rpn_box_loss", "RPN box regression"),
]


def read(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def ema(x, alpha=0.02):
    out = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc = alpha * v + (1 - alpha) * acc
        out[i] = acc
    return out


def per_epoch_mean(h, key):
    ep = h["epoch"].astype(int)
    return np.array([h[key][ep == e].mean() for e in np.unique(ep)]), np.unique(ep)


def curve(h, key, title, ylabel, out, cap, log=False):
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.plot(h["global_step"], h[key], lw=0.4, color="#0072B2", alpha=0.35,
            label="raw (per iteration)")
    ax.plot(h["global_step"], ema(h[key]), lw=1.4, color="#0072B2",
            label="EMA smoothed (alpha=0.02)")
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7)
    save(fig, out, cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    args = ap.parse_args()
    exp = args.experiment

    apply()
    logs = PHASE / "outputs" / "logs"
    out = PHASE / "outputs" / "loss_curves"
    h = read(logs / f"{exp}_training_history.csv")
    v = read(logs / f"{exp}_validation_history.csv")
    cap = (f"{exp} | train split | per-iteration training loss terms; "
           f"raw and EMA shown separately | source: plot_losses.py")

    curve(h, "loss_total", "Total loss", "loss", out / f"{exp}_total_loss_vs_epoch",
          cap)
    for key, fname, nice in TERMS:
        curve(h, key, f"{nice} loss", "loss", out / f"{exp}_{fname}", cap)

    # all terms together, per-epoch means so the panel stays readable
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for key, _, nice in TERMS:
        m, ep = per_epoch_mean(h, key)
        ax.plot(ep, m, lw=1.3, marker="o", ms=2.5, label=nice)
    tot, ep = per_epoch_mean(h, "loss_total")
    ax.plot(ep, tot, lw=1.6, color="black", ls="--", label="total")
    ax.set_yscale("log")
    ax.set_xlabel("epoch"); ax.set_ylabel("mean loss (log scale)")
    ax.set_title("All loss terms")
    ax.legend(fontsize=7, ncol=2)
    save(fig, out / f"{exp}_all_losses_combined", cap)

    # train vs validation
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.plot(v["epoch"], v["train_loss_total"], lw=1.4, marker="o", ms=3,
            color="#0072B2", label="train")
    ax.plot(v["epoch"], v["loss_total"], lw=1.4, marker="s", ms=3,
            color="#D55E00", label="validation")
    b = int(v["epoch"][int(np.argmin(v["loss_total"]))])
    ax.axvline(b, ls=":", lw=0.9, color=NEUTRAL)
    ax.annotate(f"best val (epoch {b})", (b, float(v["loss_total"].max())),
                fontsize=6.5, color=NEUTRAL, ha="left", va="top",
                xytext=(3, 0), textcoords="offset points")
    ax.set_xlabel("epoch"); ax.set_ylabel("total loss")
    ax.set_title("Training vs validation loss")
    ax.legend(fontsize=7)
    save(fig, out / f"{exp}_train_validation_loss",
         cap.replace("train split", "train + val splits"))

    # per-term validation curves, which is where overfitting shows up per head
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for key, _, nice in TERMS:
        ax.plot(v["epoch"], v[key], lw=1.3, marker="o", ms=2.5, label=nice)
    ax.set_yscale("log")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation loss (log scale)")
    ax.set_title("Validation loss by term")
    ax.legend(fontsize=7, ncol=2)
    save(fig, out / f"{exp}_validation_losses_by_term",
         cap.replace("train split", "val split"))

    # learning rate
    fig, ax = plt.subplots(figsize=(4.4, 2.4))
    ax.plot(h["global_step"], h["learning_rate"], lw=1.4, color=NEUTRAL)
    ax.set_yscale("log")
    ax.set_xlabel("iteration"); ax.set_ylabel("learning rate")
    ax.set_title("Learning rate schedule")
    save(fig, out / f"{exp}_learning_rate_schedule", cap)

    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
