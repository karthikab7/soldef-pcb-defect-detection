"""Phase 1F -- three-panel qualitative figures and failure-case triage.

    python Phase_1_Baseline/src/visualize_predictions.py --experiment P1_E01_position_reproduction

Each figure is INPUT | GROUND TRUTH | PREDICTION for one test image. Images are
sorted into categories by matching predictions to ground truth at IoU 0.5, and
written to predictions/ (correct) or failure_cases/<category>/ so the failure
modes are enumerable rather than anecdotal:

    false_negative       a GT instance with no matching prediction
    class_confusion      matched location, wrong class
    false_positive       a confident prediction at a location with no GT
    duplicate_detection  a second confident prediction on an object already
                         detected (IoU>=0.5 with a higher-scoring one), which for
                         this model is overwhelmingly the same region emitted
                         under two different classes
    poor_mask            correct class and box, mask IoU below 0.5
    correct              everything matched

An image can qualify for several; it is filed under the most severe present, in
the order listed above. duplicate_detection is separated from false_positive
because conflating them hides the dominant behaviour: torchvision applies NMS
per class, so a region the classifier is unsure about is emitted once per class
and every such image looks like a false positive.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.visualization.style import CLASS_COLORS, NEUTRAL, apply, save  # noqa: E402
from dataset import build_loader, class_maps  # noqa: E402
from evaluate import collect_predictions  # noqa: E402
from train_mask_rcnn import build_model, load_cfg  # noqa: E402

PHASE = Path(__file__).resolve().parents[1]
SEVERITY = ["false_negative", "class_confusion", "false_positive",
            "duplicate_detection", "poor_mask", "correct"]


def mask_iou(a, b):
    a, b = a.bool(), b.bool()
    inter = (a & b).sum().item()
    union = (a | b).sum().item()
    return inter / union if union else 0.0


def box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x1 - x0), max(0.0, y1 - y0)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def triage(pred, gt, classes, score_thr=0.5, iou_thr=0.5):
    """Greedy score-ordered matching; returns categories and per-instance IoUs."""
    keep = (pred["scores"] >= score_thr).nonzero().flatten().tolist()
    order = sorted(keep, key=lambda i: -float(pred["scores"][i]))
    n_gt = len(gt["labels"])
    used, cats, ious = set(), set(), []
    accepted = []                       # boxes already credited, for dup detection

    for pi in order:
        box = pred["boxes"][pi].tolist()
        best, best_iou = -1, 0.0
        for gi in range(n_gt):
            if gi in used:
                continue
            iou = box_iou(box, gt["boxes"][gi].tolist())
            if iou > best_iou:
                best, best_iou = gi, iou
        if best_iou < iou_thr:
            # unmatched: either a duplicate of an object already detected, or a
            # genuine detection where there is no ground truth at all
            if any(box_iou(box, b) >= iou_thr for b in accepted):
                cats.add("duplicate_detection")
            else:
                cats.add("false_positive")
            continue
        accepted.append(box)
        used.add(best)
        pl = int(pred["labels"][pi]); gl = int(gt["labels"][best])
        if pl != gl:
            cats.add("class_confusion")
            continue
        m_iou = mask_iou(pred["masks"][pi], gt["masks"][best])
        ious.append({"class": classes[gl - 1], "box_iou": best_iou,
                     "mask_iou": m_iou, "score": float(pred["scores"][pi])})
        if m_iou < iou_thr:
            cats.add("poor_mask")

    if len(used) < n_gt:
        cats.add("false_negative")
    if not cats:
        cats.add("correct")
    for s in SEVERITY:
        if s in cats:
            return s, cats, ious
    return "correct", cats, ious


def draw(ax, img, boxes, labels, masks, classes, title, scores=None):
    ax.imshow(img)
    for i in range(len(labels)):
        c = CLASS_COLORS[classes[int(labels[i]) - 1]]
        if masks is not None and len(masks):
            m = masks[i].numpy().astype(bool)
            overlay = np.zeros((*m.shape, 4))
            overlay[m] = (*plt.matplotlib.colors.to_rgb(c), 0.40)
            ax.imshow(overlay)
        x0, y0, x1, y1 = boxes[i].tolist()
        ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                        edgecolor=c, lw=1.4))
        txt = classes[int(labels[i]) - 1]
        if scores is not None:
            txt += f" {float(scores[i]):.2f}"
        ax.text(x0, y0 - 6, txt, fontsize=6, color="white",
                bbox=dict(facecolor=c, edgecolor="none", pad=1.0))
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-per-category", type=int, default=6)
    args = ap.parse_args()

    apply()
    cfg, exp_cfg = load_cfg()
    exp = exp_cfg["experiments"][args.experiment]
    task = exp["task"]
    classes, _, _ = class_maps(task)

    ck = PHASE / "outputs" / "checkpoints" / f"{args.experiment}_best.pth"
    if not ck.exists():
        raise SystemExit(f"no checkpoint at {ck}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ck, map_location=device, weights_only=False)
    model = build_model(len(classes) + 1, cfg).to(device)
    model.load_state_dict(ckpt["model"])

    loader = build_loader(task, args.split, cfg, train=False)
    preds, gts, stems = collect_predictions(
        model, loader, device,
        bool(cfg["optim"]["amp"]) and device.type == "cuda",
        exp_cfg["evaluation"]["score_threshold"])

    ds = loader.dataset
    counts, rows, iou_rows = Counter(), [], []
    written = Counter()
    pred_dir = PHASE / "outputs" / "predictions"
    fail_dir = PHASE / "outputs" / "failure_cases"

    for i, stem in enumerate(stems):
        cat, cats, ious = triage(preds[i], gts[i], classes)
        counts[cat] += 1
        rows.append({"stem": stem, "category": cat,
                     "all_categories": "|".join(sorted(cats)),
                     "n_gt": len(gts[i]["labels"]),
                     "n_pred": int((preds[i]["scores"] >= 0.5).sum())})
        for r in ious:
            iou_rows.append({"stem": stem, **r})

        if written[cat] >= args.max_per_category:
            continue
        written[cat] += 1
        img = ds[i][0].permute(1, 2, 0).numpy()
        keep = preds[i]["scores"] >= 0.5
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.6))
        axes[0].imshow(img); axes[0].set_title("INPUT", fontsize=8); axes[0].axis("off")
        draw(axes[1], img, gts[i]["boxes"], gts[i]["labels"], gts[i]["masks"],
             classes, "GROUND TRUTH")
        draw(axes[2], img, preds[i]["boxes"][keep], preds[i]["labels"][keep],
             preds[i]["masks"][keep], classes, "PREDICTION",
             scores=preds[i]["scores"][keep])
        cap = (f"{args.experiment} | {args.split} split | {stem} | category: {cat} "
               f"| score threshold 0.5, IoU threshold 0.5")
        out = (pred_dir if cat == "correct" else fail_dir / cat)
        save(fig, out / f"{args.experiment}_{cat}_{stem}", cap)

    # Best and typical detections, selected on matched mask IoU rather than by
    # triage category. Needed separately because for this model no image is
    # duplicate-free, so the "correct" bucket is empty and predictions/ would
    # otherwise hold nothing at all.
    by_stem = {}
    for r in iou_rows:
        by_stem.setdefault(r["stem"], []).append(r["mask_iou"])
    ranked = sorted(((np.mean(v), k) for k, v in by_stem.items()), reverse=True)
    picks = {}
    if ranked:
        for iou, stem in ranked[:3]:
            picks[stem] = "best"
        mid = len(ranked) // 2
        for iou, stem in ranked[max(0, mid - 1):mid + 2]:
            picks.setdefault(stem, "typical")
    for i, stem in enumerate(stems):
        if stem not in picks:
            continue
        kind = picks[stem]
        img = ds[i][0].permute(1, 2, 0).numpy()
        keep = preds[i]["scores"] >= 0.5
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.6))
        axes[0].imshow(img); axes[0].set_title("INPUT", fontsize=8); axes[0].axis("off")
        draw(axes[1], img, gts[i]["boxes"], gts[i]["labels"], gts[i]["masks"],
             classes, "GROUND TRUTH")
        draw(axes[2], img, preds[i]["boxes"][keep], preds[i]["labels"][keep],
             preds[i]["masks"][keep], classes, "PREDICTION",
             scores=preds[i]["scores"][keep])
        save(fig, pred_dir / f"{args.experiment}_{kind}_{stem}",
             f"{args.experiment} | {args.split} split | {stem} | {kind} detection "
             f"by mean matched mask IoU | score threshold 0.5")

    mdir = PHASE / "outputs" / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.experiment}_{args.split}"
    with open(mdir / f"{tag}_failure_triage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "category", "all_categories",
                                          "n_gt", "n_pred"])
        w.writeheader(); w.writerows(rows)
    if iou_rows:
        with open(mdir / f"{tag}_instance_ious.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["stem", "class", "box_iou",
                                              "mask_iou", "score"])
            w.writeheader(); w.writerows(iou_rows)

        fig, ax = plt.subplots(figsize=(5.0, 2.8))
        for k, c in (("box_iou", "#0072B2"), ("mask_iou", "#D55E00")):
            vals = [r[k] for r in iou_rows]
            ax.hist(vals, bins=np.linspace(0, 1, 21), alpha=0.55, color=c,
                    label=f"{k} (median {np.median(vals):.3f})")
        ax.axvline(0.5, ls="--", lw=0.9, color=NEUTRAL)
        ax.set_xlabel("IoU with matched ground truth"); ax.set_ylabel("instances")
        ax.set_title("IoU distribution over matched instances")
        ax.legend(fontsize=7)
        save(fig, mdir / f"{tag}_iou_distribution",
             f"{args.experiment} | {args.split} split | matched instances only "
             f"(IoU>=0.5 box match) | source: visualize_predictions.py")

    print(f"{args.experiment} {args.split}: " +
          ", ".join(f"{k}={counts[k]}" for k in SEVERITY if counts[k]))
    print(f"figures -> {pred_dir} and {fail_dir}")


if __name__ == "__main__":
    main()
