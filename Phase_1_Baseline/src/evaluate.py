"""Phase 1E -- COCO-style evaluation on a held-out split.

    python Phase_1_Baseline/src/evaluate.py --experiment P1_E01_position_reproduction --split test

Protocol, stated explicitly because "AP" alone is ambiguous:

  * COCO AP: mean over IoU thresholds 0.50:0.05:0.95, averaged over classes.
  * AP50 / AP75: single-threshold AP at IoU 0.50 and 0.75.
  * Computed for iou_type `bbox` (box IoU) and `segm` (mask IoU) separately.
  * Per-class AP is the same 0.50:0.05:0.95 mean restricted to one class.
  * Implementation is torchmetrics MeanAveragePrecision, which wraps pycocotools.

These are mean average precision. They are not accuracy and are never reported
as such.

Uncertainty is estimated by bootstrapping over test *images* (n=1000 resamples,
seeded). Resampling images rather than instances keeps instances from the same
image together, which is the dependence structure that matters here. The interval
describes sampling variability of this test split only -- it says nothing about
variability across training seeds, and with a single-group test split it does not
capture between-component variation at all.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torchmetrics.detection import MeanAveragePrecision

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import build_loader, class_maps  # noqa: E402
from train_mask_rcnn import build_model, load_cfg  # noqa: E402

PHASE = Path(__file__).resolve().parents[1]


@torch.no_grad()
def collect_predictions(model, loader, device, amp, score_thr):
    """Run the model once; keep CPU tensors so bootstrap can resample cheaply."""
    model.eval()
    preds, gts, stems = [], [], []
    for imgs, targets in loader:
        imgs_d = [i.to(device) for i in imgs]
        with torch.amp.autocast("cuda", enabled=amp):
            out = model(imgs_d)
        for p, t in zip(out, targets):
            keep = p["scores"] >= score_thr
            preds.append({
                "boxes": p["boxes"][keep].float().cpu(),
                "scores": p["scores"][keep].float().cpu(),
                "labels": p["labels"][keep].cpu(),
                "masks": (p["masks"][keep] > 0.5).squeeze(1).cpu().to(torch.uint8),
            })
            gts.append({"boxes": t["boxes"], "labels": t["labels"],
                        "masks": t["masks"].to(torch.uint8)})
            stems.append(t["stem"])
    return preds, gts, stems


def compute(preds, gts, iou_type, classes):
    metric = MeanAveragePrecision(iou_type=iou_type, class_metrics=True)
    metric.update(preds, gts)
    r = metric.compute()
    out = {
        "AP": float(r["map"]), "AP50": float(r["map_50"]),
        "AP75": float(r["map_75"]),
        "AR100": float(r["mar_100"]),
    }
    per = {}
    if r["classes"].numel():
        ids = r["classes"].tolist()
        aps = np.atleast_1d(r["map_per_class"].numpy()).tolist()
        for cid, ap in zip(ids, aps):
            per[classes[cid - 1]] = float(ap)
    return out, per


def bootstrap(preds, gts, iou_type, n_resamples, seed):
    """Percentile CI for AP and AP50 over resampled test images."""
    rng = np.random.default_rng(seed)
    n = len(preds)
    ap, ap50 = [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        m = MeanAveragePrecision(iou_type=iou_type)
        m.update([preds[i] for i in idx], [gts[i] for i in idx])
        r = m.compute()
        ap.append(float(r["map"]))
        ap50.append(float(r["map_50"]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {"AP_ci95": q(ap), "AP50_ci95": q(ap50)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--fold", type=int, default=None,
                    help="leave-one-group-out fold index; omit for single holdout")
    ap.add_argument("--bootstrap", type=int, default=None,
                    help="override n_resamples; 0 disables")
    args = ap.parse_args()

    cfg, exp_cfg = load_cfg()
    exp = exp_cfg["experiments"][args.experiment]
    ev = exp_cfg["evaluation"]
    task = exp["task"]
    classes, _, _ = class_maps(task)

    run_id = args.experiment if args.fold is None else \
        f"{args.experiment}_fold{args.fold}"
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (
        PHASE / "outputs" / "checkpoints" / f"{run_id}_best.pth")
    if not ckpt_path.exists():
        raise SystemExit(f"no checkpoint at {ckpt_path}; train first")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(len(classes) + 1, cfg).to(device)
    model.load_state_dict(ckpt["model"])
    amp = bool(cfg["optim"]["amp"]) and device.type == "cuda"

    loader = build_loader(task, args.split, cfg, train=False, fold=args.fold)
    preds, gts, stems = collect_predictions(
        model, loader, device, amp, ev["score_threshold"])
    print(f"{run_id}: {args.split} split, {len(preds)} images, "
          f"checkpoint epoch {ckpt.get('epoch')}", flush=True)

    n_boot = ev["bootstrap"]["n_resamples"] if ev["bootstrap"]["enabled"] else 0
    if args.bootstrap is not None:
        n_boot = args.bootstrap

    results, rows, per_rows = {}, [], []
    for iou_type in ev["iou_types"]:
        pooled, per = compute(preds, gts, iou_type, classes)
        ci = bootstrap(preds, gts, iou_type, n_boot,
                       ev["bootstrap"]["seed"]) if n_boot else {}
        results[iou_type] = {**pooled, "per_class": per, **ci}
        row = {"experiment": run_id, "split": args.split, "fold": args.fold,
               "iou_type": iou_type, **{k: round(v, 4) for k, v in pooled.items()}}
        if ci:
            row["AP_ci95_lo"] = round(ci["AP_ci95"][0], 4)
            row["AP_ci95_hi"] = round(ci["AP_ci95"][1], 4)
        rows.append(row)
        for c, v in per.items():
            per_rows.append({"experiment": run_id, "split": args.split,
                             "iou_type": iou_type, "class": c, "AP": round(v, 4)})
        print(f"  {iou_type:<5} AP {pooled['AP']:.4f}  AP50 {pooled['AP50']:.4f}  "
              f"AP75 {pooled['AP75']:.4f}"
              + (f"  95% CI [{ci['AP_ci95'][0]:.4f}, {ci['AP_ci95'][1]:.4f}]"
                 if ci else ""), flush=True)
        for c, v in sorted(per.items(), key=lambda kv: -kv[1]):
            print(f"        {c:<14} AP {v:.4f}", flush=True)

    mdir = PHASE / "outputs" / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    tag = f"{run_id}_{args.split}"
    with open(mdir / f"{tag}_metrics_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(
            {k for r in rows for k in r},
            key=lambda k: (k not in ("experiment", "split", "fold", "iou_type"), k)))
        w.writeheader(); w.writerows(rows)
    with open(mdir / f"{tag}_per_class_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "split", "iou_type",
                                          "class", "AP"])
        w.writeheader(); w.writerows(per_rows)
    (mdir / f"{tag}_metrics.json").write_text(json.dumps({
        "experiment": run_id, "split": args.split, "fold": args.fold,
        "checkpoint": str(ckpt_path), "checkpoint_epoch": ckpt.get("epoch"),
        "n_images": len(preds), "classes": classes,
        "protocol": {"AP": "COCO mean over IoU 0.50:0.05:0.95",
                     "score_threshold": ev["score_threshold"],
                     "bootstrap_resamples": n_boot,
                     "bootstrap_unit": "test image"},
        "paper_reference": exp.get("paper_reference"),
        "results": results}, indent=2))
    print(f"metrics -> {mdir}/{tag}_*", flush=True)


if __name__ == "__main__":
    main()
