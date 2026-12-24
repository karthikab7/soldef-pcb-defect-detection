"""Leave-one-group-out driver: train and evaluate every fold, then aggregate.

    python Phase_1_Baseline/src/run_logo.py --experiment P1_E02_solder_reproduction

The point of LOGO here is not a tighter mean. With 7 component groups the mean is
barely better determined than a single holdout; what LOGO buys is the *spread*
across groups, which measures how much the estimate depends on which components
happen to be held out. That spread is reported alongside the mean and should be
quoted with it.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.utils.paths import SPLITS_DIR  # noqa: E402

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parent
SRC = Path(__file__).resolve().parent


def run(cmd):
    print("  $ " + " ".join(str(c) for c in cmd[-6:]), flush=True)
    env = {**dict(__import__("os").environ), "PYTHONPATH": str(REPO)}
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}")


def aggregate(exp, folds, out):
    """Per-fold table plus mean / sd / min / max across folds."""
    mdir = PHASE / "outputs" / "metrics"
    rows, per_class, undefined = [], {}, {}
    for fd in folds:
        k = fd["fold"]
        j = mdir / f"{exp}_fold{k}_test_metrics.json"
        if not j.exists():
            print(f"  fold {k}: no metrics, skipped")
            continue
        m = json.loads(j.read_text())
        r = {"fold": k, "test_group": fd["test_group"],
             "test_images": m["n_images"]}
        for it in ("bbox", "segm"):
            res = m["results"][it]
            r[f"{it}_AP"] = round(res["AP"], 4)
            r[f"{it}_AP50"] = round(res["AP50"], 4)
            for c, v in res["per_class"].items():
                # torchmetrics/pycocotools return -1 for a class with no ground
                # truth in this fold's test split. That is "undefined", not a
                # score of -1, and averaging it in would be meaningless. Several
                # solder groups genuinely lack a class (CS2/R1206 has no
                # poor_solder, CS2/R0603 has no good), so this case is common.
                if v is not None and v >= 0:
                    per_class.setdefault((it, c), []).append(v)
                else:
                    undefined.setdefault((it, c), []).append(k)
        rows.append(r)

    with open(out / f"{exp}_logo_per_fold.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summary = {"experiment": exp, "protocol": "leave-one-group-out",
               "n_folds": len(rows), "folds": rows, "aggregate": {}}
    print(f"\n=== {exp}: LOGO over {len(rows)} groups ===")
    for key in ("bbox_AP", "bbox_AP50", "segm_AP", "segm_AP50"):
        v = np.array([r[key] for r in rows], float)
        # unweighted mean over folds: each component group counts once, which is
        # the quantity of interest (generalisation to a new component), not a
        # per-image average that would be dominated by the largest group
        summary["aggregate"][key] = {
            "mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
        print(f"  {key:<11} mean {v.mean():.4f}  sd {v.std(ddof=1):.4f}  "
              f"range [{v.min():.4f}, {v.max():.4f}]")

    pc = {}
    for (it, c), vals in sorted(per_class.items()):
        a = np.array(vals, float)
        pc.setdefault(it, {})[c] = {
            "mean": round(float(a.mean()), 4),
            "sd": round(float(a.std(ddof=1)), 4) if len(a) > 1 else None,
            "n_folds_scored": len(a),
            "folds_undefined": sorted(undefined.get((it, c), []))}
    summary["per_class"] = pc
    print("\n  per-class AP (mean +/- sd over folds where the class is present "
          "in the test split):")
    for it in sorted(pc):
        for c, d in sorted(pc[it].items(), key=lambda kv: -kv[1]["mean"]):
            sd = f"+/- {d['sd']:.4f}" if d["sd"] is not None else "(sd n/a)"
            note = (f"  [undefined in folds {d['folds_undefined']}]"
                    if d["folds_undefined"] else "")
            print(f"    {it:<5} {c:<13} {d['mean']:.4f} {sd}  "
                  f"(n={d['n_folds_scored']}){note}")

    with open(out / f"{exp}_logo_per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iou_type", "class", "mean_AP", "sd_AP",
                                          "n_folds_scored", "folds_undefined"])
        w.writeheader()
        for it in sorted(pc):
            for c, d in sorted(pc[it].items()):
                w.writerow({"iou_type": it, "class": c, "mean_AP": d["mean"],
                            "sd_AP": d["sd"],
                            "n_folds_scored": d["n_folds_scored"],
                            "folds_undefined": "|".join(
                                str(x) for x in d["folds_undefined"])})

    (out / f"{exp}_logo_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="P1_E02_solder_reproduction")
    ap.add_argument("--task", default="solder")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--folds", default=None, help="e.g. 0,1,2; default all")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="per-fold bootstrap; 0 off, spread across folds is the "
                         "primary uncertainty estimate")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    spec = json.loads((SPLITS_DIR / f"{args.task}_logo_folds.json").read_text())
    folds = spec["folds"]
    if args.folds:
        want = {int(x) for x in args.folds.split(",")}
        folds = [f for f in folds if f["fold"] in want]

    out = PHASE / "outputs" / "metrics"
    out.mkdir(parents=True, exist_ok=True)

    if not args.aggregate_only:
        t0 = time.time()
        for fd in folds:
            k = fd["fold"]
            print(f"\n--- fold {k}/{len(spec['folds'])-1}  "
                  f"test={fd['test_group']}  "
                  f"({fd['images']['train']}/{fd['images']['val']}/"
                  f"{fd['images']['test']}) ---", flush=True)
            cmd = [sys.executable, str(SRC / "train_mask_rcnn.py"),
                   "--experiment", args.experiment, "--fold", str(k)]
            if args.epochs:
                cmd += ["--epochs", str(args.epochs)]
            run(cmd)
            run([sys.executable, str(SRC / "evaluate.py"),
                 "--experiment", args.experiment, "--fold", str(k),
                 "--split", "test", "--bootstrap", str(args.bootstrap)])
        print(f"\nall folds done in {(time.time()-t0)/60:.1f} min", flush=True)

    aggregate(args.experiment, folds, out)
    print(f"\naggregate -> {out}/{args.experiment}_logo_*")


if __name__ == "__main__":
    main()
