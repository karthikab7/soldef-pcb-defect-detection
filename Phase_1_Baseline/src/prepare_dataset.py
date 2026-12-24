"""Phase 1B -- build the train/val/test split.

Two tasks are split independently, because the audit showed the annotation
vocabulary is disjoint across viewpoints (docs/DATASET_NOTES.md section 3):

    position : V1 images,       labels {good, no_good}
    solder   : V2 + V2.1 images, labels {good, exc_solder, poor_solder, spike}

Splitting is by component group (case study + component type), never by image.
Each acquisition directory holds ~10-20 consecutive frames of one physical
component; a random image-level split puts near-duplicate frames of the same
solder joint on both sides and inflates every metric. Group-level splitting is
the only defensible option here and it is what makes the Phase 1 numbers
comparable to anything.

Because there are only 15 groups, the split is chosen by exhaustive search over
group assignments rather than by shuffling: it maximises how closely each split's
class distribution matches the overall distribution, subject to hard constraints
on split size and on every class being present in every split.

    python Phase_1_Baseline/src/prepare_dataset.py

Writes data/splits/{task}_{train,val,test}.txt and split_statistics.csv.
"""
import argparse
import csv
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.datasets.provenance import build_provenance, load_shapes  # noqa: E402
from common.utils.paths import SPLITS_DIR  # noqa: E402

SEED = 20260820

TASKS = {
    "position": {"views": ("V1",), "labels": ("good", "no_good")},
    "solder": {"views": ("V2", "V2.1"),
               "labels": ("good", "exc_solder", "poor_solder", "spike")},
}
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


def collect(task):
    """stem -> (group, Counter(label)) for images belonging to one task."""
    prov = build_provenance()
    spec = TASKS[task]
    out = {}
    for stem, p in prov.items():
        if p.view not in spec["views"]:
            continue
        counts = Counter(s["label"] for s in load_shapes(stem)
                         if s["label"] in spec["labels"])
        if not counts:
            continue
        out[stem] = (p.group, counts)
    return out


def group_table(items):
    groups = defaultdict(lambda: {"images": 0, "labels": Counter()})
    for stem, (g, c) in items.items():
        groups[g]["images"] += 1
        groups[g]["labels"] += c
    return groups


def search_split(groups, labels, seed=SEED):
    """Exhaustive assignment of groups to train/val/test.

    With 15 groups there are 3**15 = 14.3M assignments. That is small enough to
    enumerate outright, which removes any dependence on shuffle order: the split
    is the argmin of a stated objective, not whatever a seed happened to produce.
    Enumeration is vectorised in chunks; the seed only breaks ties between
    equally-scoring assignments so the choice stays reproducibly pinned.

    Objective, minimised jointly:
      * L1 distance between each split's class mix and the pooled class mix
      * L1 distance between the split sizes and TARGET

    Hard constraints: no empty split, every class present in every split (else
    per-class AP on test is undefined), and split sizes within 0.15 total L1 of
    TARGET.
    """
    names = sorted(groups)
    G = len(names)
    used = [l for l in labels if sum(groups[g]["labels"].get(l, 0) for g in names)]
    imgs = np.array([groups[g]["images"] for g in names], dtype=np.int64)
    labmat = np.array([[groups[g]["labels"].get(l, 0) for l in used]
                       for g in names], dtype=np.int64)          # (G, L)

    total_imgs = int(imgs.sum())
    ref_frac = labmat.sum(0) / labmat.sum()
    target = np.array(list(TARGET.values()))

    best_score, best_assign = np.inf, None
    rng = np.random.default_rng(seed)
    pow3 = 3 ** np.arange(G, dtype=np.int64)
    n_total = 3 ** G
    CHUNK = 1 << 20

    for start in range(0, n_total, CHUNK):
        idx = np.arange(start, min(start + CHUNK, n_total), dtype=np.int64)
        digits = (idx[:, None] // pow3) % 3                       # (N, G)

        sizes = np.empty((len(idx), 3), dtype=np.int64)
        labs = np.empty((len(idx), 3, len(used)), dtype=np.int64)
        for sp in range(3):
            m = (digits == sp)
            sizes[:, sp] = m @ imgs
            labs[:, sp] = m @ labmat

        ok = sizes.min(1) > 0
        ok &= (labs > 0).all(axis=(1, 2))
        size_err = np.abs(sizes / total_imgs - target).sum(1)
        ok &= size_err <= 0.15
        if not ok.any():
            continue

        frac = labs[ok] / sizes[ok][:, :, None]
        div = np.abs(frac - ref_frac).sum(axis=(1, 2))
        score = div + size_err[ok]
        # tie-break deterministically on the seeded stream
        score = score + rng.random(score.shape) * 1e-9

        j = int(np.argmin(score))
        if score[j] < best_score:
            best_score = float(score[j])
            k = int(np.flatnonzero(ok)[j])
            best_assign = (tuple(int(d) for d in digits[k]),
                           sizes[k].tolist(),
                           [Counter(dict(zip(used, labs[k, sp].tolist())))
                            for sp in range(3)],
                           float(div[j]), float(size_err[ok][j]))

    if best_assign is None:
        raise RuntimeError(
            "no group assignment satisfies the constraints; relax the size "
            "tolerance or the all-classes-present rule and document the change")
    return names, best_assign


def build(task):
    items = collect(task)
    groups = group_table(items)
    labels = TASKS[task]["labels"]
    names, (assign, counts, lab, div, size_err) = search_split(groups, labels)

    split_of_group = {g: ("train", "val", "test")[a] for g, a in zip(names, assign)}
    stems = defaultdict(list)
    for stem, (g, _) in sorted(items.items()):
        stems[split_of_group[g]].append(stem)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        (SPLITS_DIR / f"{task}_{sp}.txt").write_text(
            "\n".join(sorted(stems[sp])) + "\n", encoding="utf-8")

    meta = {
        "task": task,
        "views": list(TASKS[task]["views"]),
        "labels": list(labels),
        "seed": SEED,
        "strategy": "exhaustive group assignment, grouped by case_study/component",
        "group_assignment": split_of_group,
        "images": {sp: len(stems[sp]) for sp in ("train", "val", "test")},
        "class_mix_l1_divergence": round(div, 4),
        "size_error_l1": round(size_err, 4),
    }
    (SPLITS_DIR / f"{task}_split.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")

    rows = []
    for si, sp in enumerate(("train", "val", "test")):
        r = {"task": task, "split": sp, "images": counts[si],
             "groups": sum(1 for a in assign if a == si),
             "instances": sum(lab[si].values())}
        for l in labels:
            r[f"n_{l}"] = lab[si].get(l, 0)
        rows.append(r)
    return meta, rows


def build_logo(task):
    """Leave-one-group-out folds.

    The solder task has only 7 component groups, so a single holdout leaves one
    group as the entire test set and the estimate depends heavily on which group
    that is. LOGO uses every group as test exactly once, which turns that
    dependence into a measurable spread instead of an unknown bias.

    Within each fold the validation split is one further held-out group, chosen to
    sit closest to 15% of the fold subject to the training portion still
    containing every class -- several groups are missing a class entirely
    (CS2/R1206 has no poor_solder, CS2/R0603 has no good), so the constraint
    binds and cannot be assumed away.
    """
    items = collect(task)
    groups = group_table(items)
    labels = TASKS[task]["labels"]
    names = sorted(groups)
    used_labels = [l for l in labels
                   if sum(groups[g]["labels"].get(l, 0) for g in names)]

    folds, rows = [], []
    for k, test_g in enumerate(names):
        rest = [g for g in names if g != test_g]
        n_rest = sum(groups[g]["images"] for g in rest)

        best, best_key = None, None
        for val_g in rest:
            train_gs = [g for g in rest if g != val_g]
            train_lab = Counter()
            for g in train_gs:
                train_lab += groups[g]["labels"]
            if any(train_lab.get(l, 0) == 0 for l in used_labels):
                continue                      # a class would be unlearnable
            frac = groups[val_g]["images"] / n_rest
            key = abs(frac - 0.15)
            if best_key is None or key < best_key:
                best_key, best = key, val_g
        if best is None:
            raise RuntimeError(f"fold {k}: no validation group keeps all classes "
                               f"in train; document before relaxing")
        val_g = best
        train_gs = [g for g in rest if g != val_g]

        assign = {test_g: "test", val_g: "val", **{g: "train" for g in train_gs}}
        stems = defaultdict(list)
        for stem, (g, _) in sorted(items.items()):
            stems[assign[g]].append(stem)

        SPLITS_DIR.mkdir(parents=True, exist_ok=True)
        for sp in ("train", "val", "test"):
            (SPLITS_DIR / f"{task}_logo{k}_{sp}.txt").write_text(
                "\n".join(sorted(stems[sp])) + "\n", encoding="utf-8")

        lab = {sp: Counter() for sp in ("train", "val", "test")}
        for g, sp in assign.items():
            lab[sp] += groups[g]["labels"]
        for sp in ("train", "val", "test"):
            r = {"task": task, "fold": k, "split": sp,
                 "images": len(stems[sp]),
                 "groups": sum(1 for v in assign.values() if v == sp),
                 "instances": sum(lab[sp].values())}
            for l in labels:
                r[f"n_{l}"] = lab[sp].get(l, 0)
            rows.append(r)

        folds.append({"fold": k, "test_group": test_g, "val_group": val_g,
                      "train_groups": train_gs,
                      "images": {sp: len(stems[sp]) for sp in
                                 ("train", "val", "test")}})

    (SPLITS_DIR / f"{task}_logo_folds.json").write_text(
        json.dumps({"task": task, "n_folds": len(folds), "seed": SEED,
                    "strategy": "leave-one-group-out over case_study/component",
                    "folds": folds}, indent=2), encoding="utf-8")

    with open(SPLITS_DIR / f"{task}_logo_statistics.csv", "w", newline="",
              encoding="utf-8") as f:
        keys = sorted({k for r in rows for k in r},
                      key=lambda k: (k not in ("task", "fold", "split"), k))
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader(); wr.writerows(rows)
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS) + ["all"], default="all")
    ap.add_argument("--logo", action="store_true",
                    help="also emit leave-one-group-out folds for the task")
    args = ap.parse_args()

    tasks = list(TASKS) if args.task == "all" else [args.task]
    all_rows = []
    for t in tasks:
        meta, rows = build(t)
        all_rows += rows
        print(f"\n=== {t} ({'+'.join(meta['views'])}) ===")
        print(f"  seed {meta['seed']}  class-mix L1 {meta['class_mix_l1_divergence']}"
              f"  size-err {meta['size_error_l1']}")
        for sp in ("train", "val", "test"):
            gs = sorted(g for g, s in meta["group_assignment"].items() if s == sp)
            print(f"  {sp:<6} {meta['images'][sp]:>4} images  {len(gs)} groups  "
                  f"{', '.join(gs)}")

    if args.logo:
        for t in tasks:
            folds = build_logo(t)
            print(f"\n=== {t} leave-one-group-out: {len(folds)} folds ===")
            for fd in folds:
                print(f"  fold {fd['fold']}  test={fd['test_group']:<12} "
                      f"val={fd['val_group']:<12} "
                      f"train/val/test = {fd['images']['train']:>3}/"
                      f"{fd['images']['val']:>3}/{fd['images']['test']:>3}")

    with open(SPLITS_DIR / "split_statistics.csv", "w", newline="",
              encoding="utf-8") as f:
        keys = sorted({k for r in all_rows for k in r},
                      key=lambda k: (k != "task", k != "split", k))
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(all_rows)
    print(f"\nsplits -> {SPLITS_DIR}")


if __name__ == "__main__":
    main()
