"""Phase 1A figures. Reads only the CSVs written by audit_dataset.py.

    python Phase_1_Baseline/src/plot_dataset_statistics.py
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.visualization.style import (  # noqa: E402
    CLASS_COLORS, NEUTRAL, VIEW_COLORS, apply, save,
)

STATS = Path(__file__).resolve().parents[1] / "outputs" / "dataset_statistics"
TAG = "P1_audit"
CAP = "Phase 1A dataset audit | SolDef_AI Labeled/ (n=428 images, 671 instances) | source: audit_dataset.py"


def read(name):
    with open(STATS / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_class_distribution(cls):
    labels = [r["label"] for r in cls]
    inst = [int(r["instances"]) for r in cls]
    imgs = [int(r["images"]) for r in cls]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    ax.barh(y - 0.19, inst, height=0.36,
            color=[CLASS_COLORS[l] for l in labels], label="instances")
    ax.barh(y + 0.19, imgs, height=0.36,
            color=[CLASS_COLORS[l] for l in labels], alpha=0.45, label="images")
    for i, (a, b) in enumerate(zip(inst, imgs)):
        ax.text(a + 3, i - 0.19, str(a), va="center", fontsize=7)
        ax.text(b + 3, i + 0.19, str(b), va="center", fontsize=7, color=NEUTRAL)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("count")
    ax.set_title("Annotation class distribution")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_xlim(0, max(inst) * 1.18)
    save(fig, STATS / f"{TAG}_class_distribution", CAP)


def fig_class_by_view(cls):
    """The key figure: labels do not mix across viewpoints."""
    views = [k.replace("instances_view_", "") for k in cls[0]
             if k.startswith("instances_view_")]
    labels = [r["label"] for r in cls]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    bottom = np.zeros(len(views))
    for lab in labels:
        row = next(r for r in cls if r["label"] == lab)
        vals = np.array([int(row[f"instances_view_{v}"]) for v in views], float)
        ax.bar(views, vals, bottom=bottom, color=CLASS_COLORS[lab], label=lab,
               width=0.6)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v:
                ax.text(i, b + v / 2, f"{int(v)}", ha="center", va="center",
                        fontsize=7, color="white", weight="bold")
        bottom += vals
    ax.set_ylabel("instances")
    ax.set_xlabel("viewpoint directory")
    ax.set_title("Class occurrence is disjoint across viewpoints")
    ax.legend(fontsize=7, ncol=1, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_xlim(-0.6, len(views) - 0.4)
    save(fig, STATS / f"{TAG}_class_by_viewpoint", CAP)


def fig_viewpoint_distribution(imgs):
    c = Counter(r["view"] for r in imgs)
    views = sorted(c)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    bars = ax.bar(views, [c[v] for v in views],
                  color=[VIEW_COLORS.get(v, NEUTRAL) for v in views], width=0.6)
    ax.bar_label(bars, fontsize=7, padding=2)
    ax.set_ylabel("labelled images")
    ax.set_xlabel("viewpoint directory")
    ax.set_title("Labelled images per viewpoint")
    ax.set_ylim(0, max(c.values()) * 1.15)
    save(fig, STATS / f"{TAG}_viewpoint_distribution", CAP)


def fig_instances_per_image(imgs):
    c = Counter(int(r["n_instances"]) for r in imgs)
    ks = sorted(c)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    bars = ax.bar(ks, [c[k] for k in ks], color="#0072B2", width=0.6)
    ax.bar_label(bars, fontsize=7, padding=2)
    ax.set_xticks(ks)
    ax.set_xlabel("annotated instances in image")
    ax.set_ylabel("images")
    ax.set_title("Instances per image")
    ax.set_ylim(0, max(c.values()) * 1.15)
    save(fig, STATS / f"{TAG}_instances_per_image", CAP)


def fig_component_distribution(grid):
    """Labelled coverage per component group, split by viewpoint."""
    views = [k.replace("images_", "") for k in grid[0] if k.startswith("images_")]
    groups = [f"{r['case_study']}/{r['component']}" for r in grid]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bottom = np.zeros(len(groups))
    for v in views:
        vals = np.array([int(r[f"images_{v}"]) for r in grid], float)
        ax.bar(groups, vals, bottom=bottom, width=0.68,
               color=VIEW_COLORS.get(v, NEUTRAL), label=v)
        bottom += vals
    ax.set_ylabel("labelled images")
    ax.set_title("Labelled coverage per component group")
    ax.legend(title="view", fontsize=7, title_fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    save(fig, STATS / f"{TAG}_component_distribution", CAP)


def fig_labelled_vs_acquired(acq, imgs):
    """How much of the acquisition is annotated -- context for Phases 2-4."""
    acq_c = Counter()
    for r in acq:
        acq_c[r["component"]] += int(r["images"])
    lab_c = Counter(r["component"] for r in imgs)
    comps = sorted(acq_c, key=lambda k: -acq_c[k])
    x = np.arange(len(comps))
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    ax.bar(x - 0.2, [acq_c[c] for c in comps], width=0.4,
           color=NEUTRAL, alpha=0.5, label="acquired")
    ax.bar(x + 0.2, [lab_c.get(c, 0) for c in comps], width=0.4,
           color="#0072B2", label="labelled")
    for i, c in enumerate(comps):
        ax.text(i + 0.2, lab_c.get(c, 0) + 8, str(lab_c.get(c, 0)),
                ha="center", fontsize=7)
        ax.text(i - 0.2, acq_c[c] + 8, str(acq_c[c]), ha="center", fontsize=7,
                color=NEUTRAL)
    ax.set_xticks(x, comps, rotation=30, ha="right")
    ax.set_ylabel("images")
    ax.set_title("Annotated fraction of the acquisition")
    ax.legend(fontsize=7)
    ax.set_ylim(0, max(acq_c.values()) * 1.2)
    save(fig, STATS / f"{TAG}_labelled_vs_acquired", CAP)


def fig_instance_size(anns):
    """Object scale drives the AP protocol choice, so measure it."""
    by = defaultdict(list)
    for a in anns:
        by[a["label"]].append(np.sqrt(float(a["polygon_area_px"])))
    labels = sorted(by, key=lambda k: -len(by[k]))
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    parts = ax.violinplot([by[l] for l in labels], showextrema=False,
                          showmedians=True, widths=0.8)
    for pc, l in zip(parts["bodies"], labels):
        pc.set_facecolor(CLASS_COLORS[l])
        pc.set_alpha(0.6)
    parts["cmedians"].set_color(NEUTRAL)
    for thr, ls, txt in ((32, "--", "COCO small/medium (32 px)"),
                         (96, ":", "COCO medium/large (96 px)")):
        ax.axhline(thr, ls=ls, lw=0.8, color=NEUTRAL)
        ax.text(0.55, thr, txt, fontsize=6, color=NEUTRAL, va="bottom", ha="left")
    ax.set_xticks(range(1, len(labels) + 1), labels, rotation=20, ha="right")
    ax.set_ylabel(r"$\sqrt{\mathrm{polygon\ area}}$  [px, native 2560$\times$1440]")
    ax.set_title("Instance scale by class")
    save(fig, STATS / f"{TAG}_instance_scale", CAP)


def main():
    apply()
    imgs = read("image_inventory.csv")
    anns = read("annotation_inventory.csv")
    cls = read("class_distribution.csv")
    grid = read("component_view_grid.csv")
    acq = read("acquisition_inventory.csv")

    fig_class_distribution(cls)
    fig_class_by_view(cls)
    fig_viewpoint_distribution(imgs)
    fig_instances_per_image(imgs)
    fig_component_distribution(grid)
    fig_labelled_vs_acquired(acq, imgs)
    fig_instance_size(anns)
    print(f"figures -> {STATS}")


if __name__ == "__main__":
    main()
