"""Phase 1A -- measure the released SolDef_AI archive.

Everything downstream (class schema, task definition, split strategy) is
derived from what this script finds, not from what the existing notebooks
assume. Writes CSVs to outputs/dataset_statistics/ and an integrity report.

    python Phase_1_Baseline/src/audit_dataset.py

Image decoding is the slow part, so --no-pixels skips the checks that need it
(dimension verification against the JSON header, corruption, duplicate bytes).
"""
import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.datasets.provenance import (  # noqa: E402
    ALL_LABELS, POSITION_LABELS, SOLDER_LABELS,
    build_provenance, load_shapes, unresolved_stems,
)
from common.utils.paths import DATASET_DIR, LABELED_DIR, require_raw  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "dataset_statistics"


def polygon_area(points) -> float:
    """Shoelace area; also detects degenerate (self-collapsed) polygons."""
    p = np.asarray(points, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def audit(check_pixels: bool = True) -> dict:
    require_raw()
    prov = build_provenance()

    rows_img, rows_ann = [], []
    integrity = collections.defaultdict(list)
    hashes = collections.defaultdict(list)

    for jpath in sorted(LABELED_DIR.glob("*.json")):
        stem = jpath.stem
        with open(jpath, encoding="utf-8") as f:
            doc = json.load(f)
        jpg = LABELED_DIR / f"{stem}.jpg"

        if not jpg.exists():
            integrity["missing_image"].append(stem)
            continue
        if doc.get("imagePath") != jpg.name:
            integrity["imagepath_mismatch"].append(stem)

        w_json, h_json = doc.get("imageWidth"), doc.get("imageHeight")
        w, h = w_json, h_json

        if check_pixels:
            try:
                from PIL import Image
                with Image.open(jpg) as im:
                    im.verify()
                with Image.open(jpg) as im:
                    w, h = im.size
            except Exception as exc:                      # corrupt / truncated
                integrity["unreadable_image"].append(f"{stem}: {exc}")
                continue
            if (w, h) != (w_json, h_json):
                integrity["dimension_mismatch"].append(
                    f"{stem}: json {w_json}x{h_json} vs pixels {w}x{h}")
            hashes[hashlib.md5(jpg.read_bytes()).hexdigest()].append(stem)

        p = prov.get(stem)
        shapes = doc.get("shapes", [])
        if not shapes:
            integrity["empty_annotation"].append(stem)

        labels_here = collections.Counter()
        for k, s in enumerate(shapes):
            lab, pts = s["label"], s["points"]
            labels_here[lab] += 1
            if lab not in ALL_LABELS:
                integrity["unknown_label"].append(f"{stem}#{k}: {lab}")
            if s["shape_type"] != "polygon":
                integrity["non_polygon"].append(f"{stem}#{k}: {s['shape_type']}")
            if len(pts) < 3:
                integrity["degenerate_polygon"].append(f"{stem}#{k}: {len(pts)} pts")
                area = 0.0
            else:
                area = polygon_area(pts)
            if area == 0.0:
                integrity["zero_area_polygon"].append(f"{stem}#{k}")

            arr = np.asarray(pts, dtype=np.float64)
            x0, y0 = arr[:, 0].min(), arr[:, 1].min()
            x1, y1 = arr[:, 0].max(), arr[:, 1].max()
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                integrity["out_of_bounds_polygon"].append(
                    f"{stem}#{k}: bbox({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}) in {w}x{h}")

            rows_ann.append({
                "stem": stem, "instance": k, "label": lab,
                "n_points": len(pts), "polygon_area_px": round(area, 1),
                "bbox_x0": round(x0, 1), "bbox_y0": round(y0, 1),
                "bbox_x1": round(x1, 1), "bbox_y1": round(y1, 1),
                "bbox_w": round(x1 - x0, 1), "bbox_h": round(y1 - y0, 1),
                "case_study": p.case_study if p else "",
                "component": p.component if p else "",
                "view": p.view if p else "",
                "setup": p.setup if p else "",
                "group": p.group if p else "",
            })

        rows_img.append({
            "stem": stem, "width": w, "height": h,
            "n_instances": len(shapes),
            "labels": "|".join(sorted(labels_here)),
            "labelme_version": doc.get("version"),
            "has_image_data": bool(doc.get("imageData")),
            "case_study": p.case_study if p else "",
            "component": p.component if p else "",
            "view": p.view if p else "",
            "setup": p.setup if p else "",
            "group": p.group if p else "",
            "provenance_ambiguous": p.ambiguous if p else "",
            "dataset_path": str(p.dataset_path.relative_to(DATASET_DIR)) if p else "",
        })

    for stem in unresolved_stems():
        integrity["provenance_unresolved"].append(stem)
    for md5, stems in hashes.items():
        if len(stems) > 1:
            integrity["duplicate_image_bytes"].append(f"{md5[:12]}: {', '.join(stems)}")

    return {"images": rows_img, "annotations": rows_ann,
            "integrity": integrity, "provenance": prov,
            "checked_pixels": check_pixels}


def audit_acquisition_duplicates():
    """Byte-level duplicate detection across the unlabelled acquisition tree.

    Filename collisions across case studies are not in themselves suspicious --
    the capture software names by timestamp. Identical *bytes* under two case
    studies are, because they inflate the apparent acquisition volume.
    """
    by_hash = collections.defaultdict(list)
    for p in sorted(DATASET_DIR.rglob("*.jpg")):
        by_hash[hashlib.md5(p.read_bytes()).hexdigest()].append(
            str(p.relative_to(DATASET_DIR)))
    dupes = {h: v for h, v in by_hash.items() if len(v) > 1}
    return by_hash, dupes


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def write_tables(res):
    OUT.mkdir(parents=True, exist_ok=True)
    imgs, anns = res["images"], res["annotations"]

    _write_csv(OUT / "image_inventory.csv", imgs)
    _write_csv(OUT / "annotation_inventory.csv", anns)

    # class distribution, split by the view a label occurs in -- this is the
    # evidence that the archive holds two distinct tasks rather than one.
    per_class = collections.defaultdict(lambda: collections.Counter())
    imgs_with = collections.defaultdict(set)
    for a in anns:
        per_class[a["label"]]["instances"] += 1
        per_class[a["label"]][f"view_{a['view']}"] += 1
        imgs_with[a["label"]].add(a["stem"])
    views = sorted({a["view"] for a in anns})
    rows = []
    for lab in sorted(per_class, key=lambda k: -per_class[k]["instances"]):
        r = {"label": lab,
             "instances": per_class[lab]["instances"],
             "images": len(imgs_with[lab])}
        for v in views:
            r[f"instances_view_{v}"] = per_class[lab].get(f"view_{v}", 0)
        rows.append(r)
    _write_csv(OUT / "class_distribution.csv", rows)

    # acquisition grid: how many labelled images per component group and view
    grid = collections.defaultdict(collections.Counter)
    for i in imgs:
        grid[(i["case_study"], i["component"])][i["view"]] += 1
    rows = []
    for (cs, comp), c in sorted(grid.items()):
        r = {"case_study": cs, "component": comp,
             "labelled_images": sum(c.values())}
        for v in views:
            r[f"images_{v}"] = c.get(v, 0)
        r["views_present"] = sum(1 for v in views if c.get(v, 0))
        rows.append(r)
    _write_csv(OUT / "component_view_grid.csv", rows)

    # unlabelled acquisition volume, for context on what Phases 2-4 could use
    unl = collections.Counter()
    for p in DATASET_DIR.rglob("*.jpg"):
        rel = p.relative_to(DATASET_DIR).parts
        unl[(rel[0], rel[1], rel[2])] += 1
    _write_csv(OUT / "acquisition_inventory.csv",
               [{"case_study": a, "component": b, "view": c, "images": n}
                for (a, b, c), n in sorted(unl.items())])

    n_ambig = sum(1 for i in imgs if i["provenance_ambiguous"] is True)
    summary = [
        ("labelled_images", len(imgs)),
        ("annotation_files", len(list(LABELED_DIR.glob("*.json")))),
        ("total_instances", len(anns)),
        ("unique_labels", len({a["label"] for a in anns})),
        ("component_groups", len({i["group"] for i in imgs})),
        ("case_studies_labelled", len({i["case_study"] for i in imgs})),
        ("component_types_labelled", len({i["component"] for i in imgs})),
        ("views_labelled", "|".join(views)),
        ("image_resolutions", "|".join(sorted(
            {f"{i['width']}x{i['height']}" for i in imgs}))),
        ("instances_per_image_min", min(i["n_instances"] for i in imgs)),
        ("instances_per_image_max", max(i["n_instances"] for i in imgs)),
        ("instances_per_image_mean",
         round(sum(i["n_instances"] for i in imgs) / len(imgs), 3)),
        ("provenance_resolved", len(imgs) - n_ambig),
        ("provenance_ambiguous", n_ambig),
        ("acquisition_images_total", sum(unl.values())),
        ("acquisition_images_unique_bytes", res.get("acquisition_unique", "skipped")),
        ("pixel_checks_run", res["checked_pixels"]),
    ]
    _write_csv(OUT / "dataset_summary.csv",
               [{"key": k, "value": v} for k, v in summary],
               fieldnames=["key", "value"])
    return summary, rows


def write_integrity_report(res, summary):
    issues = res["integrity"]
    checked = [
        "missing_image", "unreadable_image", "dimension_mismatch",
        "imagepath_mismatch", "empty_annotation", "unknown_label",
        "non_polygon", "degenerate_polygon", "zero_area_polygon",
        "out_of_bounds_polygon", "duplicate_image_bytes",
        "acquisition_duplicate_bytes", "provenance_unresolved",
    ]
    lines = [
        "# SolDef_AI integrity report",
        "",
        f"Generated by `{Path(__file__).name}`"
        f"{'' if res['checked_pixels'] else ' with --no-pixels'}.",
        "",
        "## Summary",
        "",
        "| key | value |",
        "| --- | --- |",
    ]
    lines += [f"| {k} | {v} |" for k, v in summary]
    lines += ["", "## Checks", "", "| check | failures |", "| --- | --- |"]
    for c in checked:
        skipped = (not res["checked_pixels"]
                   and c in {"unreadable_image", "dimension_mismatch",
                             "duplicate_image_bytes",
                             "acquisition_duplicate_bytes"})
        lines.append(f"| {c} | {'skipped' if skipped else len(issues.get(c, []))} |")

    detail = {c: issues[c] for c in checked if issues.get(c)}
    lines += ["", "## Failure detail", ""]
    if not detail:
        lines.append("No check produced a failure.")
    for c, items in detail.items():
        lines += [f"### {c} ({len(items)})", ""]
        lines += [f"- {i}" for i in items[:40]]
        if len(items) > 40:
            lines.append(f"- ... {len(items) - 40} more")
        lines.append("")
    (OUT / "dataset_integrity_report.md").write_text("\n".join(lines) + "\n",
                                                     encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pixels", action="store_true",
                    help="skip checks that require decoding the JPEGs")
    args = ap.parse_args()

    res = audit(check_pixels=not args.no_pixels)

    if not args.no_pixels:
        by_hash, dupes = audit_acquisition_duplicates()
        res["integrity"]["acquisition_duplicate_bytes"] = [
            "; ".join(v) for v in dupes.values()]
        res["acquisition_unique"] = len(by_hash)

    summary, _ = write_tables(res)
    write_integrity_report(res, summary)

    for k, v in summary:
        print(f"{k:<28} {v}")
    fails = {k: len(v) for k, v in res["integrity"].items() if v}
    print("\nintegrity failures:", fails or "none")
    print(f"tables -> {OUT}")


if __name__ == "__main__":
    main()
