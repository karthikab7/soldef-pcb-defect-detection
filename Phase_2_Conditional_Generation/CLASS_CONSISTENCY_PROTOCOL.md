# Class-consistency check of generated samples — protocol

Fixed 2026-09-28, before running. An automatic proxy for Gate 2's open question
("does the rendered defect look like its conditioning class?"). It does not replace
the manual review; it is reported next to it.

## Method

For every generated composite (Phase 2 `flowmatching`, Phase 3 `random_layout` and
`ar_layout`, all 7 folds) and every rendered joint in it:

1. The source image belongs to a component group g. Use the **real-only detector of the
   fold whose test group is g** (`runs/phase2/fold<j>/real`). It never trained on group g,
   so it reads the rendered joint as unseen data.
2. Run it on the composite; take the highest-scoring prediction whose box has IoU ≥ 0.5
   with the rendered joint's box.
3. **Agreement** = that prediction's class equals the intended (conditioning) class.
   **Found** = such a prediction exists at all.
4. **Control**: the same detector on the original real image, at the original joint in
   the same slot, against its original label. This is what the detector achieves on real
   joints of that group, and is the bar the generated joints are measured against.

Preprocessing, score threshold (0.05) and model are exactly those of the evaluation code.

## Reported

Per method and per class: agreement and found rate on generated joints and on the
real control, with counts.

## Rule (fixed now)

Generated joints are called **class-consistent by this proxy** if their agreement is no more
than 0.10 below the real control's agreement, overall and for `spike` and `poor_solder`.
Otherwise the synthetic data is, by this measure, not showing the class it is labelled with.

## Manual blind review (fixed now, before anyone looks)

`review/build_review.py` draws 30 joints from each of: real test-group photos, Phase 2
Flow Matching, Phase 3 AR layouts, Phase 3 random layouts — class-balanced where the pool
allows, fixed seed 20260928 — crops them exactly as the generators see them, outlines the
joint, shuffles all 120 and hides the source. The reviewer names the class (or "can't
tell") and says whether it looks like a plausible solder joint.

Rule: a generator passes the manual check if its class agreement is within 0.10 of the
real photos' agreement (the reviewer's own accuracy) **and** at least 70% of its joints are
judged plausible. Gate 2 criterion 2 is assessed from this, not from the automatic proxy.
