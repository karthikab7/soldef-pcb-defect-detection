# Phase 4 protocol — V2↔V2.1 consistency (reframed)

Fixed 2026-09-26, before any full Phase 4 training run (one 1-epoch smoke run
on fold 0 checked the code path only; its numbers are not results).

## Why reframed

The proposal as written (consistency across top / 45° / axonometric views of one
physical component) is not supported by the data — see README.md: identity is
recoverable only at component-*type* level, V3 has no annotations, and V1 has a
disjoint label space. What *is* supported: V2 and V2.1 share the four solder
labels, and `outputs/view_groups/FEASIBILITY.md` measures that 83–94% of each
fold's training instances have a same-group, same-class partner in the other
view. The claim tested is therefore weaker than the original: *does pulling
same-class joints of the same component type together across the two views
improve detection or view-invariance?* It is not a per-component claim.

## Conditions (7 LOGO folds each, same test images)

| id | auxiliary loss |
| --- | --- |
| `real` | none — reused from Phase 2's `real` run (same code, same seeding) |
| `P4_sameview` | SupCon, positives = same class, same group, **same** view |
| `P4_crossview` | SupCon, positives = same class, same group, **other** view |

`sameview` is the control that makes the view relation the only difference;
`crossview` vs `real` alone could not separate "multi-view" from "any
contrastive loss".

Loss: GT boxes → Mask R-CNN `box_roi_pool` → `box_head` (1024-d) → MLP
1024→256→128, L2-normalised; supervised contrastive, τ = 0.1, weight 0.1, over the
batch plus a 512-entry queue of detached recent embeddings (batch size 2 alone
rarely contains a positive). Anchors without a positive are skipped and counted
(`contrast_stats.json`). The extra head is created under a forked RNG so data
order and detector initialisation match `real`. The auxiliary loss is kept out of
the logged loss terms, so checkpoint selection is the unchanged Phase 1 rule
(validation detection loss).

## Measurements

- Test bbox / mask AP, AP50/75, per-class, and **per view** (V2, V2.1).
- Cross-view retrieval on the 5 folds whose test group has both views
  (0, 1, 3, 5, 6): nearest V2.1 neighbour of each V2 GT embedding (and reverse)
  by cosine on the 1024-d box-head feature; accuracy = same class. Reported
  with its chance rate. Uses the box-head feature, not the projection, so the
  `real` model is scored identically.
- Paired deltas vs `real`, and crossview − sameview.

## Claim rules (fixed now)

- A detection improvement is claimed only if the paired mean change is outside
  the Phase 1 fold spread (sd ≈ 0.10 AP) — with one seed and 7 folds a smaller
  positive mean is reported as "no measurable difference".
- A multi-view effect is claimed only if crossview beats sameview, not merely
  real.
- Higher retrieval accuracy without an AP change is reported as a representation
  effect only.

## Cost

Smoke run: ~25 s/epoch on the RTX 2060, so 20 epochs × 7 folds ≈ 1 h per
condition, ~2 h for both. `real` comes from Phase 2 (~35 min if not yet run).
