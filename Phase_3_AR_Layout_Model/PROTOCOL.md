# Phase 3 protocol — autoregressive defect layouts

Fixed 2026-09-26, before any Phase 3 model was trained. Changing a rule below
requires a new dated section, not an edit.

## Question and order

The README's first question decides everything else: with ~140–180 training
layouts per fold, each only 2–3 joints long, does an AR model learn a layout
distribution, or only marginals / copies? Stage A answers that on its own and
needs no GPU and no Phase 2 result. Stage B (rendering + detector) only runs if
Stage A passes **and** Gate 2 has a working renderer.

## Representation (measured, not assumed)

Solder task, V2 + V2.1, 200 images: 157 with 2 joints, 43 with 3; bbox width
2–24% and height 5–44% of the frame. Hence:

`[component, view, (class, x, y, w, h, shape) × n, EOS]`

- `component` ∈ R0603/R0805/R1206/C0805 and `view` ∈ V2/V2.1 are the condition.
  Case study is *not* a condition: under LOGO the test case-study/component
  group is never seen, but its component type and view always are.
- x, y: bbox centre, 32 uniform bins. w, h: 32 log bins on [0.01, 0.6].
- shape: k-means (k = 8) over contours resampled to 32 points inside their unit
  bbox, fitted **on the fold's training groups only**.
- Joints ordered left→right, so a sequence is a function of the image.
- Every model scores a token only against the legal values of its field.

## Stage A models

- **Uniform**: log(field size) per token — the floor.
- **Factorised**: each field independent given view; class/EOS also given joint
  index; add-one smoothing. This is the bar: beating uniform only shows that
  marginals are non-uniform.
- **AR**: 2-layer causal Transformer, d = 64, 4 heads, dropout 0.1, AdamW 1e-3,
  full batch, 2,000 steps, checkpoint chosen by validation-group NLL every
  25 steps. Seed 20260820 + fold.

## Stage A measurements

Per fold on the untouched test group: mean NLL per image (nats) for all three;
paired AR − factorised; exact-copy rate of 200 AR and 200 factorised samples per
test (component, view) against the training sequences, next to the rate at which
real test layouts already appear in training (the copying you'd expect from the
data alone); plausibility rate (all boxes in frame, any two joint boxes disjoint
or nested — see correction below); class counts.

## Stage A rules (fixed now)

- **G3a pass** — AR − factorised mean over 7 folds < 0 **and** AR better in ≥ 5/7.
- **G3b pass** — mean AR exact-copy rate ≤ 0.5.
- Fail either → Phase 3 reports a negative learnability result, Stage B is not
  run as an "AR helps" experiment, and the finding goes.

## Correction, 2026-09-26, before the full Stage A run

A 200-step smoke run on fold 0 showed the original plausibility rule ("no two
joint boxes intersect") was factually wrong about the data: 40 of 200 solder
images have one box fully inside another (spike inside exc_solder 24, inside
good 8, inside poor_solder 8; poor_solder inside good 1). The rule is now
"disjoint, or overlap ≥ 90% of the smaller box". G3a/G3b are unaffected. Stage B
keeps its conservative disjoint-only placement, so nested AR joints are skipped
and counted, not rendered onto an existing annotated joint.

## Stage B (prepared; runs only after G3a, G3b and Gate 2)

Renderer held fixed: the Phase 2 fold-local Flow Matching model
(`<phase2 output>/fold{k}/flowmatching/model/last.pt`). Layout source varies:

| id | layouts |
| --- | --- |
| `P3_E01_random_layout` | factorised model (independent fields) |
| `P3_E02_AR_layout` | AR model |
| reference | Phase 2 `flowmatching` (real masks), and Phase 2 `real` |

For each training image (100% ratio, as Phase 2), sample a layout for that
image's component/view and paste each new joint onto that same image. A joint is
placed only if its box is in frame and does not intersect a dilated (25 px) box
of any existing or already-placed joint; up to 20 draws per image, then the image
is skipped. Placement attempts and skips are logged, not hidden. Each new joint
is rendered by the Flow Matching model in a crop built exactly like Phase 2
(side = max(128, 1.5 × extent), resized to 256) and composited strictly inside
its polygon; new shapes are appended to the LabelMe JSON. Pixels outside the new
polygons must be unchanged (asserted).

Known and accepted: a placed joint can land where there is no pad; that is
exactly what AR vs random is meant to expose. Layouts use the full class
distribution, unlike Phase 2's poor_solder/spike targeting — compare P3 against
P3, and each against Phase 2 `real`.

Detector, epochs, selection, AP code and folds: identical to Phase 2
(`experiment.detector`). Improvement claims need the Phase 1 bar: a paired
change clearly outside sd ≈ 0.10 AP; one seed, seven folds.

## Amendment, 2026-09-26 — Stage B uses replace mode (user decision)

Reason: the additive dry run (outputs/STAGE_B_PLACEMENT.md) placed 5.5% of AR
joints vs 13.3% of random ones, leaving a spike-heavy AR remainder, so additive
placement could not compare the two layout sources fairly. Decided before any
rendering or detector run. Additive mode remains in the code (`--mode add`) and its
dry-run outputs are kept under `p3_add_*`.

Replace mode, fixed now:
- Each annotated solder joint of a training image is a slot. A sampled layout's
  joints are matched to slots by optimal assignment on bbox-centre x.
- A matched joint keeps its sampled class, size and shape, re-centred on the slot.
  The rendered region is the union of old and new polygons (dilated 2 px, one
  polygon; convex hull if the union is disconnected), so the old joint's pixels
  are always overwritten. The slot's annotation becomes the new class with the
  union polygon; unmatched slots keep their original label and pixels.
- Rejected, and counted: regions out of frame; regions overlapping another
  accepted region (larger regions win, so a nested spike yields to its host);
  regions touching any kept joint (iterated until stable).
- Up to 20 layout draws per image until ≥ 1 slot is replaced, else the image is
  skipped. Old→new class transitions are logged.
- Render + composite asserts: pixels change only inside rendered polygons, and
  each replacement polygon covers its old joint completely.

What this tests: in replace mode the layout model supplies per-slot class, size
and shape, and which slot each layout joint goes to — **not absolute position**,
which comes from the real joints. AR vs random therefore measures learned class
co-occurrence and geometry, not learned placement. Stage A's NLL remains the
evidence on placement.
