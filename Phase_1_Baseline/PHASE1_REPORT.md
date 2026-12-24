# Phase 1 report

Covers sub-phases 1A (audit) and 1B (split), both executed. 1C–1F are not
implemented; nothing in this report describes a trained model.

## 1A — Dataset audit

Executed 2026-08-20, `src/audit_dataset.py`, ~10 s. Tables and the integrity
report are in `outputs/dataset_statistics/`.

| quantity | value |
| --- | --- |
| annotated image/JSON pairs | 428 |
| annotated instances | 671 |
| distinct labels | 5 |
| resolution | 2560×1440, uniform |
| instances per image | 1 / 1.57 / 3 (min / mean / max) |
| component groups | 15, over 6 case studies and 4 component types |
| annotated viewpoints | V1, V2, V2.1 (V3: none) |
| acquisition images | 1636 (1626 distinct byte sequences) |
| annotated fraction of acquisition | 26% |

Annotation integrity is clean: no missing images, empty annotations, degenerate or
zero-area polygons, out-of-bounds polygons, `imagePath` mismatches, unreadable
JPEGs, or duplicate bytes within `Labeled/`. Format is uniformly LabelMe 4.5.7,
all shapes `polygon`, all `group_id` null.

### Class distribution

| label | instances | images | V1 | V2 | V2.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| good | 186 | 179 | 112 | 44 | 30 |
| exc_solder | 182 | 141 | 0 | 103 | 79 |
| spike | 130 | 114 | 0 | 83 | 47 |
| no_good | 116 | 116 | 116 | 0 | 0 |
| poor_solder | 57 | 51 | 0 | 24 | 33 |

Imbalance is moderate — 3.3:1 between the most and least frequent class.
`poor_solder` is the minority class in the solder task and is the one to watch.

### Principal finding: the archive encodes two tasks

The label/viewpoint cross-tabulation above is exactly disjoint, not merely skewed.
V1 carries only positioning labels; V2 and V2.1 carry only solder-quality labels.
Every V1 image has exactly one instance (228 instances over 228 images).

`good` therefore denotes two different predicates depending on viewpoint —
"component correctly positioned" in V1, "solder joint acceptable" in V2/V2.1. A
single 5-class detector over the pooled data forces one classifier head and one
class id to represent both. This is also how Fontana et al. report: a 2-class
positioning score and a 4-class solder-amount score, never a pooled 5-class score.
Phase 1 accordingly defines two experiments.

### Second finding: provenance is recoverable

`Labeled/` is flat and carries no provenance, but all 428 annotated basenames also
appear under the `Dataset/` acquisition hierarchy, and the join is unique for all
428 (zero ambiguous). This makes a leakage-free split possible. Without it the only
option is a random image-level split, and since each capture directory holds 10–20
consecutive frames of one physical component, that split leaks by construction.

### Discrepancies, unresolved

Recorded in docs/DATASET_NOTES.md §5 rather than silently reconciled:

- **Q1** acquisition volume does not match the paper's component tables; the
  through-hole case study CS7 is absent from them entirely.
- **Q2** the `V1`/`V2`/`V2.1`/`V3` tokens cannot be mapped to the paper's named
  camera poses with confidence — the setup subdirectories and the label evidence
  point in opposite directions. All code keys on the directory token.
- **Q3** `CS4/R1206/V1/Setup2/` and `CS5/R1206/V1/Setup2/` are byte-identical
  (10 files, MD5-verified).
- **Q4** the prior notebooks use a 4-class schema that omits `good`, discarding 28%
  of all instances.

## 1B — Split

Executed 2026-08-20, `src/prepare_dataset.py`, seed 20260820, ~10 s.

Splitting is by component group. The assignment is chosen by exhaustive
enumeration of all 3^15 assignments — feasible at this scale — minimising class-mix
divergence plus size error, subject to: no empty split, every class present in
every split, split sizes within 0.15 total L1 of 70/15/15.

| task | views | train | val | test | class-mix L1 |
| --- | --- | ---: | ---: | ---: | ---: |
| position | V1 | 164 (10 groups) | 34 (3) | 30 (2) | 0.042 |
| solder | V2+V2.1 | 130 (4 groups) | 30 (2) | 40 (1) | 3.623 |

Per-split class counts are in `data/splits/split_statistics.csv`. Positioning is
near-perfectly balanced (train 80/84, val 17/17, test 15/15).

## 1C–1F — `P1_E01_position_reproduction`

Executed 2026-08-20. 20 epochs, 7.9 min on an RTX 2060 (6 GB). Best validation
loss at epoch 13 (0.1342); that checkpoint is the one evaluated. Config in
`configs/mask_rcnn.yaml`, seed 20260820.

Training converged cleanly with no overfitting: training loss 0.468 → 0.089,
validation loss 0.222 → 0.134, the two curves flat and parallel from ~epoch 9
(`outputs/loss_curves/P1_E01_position_reproduction_train_validation_loss.png`).
The StepLR drop at epoch 8 is visible and produced no instability.

### Test results (30 images, 30 instances, held out by component group)

| iou_type | AP | AP50 | AP75 | AP (95% CI) |
| --- | ---: | ---: | ---: | --- |
| bbox | 0.5738 | 0.7190 | 0.6818 | [0.4616, 0.7246] |
| segm | 0.6972 | 0.7190 | 0.7190 | [0.5679, 0.8638] |

Per-class AP: bbox `no_good` 0.6022, `good` 0.5454; segm `no_good` 0.6981,
`good` 0.6964.

AP is COCO mean average precision over IoU 0.50:0.05:0.95. Confidence intervals
are percentile bootstrap over test images, 200 resamples, seed 20260820. They
describe sampling variability of this 30-image split only — not variability across
training seeds, and not between-component variation.

Against Fontana et al.'s 2-class positioning figures (det 62.11, seg 68.57): our
segmentation AP (69.72) is slightly above theirs and our detection AP (57.38) below,
with both paper values falling inside our bootstrap intervals. That is consistent
with a successful reproduction, but the interval is wide enough that it is equally
consistent with a modest real difference. Comparability remains provisional under
Q1 regardless.

### Failure analysis (1F)

Triage over all 30 test images, at score threshold 0.5 and IoU 0.5:

| category (most severe per image) | images |
| --- | ---: |
| duplicate_detection | 18 |
| class_confusion | 9 |
| false_positive | 3 |
| false_negative | 0 |
| poor_mask | 0 |

**Localization is essentially solved; classification is the entire bottleneck.**
Every ground-truth instance was found — zero false negatives — and every matched
mask cleared IoU 0.5, with mean box IoU 0.897 and mean mask IoU **0.962**. That is
why segm AP exceeds bbox AP here: the masks are tighter than the boxes.

The dominant behaviour is cross-class duplication. Of 36 detections above 0.5
beyond the top-scoring one per image, 27 (75%) overlap the top detection at
IoU ≥ 0.5 — the *same component* emitted twice under both class labels. Only 9 sit
at a distinct location. Torchvision applies NMS per class, so a region the
classifier cannot decide on survives once as `good` and once as `no_good`. The
example in
`outputs/failure_cases/duplicate_detection/` shows one component boxed twice,
`good` at 0.50 and `no_good` at 0.55.

Top-1 class is correct on 21/30 images (70.0%). So the model reliably finds the
component and outlines it precisely, then hedges on whether it is correctly placed.

This was initially mis-triaged: the first implementation filed all 30 images as
`false_positive`, because it counted any unmatched detection as spurious without
checking whether it overlapped an already-detected object. Conflating the two hid
the finding entirely. `duplicate_detection` is now a separate category.

## 1C–1F — `P1_E02_solder_reproduction` (leave-one-group-out)

Executed 2026-08-20. Seven folds, each holding out one component group as test,
20 epochs per fold. Folds 3–6 took 33 min after the stall described below; folds
0–2 ran earlier at comparable cost.

LOGO was chosen over a single holdout because the solder task has only 7 groups,
which would make the test set one component group and the estimate a function of
which one. The results show that concern was justified.

### Per fold

| fold | test group | test images | bbox AP | bbox AP50 | segm AP | segm AP50 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | CS1/R0805 | 40 | 0.3741 | 0.6128 | 0.3898 | 0.6485 |
| 1 | CS1/R1206 | 20 | 0.4307 | 0.6641 | 0.4233 | 0.6641 |
| 2 | CS2/R0603 | 10 | 0.6307 | 0.8866 | 0.6273 | 0.8881 |
| 3 | CS2/R0805 | 36 | 0.4563 | 0.7050 | 0.5059 | 0.7031 |
| 4 | CS2/R1206 | 10 | 0.5839 | 0.8064 | 0.5805 | 0.8775 |
| 5 | CS6/C0805 | 21 | 0.3819 | 0.5199 | 0.3270 | 0.5245 |
| 6 | CS6/R0805 | 63 | 0.4254 | 0.7276 | 0.4470 | 0.7221 |

### Aggregate

| metric | mean | sd | range |
| --- | ---: | ---: | --- |
| bbox AP | 0.4690 | 0.0996 | [0.3741, 0.6307] |
| bbox AP50 | 0.7032 | 0.1212 | [0.5199, 0.8866] |
| segm AP | 0.4715 | 0.1063 | [0.3270, 0.6273] |
| segm AP50 | 0.7183 | 0.1290 | [0.5245, 0.8881] |

Means are unweighted over folds: each component group counts once, because the
quantity of interest is generalisation to a *new component*, not a per-image
average that the largest group (CS6/R0805, 63 images) would dominate.

**The spread is the result, not a nuisance.** bbox AP ranges from 0.374 to 0.631
depending purely on which group is held out — a factor of 1.7. A single holdout
would have reported one arbitrary point in that range with false precision. Any
Phase 2 claim that synthetic data improves the solder detector has to clear a
standard deviation of roughly 0.10 AP, which is a demanding bar and needs to be
stated up front rather than discovered when the comparison comes out ambiguous.

Against Fontana et al.'s 4-class solder-amount figures (det 42.70, seg 48.30): our
means, 46.90 and 47.15, sit either side of theirs and well inside one standard
deviation. Consistent with reproduction, under the same Q1 caveat about
comparability.

### Per class

| class | bbox AP | segm AP | folds scored |
| --- | ---: | ---: | ---: |
| exc_solder | 0.6996 ± 0.0521 | 0.7116 ± 0.0475 | 7 |
| good | 0.5287 ± 0.1074 | 0.5346 ± 0.1134 | 6 |
| poor_solder | 0.3536 ± 0.2063 | 0.3131 ± 0.1718 | 6 |
| spike | 0.2467 ± 0.1714 | 0.2754 ± 0.1827 | 7 |

`good` is undefined in fold 2 and `poor_solder` in fold 4, because CS2/R0603 has no
`good` instances and CS2/R1206 has no `poor_solder` — exactly as the audit's
per-group class table predicted. Those folds are excluded from the class mean
rather than scored as zero.

The class ordering is stable and interpretable. `exc_solder` — excess solder, a
large bright blob — is easy and consistent (sd 0.05). `spike` is by far the
hardest at 0.25, and `poor_solder` is both weak and highly variable (sd 0.21),
which is expected: it is the minority class at 57 instances total, and its
prevalence swings from 0% to 28% across groups.

**This identifies the target for Phase 2.** If conditional synthetic data is worth
anything here, it should raise `spike` and `poor_solder` AP specifically. Those are
the classes that are rare, variable, and poorly learned — and unlike the
positioning task, this one is *not* bottlenecked purely on classification, so
generating well-formed defect geometry is a plausible intervention rather than a
misdirected one.

## Research notes

### What worked

Leave-one-group-out was the right call and paid for itself immediately: it turned
an unknowable dependence on split choice into a measured sd of ~0.10 AP, and it
exposed that two of seven groups lack a class entirely — which a single holdout
would have hidden or silently scored as zero.

`P1_E01_position_reproduction` reproduces the paper's positioning result within
bootstrap error, on a leakage-free component-grouped split, in 8 minutes. The
per-term loss logging and the failure triage together localised the weakness
precisely — classifier, not localizer — which a scalar loss and an AP number alone
would not have shown.

The filename join between `Labeled/` and `Dataset/` recovered provenance for every
annotated image, which is what turned an image-level split into a group-level one.
Auditing the annotations before trusting any existing code caught a class-schema
error that would have silently discarded 28% of instances, and surfaced the
two-task structure, which changes the experiment design rather than just a
hyperparameter. Exhaustive enumeration over group assignments removed shuffle-order
dependence from the split entirely, at a cost of 9 seconds.

### What failed

The first split implementation enumerated 3^15 assignments in pure Python with
`Counter` arithmetic and did not finish in 2 minutes; it was rewritten with
chunked NumPy and runs in 9 s. No scientific consequence, but the objective was
kept identical across the rewrite so the two are comparable.

The first aggregation was wrong twice over. It averaged only the four folds passed
on the resumed command line rather than all seven, and it treated the -1 that
torchmetrics returns for a class absent from a fold's test split as a *score*,
producing a nonsensical `poor_solder` AP of -0.078. Undefined and zero are not the
same thing, and averaging them together is not a rounding error but a category
mistake. The aggregator now excludes undefined folds and reports which they were.

The LOGO sweep stalled on fold 3 and had to be killed and resumed. `build_loader`
gave the *validation* loader the same `num_workers=4` and `persistent_workers=True`
as the training loader, so every fold kept eight worker processes alive, each
holding decoded 1280x720 buffers. Resident memory reached ~7.5 GB of worker state
on a 24 GB machine; fold 3 ran 4 h 11 min of wall clock against 7 minutes of CPU
time with the GPU idle at 0%. Folds 0-2 had already completed before the pressure
built up, so their results are unaffected and were kept. The validation loader now
takes at most 2 non-persistent workers, after which the same fold ran at 20 s/epoch
with the GPU at 93%. The fold-3 checkpoint from the stalled run was discarded
rather than reused.

The failure triage was wrong on its first run and had to be fixed. It filed all
30 test images under `false_positive`, which is technically defensible and
analytically useless: it treated a duplicate box on an already-detected object the
same as a detection in empty space. The dominant failure mode only became visible
after separating the two. The lesson is that a triage category that matches
everything is a bug even when each individual classification is correct.

The prior baseline (`P1_E00_legacy_pooled`, registry) is not usable as a Phase 1
result despite being a genuine executed run reaching bbox mAP 0.6343 / mask mAP
0.6469. Its split is random and image-level, so it leaks; it has no test set, with
metrics computed on validation; and it pools the two tasks. It stays in the
registry marked `SUPERSEDED`.

### What remains uncertain

- **L1 — the paper's numbers may not be comparable to ours.** Q1 shows the released
  archive is not the set the paper's tables describe. Until reconciled, treating
  62.11 / 42.70 as reproduction targets is provisional, and any claim of
  "reproduced" needs that caveat attached.
- **L2 — resolved by LOGO, and the answer was unfavourable.** The concern was that
  a one-group test split would be unreliable. Measured: bbox AP varies from 0.374 to
  0.631 across groups, sd 0.0996. The single-holdout number would have been fold 0's
  0.374 — near the bottom of the range. LOGO is now the protocol of record for the
  solder task and must be used for every Phase 2–4 comparison on it, at ~35 min per
  condition. Original concern, retained for context: the solder test split is one
  component group. Only 7 groups carry V2/V2.1
  annotations and their class mixes range from 0% to 28% `poor_solder`, so no group
  assignment is both leakage-free and balanced. The chosen split leaves test as
  CS1/R0805 alone: 40 images, 88 instances, 25 of them `poor_solder`. That
  confounds "generalises to unseen components" with "works on this component", and
  per-class AP for a 25-instance class on one group will be noisy. Grouped k-fold is the stronger choice and is affordable.
- **L3 — Q2 is unresolved**, so no claim about physical camera geometry can be made.
  This does not block Phases 1–3; it does bear on Phase 4.
- Whether `good` in V2/V2.1 (74 instances) is frequent enough to learn as a
  distinct class, or whether the solder task is better posed as 3-class
  defect-only detection, is untested.

### Interpretation

The positioning task behaves as hoped and the number is credible. The substantive
finding is *where* the difficulty lies: with mean mask IoU 0.962 and zero missed
instances, nothing in this task is limited by segmentation quality. It is limited
by a 2-way classification the model gets right 70% of the time. Two consequences
follow. First, reporting a single pooled AP for this task obscures more than it
reveals — the mask head is near-ceiling while the classifier is not. Second, and
more important for later phases: if synthetic data is to help the positioning task,
it has to improve *class discrimination*, not mask fidelity. Generating more
sharply-outlined defects would target a bottleneck that does not exist.

The dataset is small — 428 annotated images, 671 instances, 15 component groups —
and the honest constraint is not model capacity but evaluation reliability. The
positioning task is well posed and cleanly splittable and should give a stable
number. The solder task, which is the one that matters for the later phases, is the
one where held-out evaluation is fragile. That is worth knowing before training
rather than after: it means Phase 2's claim that synthetic data helps will have to
clear a noisy bar, and the noise must be quantified in Phase 1 rather than
discovered when the Phase 2 comparison comes out ambiguous.

### Next experiment

1. Test whether class-agnostic NMS or argmax-per-region decoding recovers the AP
   lost to cross-class duplicates. Cheap (no retraining) and it would shift every
   later baseline.
2. Superseded — Gate 1 resolved: grouped k-fold over the 7 solder groups, or
   single holdout with bootstrap intervals. This decision fixes the evaluation
   protocol for every later phase and should not be deferred.
   before reporting any solder number, since it changes what that number means.
3. Test whether class-agnostic NMS or argmax-per-region post-processing recovers
   the AP lost to cross-class duplicates. This is a decoding change, not a
   retraining one, so it is cheap and belongs in Phase 1.

---

STATUS: COMPLETE

1A–1F executed for both tasks. `P1_E01_position_reproduction` (single holdout,
bootstrap intervals, failure triage) and `P1_E02_solder_reproduction`
(leave-one-group-out over all 7 component groups, per-fold and per-class
aggregates). Checkpoints, full per-term loss logs, held-out metrics and failure
figures exist for both.

Outstanding within Phase 1, not blocking: the class-agnostic NMS test, and Phase 1
notebooks (all analysis currently lives in `src/`).
