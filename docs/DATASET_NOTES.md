# Dataset notes — SolDef_AI

Everything here is measured by `Phase_1_Baseline/src/audit_dataset.py` against the
extracted archive, or quoted from Fontana et al. (2024) with a page-level pointer.
Where the two disagree the disagreement is recorded rather than resolved.

Regenerate all numbers on this page:

```bash
python Phase_1_Baseline/src/audit_dataset.py
python Phase_1_Baseline/src/plot_dataset_statistics.py
```

## 1. What the archive physically contains

The release ships two parallel trees under `SolDef_AI/`:

```
Dataset/<case study>/<component>/<view>[/<setup>]/<name>.jpg     1636 files
Labeled/<name>.jpg + <name>.json                                  428 pairs
```

`Labeled/` is flat and carries no provenance of its own. `Dataset/` carries the
full acquisition hierarchy but no annotations.

| quantity | measured |
| --- | --- |
| acquisition images (`Dataset/`) | 1636 |
| distinct image bytes in `Dataset/` | 1626 |
| annotated image/JSON pairs (`Labeled/`) | 428 |
| annotated instances | 671 |
| distinct labels | 5 |
| image resolution | 2560×1440, uniform |
| annotation format | LabelMe 4.5.7, polygons, `imageData` embedded |
| instances per image | min 1, max 3, mean 1.57 |

Annotation integrity is clean: no missing images, no empty annotation files, no
polygons with fewer than three vertices, no zero-area or out-of-bounds polygons,
no `imagePath` mismatches, no unreadable JPEGs, no duplicate bytes *within*
`Labeled/`. `audit_dataset.py` writes the full integrity report.

## 2. Provenance recovery (the enabling result)

Every one of the 428 annotated basenames also occurs somewhere under `Dataset/`,
so case study, component type, viewpoint and setup can be joined back onto each
annotated image by filename. The join is unique for all 428 — zero ambiguous.

This matters because it is what makes a leakage-free split possible. Each
`Dataset/.../Setup*/` directory holds ~10–20 consecutive frames of *one physical
component*. A random image-level split therefore puts near-duplicate frames of the
same solder joint into both train and test. `common/datasets/provenance.py`
exposes this join; `group` = `case study / component type` is the split unit.

Recovered grouping: **15 component groups** over 6 case studies (CS1–CS6) and 4
component types (R0603, R0805, R1206, C0805).

## 3. The archive encodes two tasks, not one

Cross-tabulating label against viewpoint directory (`class_distribution.csv`,
figure `P1_audit_class_by_viewpoint`):

| label | total | V1 | V2 | V2.1 |
| --- | ---: | ---: | ---: | ---: |
| good | 186 | 112 | 44 | 30 |
| no_good | 116 | **116** | 0 | 0 |
| exc_solder | 182 | 0 | 103 | 79 |
| spike | 130 | 0 | 83 | 47 |
| poor_solder | 57 | 0 | 24 | 33 |

The separation is exact, not approximate:

- **V1 carries only `good` / `no_good`.** Every V1 image has exactly one instance
  (112 + 116 = 228 instances over 228 images). Per the paper, top-view imagery is
  used to judge *component placement*. This is a 2-class positioning task.
- **V2 and V2.1 carry only `good` / `exc_solder` / `poor_solder` / `spike`.**
  Per the paper, the angled views are used to judge *solder joint status*. This is
  a 4-class solder-quality task.

**Consequence: `good` is overloaded.** In V1 it means "component correctly
positioned"; in V2/V2.1 it means "solder joint acceptable". These are different
predicates over different image content that happen to share a string. Training one
5-class detector over the pooled data merges two tasks and forces one classifier head to represent both meanings under
one class id. Phase 1 therefore treats the two tasks separately, which also
matches how Fontana et al. report results (a 2-class positioning score and a
4-class solder-amount score, never a pooled 5-class score).

## 4. Coverage gaps

- **V3 has zero annotations.** The `Dataset/` tree has a V3 directory for every
  component group, but no V3 image appears in `Labeled/`.
- **CS7 has zero annotations.** CS7 is the through-hole set (`LED_TH`, `R_TH`,
  `TR_TH`), 500 acquisition images, entirely unlabelled.
- Only **5 of 15** component groups have all three annotated views — CS1/R0805,
  CS1/R1206, CS2/R0805, CS6/C0805, CS6/R0805. Two more (CS2/R0603, CS2/R1206) have
  V1+V2. The remaining eight, all of CS3/CS4/CS5, are **V1-only**. See
  `component_view_grid.csv` for the full grid.
- Annotated fraction of the acquisition: 428 / 1636 ≈ 26%.

The unlabelled remainder is the natural source of *context* images for the
Phase 2 conditional renderer, and the reason Phase 4's feasibility must be checked
against the grid rather than assumed.

## 5. Open discrepancies

These are unresolved on purpose. Do not silently pick a number.

### Q1 — acquisition volume does not match the paper's component table

Fontana et al. Table 4/5 describe 15 C0805, 30 R0603, 135 R0805 and 50 R1206
components (230 total), with 460 forty-five-degree images (Setup 1 + Setup 2) and
230 axonometric images.

Measured per component type across the whole `Dataset/` tree:

| component | measured images | paper components |
| --- | ---: | ---: |
| C0805 | 70 | 15 |
| R0603 | 150 | 30 |
| R0805 | 666 | 135 |
| R1206 | 250 | 50 |
| LED_TH | 292 | not in paper's SMT tables |
| R_TH | 168 | not in paper's SMT tables |
| TR_TH | 40 | not in paper's SMT tables |

R0603 divides cleanly (150 = 30 × 5 view-sets). C0805 gives 14 per view-set against
a stated 15. R0805 and R1206 do not divide evenly because CS1 uses `Setup1`/`Setup3`
while CS2–CS5 use `Setup1`/`Setup2`. The through-hole case study CS7 is absent from
the paper's SMT tables entirely. **The released archive is not the exact set the
paper's tables describe.** Until reconciled, this repository quotes only its own
measured counts and never the paper's totals as if they described these files.

### Q2 — `V1`/`V2`/`V2.1`/`V3` cannot be mapped to named camera poses with confidence

The paper names three poses: top, 45-degree (in two opposing scan directions,
Setup 1 top–bottom and Setup 2 bottom–top), and axonometric. The directory tree has
four view tokens, and the setup subdirectories sit under **V1**, which would suggest
V1 is the 45-degree view. But V1 is exactly the view whose labels are positioning
labels (`good`/`no_good`), which the paper attributes to the **top** view. The two
signals point in opposite directions.

This is unresolved. All code therefore keys on the directory token (`V1`, `V2`, …)
and never on an assumed camera angle, and the task split in §3 is justified by the
*label evidence*, which is unambiguous, rather than by the pose naming, which is not.
Resolving Q2 needs either correspondence with the authors or visual inspection of
the imagery against Figure 1 of the paper; it is not required for Phases 1–3.

### Q3 — duplicated acquisition directory

`Dataset/CS4/R1206/V1/Setup2/` and `Dataset/CS5/R1206/V1/Setup2/` contain the same
10 files, byte-for-byte identical (verified by MD5). This is why 1636 acquisition
images reduce to 1626 distinct byte sequences. Neither copy is annotated, so Phase 1
is unaffected, but any Phase 2/3 use of unlabelled context imagery must deduplicate,
and CS4 and CS5 cannot be treated as fully independent for that view.

### Q4 — `good` must not be dropped

`good` is the single most common label (186 of 671 instances). A class list that contains
only the defect labels silently discards 28% of all instances and cannot express the
majority outcome for either task. All code here keeps the full vocabulary.

## References

- Fontana, G.; Calabrese, M.; Agnusdei, L.; Papadia, G.; Del Prete, A. SolDef_AI:
  An Open Source PCB Dataset for Mask R-CNN Defect Detection in Soldering Processes
  of Electronic Components. *J. Manuf. Mater. Process.* **2024**, 8, 117.
