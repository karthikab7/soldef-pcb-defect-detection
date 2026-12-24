# Phase 3 Stage B — placement dry run (measured, no rendering)

Sum over 7 folds; one image-slot per training image per fold. Rule: new joint box in frame and ≥25 px from every existing/placed joint box; up to 20 layout draws per image.

| layout | image-slots | skipped | joints sampled | placed | placed rate | good | exc_solder | poor_solder | spike |
|---|---|---|---|---|---|---|---|---|---|
| random_layout | 1054 | 4 | 8487 | 1127 | 0.133 | 193 | 428 | 181 | 325 |
| ar_layout | 1054 | 134 | 17596 | 960 | 0.055 | 135 | 244 | 129 | 452 |

Reading: AR layouts put joints where the image's annotated joints already are, so additive placement rejects most of them and keeps a biased remainder (small joints, mostly spike). Running Stage B as specified would therefore compare random layouts against a filtered, spike-heavy slice of AR layouts, not against AR layouts. This is recorded before any rendering; Stage B was then run in replace mode instead (see the protocol amendment).

## Replace mode (protocol since 2026-09-26) — measured, no rendering

| layout | image-slots | skipped | joints sampled | replaced | replaced/sampled | rejected (frame / overlap) | good | exc_solder | poor_solder | spike |
|---|---|---|---|---|---|---|---|---|---|---|
| random_layout | 1054 | 0 | 2530 | 1892 | 0.748 | 0 / 410 | 344 | 708 | 270 | 570 |
| ar_layout | 1054 | 0 | 2358 | 1896 | 0.804 | 0 / 289 | 339 | 700 | 273 | 584 |

- random_layout: slot keeps its original class in 557/1892 replacements (0.29).
- ar_layout: slot keeps its original class in 652/1896 replacements (0.34).

Reading: replace mode removes the additive imbalance — both sources replace joints in every image-slot at similar rates. The class mix and class-keeping rate are what the two layout sources differ in.
