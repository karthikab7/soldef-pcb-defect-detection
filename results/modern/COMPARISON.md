# Modern detector baselines and detector transfer

Same 7 solder LOGO folds, test images and AP code (Phase 1 evaluate.compute). One seed. flowmatching = real + the same Flow Matching composites (ratio 1.0) for every detector.

| detector | condition | bbox AP mean ± SD | Δ vs real (paired) | better folds | mask AP mean ± SD | spike AP | poor_solder AP |
|---|---|---|---|---|---|---|---|
| maskrcnn | real | 0.4925 ± 0.0761 | — | — | 0.4916 ± 0.0818 | 0.303 | 0.432 |
| maskrcnn | flowmatching | 0.5082 ± 0.0754 | +0.0157 ± 0.0778 | 5/7 | 0.5202 ± 0.0804 | 0.372 | 0.396 |
| yolo | real | 0.4503 ± 0.0924 | — | — | 0.4202 ± 0.0881 | 0.301 | 0.359 |
| yolo | flowmatching | 0.4461 ± 0.0926 | -0.0041 ± 0.0381 | 3/7 | 0.4219 ± 0.1018 | 0.298 | 0.358 |

Claim rule: no improvement claim inside the Phase 1 fold spread (sd ≈ 0.10 AP). RT-DETR has no mask head. Training recipes differ by detector (see protocol).
