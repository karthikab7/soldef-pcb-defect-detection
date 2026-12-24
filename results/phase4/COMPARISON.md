# Phase 4 measured comparison (V2↔V2.1 consistency)

| condition | bbox AP mean ± SD | Δ vs real (paired mean ± SD) | mask AP mean ± SD | cross-view NN class acc (5 folds) |
|---|---|---|---|---|
| real | 0.4925 ± 0.0761 | +0.0000 ± 0.0000 | 0.4916 ± 0.0818 | 0.720 (chance 0.353) |
| crossview | 0.4558 ± 0.1400 | -0.0367 ± 0.0949 | 0.4658 ± 0.1192 | 0.718 (chance 0.353) |
| sameview | 0.4374 ± 0.0998 | -0.0551 ± 0.0550 | 0.4596 ± 0.0936 | 0.766 (chance 0.353) |

crossview − sameview bbox AP, paired: +0.0184 ± 0.1192 (better in 4/7 folds).
Claim rule (PROTOCOL.md): no improvement claim inside the Phase 1 fold spread, sd ≈ 0.10 AP.
