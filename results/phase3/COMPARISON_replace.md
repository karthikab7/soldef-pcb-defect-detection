# Phase 3 Stage B measured comparison (replace mode)

| condition | bbox AP mean ± SD | Δ vs real | mask AP mean ± SD | spike AP | poor_solder AP |
|---|---|---|---|---|---|
| real | 0.4925 ± 0.0761 | +0.0000 ± 0.0000 | 0.4916 ± 0.0818 | 0.303 | 0.432 |
| flowmatching | 0.5082 ± 0.0754 | +0.0157 ± 0.0778 | 0.5202 ± 0.0804 | 0.372 | 0.396 |
| random_layout | 0.4742 ± 0.0678 | -0.0183 ± 0.0997 | 0.4716 ± 0.0544 | 0.230 | 0.399 |
| ar_layout | 0.4749 ± 0.0865 | -0.0176 ± 0.0809 | 0.4769 ± 0.0923 | 0.310 | 0.321 |

No improvement claim inside the Phase 1 fold spread (sd ≈ 0.10 AP). One seed, seven folds.
