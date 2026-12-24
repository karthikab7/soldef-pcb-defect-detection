# Phase 2 measured comparison — local conditions (real, aug, flowmatching)

ControlNet is not included (Colab run pending), so this is 3 of the 4 planned conditions. Same 7 LOGO folds, same test images, one seed.

| condition | bbox AP mean ± SD | Δ vs real (paired) | better folds | mask AP mean ± SD | Δ vs real (paired) |
|---|---|---|---|---|---|
| real | 0.4925 ± 0.0761 | +0.0000 ± 0.0000 | 0/7 | 0.4916 ± 0.0818 | +0.0000 ± 0.0000 |
| aug | 0.4924 ± 0.0981 | -0.0001 ± 0.0495 | 5/7 | 0.5021 ± 0.0976 | +0.0105 ± 0.0450 |
| flowmatching | 0.5082 ± 0.0754 | +0.0157 ± 0.0778 | 5/7 | 0.5202 ± 0.0804 | +0.0285 ± 0.0621 |

Per-class bbox AP, mean over folds where the class is present (paired Δ vs real):

| class | real | aug | flowmatching |
|---|---|---|---|
| good | 0.519 | 0.574 (+0.055) | 0.564 (+0.045) |
| exc_solder | 0.693 | 0.694 (+0.001) | 0.699 (+0.006) |
| poor_solder | 0.432 | 0.374 (-0.058) | 0.396 (-0.036) |
| spike | 0.303 | 0.313 (+0.010) | 0.372 (+0.069) |

Claim rule (PROTOCOL.md): no improvement is claimed inside the Phase 1 fold spread (sd ≈ 0.10 AP).
Generated samples have not been reviewed for class realism.
