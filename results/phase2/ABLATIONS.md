# Phase 2 ablations: synthetic ratio and label source

Same 7 LOGO folds, test images and trainer as runs/phase2; one seed. fm_r1.0 = the existing flowmatching condition; fm_pseudo = the fm_r1.0 images relabelled by the fold's real-only detector.

| condition | synthetic per real | bbox AP mean ± SD | Δ vs real (paired) | better folds | mask AP mean ± SD | spike AP | poor_solder AP |
|---|---|---|---|---|---|---|---|
| real | 0 | 0.4925 ± 0.0761 | +0.0000 ± 0.0000 | -/7 | 0.4916 ± 0.0818 | 0.303 | 0.432 |
| fm_r0.25 | 0.25 | 0.4483 ± 0.1078 | -0.0442 ± 0.0894 | 2/7 | 0.4708 ± 0.1105 | 0.286 | 0.344 |
| fm_r0.5 | 0.5 | 0.4780 ± 0.1150 | -0.0145 ± 0.0876 | 4/7 | 0.4872 ± 0.1079 | 0.256 | 0.338 |
| fm_r1.0 | 1.0 | 0.5082 ± 0.0754 | +0.0157 ± 0.0778 | 5/7 | 0.5202 ± 0.0804 | 0.372 | 0.396 |
| fm_r2.0 | 2.0 | 0.4414 ± 0.1228 | -0.0511 ± 0.0901 | 3/7 | 0.4556 ± 0.1264 | 0.278 | 0.265 |
| fm_pseudo | 1.0 | 0.4493 ± 0.0731 | -0.0432 ± 0.0469 | 1/7 | 0.4556 ± 0.0953 | 0.310 | 0.336 |

## Does the real-only detector see the class we painted?

Generated target joint found (mask IoU ≥ 0.5) and given the conditioning class, pooled over folds. The source column runs the same detector on the untouched original joint; it trained on those images, so it is an optimistic ceiling.

| class | joints | generated: found | generated: same class | source: same class |
|---|---|---|---|---|
| poor_solder | 315 | 0.91 | 0.50 | 0.69 |
| spike | 739 | 0.90 | 0.62 | 0.81 |

Claim rule: no improvement claim inside the Phase 1 fold spread (sd ≈ 0.10 AP). Equal epochs, so larger ratios also mean more optimizer updates.
