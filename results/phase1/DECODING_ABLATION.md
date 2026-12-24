# Decoding ablation — per-class NMS (default) vs class-agnostic NMS

Rules: `Phase_1_Baseline/DECODING_ABLATION_PROTOCOL.md`. Same predictions, decoded two ways; no retraining.

| checkpoints | bbox AP default | bbox AP agnostic | change | mask AP default | mask AP agnostic | boxes kept (default → agnostic) |
|---|---|---|---|---|---|---|
| P1_E01 positioning | 0.5738 | 0.4498 | -0.1240 | 0.6972 | 0.5444 | 90 → 45 |
| P1_E02 (historical) | 0.4690 | 0.3793 | -0.0897 | 0.4715 | 0.3862 | 2091 → 952 |
| real | 0.4925 | 0.3999 | -0.0926 | 0.4916 | 0.4029 | 1812 → 717 |
| aug | 0.4924 | 0.4066 | -0.0858 | 0.5021 | 0.4150 | 1930 → 1059 |
| flowmatching | 0.5082 | 0.4279 | -0.0802 | 0.5202 | 0.4350 | 1459 → 739 |
| P3 random layouts | 0.4742 | 0.4032 | -0.0710 | 0.4716 | 0.3815 | 1736 → 723 |
| P3 AR layouts | 0.4749 | 0.3392 | -0.1356 | 0.4769 | 0.3454 | 1974 → 858 |
| P4 same-view | 0.4374 | 0.3516 | -0.0858 | 0.4596 | 0.3723 | 1953 → 915 |
| P4 cross-view | 0.4558 | 0.3689 | -0.0869 | 0.4658 | 0.3752 | 2289 → 1024 |

Paired Δ bbox AP vs real-only, under each decoding:

| condition | Δ default | Δ agnostic | decoding-dependent? |
|---|---|---|---|
| aug | -0.0001 | +0.0067 | YES |
| flowmatching | +0.0157 | +0.0280 | no |
| P3 random layouts | -0.0183 | +0.0033 | YES |
| P3 AR layouts | -0.0176 | -0.0606 | no |
| P4 same-view | -0.0551 | -0.0483 | no |
| P4 cross-view | -0.0367 | -0.0310 | no |

Real-only gain from agnostic decoding: -0.0926 bbox AP (not above the 0.02 recommendation threshold).
