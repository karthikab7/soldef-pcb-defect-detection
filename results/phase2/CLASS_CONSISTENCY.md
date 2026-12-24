# Class consistency of generated joints (automatic proxy)

Rules: `Phase_2_Conditional_Generation/CLASS_CONSISTENCY_PROTOCOL.md`. Each joint is read by the real-only
detector of the fold that held its component group out. Control = same detector on the original real joint.

| method | class | joints | generated: found | generated: agree | real control: found | real control: agree | gap | consistent? |
|---|---|---|---|---|---|---|---|---|
| flowmatching | all | 1054 | 0.93 | 0.50 | 0.93 | 0.66 | -0.16 | NO |
| flowmatching | poor_solder | 315 | 0.97 | 0.25 | 1.00 | 0.48 | -0.22 | NO |
| flowmatching | spike | 739 | 0.91 | 0.60 | 0.90 | 0.74 | -0.14 | NO |
| random_layout | all | 1892 | 0.99 | 0.32 | 1.00 | 0.78 | -0.46 | NO |
| random_layout | good | 344 | 0.99 | 0.19 | 1.00 | 0.67 | -0.49 | NO |
| random_layout | exc_solder | 708 | 0.99 | 0.56 | 1.00 | 0.95 | -0.40 | NO |
| random_layout | poor_solder | 270 | 0.99 | 0.11 | 1.00 | 0.46 | -0.35 | NO |
| random_layout | spike | 570 | 0.99 | 0.21 | 1.00 | 0.76 | -0.55 | NO |
| ar_layout | all | 1896 | 1.00 | 0.38 | 1.00 | 0.78 | -0.40 | NO |
| ar_layout | good | 339 | 0.99 | 0.16 | 1.00 | 0.68 | -0.52 | NO |
| ar_layout | exc_solder | 700 | 1.00 | 0.75 | 1.00 | 0.95 | -0.21 | NO |
| ar_layout | poor_solder | 273 | 1.00 | 0.07 | 1.00 | 0.46 | -0.39 | NO |
| ar_layout | spike | 584 | 1.00 | 0.21 | 1.00 | 0.76 | -0.55 | NO |

Verdict under the pre-set rule (overall, spike and poor_solder within 0.10 of the real control):

- flowmatching: **NOT class-consistent by this proxy**
- random_layout: **NOT class-consistent by this proxy**
- ar_layout: **NOT class-consistent by this proxy**

This is a detector reading, not a human judgement; the manual review is still required for Gate 2.
