# Phase 3 Stage A — layout learnability (measured)

Rules fixed in advance in `PROTOCOL.md`. NLL in nats per test image; lower is better.

| fold | test imgs | uniform | factorised | AR | AR−fact | AR copy | fact copy | test-in-train | AR plausible | fact plausible | test plausible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 40 | 40.22 | 30.01 | 28.66 | -1.35 | 0.00 | 0.00 | 0.00 | 0.79 | 0.47 | 1.00 |
| 1 | 20 | 41.10 | 29.05 | 26.58 | -2.48 | 0.00 | 0.00 | 0.00 | 0.78 | 0.57 | 1.00 |
| 2 | 10 | 38.47 | 31.06 | 30.84 | -0.22 | 0.00 | 0.00 | 0.00 | 0.80 | 0.54 | 0.90 |
| 3 | 36 | 39.15 | 28.36 | 27.27 | -1.09 | 0.00 | 0.00 | 0.00 | 0.74 | 0.54 | 0.94 |
| 4 | 10 | 38.47 | 27.17 | 23.94 | -3.23 | 0.00 | 0.00 | 0.00 | 0.80 | 0.53 | 1.00 |
| 5 | 21 | 43.40 | 34.30 | 30.86 | -3.43 | 0.00 | 0.00 | 0.00 | 0.81 | 0.54 | 1.00 |
| 6 | 63 | 40.89 | 32.83 | 32.91 | +0.08 | 0.00 | 0.00 | 0.00 | 0.81 | 0.58 | 0.97 |

AR − factorised: mean -1.675 nats, sd 1.402, AR better in 6/7 folds.
Mean AR exact-copy rate: 0.000.

- G3a (AR learns structure beyond marginals): **PASS**
- G3b (AR samples are not training copies, rate ≤ 0.5): **PASS**

A FAIL is a result: it means Stage B would be testing a layout model that has not learned layouts.
