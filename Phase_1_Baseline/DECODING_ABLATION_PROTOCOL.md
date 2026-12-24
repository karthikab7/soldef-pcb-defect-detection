# Decoding ablation — protocol

Fixed 2026-09-28, before running. Closes the open Phase 1 item
("test whether class-agnostic NMS recovers the AP lost to cross-class duplicates").

## What changes

Nothing is retrained. Every saved best checkpoint is evaluated twice on its own test split:

- **default**: torchvision's per-class NMS (IoU 0.5), exactly as all reported results.
- **agnostic**: the same predictions, then one extra NMS across classes (IoU 0.5), keeping
  the highest-scoring box where two classes claim the same object.

Score threshold 0.05 and the AP code are unchanged.

## Checkpoints

P1_E01 (positioning holdout), P1_E02 folds 0–6, and every Phase 2–4 condition that has
7 finished folds: real, aug, flowmatching, P3 random/AR layouts, P4 same-view/cross-view.

## Reported

Per condition: mean bbox and mask AP under both decodings, the paired change, and each
condition's paired Δ vs real-only under both decodings.

## Rules (fixed now)

- The reported results stay on default decoding; this is a robustness check.
- A conclusion from Phases 2–4 counts as **decoding-dependent** if its paired Δ vs real-only
  changes sign between decodings, or moves across the 0.1 AP claim bar.
- If agnostic decoding raises real-only mean AP by more than 0.02, it is recommended as the
  decoding for future work; this does not rewrite past results.
