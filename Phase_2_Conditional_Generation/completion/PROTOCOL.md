# Phase 1 / Phase 2 completion protocol

Fixed 2026-09-26, before training. The real, translation and Flow Matching conditions have since run
(see `results/phase2/`). The ControlNet condition has not been run; its trainer is the Hugging Face
diffusers example script and is not included here.

## Phase 1

The existing positioning holdout and seven solder LOGO folds are the baseline.
The accompanying `phase12_audit.py` checks saved histories, split disjointness at
image and component-group level, checkpoints, coverage and metric aggregation.
Historical solder bbox AP: 0.4690 ± 0.0996; mask AP: 0.4715 ± 0.1063.
These are existing results, not new measurements from this package.

Retain the original decoding for all four Phase 2 conditions. The suggested
class-agnostic NMS experiment remains a separate optional ablation; it must not
silently change the baseline after synthetic results are seen.

## Experiment fixed before generation

Seven original folds, four conditions: real; real + classical translation;
real + fine-tuned ControlNet composites; real + conditional Flow Matching
composites. The detector architecture, optimizer, learning rate, 20 epochs,
validation-loss checkpoint selection and test AP code are reused from Phase 1.
All four conditions rerun. NumPy and Python random seeds are now fixed alongside
the existing torch seed. This reproducibility fix is applied to every condition;
compare against the new real-only runs, not only the historical aggregate.

Generators train separately for every fold using training data only. No generator
weights learned on one fold are reused in another. The split files are hashed.
For each training instance, crop a square containing its whole polygon with 50%
context margin (bounded by the source image), then resize to 256 × 256.
All four solder classes can train the generator. Synthetic samples target the
weak `poor_solder` and `spike` classes, sampled uniformly from eligible instances,
with one synthetic full image per real training image (100% ratio).
The same source-instance sampling and seeds apply to both generators.

ControlNet starts from the SD1.5 U-Net, with its zero-initialized conditioning
branch trained on masked RGB context plus a fixed class-color mask. The backbone
remains frozen. It uses the bundled Hugging Face trainer, batch 1, accumulation 2,
fp16, gradient checkpointing, learning rate 1e-5, and 2,000 optimizer steps.
Generation uses 30 UniPC steps and guidance 7.0.

Flow Matching uses a small pixel-space U-Net, four one-hot class mask channels,
masked RGB context, and a continuous time input. It regresses the linear-path
velocity `x_data - x_noise` inside the target mask, using AdamW, learning rate
1e-4, batch 2, and 2,000 steps. Sampling uses 40 midpoint ODE steps. The context
is observed surrounding PCB, **not a verified normal/healthy image**. This is an
explicit implementation choice resolving the original normal-context ambiguity.

Reference methods:
- Lipman et al., [Flow Matching](https://arxiv.org/abs/2210.02747), sections 3–4.
- Zhang et al., [ControlNet](https://arxiv.org/abs/2302.05543).

This is a practical comparison of two augmentation pipelines, not a controlled
comparison of equally pretrained architectures. A 2,000-step budget is a fixed
initial experiment, not a claim of convergence. The low-resolution, small-data
Flow Matching model may produce poor samples or overfit.

## Quality checks and interpretation

Before any generation, fix the geometric requirement: generated composites must
change **zero pixels outside the original target polygon**, and keep every
original annotation unchanged. The original full-resolution mask controls paste
support; no predicted mask replaces the conditioning label. This establishes
label-coordinate integrity, not semantic mask/image alignment. Raw renders are
saved alongside composites so paste support cannot conceal generator failures.

Class consistency and semantic alignment still need independent annotation of
generated samples. Until that review exists, report these as unverified; do not
mark Gate 2 passed based on the paste constraint. Include all samples in the
initial detector experiment; do not cherry-pick attractive examples or filter
using test AP. A negative downstream result is a valid experimental result.
The measured downstream comparison is the primary usefulness test. Review
diversity and potential training-image memorization as additional diagnostics.

Classical augmentation translates full training images by up to 4%, restricting
the offset so no annotated object is clipped; masks and boxes move together.
There is no brightness jitter or vertical flipping. Phase 1's horizontal flip
also applies to generated images. Augmented datasets contain twice as many
examples: equal epochs therefore mean more updates; this limitation is reported.

All conditions use the same held-out real test images for each fold, with bbox
and mask AP, AP50/AP75, per-class AP, unweighted fold means and sample SD, and
paired changes against real-only. Missing-class AP is excluded, not averaged as
-1. Do not claim improvement based on a small positive mean inside the historical
~0.10 AP fold spread. Seven folds and one seed do not establish broad superiority.

## Resumption

Output includes an immutable `protocol.json` with code and split hashes. Changed
settings or code require a new output folder. Finished metrics skip detector
retraining; interrupted detector folds restart. Flow Matching saves optimizer and
RNG state every 100 steps. ControlNet uses its trainer's 500-step checkpoints.
Do not edit or reuse completion markers from another experiment.

Phase 2 remains incomplete until actual runs and the independent semantic quality
assessment are available. A generated notebook or a CPU smoke test is not that evidence.

## Addendum 2026-11-27 — ablations to complete the Aug-18 proposal (fixed before running)

Output: `runs/phase2_ablations/`. Same 7 LOGO folds, same Phase 1 trainer, config,
seed and test images; `real` and `flowmatching` (ratio 1.0) are reused from
`runs/phase2/`, not retrained. Same claim rule: no improvement claim inside the
~0.10 AP fold spread.

**Synthetic ratio (proposal slide 10, "data ratio").** Flow Matching composites at
0.25, 0.5 and 2.0 × the fold's real training images, next to the existing 1.0.
0.25 and 0.5 are the first ⌊rN⌉ rows of the existing `generated.json` (nested
subsets of the same draws). 2.0 keeps all existing rows and adds N new ones from
the same trained fold model (`flowmatching/model/last.pt`, 2,000 steps),
continuing the same RNG stream (draws N..2N−1) with seed rule
`seed + 1e4·fold + i`. The first N redrawn rows must reproduce the existing
sources exactly, or the run stops. Equal epochs: more data = more updates; reported.

**Generated mask vs pseudo-label (slide 10, "label quality").** The same 1.0
composites as `flowmatching`, but every label is replaced by predictions of that
fold's `real` detector (trained on the fold's training groups only): score ≥ 0.5,
mask > 0.5, greedy class-agnostic mask-IoU suppression at 0.7 (higher score
kept), polygon = largest external contour. Images with no prediction are kept
with no instances. Also reported, per class: the fraction of generated target
joints that the real detector finds (mask IoU ≥ 0.5) and gives the conditioning
class. This is an automatic class-realism proxy, not a substitute for the blind
human review; the same rate on the untouched source joints is reported as the
detector's ceiling (it was trained on those images, so it is optimistic).
