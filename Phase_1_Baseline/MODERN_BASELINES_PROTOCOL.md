# Modern detector baselines and detector transfer — protocol

Fixed 2026-11-27, before any YOLO or DETR model was trained. Changing a rule
requires a new dated section, not an edit. Completes two items of the Aug-18
proposal: "Mask R-CNN, YOLO/DETR" (Phase 1, slide 11) and "detector transfer"
(slide 10).

## Detectors

| id | model | weights | output | why |
|---|---|---|---|---|
| `yolo` | YOLOv8s-seg (ultralytics 8.4.220) | COCO-pretrained `yolov8s-seg.pt` | box + mask | the YOLO family the proposal cites (Mask R-CNN vs YOLOv8, 2025) |
| `rtdetr` | RT-DETR-l (ultralytics 8.4.220) | COCO-pretrained `rtdetr-l.pt` | box only | a DETR-style transformer detector that trains on a 6 GB GPU |

RT-DETR has no mask head, so it reports bbox AP only.

## Data, folds, evaluation — identical to Mask R-CNN

- The same 7 solder LOGO folds (`data/splits/solder_logo{k}_{train,val,test}.txt`).
  The val split selects the checkpoint, the test group is touched once.
- Labels are the LabelMe polygons themselves (all 671 are polygons), normalised;
  only the four solder classes.
- Test: each test image is resized to 1,280 px wide exactly as Phase 1's loader
  does, then predicted at confidence ≥ 0.05 (Phase 1's score threshold), and
  scored by **Phase 1's own `evaluate.compute`** (torchmetrics COCO AP 0.50:0.95,
  per class) against Phase 1's ground truth tensors. The numbers are therefore
  directly comparable with `runs/phase2/fold*/real`.

## Training recipe (fixed)

Each detector uses its standard ultralytics recipe with these changes, chosen
for this dataset before training:
- photometric augmentation off (`hsv_h=hsv_s=hsv_v=0`), like Phase 1: solder
  brightness is part of the class;
- no vertical flip (`flipud=0`), horizontal flip 0.5, like Phase 1;
- `imgsz=1024` (Mask R-CNN sees 1024 px on the long side), 100 epochs, seed 20260820,
  `deterministic=True`, best checkpoint by the ultralytics validation fitness on the fold's val split;
- batch 4 (YOLO) / 2 (RT-DETR) to fit 6 GB; AMP on.

Geometric augmentation (mosaic, scale, translate) stays at the ultralytics
default. It is part of what these detectors are, and is stated as a difference.

## Conditions (detector transfer)

- `real`: the fold's real training images.
- `flowmatching`: real + the exact Flow Matching composites of `runs/phase2/fold{k}/flowmatching`
  (ratio 1.0, conditioning labels), the same images Mask R-CNN saw.

Reported per detector: bbox (and mask for YOLO) AP mean ± SD over folds, paired
Δ flowmatching − real, folds better, per-class AP. Same claim rule as everywhere
else: no improvement claim inside the ~0.10 AP Phase 1 fold spread. One seed.

## Addendum 2026-11-27 — where each detector runs

RT-DETR runs on a Colab Pro GPU (bundle and notebook built by `Phase_1_Baseline/colab/build_rtdetr_colab.py`;
every bundled file is SHA-256-checked against the laptop before training). YOLO and Mask R-CNN run on the
laptop RTX 2060. Both conditions of a detector run on the same GPU, so each paired real-vs-flowmatching Δ is
within one machine. Recipe unchanged (batch 2, imgsz 1024, 100 epochs, seed 20260820). Absolute AP across
detectors also reflects the hardware and library versions, recorded in `runs/modern/rtdetr_colab_env.json`.
