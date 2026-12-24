# PCB solder-joint defect detection (AOI) on SolDef_AI

Detection and instance segmentation of PCB solder-joint defects with Mask R-CNN and YOLOv8, tested on
component groups the model has never seen, plus a controlled study of whether synthetic defects help.

Personal project by [Karthik Balasubramaniam](https://karthikab7.github.io), 2026. It grew out of a
Python deep-learning course at LCCNet, Taiwan.

## Results

**Baseline: Mask R-CNN (ResNet-50 FPN), COCO AP averaged over IoU 0.50:0.95**

| Task | Test protocol | bbox AP | mask AP | Paper (bbox / mask) |
|---|---|---|---|---|
| Component positioning, 2 classes | one held-out split, 30 images | 0.574 | 0.697 | 0.621 / 0.686 |
| Solder quality, 4 classes | leave-one-group-out, 7 folds | 0.469 ± 0.100 | 0.472 ± 0.106 | 0.427 / 0.483 |

The released files do not exactly match the tables in the paper, so treat the comparison as approximate.

**The score depends heavily on which component is held out.** Solder bbox AP ranges from 0.374 to 0.631,
a factor of 1.7. A single test split would hide this.

![bbox AP for each held-out component group](figures/p1_logo_folds.png)

**Mask R-CNN and YOLOv8 on the same seven folds, test images and AP code**

| Detector | bbox AP | mask AP |
|---|---|---|
| Mask R-CNN (rerun with fixed seeds) | 0.493 ± 0.076 | 0.492 ± 0.082 |
| YOLOv8s-seg | 0.450 ± 0.092 | 0.420 ± 0.088 |

The training recipes differ, and the gap is within the spread between folds.

**Synthetic data did not give a measurable improvement.** I set a bar of ±0.10 AP before running, then
tested Flow Matching defect generation, a Transformer that proposes defect layouts, and a cross-view
contrastive loss, each against a matched control. None cleared the bar.

![Change in AP for each method against the real-only detector](figures/all_forest.png)

A likely reason: a detector read the generated joints as their intended class only 32–50% of the time,
against 66–78% for the real joints in the same places. More detail is in [`results/`](results).

## How the evaluation avoids fooling itself

- **Two tasks, not one.** Labels are completely separate by camera view, and `good` means different things
  in each. Pooling them mixes two problems.
- **No leakage.** The dataset has 10–20 consecutive frames of the same component. Splitting by image puts
  near-duplicates in both train and test, so I split by component group.
- **Rules fixed first.** Protocols and the ±0.10 AP bar were written before the comparison runs.
- **Bugs reported.** A dataloader worker leak and undefined per-class AP being averaged in as a score were
  both found and fixed. See [`PHASE1_REPORT.md`](Phase_1_Baseline/PHASE1_REPORT.md).

## Limits

- One training seed per condition. Rerunning the baseline moved a single fold by up to 0.16 AP.
- Small dataset: 428 annotated images, and only seven component groups for the solder task.
- Generated defects have not been reviewed by a person. ControlNet and RT-DETR were prepared but not run.
- Not deployed: no ONNX export, Docker image or inference-speed measurement yet.

## Repository

| Path | Contents |
|---|---|
| `common/` | dataset paths, component-group recovery, plot style |
| `Phase_1_Baseline/` | data audit, splits, Mask R-CNN training and evaluation, YOLOv8 comparison |
| `Phase_2_Conditional_Generation/` | Flow Matching generator, ablations, class-consistency check |
| `Phase_3_AR_Layout_Model/` | autoregressive Transformer for defect layouts |
| `Phase_4_Multiview_Consistency/` | cross-view contrastive loss and same-view control |
| `data/splits/` | the exact splits (image names only) |
| `results/` | result tables |
| `docs/DATASET_NOTES.md` | what the dataset contains, and open discrepancies |

## Run it

Get the dataset first ([`data/README.md`](data/README.md)). Training used a 6 GB RTX 2060.

```bash
conda env create -f environment.yml && conda activate soldef
export PYTHONPATH=.

python Phase_1_Baseline/src/audit_dataset.py      # check the dataset
python Phase_1_Baseline/src/prepare_dataset.py    # rebuild the splits
python Phase_1_Baseline/src/train_mask_rcnn.py --experiment P1_E01_position_reproduction
python Phase_1_Baseline/src/evaluate.py --experiment P1_E01_position_reproduction --split test
python Phase_1_Baseline/src/run_logo.py           # solder task, 7 folds

bash run_phases.sh all                            # Phases 2-4
bash run_tests.sh                                 # CPU tests
```

## Credits

Dataset and original baseline: G. Fontana, M. Calabrese, L. Agnusdei, G. Papadia, A. Del Prete, "SolDef_AI:
An Open Source PCB Dataset for Mask R-CNN Defect Detection in Soldering Processes of Electronic Components",
*J. Manuf. Mater. Process.* 2024, 8, 117. <https://doi.org/10.3390/jmmp8030117>

No dataset images or trained weights are included. The YOLOv8 comparison uses Ultralytics, which has its own
(AGPL-3.0) licence.
