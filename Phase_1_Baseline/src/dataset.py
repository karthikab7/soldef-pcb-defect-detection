"""SolDef_AI torch Dataset, task-aware.

Reads LabelMe polygons from Labeled/ and rasterises them to instance masks. The
task determines which labels are admitted, so the positioning and solder problems
never share a class id -- `good` means different things in the two and must not
be collapsed onto one index (docs/DATASET_NOTES.md section 3).

Class ids are 1-based; 0 is background, as torchvision's heads require.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.utils.data

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.utils.paths import LABELED_DIR, SPLITS_DIR  # noqa: E402

TASK_CLASSES = {
    "position": ["good", "no_good"],
    "solder": ["good", "exc_solder", "poor_solder", "spike"],
}


def class_maps(task):
    classes = TASK_CLASSES[task]
    label2id = {c: i + 1 for i, c in enumerate(classes)}
    return classes, label2id, {v: k for k, v in label2id.items()}


def read_split(task, split, fold=None):
    """fold=None reads the single holdout; fold=k reads LOGO fold k."""
    name = f"{task}_{split}.txt" if fold is None else f"{task}_logo{fold}_{split}.txt"
    path = SPLITS_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Run Phase_1_Baseline/src/prepare_dataset.py"
            f"{' --logo' if fold is not None else ''} first.")
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


class SolDefDataset(torch.utils.data.Dataset):
    """One image -> (float tensor CHW in [0,1], target dict).

    train=True enables horizontal flip. No colour jitter: the defect classes are
    partly distinguished by solder brightness and geometry, so photometric
    augmentation risks changing the label. Vertical flip is likewise excluded --
    the acquisition geometry is fixed and gravity affects solder shape.
    """

    def __init__(self, stems, task, max_width=1280, train=False):
        self.stems = list(stems)
        self.task = task
        self.max_width = max_width
        self.train = train
        self.classes, self.label2id, self.id2label = class_maps(task)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        with open(LABELED_DIR / f"{stem}.json", encoding="utf-8") as f:
            doc = json.load(f)

        img = cv2.imread(str(LABELED_DIR / f"{stem}.jpg"))
        if img is None:
            raise RuntimeError(f"unreadable image: {stem}.jpg")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]
        scale = min(1.0, self.max_width / w)
        if scale < 1.0:
            w, h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

        masks, boxes, labels = [], [], []
        for s in doc["shapes"]:
            if s["label"] not in self.label2id:
                continue                       # other task's vocabulary
            pts = (np.asarray(s["points"], dtype=np.float32) * scale)
            pts_i = np.round(pts).astype(np.int32)
            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
            if x1 - x0 < 1 or y1 - y0 < 1:     # degenerate after downscale
                continue
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [pts_i], 1)
            if m.sum() == 0:
                continue
            masks.append(m)
            boxes.append([x0, y0, x1, y1])
            labels.append(self.label2id[s["label"]])

        if self.train and len(masks) and np.random.rand() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            masks = [np.ascontiguousarray(m[:, ::-1]) for m in masks]
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]

        target = {
            "boxes": torch.as_tensor(np.asarray(boxes, np.float32).reshape(-1, 4)),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.as_tensor(
                np.asarray(masks, np.uint8).reshape(-1, h, w)),
            "image_id": torch.tensor([idx]),
            "stem": stem,
        }
        img_t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        return img_t, target


def collate(batch):
    return tuple(zip(*batch))


def build_loader(task, split, cfg, train=False, stems=None, fold=None):
    stems = read_split(task, split, fold) if stems is None else stems
    ds = SolDefDataset(stems, task, max_width=cfg["data"]["max_width"],
                       train=train)
    # Only the training loader gets persistent workers. Giving them to the
    # validation loader too keeps a second set of processes alive for the whole
    # run, each holding decoded 1280x720 buffers. Across a multi-fold sweep that
    # is enough to exhaust RAM on a 24 GB machine and stall training outright
    # (observed on fold 3 of the LOGO sweep: 8 workers, ~7.5 GB resident, GPU
    # idle at 0% while wall-clock ran 30x ahead of CPU time).
    n_workers = cfg["data"]["num_workers"] if train else min(
        2, cfg["data"]["num_workers"])
    return torch.utils.data.DataLoader(
        ds,
        batch_size=cfg["data"]["batch_size"] if train else 1,
        shuffle=train,
        num_workers=n_workers,
        collate_fn=collate,
        persistent_workers=train and n_workers > 0,
    )
