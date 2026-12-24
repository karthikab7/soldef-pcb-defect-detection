"""Phase 1C/1D -- train the Mask R-CNN baseline and log every loss term.

    python Phase_1_Baseline/src/train_mask_rcnn.py --experiment P1_E01_position_reproduction

The legacy run logged only a scalar total, which hides which head is failing.
Here all five torchvision loss terms are recorded per iteration, plus the same
terms evaluated on the validation split each epoch.

Validation loss needs care. Torchvision detection models return losses only in
train() mode and predictions only in eval() mode, so measuring val loss means
running the model in train() mode over validation data. That would normally
update BatchNorm running statistics on the validation split -- a quiet form of
leakage.

It happens not to bite here: this backbone uses FrozenBatchNorm2d (53 layers),
which keeps running-stat buffers but never updates them, so there is nothing to
contaminate. `_freeze_bn` is kept anyway as a guard for the case where someone
swaps in a backbone with trainable norm layers, and `--check-bn` asserts the
buffers are byte-identical across a validation pass rather than assuming it.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import TASK_CLASSES, build_loader, class_maps  # noqa: E402

PHASE = Path(__file__).resolve().parents[1]
CONFIGS = PHASE / "configs"
LOSS_TERMS = ["loss_classifier", "loss_box_reg", "loss_mask",
              "loss_objectness", "loss_rpn_box_reg"]


def load_cfg():
    with open(CONFIGS / "mask_rcnn.yaml") as f:
        model_cfg = yaml.safe_load(f)
    with open(CONFIGS / "experiment.yaml") as f:
        exp_cfg = yaml.safe_load(f)
    return model_cfg, exp_cfg


def build_model(num_classes, cfg):
    m = maskrcnn_resnet50_fpn(
        weights=cfg["model"]["weights"],
        min_size=cfg["model"]["min_size"],
        max_size=cfg["model"]["max_size"],
        trainable_backbone_layers=cfg["model"]["trainable_backbone_layers"],
    )
    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    in_fm = m.roi_heads.mask_predictor.conv5_mask.in_channels
    m.roi_heads.mask_predictor = MaskRCNNPredictor(in_fm, 256, num_classes)
    return m


def _freeze_bn(model):
    """Put any trainable BatchNorm into eval() so val passes cannot update stats.

    A no-op for the default FrozenBatchNorm2d backbone; see module docstring.
    """
    n = 0
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()
            n += 1
    return n


@torch.no_grad()
def validation_losses(model, loader, device, amp):
    """Mean of each loss term over the validation split.

    train() mode is required to get losses at all; BatchNorm is forced back to
    eval() immediately after so running statistics never see validation data.
    """
    was_training = model.training
    model.train()
    _freeze_bn(model)
    totals, n = {k: 0.0 for k in LOSS_TERMS}, 0
    for imgs, targets in loader:
        imgs = [i.to(device) for i in imgs]
        targets = [{k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in t.items()} for t in targets]
        with torch.amp.autocast("cuda", enabled=amp):
            losses = model(imgs, targets)
        for k in LOSS_TERMS:
            totals[k] += float(losses[k])
        n += 1
    if not was_training:
        model.eval()
    out = {k: v / max(n, 1) for k, v in totals.items()}
    out["loss_total"] = sum(out.values())
    return out


def train(exp_id, cfg, exp, out_root, epochs=None, fold=None, train_loader=None,
          extension=None):
    task = exp["task"]
    if fold is not None:
        exp_id = f"{exp_id}_fold{fold}"
    classes, _, _ = class_maps(task)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])

    if train_loader is None:
        train_loader = build_loader(task, "train", cfg, train=True, fold=fold)
    val_loader = build_loader(task, "val", cfg, train=False, fold=fold)

    n_epochs = epochs or cfg["optim"]["epochs"]
    model = build_model(len(classes) + 1, cfg).to(device)
    if extension is not None:
        # Phase 4 attaches its projection head here so the optimizer sees it.
        extension.attach(model)

    o = cfg["optim"]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=o["lr"], momentum=o["momentum"],
                                weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=o["step_size"],
                                            gamma=o["gamma"])
    amp = bool(o["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    logs = out_root / "logs"
    ckpts = out_root / "checkpoints"
    logs.mkdir(parents=True, exist_ok=True)
    ckpts.mkdir(parents=True, exist_ok=True)

    hist_path = logs / f"{exp_id}_training_history.csv"
    val_path = logs / f"{exp_id}_validation_history.csv"
    hist_f = open(hist_path, "w", newline="", encoding="utf-8")
    hist = csv.DictWriter(hist_f, fieldnames=[
        "epoch", "iteration", "global_step", "learning_rate",
        "loss_total", *LOSS_TERMS])
    hist.writeheader()
    val_f = open(val_path, "w", newline="", encoding="utf-8")
    valw = csv.DictWriter(val_f, fieldnames=[
        "epoch", "learning_rate", "train_loss_total", "loss_total", *LOSS_TERMS])
    valw.writeheader()

    print(f"{exp_id}: task={task} classes={classes} device={device} "
          f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
          f"epochs={n_epochs}", flush=True)

    step = 0
    t_start = time.time()
    best = float("inf")
    for epoch in range(1, n_epochs + 1):
        model.train()
        running, t0 = 0.0, time.time()
        for it, (imgs, targets) in enumerate(train_loader):
            imgs = [i.to(device) for i in imgs]
            targets = [{k: (v.to(device) if torch.is_tensor(v) else v)
                        for k, v in t.items()} for t in targets]
            with torch.amp.autocast("cuda", enabled=amp):
                losses = model(imgs, targets)
                loss = sum(losses.values())
                if extension is not None:
                    # Kept out of `losses` so logging and val-loss selection are unchanged.
                    loss = loss + extension.loss(model, targets)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if o.get("grad_clip"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

            lr = optimizer.param_groups[0]["lr"]
            row = {"epoch": epoch, "iteration": it, "global_step": step,
                   "learning_rate": lr, "loss_total": float(loss)}
            row.update({k: float(losses[k]) for k in LOSS_TERMS})
            hist.writerow(row)
            running += float(loss)
            step += 1

        hist_f.flush()
        train_mean = running / max(len(train_loader), 1)
        v = validation_losses(model, val_loader, device, amp)
        valw.writerow({"epoch": epoch,
                       "learning_rate": optimizer.param_groups[0]["lr"],
                       "train_loss_total": train_mean, **v})
        val_f.flush()
        sched.step()

        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "experiment": exp_id, "task": task, "classes": classes},
                   ckpts / f"{exp_id}_last.pth")
        if v["loss_total"] < best:
            best = v["loss_total"]
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "experiment": exp_id, "task": task, "classes": classes},
                       ckpts / f"{exp_id}_best.pth")

        print(f"  epoch {epoch:>2}/{n_epochs}  train {train_mean:.4f}  "
              f"val {v['loss_total']:.4f}  ({time.time()-t0:.0f}s)"
              f"{'  *best' if v['loss_total'] == best else ''}", flush=True)

    hist_f.close()
    val_f.close()
    meta = {"experiment": exp_id, "task": task, "classes": classes, "fold": fold,
            "epochs": n_epochs, "seed": cfg["seed"],
            "minutes": round((time.time() - t_start) / 60, 2),
            "best_val_loss_total": round(best, 4),
            "train_images": len(train_loader.dataset),
            "val_images": len(val_loader.dataset),
            "config": cfg}
    (logs / f"{exp_id}_run.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {meta['minutes']} min -> {ckpts}/{exp_id}_best.pth", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None,
                    help="leave-one-group-out fold index; omit for single holdout")
    ap.add_argument("--check-bn", action="store_true",
                    help="verify the val-loss pass leaves BatchNorm stats intact")
    args = ap.parse_args()

    cfg, exp_cfg = load_cfg()
    if args.experiment not in exp_cfg["experiments"]:
        raise SystemExit(f"unknown experiment; choose from "
                         f"{list(exp_cfg['experiments'])}")
    exp = exp_cfg["experiments"][args.experiment]

    if args.check_bn:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        classes, _, _ = class_maps(exp["task"])
        m = build_model(len(classes) + 1, cfg).to(device)
        loader = build_loader(exp["task"], "val", cfg, train=False)
        from torchvision.ops.misc import FrozenBatchNorm2d
        norm = [x for x in m.modules()
                if isinstance(x, (torch.nn.modules.batchnorm._BatchNorm,
                                  FrozenBatchNorm2d))]
        before = [b.running_mean.clone() for b in norm
                  if getattr(b, "running_mean", None) is not None]
        validation_losses(m, loader, device, bool(cfg["optim"]["amp"]))
        after = [b.running_mean for b in norm
                 if getattr(b, "running_mean", None) is not None]
        same = all(torch.equal(a, b) for a, b in zip(before, after))
        trainable = sum(1 for x in norm
                        if isinstance(x, torch.nn.modules.batchnorm._BatchNorm))
        print(f"norm layers: {len(norm)} ({trainable} trainable, "
              f"{len(norm) - trainable} frozen); "
              f"running stats unchanged after a val pass: {same}")
        raise SystemExit(0 if same else 1)

    out_root = PHASE / "outputs"
    train(args.experiment, cfg, exp, out_root, epochs=args.epochs, fold=args.fold)


if __name__ == "__main__":
    main()
