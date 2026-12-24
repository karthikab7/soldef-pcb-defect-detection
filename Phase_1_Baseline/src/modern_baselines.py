"""YOLOv8-seg and RT-DETR on the solder LOGO folds; see ../MODERN_BASELINES_PROTOCOL.md.

  python modern_baselines.py --detector yolo|rtdetr --condition real|flowmatching --fold k
  python modern_baselines.py --summarize

Evaluation reuses Phase 1's loader (ground truth at 1,280 px) and evaluate.compute,
so AP is directly comparable with the Mask R-CNN runs in runs/phase2.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC))
from dataset import build_loader, read_split  # noqa: E402
from evaluate import compute  # noqa: E402
from train_mask_rcnn import load_cfg  # noqa: E402
from common.utils.paths import LABELED_DIR  # noqa: E402

CLASSES = ['good', 'exc_solder', 'poor_solder', 'spike']
# Laptop defaults; Colab sets these (outputs on Drive, exported datasets on local disk).
OUT = Path(os.environ.get('SOLDEF_MODERN_OUT', ROOT / 'runs/modern'))
DATA = Path(os.environ.get('SOLDEF_MODERN_DATA', OUT))
P2 = ROOT / 'runs/phase2'
SEED = 20260820
RECIPE = {'yolo': dict(weights='yolov8s-seg.pt', batch=4), 'rtdetr': dict(weights='rtdetr-l.pt', batch=2)}
COMMON = dict(epochs=100, imgsz=1024, seed=SEED, deterministic=True, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
              flipud=0.0, fliplr=0.5, workers=2, amp=True, plots=False, verbose=False)


def local(path):
    """generated.json holds laptop paths; on another machine resolve them under ROOT."""
    path = Path(path)
    if path.exists():
        return path
    parts = path.parts
    return ROOT.joinpath(*parts[parts.index('runs'):])


def write_label(doc, path):
    w, h = doc['imageWidth'], doc['imageHeight']
    lines = []
    for s in doc['shapes']:
        if s['label'] not in CLASSES or len(s['points']) < 3:
            continue
        pts = np.clip(np.array(s['points'], float) / [w, h], 0, 1).flatten()
        lines.append(' '.join([str(CLASSES.index(s['label']))] + [f'{v:.6f}' for v in pts]))
    path.write_text('\n'.join(lines) + ('\n' if lines else ''))


def link(src, images, labels, name, doc):
    dst = images / (name + Path(src).suffix)
    if not dst.exists():
        os.symlink(Path(src).resolve(), dst)
    write_label(doc, labels / f'{name}.txt')


def export(fold, condition):
    data = DATA / f'fold{fold}/{condition}/data'
    yaml = data / 'data.yaml'
    if yaml.exists():
        return yaml
    for split in ('train', 'val'):
        images, labels = data / 'images' / split, data / 'labels' / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for stem in read_split('solder', split, fold):
            doc = json.loads((LABELED_DIR / f'{stem}.json').read_text())
            link(LABELED_DIR / f'{stem}.jpg', images, labels, stem, doc)
        if split == 'train' and condition == 'flowmatching':
            train = set(read_split('solder', 'train', fold))
            for r in json.loads((P2 / f'fold{fold}/flowmatching/generated.json').read_text()):
                if r['source_stem'] not in train:
                    raise ValueError('synthetic source outside fold training set')
                link(local(r['image']), images, labels, r['stem'], json.loads(local(r['annotation']).read_text()))
    yaml.write_text(f'path: {data}\ntrain: images/train\nval: images/val\n'
                    'names:\n' + ''.join(f'  {i}: {c}\n' for i, c in enumerate(CLASSES)))
    return yaml


def model_class(detector):
    from ultralytics import RTDETR, YOLO
    return RTDETR if detector == 'rtdetr' else YOLO


def train(detector, fold, condition):
    run = OUT / f'fold{fold}/{condition}/{detector}'
    best, last, done = run / 'weights/best.pt', run / 'weights/last.pt', run / 'train_complete.json'
    if done.exists():
        return best
    cls = model_class(detector)
    weights = OUT / 'weights'
    weights.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(weights)                                 # pretrained downloads land here
    try:
        if last.exists():
            cls(str(last)).train(resume=True)
        else:
            cls(RECIPE[detector]['weights']).train(
                data=str(export(fold, condition)), project=str(run.parent), name=detector, exist_ok=True,
                batch=RECIPE[detector]['batch'], **COMMON)
    finally:
        os.chdir(cwd)
    done.write_text(json.dumps({'recipe': {**RECIPE[detector], **COMMON}}, indent=2))
    return best


def evaluate(detector, fold, condition):
    out = OUT / f'fold{fold}/{condition}/{detector}/metrics.json'
    if out.exists():
        return json.loads(out.read_text())
    best = train(detector, fold, condition)
    model = model_class(detector)(str(best))
    cfg, exp_cfg = load_cfg()
    loader = build_loader('solder', 'test', cfg, train=False, fold=fold)
    thr = exp_cfg['evaluation']['score_threshold']
    preds, gts, stems = [], [], []
    for imgs, targets in loader:
        img, t = imgs[0], targets[0]
        bgr = cv2.cvtColor((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        r = model.predict(bgr, imgsz=COMMON['imgsz'], conf=thr, retina_masks=True, max_det=100,
                          verbose=False)[0]
        p = {'boxes': r.boxes.xyxy.float().cpu(), 'scores': r.boxes.conf.float().cpu(),
             'labels': r.boxes.cls.long().cpu() + 1}
        h, w = img.shape[-2:]
        if detector == 'yolo':
            m = r.masks.data.cpu() if r.masks is not None else torch.zeros(0, h, w)
            if m.shape[-2:] != (h, w):
                raise ValueError(f'mask size {tuple(m.shape[-2:])} != image {(h, w)}')
            p['masks'] = (m > 0.5).to(torch.uint8)
        preds.append(p)
        gts.append({'boxes': t['boxes'], 'labels': t['labels'], 'masks': t['masks'].to(torch.uint8)})
        stems.append(t['stem'])
    report = {'fold': fold, 'condition': condition, 'detector': detector, 'test_stems': stems, 'results': {}}
    for kind in (('bbox', 'segm') if detector == 'yolo' else ('bbox',)):
        pooled, per = compute(preds, gts, kind, CLASSES)
        report['results'][kind] = {**pooled, 'per_class': per}
    out.write_text(json.dumps(report, indent=2))
    print(detector, condition, fold, {k: round(v['AP'], 4) for k, v in report['results'].items()}, flush=True)
    return report


def summarize():
    mrcnn = lambda c, k: json.loads((P2 / f'fold{k}/{c}/detector/metrics.json').read_text())
    rows = {('maskrcnn', c): [mrcnn(c, k) for k in range(7)] for c in ('real', 'flowmatching')}
    for d in RECIPE:
        for c in ('real', 'flowmatching'):
            files = [OUT / f'fold{k}/{c}/{d}/metrics.json' for k in range(7)]
            if all(f.exists() for f in files):
                rows[(d, c)] = [json.loads(f.read_text()) for f in files]
    for k in range(7):
        if any(r[k]['test_stems'] != rows[('maskrcnn', 'real')][k]['test_stems'] for r in rows.values()):
            raise ValueError('test sets differ')
    lines = ['# Modern detector baselines and detector transfer', '',
             'Same 7 solder LOGO folds, test images and AP code (Phase 1 evaluate.compute). One seed. '
             'flowmatching = real + the same Flow Matching composites (ratio 1.0) for every detector.', '',
             '| detector | condition | bbox AP mean ± SD | Δ vs real (paired) | better folds | mask AP mean ± SD | '
             'spike AP | poor_solder AP |', '|---|---|---|---|---|---|---|---|']
    summary = {}
    for (d, c), reps in rows.items():
        base = rows[(d, 'real')]
        entry = {}
        for kind in ('bbox', 'segm'):
            if kind not in reps[0]['results']:
                continue
            v = [r['results'][kind]['AP'] for r in reps]
            diff = [a - b['results'][kind]['AP'] for a, b in zip(v, base)]
            pc = {cls: statistics.mean(x) if (x := [r['results'][kind]['per_class'][cls] for r in reps
                  if r['results'][kind]['per_class'].get(cls, -1) >= 0]) else None for cls in CLASSES}
            entry[kind] = {'mean': statistics.mean(v), 'sd': statistics.stdev(v), 'delta': statistics.mean(diff),
                           'delta_sd': statistics.stdev(diff), 'better': sum(x > 0 for x in diff),
                           'per_fold': v, 'per_class': pc}
        summary[f'{d}/{c}'] = entry
        b = entry['bbox']
        seg = f'{entry["segm"]["mean"]:.4f} ± {entry["segm"]["sd"]:.4f}' if 'segm' in entry else '—'
        delta = '—' if c == 'real' else f'{b["delta"]:+.4f} ± {b["delta_sd"]:.4f}'
        better = '—' if c == 'real' else f'{b["better"]}/7'
        lines.append(f'| {d} | {c} | {b["mean"]:.4f} ± {b["sd"]:.4f} | {delta} | {better} | {seg} | '
                     f'{b["per_class"]["spike"]:.3f} | {b["per_class"]["poor_solder"]:.3f} |')
    lines += ['', 'Claim rule: no improvement claim inside the Phase 1 fold spread (sd ≈ 0.10 AP). '
              'RT-DETR has no mask head. Training recipes differ by detector (see protocol).']
    (OUT / 'comparison.json').write_text(json.dumps(summary, indent=2))
    (OUT / 'COMPARISON.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--detector', choices=list(RECIPE))
    p.add_argument('--condition', choices=['real', 'flowmatching'], default='real')
    p.add_argument('--fold', type=int, choices=range(7), default=0)
    p.add_argument('--summarize', action='store_true')
    a = p.parse_args()
    if a.summarize:
        return summarize()
    evaluate(a.detector, a.fold, a.condition)


if __name__ == '__main__':
    main()
