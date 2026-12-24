"""Run all four Phase 2 conditions on the unchanged Phase 1 LOGO folds.

This is an experiment runner, not evidence of improved detector performance.
Outputs are resumable by completed stage; an interrupted detector restarts its fold.
"""
import argparse
import copy
import csv
import importlib.util
import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from data import CLASSES, export_sample, export_coco, fold_stems, prepare, sha256

CONDITIONS = ['real', 'aug', 'controlnet', 'flowmatching']


def baseline_modules(root):
    # Import Phase 1's own model, optimizer, training loop and AP implementation.
    sys.path.insert(0, str(root))
    source = root / 'Phase_1_Baseline/src'
    # Local data.py intentionally differs from the Phase 1 module dataset.py.
    sys.path.insert(0, str(source))
    import dataset
    import train_mask_rcnn
    import evaluate
    return dataset, train_mask_rcnn, evaluate


class GeneratedDataset(Dataset):
    def __init__(self, rows, max_width):
        self.rows, self.max_width = rows, max_width

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        doc = json.loads(Path(row['annotation']).read_text())
        image = np.array(Image.open(row['image']).convert('RGB'))
        h, w = image.shape[:2]
        scale = min(1.0, self.max_width / w)
        w, h = int(w * scale), int(h * scale)
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        masks, boxes, labels = [], [], []
        for s in doc['shapes']:
            if s['label'] not in CLASSES:
                continue
            points = np.array(s['points'], dtype=np.float32) * scale
            lo, hi = points.min(0), points.max(0)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [points.round().astype(np.int32)], 1)
            if min(hi - lo) < 1 or not m.any():
                continue
            masks.append(m)
            boxes.append([*lo, *hi])
            labels.append(CLASSES.index(s['label']) + 1)
        if np.random.rand() < 0.5:
            image = image[:, ::-1].copy()
            masks = [m[:, ::-1].copy() for m in masks]
            boxes = [[w-b[2], b[1], w-b[0], b[3]] for b in boxes]
        return torch.from_numpy(image).permute(2, 0, 1).float() / 255, {
            'boxes': torch.tensor(np.array(boxes, np.float32).reshape(-1, 4)),
            'labels': torch.tensor(labels, dtype=torch.int64),
            'masks': torch.tensor(np.array(masks, np.uint8).reshape(-1, h, w)),
            'image_id': torch.tensor([100000 + i]), 'stem': row['stem']}


class ClassicalDataset(Dataset):
    """Translation only; geometry and labels move together, no brightness changes."""
    def __init__(self, base, count, seed):
        self.base, self.count, self.seed = base, count, seed

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        from torchvision.transforms.functional import affine
        image, target = self.base[i % len(self.base)]
        target = {k: v.clone() if torch.is_tensor(v) else v for k, v in target.items()}
        rng = np.random.default_rng(self.seed + i)
        h, w = image.shape[-2:]
        boxes = target['boxes']
        # Bound translation so no annotated object is clipped.
        lowx = max(-int(w * .04), int(np.ceil(-float(boxes[:, 0].min()))))
        highx = min(int(w * .04), int(np.floor(w - float(boxes[:, 2].max()))))
        lowy = max(-int(h * .04), int(np.ceil(-float(boxes[:, 1].min()))))
        highy = min(int(h * .04), int(np.floor(h - float(boxes[:, 3].max()))))
        dx = int(rng.integers(lowx, highx + 1))
        dy = int(rng.integers(lowy, highy + 1))
        image = affine(image, 0, [dx, dy], 1, [0, 0])
        target['masks'] = affine(target['masks'], 0, [dx, dy], 1, [0, 0])
        target['boxes'] += torch.tensor([dx, dy, dx, dy])
        target['stem'] += f'_translated_{i}'
        target['image_id'] += 200000 + i
        return image, target


def generate(args, fold, folder, method):
    crops = folder / 'crops'
    manifest = json.loads((crops / 'manifest.json').read_text())
    output = folder / method
    output.mkdir(exist_ok=True)
    finished = output / 'generated.json'
    if finished.exists():
        rows = json.loads(finished.read_text())
        if not all(Path(r['image']).is_file() and Path(r['annotation']).is_file() for r in rows):
            raise RuntimeError('Incomplete generated files; remove generated.json to regenerate')
        export_coco(rows, output / 'annotations_coco.json')
        return rows
    rng = np.random.default_rng(args.seed + fold)
    eligible = [r for r in manifest['rows'] if r['class_name'] in ('poor_solder', 'spike')]
    if not eligible:
        raise ValueError('No rare-class training crops in fold')
    count = len(manifest['train_stems'])  # fixed 100% augmentation ratio
    selected = [eligible[int(rng.integers(len(eligible)))] for _ in range(count)]
    if method == 'flowmatching':
        from flow_matching import train, sample
        model = train(crops, output / 'model', args.generator_steps, args.seed + fold)
        render = lambda row, seed: sample(model, crops, row, seed)
    else:
        checkpoint = output / 'model'
        marker = output / 'training_complete.json'
        if not marker.exists():
            trainer = Path(__file__).parent / 'train_controlnet.py'
            if not trainer.is_file():
                raise FileNotFoundError('Put the diffusers ControlNet example trainer (train_controlnet.py) next to this file')
            command = [sys.executable, str(trainer),
                       '--pretrained_model_name_or_path', args.base_model,
                       '--train_data_dir', str(crops), '--image_column', 'image',
                       '--conditioning_image_column', 'condition', '--caption_column', 'text',
                       '--output_dir', str(checkpoint), '--resolution', '256',
                       '--train_batch_size', '1', '--gradient_accumulation_steps', '2',
                       '--learning_rate', '1e-5', '--max_train_steps', str(args.generator_steps),
                       '--gradient_checkpointing', '--mixed_precision', 'fp16',
                       '--checkpointing_steps', '500', '--checkpoints_total_limit', '2',
                       '--resume_from_checkpoint', 'latest', '--report_to', 'none',
                       '--seed', str(args.seed + fold)]
            subprocess.run(command, check=True)
            marker.write_text(json.dumps({'command': command, 'steps': args.generator_steps}))
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
        control = ControlNetModel.from_pretrained(checkpoint, torch_dtype=torch.float16)
        pipeline = StableDiffusionControlNetPipeline.from_pretrained(
            args.base_model, controlnet=control, torch_dtype=torch.float16)
        pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config)
        pipeline.enable_model_cpu_offload()

        def render(row, seed):
            return pipeline(row['text'], image=Image.open(crops / row['condition']).convert('RGB'),
                            height=256, width=256, num_inference_steps=30, guidance_scale=7.0,
                            generator=torch.Generator(device='cpu').manual_seed(seed)).images[0]
    rows = []
    for i, row in enumerate(selected):
        seed = args.seed + fold * 10000 + i
        image = render(row, seed)
        raw = output / 'raw'
        raw.mkdir(exist_ok=True)
        image.save(raw / f'{i:04d}.png')
        result = export_sample(args.root, crops, row, image, output / 'samples', seed, method)
        result['raw_render'] = str(raw / f'{i:04d}.png')
        rows.append(result)
        print(f'{method} fold {fold}: {i+1}/{count}', flush=True)
    export_coco(rows, output / 'annotations_coco.json')
    finished.write_text(json.dumps(rows, indent=2))
    return rows


def detector(args, fold, folder, condition, synthetic):
    dsmod, trainer, evaluator = baseline_modules(args.root)
    cfg, exp_cfg = trainer.load_cfg()
    cfg = copy.deepcopy(cfg)
    # Explicitly seed numpy too: Phase 1's augmentation uses np.random.
    # All four rerun conditions use this fix; historical AP is context only.
    np.random.seed(cfg['seed'])
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    out = folder / condition / 'detector'
    metric_file = out / 'metrics.json'
    if metric_file.exists():
        return json.loads(metric_file.read_text())
    train_loader = dsmod.build_loader('solder', 'train', cfg, train=True, fold=fold)
    if condition != 'real':
        if condition == 'aug':
            extra = ClassicalDataset(train_loader.dataset, len(train_loader.dataset), args.seed + fold)
        else:
            train_set = set(fold_stems(args.root, fold, 'train'))
            if any(r['source_stem'] not in train_set for r in synthetic):
                raise ValueError('Synthetic source outside fold training set')
            extra = GeneratedDataset(synthetic, cfg['data']['max_width'])
        combined = ConcatDataset([train_loader.dataset, extra])
        train_loader = DataLoader(combined, batch_size=cfg['data']['batch_size'],
                                  shuffle=True, num_workers=cfg['data']['num_workers'],
                                  collate_fn=dsmod.collate)
    # Dependency injection added to Phase 1's trainer; its optimization is unchanged.
    run_id = f'P2_{condition}_fold{fold}'
    best = out / 'checkpoints' / f'{run_id}_best.pth'
    complete = out / 'logs' / f'{run_id}_run.json'
    if not complete.exists():
        trainer.train(f'P2_{condition}', cfg, {'task': 'solder'}, out, fold=fold,
                      train_loader=train_loader)
    checkpoint = torch.load(best, map_location='cpu', weights_only=False)
    model = trainer.build_model(5, cfg).cuda()
    model.load_state_dict(checkpoint['model'])
    loader = dsmod.build_loader('solder', 'test', cfg, train=False, fold=fold)
    preds, gts, stems = evaluator.collect_predictions(
        model, loader, torch.device('cuda'), cfg['optim']['amp'], exp_cfg['evaluation']['score_threshold'])
    report = {'fold': fold, 'condition': condition, 'test_stems': stems,
              'checkpoint_epoch': checkpoint['epoch'], 'results': {}}
    for kind in ('bbox', 'segm'):
        pooled, per = evaluator.compute(preds, gts, kind, CLASSES)
        report['results'][kind] = {**pooled, 'per_class': per}
    metric_file.write_text(json.dumps(report, indent=2))
    return report


def summarize(out):
    reports = {}
    for condition in CONDITIONS:
        files = [out / f'fold{k}' / condition / 'detector/metrics.json' for k in range(7)]
        if not all(p.exists() for p in files):
            raise RuntimeError(f'{condition}: all seven fold results are required')
        reports[condition] = [json.loads(p.read_text()) for p in files]
    for k in range(7):
        expected = reports['real'][k]['test_stems']
        if any(reports[c][k]['test_stems'] != expected for c in CONDITIONS):
            raise ValueError('Conditions evaluated on different test sets')
    summary = {'status': 'EVALUATED', 'conditions': {}, 'limitations': [
        'One detector seed; fold spread is not seed uncertainty.',
        'Label geometry is inherited by compositing; defect semantics require independent review.',
        'Both learned generators are evaluated even if their synthetic data reduces AP.',
        'Same epochs as Phase 1; doubled datasets have twice as many optimizer updates.',
        'Flow Matching is a small pixel-space model trained from scratch, ControlNet uses pretrained SD1.5.']}
    for c in CONDITIONS:
        summary['conditions'][c] = {}
        for kind in ('bbox', 'segm'):
            vals = [r['results'][kind]['AP'] for r in reports[c]]
            differences = [v - b['results'][kind]['AP'] for v, b in zip(vals, reports['real'])]
            per_class = {}
            for cls in CLASSES:
                pairs = [(r['results'][kind]['per_class'].get(cls, -1), b['results'][kind]['per_class'].get(cls, -1))
                         for r, b in zip(reports[c], reports['real'])]
                pairs = [(a, b) for a, b in pairs if a >= 0 and b >= 0]
                per_class[cls] = {'n_folds': len(pairs),
                                  'mean_AP': statistics.mean(a for a, _ in pairs) if pairs else None,
                                  'paired_delta': statistics.mean(a-b for a, b in pairs) if pairs else None}
            summary['conditions'][c][kind] = {
                'mean_AP': statistics.mean(vals), 'sd_AP': statistics.stdev(vals),
                'paired_delta_mean': statistics.mean(differences),
                'paired_delta_sd': statistics.stdev(differences),
                'per_fold_AP': vals, 'per_class': per_class}
    (out / 'comparison.json').write_text(json.dumps(summary, indent=2))
    lines = ['# Phase 2 measured detector comparison', '',
             '| Condition | Bbox AP mean ± SD | Mask AP mean ± SD |', '|---|---|---|']
    for c, r in summary['conditions'].items():
        lines.append(f'| {c} | {r["bbox"]["mean_AP"]:.4f} ± {r["bbox"]["sd_AP"]:.4f} | '
                     f'{r["segm"]["mean_AP"]:.4f} ± {r["segm"]["sd_AP"]:.4f} |')
    lines += ['', 'Evaluation complete does not imply improvement or semantic quality approval.', '']
    lines += ['- ' + x for x in summary['limitations']]
    (out / 'COMPARISON.md').write_text('\n'.join(lines) + '\n')
    print(out / 'COMPARISON.md')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=['prepare', 'generate', 'detector', 'summarize'], required=True)
    p.add_argument('--fold', type=int, choices=range(7), default=0)
    p.add_argument('--condition', choices=CONDITIONS, default='real')
    p.add_argument('--generator-steps', type=int, default=2000)
    p.add_argument('--seed', type=int, default=20260820)
    p.add_argument('--base-model', default='stable-diffusion-v1-5/stable-diffusion-v1-5')
    args = p.parse_args()
    args.root, args.output = args.root.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {'generator_steps': args.generator_steps, 'seed': args.seed, 'base_model': args.base_model,
                'augmentation_ratio': 1.0, 'resolution': 256, 'flow_solver_steps': 40,
                'controlnet_solver_steps': 30,
                'split_hashes': {p.name: sha256(p) for p in sorted((args.root / 'data/splits').glob('solder_logo*.txt'))},
                'code_hashes': {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                'baseline_hashes': {name: sha256(args.root / 'Phase_1_Baseline' / name) for name in
                    ['src/train_mask_rcnn.py', 'src/dataset.py', 'src/evaluate.py',
                     'configs/mask_rcnn.yaml', 'configs/experiment.yaml']}}
    protocol_file = args.output / 'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError('Protocol changed: use a new output directory')
    protocol_file.write_text(json.dumps(protocol, indent=2))
    folder = args.output / f'fold{args.fold}'
    folder.mkdir(exist_ok=True)
    if args.stage == 'prepare':
        m = prepare(args.root, args.fold, folder / 'crops')
        print(f'Fold {args.fold}: {len(m["rows"])} training crops')
    elif args.stage == 'summarize':
        summarize(args.output)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('Select a GPU runtime for generator/detector training')
        rows = None
        if args.condition in ('controlnet', 'flowmatching'):
            if args.stage == 'generate':
                generate(args, args.fold, folder, args.condition)
                return
            path = folder / args.condition / 'generated.json'
            rows = json.loads(path.read_text())
        elif args.stage == 'generate':
            raise ValueError('Generation requires controlnet or flowmatching')
        detector(args, args.fold, folder, args.condition, rows)


if __name__ == '__main__':
    main()
