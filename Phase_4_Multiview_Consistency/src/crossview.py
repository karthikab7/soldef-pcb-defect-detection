"""Phase 4 (reframed): V2<->V2.1 consistency inside the solder task.

    python Phase_4_Multiview_Consistency/src/crossview.py --stage detector --condition crossview --fold 0 \
        --output runs/phase4 --phase2-output runs/phase2
    python Phase_4_Multiview_Consistency/src/crossview.py --stage summarize --output runs/phase4 --phase2-output runs/phase2

Auxiliary supervised-contrastive loss on the Mask R-CNN box-head embedding of
ground-truth boxes. `crossview`: positives share class and component group but
come from the *other* view. `sameview` is the control: same class and group, same
view. The only difference between the two is the view relation, so a gap between
them is attributable to multi-view pairing rather than to adding a contrastive loss.
The detector, optimizer, epochs, val-loss checkpoint rule and AP code are Phase 1's.
"""
import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'Phase_1_Baseline/src'))
import dataset as dsmod  # noqa: E402
import evaluate as evaluator  # noqa: E402
import train_mask_rcnn as trainer  # noqa: E402

CLASSES = ['good', 'exc_solder', 'poor_solder', 'spike']
CONDITIONS = ['crossview', 'sameview']
VIEWS = ['V2', 'V2.1']


class ViewContrast:
    def __init__(self, mode, weight=0.1, tau=0.1, queue=512, dim=128, seed=20260820):
        self.mode, self.weight, self.tau, self.size, self.dim, self.seed = mode, weight, tau, queue, dim, seed
        inv = csv.DictReader((ROOT / 'Phase_1_Baseline/outputs/dataset_statistics/image_inventory.csv').open())
        self.meta = {r['stem']: (r['group'], VIEWS.index(r['view']) if r['view'] in VIEWS else -1) for r in inv}
        self.groups = sorted({g for g, _ in self.meta.values()})
        self.cache = None
        self.stats = {'steps': 0, 'anchors': 0, 'embeddings': 0}

    def attach(self, model):
        # Forked RNG: the extra head must not shift the data order or init the baseline sees.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            model.view_proj = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, self.dim))
        model.view_proj.to(next(model.parameters()).device)
        device = next(model.parameters()).device
        self.bank_z = torch.zeros(0, self.dim, device=device)
        self.bank_meta = torch.zeros(0, 3, dtype=torch.long, device=device)
        # roi_heads(features, proposals, image_sizes, targets): targets here are already resized.
        model.roi_heads.register_forward_pre_hook(self._grab)

    def _grab(self, module, args):
        if module.training:
            self.cache = (args[0], args[2], args[3])

    def embed(self, model, features, sizes, boxes):
        return model.roi_heads.box_head(model.roi_heads.box_roi_pool(features, boxes, sizes))

    def loss(self, model, targets):
        features, sizes, resized = self.cache
        self.cache = None
        z = F.normalize(model.view_proj(self.embed(model, features, sizes, [t['boxes'] for t in resized]).float()), dim=1)
        meta = torch.tensor([[int(l), self.groups.index(self.meta[t['stem']][0]), self.meta[t['stem']][1]]
                             for t in resized for l in t['labels']], device=z.device).reshape(-1, 3)
        allz = torch.cat([z, self.bank_z])
        allm = torch.cat([meta, self.bank_meta])
        same = (meta[:, None, 0] == allm[None, :, 0]) & (meta[:, None, 1] == allm[None, :, 1])
        view_eq = meta[:, None, 2] == allm[None, :, 2]
        pos = same & (~view_eq if self.mode == 'crossview' else view_eq)
        self_mask = torch.zeros_like(pos)
        self_mask[:, :len(z)] = torch.eye(len(z), dtype=torch.bool, device=z.device)
        pos &= ~self_mask
        logits = (z @ allz.T / self.tau).masked_fill(self_mask, float('-inf'))
        logp = logits - torch.logsumexp(logits, 1, keepdim=True)
        has = pos.any(1)
        self.stats['steps'] += 1
        self.stats['anchors'] += int(has.sum())
        self.stats['embeddings'] += len(z)
        # Queue holds detached embeddings from recent steps, so batch size 2 still sees positives.
        self.bank_z = torch.cat([z.detach(), self.bank_z])[:self.size]
        self.bank_meta = torch.cat([meta, self.bank_meta])[:self.size]
        if not has.any():
            return z.sum() * 0
        per_anchor = -(logp.masked_fill(~pos, 0).sum(1)[has] / pos.sum(1)[has])
        return self.weight * per_anchor.mean()


def load_detector(path, cfg):
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = trainer.build_model(len(CLASSES) + 1, cfg)
    model.load_state_dict({k: v for k, v in state['model'].items() if not k.startswith('view_proj.')})
    return model.cuda().eval(), state['epoch']


@torch.no_grad()
def retrieval(model, loader):
    """Cross-view nearest neighbour on GT box embeddings: does V2 find its class in V2.1?"""
    inv = {r['stem']: r['view'] for r in csv.DictReader(
        (ROOT / 'Phase_1_Baseline/outputs/dataset_statistics/image_inventory.csv').open())}
    embs, labels, views = [], [], []
    for imgs, targets in loader:
        images, t = model.transform([i.cuda() for i in imgs], [{'boxes': x['boxes'].cuda()} for x in targets])
        feats = model.backbone(images.tensors)
        e = model.roi_heads.box_head(model.roi_heads.box_roi_pool(feats, [x['boxes'] for x in t], images.image_sizes))
        embs.append(F.normalize(e.float(), dim=1).cpu())
        for x in targets:
            labels += x['labels'].tolist()
            views += [inv[x['stem']]] * len(x['labels'])
    z, y, v = torch.cat(embs), np.array(labels), np.array(views)
    if len(set(v)) < 2:
        return None
    acc, chance = [], []
    for a, b in [('V2', 'V2.1'), ('V2.1', 'V2')]:
        qa, gb = np.where(v == a)[0], np.where(v == b)[0]
        nn_idx = gb[(z[qa] @ z[gb].T).argmax(1).numpy()]
        acc.append(float(np.mean(y[nn_idx] == y[qa])))
        # Chance: match rate of a class-blind nearest neighbour drawn from the gallery's class mix.
        chance.append(float(sum(np.mean(y[qa] == c) * np.mean(y[gb] == c) for c in set(y))))
    return {'accuracy': statistics.mean(acc), 'chance': statistics.mean(chance), 'n': int(len(y))}


def evaluate_checkpoint(path, fold, cfg, exp_cfg):
    model, epoch = load_detector(path, cfg)
    loader = dsmod.build_loader('solder', 'test', cfg, train=False, fold=fold)
    preds, gts, stems = evaluator.collect_predictions(
        model, loader, torch.device('cuda'), cfg['optim']['amp'], exp_cfg['evaluation']['score_threshold'])
    views = {r['stem']: r['view'] for r in csv.DictReader(
        (ROOT / 'Phase_1_Baseline/outputs/dataset_statistics/image_inventory.csv').open())}
    report = {'fold': fold, 'test_stems': stems, 'checkpoint_epoch': epoch, 'results': {}, 'per_view': {}}
    for kind in ('bbox', 'segm'):
        pooled, per = evaluator.compute(preds, gts, kind, CLASSES)
        report['results'][kind] = {**pooled, 'per_class': per}
        for view in VIEWS:
            idx = [i for i, s in enumerate(stems) if views[s] == view]
            if idx:
                report['per_view'].setdefault(view, {})[kind] = evaluator.compute(
                    [preds[i] for i in idx], [gts[i] for i in idx], kind, CLASSES)[0]['AP']
    report['crossview_retrieval'] = retrieval(model, loader)
    return report


def detector(args):
    cfg, exp_cfg = trainer.load_cfg()
    # Same seeding order as Phase 2's detector(), so `real` there is the paired baseline.
    np.random.seed(cfg['seed'])
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    out = args.output / f'fold{args.fold}' / args.condition
    metric_file = out / 'metrics.json'
    if metric_file.exists():
        return
    run_id = f'P4_{args.condition}_fold{args.fold}'
    if not (out / 'logs' / f'{run_id}_run.json').exists():
        loader = dsmod.build_loader('solder', 'train', cfg, train=True, fold=args.fold)
        ext = ViewContrast(args.condition, args.weight, args.tau, args.queue, seed=cfg['seed'])
        trainer.train(f'P4_{args.condition}', cfg, {'task': 'solder'}, out, fold=args.fold,
                      train_loader=loader, extension=ext, epochs=args.epochs)
        (out / 'contrast_stats.json').write_text(json.dumps(ext.stats, indent=2))
    report = evaluate_checkpoint(out / 'checkpoints' / f'{run_id}_best.pth', args.fold, cfg, exp_cfg)
    report['condition'] = args.condition
    metric_file.write_text(json.dumps(report, indent=2))


def baseline(args, fold):
    """Phase 2 `real` for this fold, plus its per-view AP and retrieval (computed once, cached)."""
    cache = args.output / f'fold{fold}' / 'real_from_phase2.json'
    if cache.exists():
        return json.loads(cache.read_text())
    ckpt = args.phase2_output / f'fold{fold}/real/detector/checkpoints/P2_real_fold{fold}_best.pth'
    if not ckpt.exists():
        raise FileNotFoundError(f'Run Phase 2 real-only fold {fold} first: {ckpt}')
    cfg, exp_cfg = trainer.load_cfg()
    report = evaluate_checkpoint(ckpt, fold, cfg, exp_cfg)
    report['condition'] = 'real'
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(report, indent=2))
    return report


def summarize(args):
    reports = {'real': [baseline(args, k) for k in range(7)]}
    for c in CONDITIONS:
        files = [args.output / f'fold{k}' / c / 'metrics.json' for k in range(7)]
        missing = [str(p) for p in files if not p.exists()]
        if missing:
            raise RuntimeError(f'{c}: missing {missing}')
        reports[c] = [json.loads(p.read_text()) for p in files]
    for k in range(7):
        if any(reports[c][k]['test_stems'] != reports['real'][k]['test_stems'] for c in CONDITIONS):
            raise ValueError('Conditions evaluated on different test images')
    lines = ['# Phase 4 measured comparison (V2↔V2.1 consistency)', '',
             '| condition | bbox AP mean ± SD | Δ vs real (paired mean ± SD) | mask AP mean ± SD | cross-view NN class acc (5 folds) |',
             '|---|---|---|---|---|']
    summary = {}
    for c in ['real'] + CONDITIONS:
        b = [r['results']['bbox']['AP'] for r in reports[c]]
        m = [r['results']['segm']['AP'] for r in reports[c]]
        d = [x - r['results']['bbox']['AP'] for x, r in zip(b, reports['real'])]
        ret = [r['crossview_retrieval'] for r in reports[c] if r['crossview_retrieval']]
        acc = [x['accuracy'] for x in ret]
        summary[c] = {'bbox': b, 'segm': m, 'bbox_delta': d, 'retrieval': ret,
                      'per_view': [r['per_view'] for r in reports[c]]}
        lines.append(f'| {c} | {statistics.mean(b):.4f} ± {statistics.stdev(b):.4f} | '
                     f'{statistics.mean(d):+.4f} ± {statistics.stdev(d):.4f} | '
                     f'{statistics.mean(m):.4f} ± {statistics.stdev(m):.4f} | '
                     f'{statistics.mean(acc):.3f} (chance {statistics.mean(x["chance"] for x in ret):.3f}) |')
    cv = [a - b for a, b in zip(summary['crossview']['bbox'], summary['sameview']['bbox'])]
    lines += ['', f'crossview − sameview bbox AP, paired: {statistics.mean(cv):+.4f} ± {statistics.stdev(cv):.4f} '
              f'(better in {sum(x > 0 for x in cv)}/7 folds).',
              'Claim rule (PROTOCOL.md): no improvement claim inside the Phase 1 fold spread, sd ≈ 0.10 AP.']
    (args.output / 'comparison.json').write_text(json.dumps(summary, indent=2))
    (args.output / 'COMPARISON.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['detector', 'summarize'], required=True)
    p.add_argument('--condition', choices=CONDITIONS, default='crossview')
    p.add_argument('--fold', type=int, choices=range(7), default=0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase2-output', type=Path, required=True)
    p.add_argument('--weight', type=float, default=0.1)
    p.add_argument('--tau', type=float, default=0.1)
    p.add_argument('--queue', type=int, default=512)
    p.add_argument('--epochs', type=int, default=None, help='smoke tests only; default is Phase 1 config')
    args = p.parse_args()
    args.output, args.phase2_output = args.output.resolve(), args.phase2_output.resolve()
    protocol = {'weight': args.weight, 'tau': args.tau, 'queue': args.queue, 'dim': 128, 'epochs': args.epochs}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / 'protocol.json'
    if pf.exists() and json.loads(pf.read_text()) != protocol:
        raise ValueError('Protocol changed: use a new output directory')
    pf.write_text(json.dumps(protocol, indent=2))
    if args.stage == 'summarize':
        summarize(args)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('GPU required')
        detector(args)


if __name__ == '__main__':
    main()
