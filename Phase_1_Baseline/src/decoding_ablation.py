"""Default (per-class NMS) vs class-agnostic NMS on every saved checkpoint. No retraining.

    python Phase_1_Baseline/src/decoding_ablation.py

Rules: Phase_1_Baseline/DECODING_ABLATION_PROTOCOL.md.
"""
import json
import statistics
import sys
from pathlib import Path

import torch
from torchvision.ops import nms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import build_loader, class_maps  # noqa: E402
from evaluate import collect_predictions, compute  # noqa: E402
from train_mask_rcnn import build_model, load_cfg  # noqa: E402

RUNS = ROOT / 'runs'
P1 = ROOT / 'Phase_1_Baseline/outputs/checkpoints'
OUT = ROOT / 'Phase_1_Baseline/outputs/metrics'
SOLDER = {
    'P1_E02 (historical)': lambda k: P1 / f'P1_E02_solder_reproduction_fold{k}_best.pth',
    'real': lambda k: RUNS / f'phase2/fold{k}/real/detector/checkpoints/P2_real_fold{k}_best.pth',
    'aug': lambda k: RUNS / f'phase2/fold{k}/aug/detector/checkpoints/P2_aug_fold{k}_best.pth',
    'flowmatching': lambda k: RUNS / f'phase2/fold{k}/flowmatching/detector/checkpoints/P2_flowmatching_fold{k}_best.pth',
    'P3 random layouts': lambda k: RUNS / f'phase3/fold{k}/p3_replace_random_layout/detector/checkpoints/P2_p3_replace_random_layout_fold{k}_best.pth',
    'P3 AR layouts': lambda k: RUNS / f'phase3/fold{k}/p3_replace_ar_layout/detector/checkpoints/P2_p3_replace_ar_layout_fold{k}_best.pth',
    'P4 same-view': lambda k: RUNS / f'phase4/fold{k}/sameview/checkpoints/P4_sameview_fold{k}_best.pth',
    'P4 cross-view': lambda k: RUNS / f'phase4/fold{k}/crossview/checkpoints/P4_crossview_fold{k}_best.pth',
}


def agnostic(preds, iou=0.5):
    out = []
    for p in preds:
        keep = nms(p['boxes'], p['scores'], iou)
        out.append({k: v[keep] for k, v in p.items()})
    return out


def evaluate(path, task, fold, cfg, exp_cfg, classes):
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = build_model(len(classes) + 1, cfg)
    # Phase 4 checkpoints also hold the contrastive projection head; it plays no part at test time.
    model.load_state_dict({k: v for k, v in state['model'].items() if not k.startswith('view_proj.')})
    model = model.cuda().eval()
    loader = build_loader(task, 'test', cfg, train=False, fold=fold)
    preds, gts, _ = collect_predictions(model, loader, torch.device('cuda'), cfg['optim']['amp'],
                                        exp_cfg['evaluation']['score_threshold'])
    res = {}
    for name, p in (('default', preds), ('agnostic', agnostic(preds))):
        res[name] = {kind: compute(p, gts, kind, classes)[0]['AP'] for kind in ('bbox', 'segm')}
        res[name]['kept_boxes'] = int(sum(len(x['boxes']) for x in p))
    del model
    torch.cuda.empty_cache()
    return res


def main():
    cfg, exp_cfg = load_cfg()
    results = {}
    classes, _, _ = class_maps('position')
    results['P1_E01 positioning'] = [evaluate(P1 / 'P1_E01_position_reproduction_best.pth', 'position', None, cfg, exp_cfg, classes)]
    print('P1_E01 done', flush=True)
    classes, _, _ = class_maps('solder')
    for name, path in SOLDER.items():
        paths = [path(k) for k in range(7)]
        if not all(p.exists() for p in paths):
            print(f'{name}: skipped, missing checkpoints', flush=True)
            continue
        results[name] = [evaluate(p, 'solder', k, cfg, exp_cfg, classes) for k, p in enumerate(paths)]
        print(f'{name} done', flush=True)
    (OUT / 'decoding_ablation.json').write_text(json.dumps(results, indent=2))

    m = lambda v: statistics.mean(v)
    lines = ['# Decoding ablation — per-class NMS (default) vs class-agnostic NMS', '',
             'Rules: `Phase_1_Baseline/DECODING_ABLATION_PROTOCOL.md`. Same predictions, decoded two ways; no retraining.', '',
             '| checkpoints | bbox AP default | bbox AP agnostic | change | mask AP default | mask AP agnostic | boxes kept (default → agnostic) |',
             '|---|---|---|---|---|---|---|']
    for name, rs in results.items():
        bd = [r['default']['bbox'] for r in rs]; ba = [r['agnostic']['bbox'] for r in rs]
        sd = [r['default']['segm'] for r in rs]; sa = [r['agnostic']['segm'] for r in rs]
        kd = sum(r['default']['kept_boxes'] for r in rs); ka = sum(r['agnostic']['kept_boxes'] for r in rs)
        lines.append(f'| {name} | {m(bd):.4f} | {m(ba):.4f} | {m(ba) - m(bd):+.4f} | {m(sd):.4f} | {m(sa):.4f} | {kd} → {ka} |')
    if 'real' in results:
        lines += ['', 'Paired Δ bbox AP vs real-only, under each decoding:', '',
                  '| condition | Δ default | Δ agnostic | decoding-dependent? |', '|---|---|---|---|']
        real = results['real']
        for name, rs in results.items():
            if name in ('real', 'P1_E01 positioning', 'P1_E02 (historical)'):
                continue
            dd = m([r['default']['bbox'] - b['default']['bbox'] for r, b in zip(rs, real)])
            da = m([r['agnostic']['bbox'] - b['agnostic']['bbox'] for r, b in zip(rs, real)])
            flip = (dd > 0) != (da > 0) or (abs(dd) >= 0.1) != (abs(da) >= 0.1)
            lines.append(f'| {name} | {dd:+.4f} | {da:+.4f} | {"YES" if flip else "no"} |')
        gain = m([r['agnostic']['bbox'] for r in real]) - m([r['default']['bbox'] for r in real])
        lines += ['', f'Real-only gain from agnostic decoding: {gain:+.4f} bbox AP '
                  f'({"above" if gain > 0.02 else "not above"} the 0.02 recommendation threshold).']
    (OUT / 'DECODING_ABLATION.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
