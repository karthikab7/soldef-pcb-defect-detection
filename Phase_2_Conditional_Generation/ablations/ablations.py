"""Proposal-completion ablations: synthetic ratio and generated-mask vs pseudo-label.

Rules: PROTOCOL.md, "Addendum 2026-11-27". Reuses runs/phase2 (real, flowmatching r=1.0)
and Phase 1's trainer/evaluator through experiment.detector, so only the training
data differs between conditions.

  python ablations.py --stage extra   --fold k        # 2.0x: N more FM composites
  python ablations.py --stage pseudo  --fold k        # relabel 1.0x composites with real detector
  python ablations.py --stage detector --fold k --condition fm_r0.25|fm_r0.5|fm_r2.0|fm_pseudo
  python ablations.py --stage summarize
"""
import argparse
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'completion'))
import experiment  # noqa: E402
from data import CLASSES, export_sample  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / 'runs/phase2'
OUT = ROOT / 'runs/phase2_ablations'
SEED = 20260820
CONDITIONS = ['fm_r0.25', 'fm_r0.5', 'fm_r2.0', 'fm_pseudo']
SCORE, SUPPRESS_IOU, MATCH_IOU = 0.5, 0.7, 0.5


def existing_rows(fold):
    rows = json.loads((P2 / f'fold{fold}/flowmatching/generated.json').read_text())
    if not all(Path(r['image']).is_file() and Path(r['annotation']).is_file() for r in rows):
        raise RuntimeError(f'fold {fold}: existing Flow Matching composites missing')
    return rows


def ratio_rows(fold, ratio):
    rows = existing_rows(fold)
    if ratio < 1:
        return rows[:int(round(ratio * len(rows)))]
    extra = OUT / f'fold{fold}/fm_extra/generated.json'
    return rows + json.loads(extra.read_text())


def stage_extra(fold):
    out = OUT / f'fold{fold}/fm_extra'
    done = out / 'generated.json'
    if done.exists():
        return
    from flow_matching import Velocity, sample
    crops = P2 / f'fold{fold}/crops'
    manifest = json.loads((crops / 'manifest.json').read_text())
    rows = existing_rows(fold)
    n = len(manifest['train_stems'])
    if len(rows) != n:
        raise ValueError('existing generation is not ratio 1.0')
    eligible = [r for r in manifest['rows'] if r['class_name'] in ('poor_solder', 'spike')]
    rng = np.random.default_rng(SEED + fold)          # same stream as experiment.generate
    drawn = [eligible[int(rng.integers(len(eligible)))] for _ in range(2 * n)]
    for i, (row, old) in enumerate(zip(drawn[:n], rows)):
        if old['stem'] != f'flowmatching_{row["id"]}_seed{SEED + fold * 10000 + i}':
            raise RuntimeError(f'RNG replay mismatch at draw {i}: {old["stem"]}')
    saved = torch.load(P2 / f'fold{fold}/flowmatching/model/last.pt', map_location='cuda', weights_only=False)
    if saved['steps'] != 2000 or saved['manifest'] != manifest:
        raise ValueError('fold model is not the 2,000-step model of this fold')
    model = Velocity().cuda()
    model.load_state_dict(saved['model'])
    model.eval()
    new = []
    for i in range(n, 2 * n):
        seed = SEED + fold * 10000 + i
        image = sample(model, crops, drawn[i], seed)
        (out / 'raw').mkdir(parents=True, exist_ok=True)
        image.save(out / 'raw' / f'{i:04d}.png')
        r = export_sample(ROOT, crops, drawn[i], image, out / 'samples', seed, 'flowmatching')
        r['raw_render'] = str(out / 'raw' / f'{i:04d}.png')
        new.append(r)
        print(f'extra fold {fold}: {i + 1 - n}/{n}', flush=True)
    done.write_text(json.dumps(new, indent=2))


def load_labeler(fold):
    _, trainer, _ = experiment.baseline_modules(ROOT)
    cfg, _ = trainer.load_cfg()
    model = trainer.build_model(5, cfg).cuda().eval()
    ck = torch.load(P2 / f'fold{fold}/real/detector/checkpoints/P2_real_fold{fold}_best.pth',
                    map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'])
    return model, cfg


@torch.no_grad()
def predict(model, path, max_width):
    image = np.array(Image.open(path).convert('RGB'))
    h0, w0 = image.shape[:2]
    scale = min(1.0, max_width / w0)
    w, h = int(w0 * scale), int(h0 * scale)
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(image).permute(2, 0, 1).float().div(255).cuda()
    with torch.amp.autocast('cuda'):
        p = model([x])[0]
    keep = p['scores'] >= SCORE
    masks = (p['masks'][keep, 0] > 0.5).cpu().numpy()
    scores, labels = p['scores'][keep].float().cpu().numpy(), p['labels'][keep].cpu().numpy()
    chosen = []                                     # greedy class-agnostic suppression
    for i in np.argsort(-scores):
        if all(iou(masks[i], masks[j]) < SUPPRESS_IOU for j in chosen):
            chosen.append(i)
    return [(masks[i], int(labels[i]), float(scores[i])) for i in chosen], scale, (h, w)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / u if u else 0.0


def polygon_mask(points, scale, hw):
    m = np.zeros(hw, np.uint8)
    cv2.fillPoly(m, [np.rint(np.array(points) * scale).astype(np.int32)], 1)
    return m.astype(bool)


def agreement(preds, target_mask, cls):
    best = max(preds, key=lambda p: iou(p[0], target_mask), default=None)
    found = best is not None and iou(best[0], target_mask) >= MATCH_IOU
    return found, found and CLASSES[best[1] - 1] == cls


def stage_pseudo(fold):
    out = OUT / f'fold{fold}/fm_pseudo_labels'
    done = out / 'generated.json'
    if done.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    model, cfg = load_labeler(fold)
    mw = cfg['data']['max_width']
    labeled = ROOT / 'data/raw/SolDef_AI/Labeled'
    rows, stats, source_cache = [], {}, {}
    for r in existing_rows(fold):
        preds, scale, hw = predict(model, r['image'], mw)
        doc = json.loads(Path(r['annotation']).read_text())
        target = polygon_mask(doc['shapes'][r['shape_index']]['points'], scale, hw)
        s = stats.setdefault(r['class_name'], {'n': 0, 'found': 0, 'agree': 0,
                                               'src_found': 0, 'src_agree': 0})
        found, agree = agreement(preds, target, r['class_name'])
        if r['source_stem'] not in source_cache:
            source_cache[r['source_stem']] = predict(model, labeled / f'{r["source_stem"]}.jpg', mw)[0]
        sf, sa = agreement(source_cache[r['source_stem']], target, r['class_name'])
        for k, v in (('n', 1), ('found', found), ('agree', agree), ('src_found', sf), ('src_agree', sa)):
            s[k] += int(v)
        shapes = []
        for m, label, score in preds:
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(contours, key=cv2.contourArea)
            if len(c) < 3:
                continue
            shapes.append({'label': CLASSES[label - 1], 'score': score, 'shape_type': 'polygon',
                           'points': (c[:, 0, :].astype(np.float64) / scale).tolist()})
        doc.update(shapes=shapes, pseudo_label_rule=f'real fold{fold} detector, score>={SCORE}, '
                   f'class-agnostic mask NMS {SUPPRESS_IOU}')
        ann = out / f'{r["stem"]}.json'
        ann.write_text(json.dumps(doc))
        rows.append({**r, 'annotation': str(ann), 'n_pseudo': len(shapes)})
    (out / 'agreement.json').write_text(json.dumps({'fold': fold, 'per_class': stats,
        'images_without_pseudo_labels': sum(r['n_pseudo'] == 0 for r in rows)}, indent=2))
    done.write_text(json.dumps(rows, indent=2))


def stage_detector(fold, condition):
    if condition == 'fm_pseudo':
        rows = json.loads((OUT / f'fold{fold}/fm_pseudo_labels/generated.json').read_text())
    else:
        rows = ratio_rows(fold, float(condition.split('_r')[1]))
    args = SimpleNamespace(root=ROOT, seed=SEED)
    folder = OUT / f'fold{fold}'
    report = experiment.detector(args, fold, folder, condition, rows)
    for last in (folder / condition / 'detector/checkpoints').glob('*_last.pth'):
        last.unlink()                                # finished: keep only best (disk)
    print(condition, fold, 'bbox AP', round(report['results']['bbox']['AP'], 4))


def summarize():
    sources = {'real': lambda k: P2 / f'fold{k}/real', 'fm_r1.0': lambda k: P2 / f'fold{k}/flowmatching'}
    sources.update({c: (lambda c: lambda k: OUT / f'fold{k}/{c}')(c) for c in CONDITIONS})
    rep = {c: [json.loads((f(k) / 'detector/metrics.json').read_text()) for k in range(7)]
           for c, f in sources.items()}
    for k in range(7):
        if any(rep[c][k]['test_stems'] != rep['real'][k]['test_stems'] for c in rep):
            raise ValueError('test sets differ')
    order = ['real', 'fm_r0.25', 'fm_r0.5', 'fm_r1.0', 'fm_r2.0', 'fm_pseudo']
    summary, lines = {}, ['# Phase 2 ablations: synthetic ratio and label source', '',
        'Same 7 LOGO folds, test images and trainer as runs/phase2; one seed. '
        'fm_r1.0 = the existing flowmatching condition; fm_pseudo = the fm_r1.0 images '
        'relabelled by the fold\'s real-only detector.', '',
        '| condition | synthetic per real | bbox AP mean ± SD | Δ vs real (paired) | better folds | '
        'mask AP mean ± SD | spike AP | poor_solder AP |', '|---|---|---|---|---|---|---|---|']
    for c in order:
        row = {}
        for kind in ('bbox', 'segm'):
            v = [r['results'][kind]['AP'] for r in rep[c]]
            d = [a - b['results'][kind]['AP'] for a, b in zip(v, rep['real'])]
            pc = {}
            for cls in CLASSES:
                vals = [r['results'][kind]['per_class'][cls] for r in rep[c]
                        if r['results'][kind]['per_class'].get(cls, -1) >= 0]
                pc[cls] = statistics.mean(vals) if vals else None
            row[kind] = {'mean': statistics.mean(v), 'sd': statistics.stdev(v), 'delta': statistics.mean(d),
                         'delta_sd': statistics.stdev(d), 'better': sum(x > 0 for x in d),
                         'per_fold': v, 'per_class': pc}
        summary[c] = row
        b, s = row['bbox'], row['segm']
        ratio = {'real': '0', 'fm_pseudo': '1.0'}.get(c, c.split('_r')[-1])
        lines.append(f'| {c} | {ratio} | {b["mean"]:.4f} ± {b["sd"]:.4f} | {b["delta"]:+.4f} ± {b["delta_sd"]:.4f} | '
                     f'{b["better"] if c != "real" else "-"}/7 | {s["mean"]:.4f} ± {s["sd"]:.4f} | '
                     f'{b["per_class"]["spike"]:.3f} | {b["per_class"]["poor_solder"]:.3f} |')
    agg = {}
    for k in range(7):
        for cls, s in json.loads((OUT / f'fold{k}/fm_pseudo_labels/agreement.json').read_text())['per_class'].items():
            a = agg.setdefault(cls, dict.fromkeys(s, 0))
            for key in s:
                a[key] += s[key]
    lines += ['', '## Does the real-only detector see the class we painted?', '',
              'Generated target joint found (mask IoU ≥ 0.5) and given the conditioning class, pooled over folds. '
              'The source column runs the same detector on the untouched original joint; it trained on those '
              'images, so it is an optimistic ceiling.', '',
              '| class | joints | generated: found | generated: same class | source: same class |', '|---|---|---|---|---|']
    for cls, a in sorted(agg.items()):
        lines.append(f'| {cls} | {a["n"]} | {a["found"]/a["n"]:.2f} | {a["agree"]/a["n"]:.2f} | {a["src_agree"]/a["n"]:.2f} |')
    lines += ['', 'Claim rule: no improvement claim inside the Phase 1 fold spread (sd ≈ 0.10 AP). '
              'Equal epochs, so larger ratios also mean more optimizer updates.']
    (OUT / 'comparison.json').write_text(json.dumps({'conditions': summary, 'agreement': agg}, indent=2))
    (OUT / 'COMPARISON.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['extra', 'pseudo', 'detector', 'summarize'], required=True)
    p.add_argument('--fold', type=int, choices=range(7), default=0)
    p.add_argument('--condition', choices=CONDITIONS)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == 'summarize':
        return summarize()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    {'extra': lambda: stage_extra(a.fold), 'pseudo': lambda: stage_pseudo(a.fold),
     'detector': lambda: stage_detector(a.fold, a.condition)}[a.stage]()


if __name__ == '__main__':
    main()
