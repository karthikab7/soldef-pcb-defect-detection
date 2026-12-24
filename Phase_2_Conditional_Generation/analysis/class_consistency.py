"""Do generated joints show their conditioning class to a detector that never saw that group?

    python Phase_2_Conditional_Generation/analysis/class_consistency.py

Rules: Phase_2_Conditional_Generation/CLASS_CONSISTENCY_PROTOCOL.md.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'Phase_1_Baseline/src'))
from train_mask_rcnn import build_model, load_cfg  # noqa: E402

RUNS = ROOT / 'runs'
LABELED = ROOT / 'data/raw/SolDef_AI/Labeled'
CLASSES = ['good', 'exc_solder', 'poor_solder', 'spike']
METHODS = {'flowmatching': 'phase2/fold{k}/flowmatching', 'random_layout': 'phase3/fold{k}/p3_replace_random_layout',
           'ar_layout': 'phase3/fold{k}/p3_replace_ar_layout'}
OUT = ROOT / 'Phase_2_Conditional_Generation/outputs/metrics'


def targets(method, row):
    """(intended class, rendered polygon, original class, original polygon) for each rendered joint."""
    doc = json.loads(Path(row['annotation']).read_text())
    src = json.loads((LABELED / f'{row["source_stem"]}.json').read_text())
    if method == 'flowmatching':
        i = row['shape_index']
        s = doc['shapes'][i]
        return [(s['label'], s['points'], src['shapes'][i]['label'], src['shapes'][i]['points'])]
    return [(s['label'], s['points'], src['shapes'][i]['label'], src['shapes'][i]['points'])
            for i, s in enumerate(doc['shapes']) if str(s.get('description', '')).startswith('phase3')]


def load(path, max_width):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = min(1.0, max_width / w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0), scale


def read_class(pred, polygon, scale):
    p = np.asarray(polygon, np.float32) * scale
    box = torch.tensor([[*p.min(0), *p.max(0)]])
    if not len(pred['boxes']):
        return None
    iou = box_iou(box, pred['boxes'])[0]
    ok = (iou >= 0.5).nonzero().flatten()
    if not len(ok):
        return None
    best = ok[pred['scores'][ok].argmax()]
    return CLASSES[int(pred['labels'][best]) - 1]


def main():
    cfg, exp_cfg = load_cfg()
    thr = exp_cfg['evaluation']['score_threshold']
    inv = {r['stem']: r['group'] for r in csv.DictReader(
        (ROOT / 'Phase_1_Baseline/outputs/dataset_statistics/image_inventory.csv').open())}
    folds = json.loads((ROOT / 'data/splits/solder_logo_folds.json').read_text())['folds']
    held_out_by = {f['test_group']: f['fold'] for f in folds}
    # Group jobs by evaluator fold so each detector is loaded once.
    jobs = defaultdict(list)
    for method, pattern in METHODS.items():
        for k in range(7):
            for row in json.loads((RUNS / pattern.format(k=k) / 'generated.json').read_text()):
                jobs[held_out_by[inv[row['source_stem']]]].append((method, k, row))
    records = []
    for j, items in sorted(jobs.items()):
        state = torch.load(RUNS / f'phase2/fold{j}/real/detector/checkpoints/P2_real_fold{j}_best.pth',
                           map_location='cpu', weights_only=False)
        model = build_model(len(CLASSES) + 1, cfg)
        model.load_state_dict(state['model'])
        model = model.cuda().eval()
        cache = {}

        @torch.no_grad()
        def predict(path):
            if path not in cache:
                img, scale = load(path, cfg['data']['max_width'])
                with torch.amp.autocast('cuda', enabled=cfg['optim']['amp']):
                    p = model([img.cuda()])[0]
                keep = p['scores'] >= thr
                cache[path] = ({k: p[k][keep].float().cpu() if k != 'labels' else p[k][keep].cpu()
                                for k in ('boxes', 'scores', 'labels')}, scale)
            return cache[path]

        for method, k, row in items:
            gen, gs = predict(str(row['image']))
            real, rs = predict(str(LABELED / f'{row["source_stem"]}.jpg'))
            for intended, poly, orig_cls, orig_poly in targets(method, row):
                records.append({'method': method, 'fold': k, 'evaluator_fold': j, 'stem': row['stem'],
                                'intended': intended, 'generated_read': read_class(gen, poly, gs),
                                'original': orig_cls, 'real_read': read_class(real, orig_poly, rs)})
        print(f'evaluator fold {j}: {len(items)} composites', flush=True)
        del model
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'class_consistency_records.json').write_text(json.dumps(records, indent=1))

    def rates(rs, read, truth):
        n = len(rs)
        found = sum(r[read] is not None for r in rs)
        agree = sum(r[read] == r[truth] for r in rs)
        return n, found / n if n else float('nan'), agree / n if n else float('nan')

    summary, lines = {}, ['# Class consistency of generated joints (automatic proxy)', '',
                          'Rules: `Phase_2_Conditional_Generation/CLASS_CONSISTENCY_PROTOCOL.md`. Each joint is read by the real-only',
                          'detector of the fold that held its component group out. Control = same detector on the original real joint.', '',
                          '| method | class | joints | generated: found | generated: agree | real control: found | real control: agree | gap | consistent? |',
                          '|---|---|---|---|---|---|---|---|---|']
    for method in METHODS:
        for cls in ['all'] + CLASSES:
            rs = [r for r in records if r['method'] == method and (cls == 'all' or r['intended'] == cls)]
            ctrl = [r for r in records if r['method'] == method and (cls == 'all' or r['original'] == cls)]
            if not rs or not ctrl:
                continue
            n, gf, ga = rates(rs, 'generated_read', 'intended')
            m, cf, ca = rates(ctrl, 'real_read', 'original')
            gap = ga - ca
            ok = gap >= -0.10
            summary[f'{method}/{cls}'] = {'joints': n, 'gen_found': gf, 'gen_agree': ga, 'ctrl_joints': m,
                                          'ctrl_found': cf, 'ctrl_agree': ca, 'gap': gap, 'consistent': ok}
            lines.append(f'| {method} | {cls} | {n} | {gf:.2f} | {ga:.2f} | {cf:.2f} | {ca:.2f} | {gap:+.2f} | '
                         f'{"yes" if ok else "NO"} |')
    verdict = {m: all(summary[f'{m}/{c}']['consistent'] for c in ('all', 'spike', 'poor_solder') if f'{m}/{c}' in summary)
               for m in METHODS}
    lines += ['', 'Verdict under the pre-set rule (overall, spike and poor_solder within 0.10 of the real control):', '']
    lines += [f'- {m}: **{"class-consistent by this proxy" if v else "NOT class-consistent by this proxy"}**' for m, v in verdict.items()]
    lines += ['', 'This is a detector reading, not a human judgement; the manual review is still required for Gate 2.']
    (OUT / 'class_consistency.json').write_text(json.dumps({'summary': summary, 'verdict': verdict}, indent=2))
    (OUT / 'CLASS_CONSISTENCY.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
