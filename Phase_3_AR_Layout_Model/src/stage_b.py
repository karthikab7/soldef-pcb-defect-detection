"""Phase 3 Stage B: layouts -> Phase 2 Flow Matching renderer -> detector. Rules in ../PROTOCOL.md.

Two modes. `replace` (protocol default since 2026-09-26): each annotated joint is
a slot; a layout joint matched to it supplies class, size and shape, rendered over
the union of old and new polygon so the old joint is fully overwritten. `add`:
new joints only where no joint exists (kept for the recorded dry run).

    python Phase_3_AR_Layout_Model/src/stage_b.py --stage place --mode replace --condition ar_layout --fold 0 --output runs/phase3
    python Phase_3_AR_Layout_Model/src/stage_b.py --stage generate ... --phase2-output runs/phase2
    python Phase_3_AR_Layout_Model/src/stage_b.py --stage detector ... ; --stage summarize ...
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Phase_2_Conditional_Generation/completion'))
from ar_model import Factorised, sample_ar, train_ar  # noqa: E402
from layouts import CLASSES, COMPONENTS, OFFSET, VIEWS, decode, fit_codebook, fold_sequences, inventory, read_instances  # noqa: E402

CONDITIONS = ['random_layout', 'ar_layout']
MODES = ['replace', 'add']
MARGIN = 25
DRAWS = 20


def boxes_clear(box, others, width, height):
    lo, hi = box
    if lo[0] < 0 or lo[1] < 0 or hi[0] >= width or hi[1] >= height:
        return False
    return all(np.any(hi <= o_lo - MARGIN) or np.any(lo >= o_hi + MARGIN) for o_lo, o_hi in others)


def layout_source(fold, condition, seed):
    """Rebuild exactly the Stage A model for this fold (same data, seed and steps)."""
    inv = inventory(ROOT)
    train = (ROOT / 'data/splits' / f'solder_logo{fold}_train.txt').read_text().split()
    codebook = fit_codebook(ROOT, train, seed + fold)
    _, seqs, _ = fold_sequences(ROOT, fold, codebook, inv)
    tr, va = [q for _, q in seqs['train']], [q for _, q in seqs['val']]
    if condition == 'ar_layout':
        model, _ = train_ar(tr, va, 2000, seed + fold)
        draw = lambda c, v, s: sample_ar(model, c, v, 1, s)[0]
    else:
        fact = Factorised(tr)
        draw = lambda c, v, s: fact.sample(c, v, 1, s)[0]
    return inv, train, codebook, draw


def fill(polygon, width, height):
    m = np.zeros((height, width), np.uint8)
    cv2.fillPoly(m, [np.rint(polygon).astype(np.int32)], 1)
    return m.astype(bool)


def union_polygon(old, new, width, height):
    """One polygon covering both; dilated 2 px so re-rasterising it still covers `old` exactly."""
    m = (fill(old, width, height) | fill(new, width, height)).astype(np.uint8)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = np.vstack(contours).reshape(-1, 2)
    # A non-centred codebook shape can leave two blobs; the hull keeps one instance, one polygon.
    poly = pts if len(contours) == 1 else cv2.convexHull(pts).reshape(-1, 2)
    poly = cv2.approxPolyDP(poly.reshape(-1, 1, 2).astype(np.int32), 1.0, True).reshape(-1, 2).astype(np.float64)
    if not np.all(fill(poly, width, height) >= fill(old, width, height)):
        poly = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
    return poly


def plan_replace(existing, layout, width, height):
    """Match layout joints to annotated slots by x-position, then accept non-conflicting replacements."""
    if not layout:
        return [], {'rejected_frame': 0, 'rejected_overlap': 0}
    ex = np.array([[e['cx'] * width] for e in existing])
    lx = np.array([[(j['polygon'].min(0)[0] + j['polygon'].max(0)[0]) / 2] for j in layout])
    rows, cols = linear_sum_assignment(np.abs(ex - lx.T))
    pairs = []
    for r, c in zip(rows, cols):
        old, joint = existing[r], layout[c]
        slot = (old['points'].min(0) + old['points'].max(0)) / 2
        centre = (joint['polygon'].min(0) + joint['polygon'].max(0)) / 2
        new = joint['polygon'] - centre + slot
        pairs.append((old, joint, union_polygon(old['points'], new, width, height)))
    # Larger regions first, so a nested spike yields to its host joint rather than the reverse.
    pairs.sort(key=lambda p: -fill(p[2], width, height).sum())
    stats = {'rejected_frame': 0, 'rejected_overlap': 0}
    accepted, taken = [], np.zeros((height, width), bool)
    replaced = set()
    for old, joint, poly in pairs:
        lo, hi = poly.min(0), poly.max(0)
        if lo[0] < 0 or lo[1] < 0 or hi[0] >= width or hi[1] >= height:
            stats['rejected_frame'] += 1
            continue
        region = fill(poly, width, height)
        if (region & taken).any():
            stats['rejected_overlap'] += 1
            continue
        accepted.append((old, joint, poly, region))
        taken |= region
    # A region may not touch any joint that keeps its original label. Dropping one
    # replacement turns its joint back into a kept one, so repeat until stable.
    while True:
        replaced = {a[0]['index'] for a in accepted}
        kept = np.zeros((height, width), bool)
        for e in existing:
            if e['index'] not in replaced:
                kept |= fill(e['points'], width, height)
        clash = [a for a in accepted if (a[3] & kept).any()]
        if not clash:
            break
        stats['rejected_overlap'] += len(clash)
        accepted = [a for a in accepted if not any(a is c for c in clash)]
    final = [{'shape_index': old['index'], 'old_class': CLASSES[old['cls']],
              'class_name': joint['class_name'], 'class_id': joint['class_id'],
              'polygon': poly.round(1).tolist()} for old, joint, poly, _ in accepted]
    return final, stats


def place(fold, condition, seed, mode):
    inv, train, codebook, draw = layout_source(fold, condition, seed)
    plans = []
    stats = {'mode': mode, 'images': len(train), 'skipped': 0, 'draws': 0, 'joints_sampled': 0,
             'joints_placed': 0, 'placed_classes': dict.fromkeys(CLASSES, 0)}
    if mode == 'replace':
        stats.update(slots=0, rejected_frame=0, rejected_overlap=0, transitions={})
    for i, stem in enumerate(sorted(train)):
        existing, (W, H) = read_instances(ROOT, stem)
        c = OFFSET['comp'] + COMPONENTS.index(inv[stem]['component'])
        v = OFFSET['view'] + VIEWS.index(inv[stem]['view'])
        placed = []
        for d in range(DRAWS):
            stats['draws'] += 1
            layout = decode(draw(c, v, seed + fold * 100000 + i * DRAWS + d), codebook, W, H)
            stats['joints_sampled'] += len(layout)
            if mode == 'replace':
                placed, s = plan_replace(existing, layout, W, H)
                stats['rejected_frame'] += s['rejected_frame']
                stats['rejected_overlap'] += s['rejected_overlap']
            else:
                occupied = [(e['points'].min(0), e['points'].max(0)) for e in existing]
                for joint in layout:
                    box = (joint['polygon'].min(0), joint['polygon'].max(0))
                    if boxes_clear(box, occupied, W, H):
                        occupied.append(box)
                        placed.append({'class_name': joint['class_name'], 'class_id': joint['class_id'],
                                       'polygon': joint['polygon'].round(1).tolist()})
            if placed:
                break
        if not placed:
            stats['skipped'] += 1
            continue
        stats['joints_placed'] += len(placed)
        if mode == 'replace':
            stats['slots'] += len(existing)
        for j in placed:
            stats['placed_classes'][j['class_name']] += 1
            if mode == 'replace':
                key = f"{j['old_class']}->{j['class_name']}"
                stats['transitions'][key] = stats['transitions'].get(key, 0) + 1
        plans.append({'stem': stem, 'joints': placed})
    return plans, stats


def render(fold, plans, folder, model, seed, condition, device='cuda', solver_steps=40):
    from flow_matching import sample
    labeled = ROOT / 'data/raw/SolDef_AI/Labeled'
    crops, samples = folder / 'crops', folder / 'samples'
    crops.mkdir(parents=True, exist_ok=True)
    samples.mkdir(exist_ok=True)
    rows = []
    for i, plan in enumerate(plans):
        stem = plan['stem']
        doc = json.loads((labeled / f'{stem}.json').read_text())
        original = np.array(Image.open(labeled / f'{stem}.jpg').convert('RGB'))
        image, support = original.copy(), np.zeros(original.shape[:2], bool)
        H, W = original.shape[:2]
        for j, joint in enumerate(plan['joints']):
            pts = np.array(joint['polygon'], np.float32)
            lo, hi = pts.min(0), pts.max(0)
            # Same crop geometry as Phase 2 data.prepare, so the renderer sees familiar inputs.
            side = min(max(128, int(np.ceil(max(hi - lo) * 1.5))), H, W)
            cx, cy = (lo + hi) / 2
            x, y = int(np.clip(cx - side / 2, 0, W - side)), int(np.clip(cy - side / 2, 0, H - side))
            mask = np.zeros((side, side), np.uint8)
            cv2.fillPoly(mask, [np.rint(pts - [x, y]).astype(np.int32)], 1)
            crop = cv2.resize(image[y:y + side, x:x + side], (256, 256), interpolation=cv2.INTER_AREA)
            small = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
            context = crop.copy()
            context[small > 0] = 127
            name = f'{i:04d}_{j}'
            for suffix, arr in [('image', crop), ('mask', small * 255), ('context', context)]:
                Image.fromarray(arr).save(crops / f'{name}_{suffix}.png')
            row = {'image': f'{name}_image.png', 'mask': f'{name}_mask.png',
                   'context': f'{name}_context.png', 'class_id': joint['class_id']}
            rendered = sample(model, crops, row, seed + fold * 10000 + i * 10 + j, steps=solver_steps, device=device)
            patch = np.array(rendered.resize((side, side), Image.Resampling.BILINEAR))
            region = image[y:y + side, x:x + side]
            region[mask > 0] = patch[mask > 0]
            support[y:y + side, x:x + side] |= mask.astype(bool)
            shape = {'label': joint['class_name'], 'points': joint['polygon'], 'shape_type': 'polygon',
                     'group_id': None, 'flags': {}, 'description': f'phase3 {condition} synthetic'}
            if 'shape_index' in joint:
                old = np.array(doc['shapes'][joint['shape_index']]['points'])
                if np.any(fill(old, W, H) & ~fill(pts, W, H)):
                    raise AssertionError('Replacement region does not cover the old joint')
                doc['shapes'][joint['shape_index']] = shape
            else:
                doc['shapes'].append(shape)
        changed = np.any(image != original, axis=2)
        if np.any(changed & ~support):
            raise AssertionError('Pixels outside the rendered polygons changed')
        out = f'{condition}_{stem}'
        Image.fromarray(image).save(samples / f'{out}.png')
        doc.update(imagePath=f'{out}.png', imageData=None)
        (samples / f'{out}.json').write_text(json.dumps(doc))
        rows.append({'stem': out, 'source_stem': stem, 'image': str(samples / f'{out}.png'),
                     'annotation': str(samples / f'{out}.json'), 'n_rendered_joints': len(plan['joints']),
                     'semantic_label_status': 'conditioning label; not independently verified'})
        print(f'{condition} fold {fold}: {i + 1}/{len(plans)}', flush=True)
    return rows


def load_renderer(phase2, fold):
    from flow_matching import Velocity
    saved = torch.load(phase2 / f'fold{fold}/flowmatching/model/last.pt', map_location='cuda', weights_only=False)
    model = Velocity().cuda()
    model.load_state_dict(saved['model'])
    return model.eval()


def summarize(out, phase2, mode):
    # Paired baselines come from the Phase 2 runner's own output folders.
    ref = {c: [json.loads((phase2 / f'fold{k}/{c}/detector/metrics.json').read_text()) for k in range(7)]
           for c in ('real', 'flowmatching')}
    mine = {c: [json.loads((out / f'fold{k}/p3_{mode}_{c}/detector/metrics.json').read_text()) for k in range(7)]
            for c in CONDITIONS}
    allr = {**ref, **mine}
    for k in range(7):
        if any(allr[c][k]['test_stems'] != ref['real'][k]['test_stems'] for c in allr):
            raise ValueError('Different test images across conditions')
    lines = [f'# Phase 3 Stage B measured comparison ({mode} mode)', '',
             '| condition | bbox AP mean ± SD | Δ vs real | mask AP mean ± SD | spike AP | poor_solder AP |', '|---|---|---|---|---|---|']
    for c, rs in allr.items():
        b = [r['results']['bbox']['AP'] for r in rs]
        m = [r['results']['segm']['AP'] for r in rs]
        d = [x - r['results']['bbox']['AP'] for x, r in zip(b, ref['real'])]
        cls = {n: [r['results']['bbox']['per_class'][n] for r in rs if r['results']['bbox']['per_class'].get(n, -1) >= 0]
               for n in ('spike', 'poor_solder')}
        lines.append(f'| {c} | {statistics.mean(b):.4f} ± {statistics.stdev(b):.4f} | {statistics.mean(d):+.4f} ± '
                     f'{statistics.stdev(d):.4f} | {statistics.mean(m):.4f} ± {statistics.stdev(m):.4f} | '
                     f'{statistics.mean(cls["spike"]):.3f} | {statistics.mean(cls["poor_solder"]):.3f} |')
    lines += ['', 'No improvement claim inside the Phase 1 fold spread (sd ≈ 0.10 AP). One seed, seven folds.']
    (out / f'COMPARISON_{mode}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['place', 'generate', 'detector', 'summarize'], required=True)
    p.add_argument('--mode', choices=MODES, default='replace')
    p.add_argument('--condition', choices=CONDITIONS, default='ar_layout')
    p.add_argument('--fold', type=int, choices=range(7), default=0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase2-output', type=Path)
    p.add_argument('--seed', type=int, default=20260820)
    a = p.parse_args()
    a.output = a.output.resolve()
    if a.stage == 'summarize':
        summarize(a.output, a.phase2_output.resolve(), a.mode)
        return
    name = f'p3_{a.mode}_{a.condition}'
    folder = a.output / f'fold{a.fold}' / name
    folder.mkdir(parents=True, exist_ok=True)
    if a.stage in ('place', 'generate'):
        plan_file = folder / 'placement.json'
        if not plan_file.exists():
            plans, stats = place(a.fold, a.condition, a.seed, a.mode)
            plan_file.write_text(json.dumps({'stats': stats, 'plans': plans}, indent=1))
        saved = json.loads(plan_file.read_text())
        print(json.dumps(saved['stats']))
        if a.stage == 'generate' and not (folder / 'generated.json').exists():
            gate = json.loads((ROOT / 'Phase_3_AR_Layout_Model/outputs/metrics/stage_a_summary.json').read_text())
            if not (gate['G3a_pass'] and gate['G3b_pass']):
                raise SystemExit('Stage A failed G3a/G3b; PROTOCOL.md says Stage B is not run.')
            model = load_renderer(a.phase2_output.resolve(), a.fold)
            rows = render(a.fold, saved['plans'], folder, model, a.seed, a.condition)
            (folder / 'generated.json').write_text(json.dumps(rows, indent=2))
        return
    import experiment
    rows = json.loads((folder / 'generated.json').read_text())
    a.root = ROOT
    experiment.detector(a, a.fold, a.output / f'fold{a.fold}', name, rows)


if __name__ == '__main__':
    main()
