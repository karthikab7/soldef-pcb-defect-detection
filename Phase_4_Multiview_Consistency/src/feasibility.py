"""Phase 4 feasibility, per LOGO fold: how much V2<->V2.1 signal the training groups carry.

    python Phase_4_Multiview_Consistency/src/feasibility.py

Pairing unit is (component group, class, view), because the metadata identifies
component type, not the individual physical component (README, blocker 1).
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ['good', 'exc_solder', 'poor_solder', 'spike']
OUT = ROOT / 'Phase_4_Multiview_Consistency/outputs/view_groups'


def main():
    inv = {r['stem']: r for r in csv.DictReader(
        (ROOT / 'Phase_1_Baseline/outputs/dataset_statistics/image_inventory.csv').open())}
    spec = json.loads((ROOT / 'data/splits/solder_logo_folds.json').read_text())
    labeled = ROOT / 'data/raw/SolDef_AI/Labeled'
    report = []
    for f in spec['folds']:
        k = f['fold']
        rows = {}
        for split in ('train', 'test'):
            cells = Counter()
            for stem in (ROOT / 'data/splits' / f'solder_logo{k}_{split}.txt').read_text().split():
                for s in json.loads((labeled / f'{stem}.json').read_text())['shapes']:
                    if s['label'] in CLASSES:
                        cells[(inv[stem]['group'], s['label'], inv[stem]['view'])] += 1
            both = {(g, c) for g, c, v in cells if v == 'V2' and (g, c, 'V2.1') in cells}
            rows[split] = {
                'instances': sum(cells.values()),
                # An anchor has a cross-view positive iff its (group, class) exists in the other view.
                'crossview_anchor_instances': sum(n for (g, c, v), n in cells.items() if (g, c) in both),
                'sameview_anchor_instances': sum(n for n in cells.values() if n >= 2),
                'crossview_cells': sorted(f'{g} {c}' for g, c in both),
                'views': dict(Counter(inv[s]['view'] for s in
                                      (ROOT / 'data/splits' / f'solder_logo{k}_{split}.txt').read_text().split()))}
        report.append({'fold': k, 'test_group': f['test_group'], **rows})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'feasibility.json').write_text(json.dumps(report, indent=2))
    lines = ['# Phase 4 feasibility (measured from annotations)', '',
             '| fold | test group | train inst | cross-view anchors | same-view anchors | test views | retrieval diagnostic |',
             '|---|---|---|---|---|---|---|']
    for r in report:
        tv = r['test']['views']
        lines.append(f"| {r['fold']} | {r['test_group']} | {r['train']['instances']} | "
                     f"{r['train']['crossview_anchor_instances']} | {r['train']['sameview_anchor_instances']} | "
                     f"{', '.join(f'{v} {n}' for v, n in sorted(tv.items()))} | "
                     f"{'yes' if len(tv) == 2 else 'no (one view)'} |")
    (OUT / 'FEASIBILITY.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
