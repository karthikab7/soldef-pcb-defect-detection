"""Verify saved Phase 1 evidence without retraining or changing the fixed splits."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def audit(root):
    phase = root / 'Phase_1_Baseline'
    splits = root / 'data/splits'
    inventory = {r['stem']: r for r in csv.DictReader(
        (phase / 'outputs/dataset_statistics/image_inventory.csv').open())}
    spec = json.loads((splits / 'solder_logo_folds.json').read_text())
    checks, results = [], []

    def check(name, passed):
        checks.append({'check': name, 'passed': bool(passed)})

    all_test = []
    runs = [('P1_E01_position_reproduction', 'position', None)] + [
        ('P1_E02_solder_reproduction', 'solder', f['fold']) for f in spec['folds']]
    for exp, task, fold in runs:
        run = exp if fold is None else f'{exp}_fold{fold}'
        prefix = task if fold is None else f'{task}_logo{fold}'
        sets = {s: (splits / f'{prefix}_{s}.txt').read_text().split()
                for s in ('train', 'val', 'test')}
        for split, stems in sets.items():
            check(f'{run}: {split} unique nonempty stems', len(stems) == len(set(stems)) > 0)
            check(f'{run}: {split} images and annotations exist', all(
                (root / 'data/raw/SolDef_AI/Labeled' / (stem + ext)).is_file()
                for stem in stems for ext in ('.jpg', '.json')))
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            check(f'{run}: {a}/{b} image disjointness', not set(sets[a]) & set(sets[b]))
            ga = {inventory[x]['group'] for x in sets[a]}
            gb = {inventory[x]['group'] for x in sets[b]}
            check(f'{run}: {a}/{b} group disjointness', not ga & gb)
        if fold is not None:
            fd = next(f for f in spec['folds'] if f['fold'] == fold)
            check(f'{run}: fold groups match specification',
                  {inventory[x]['group'] for x in sets['test']} == {fd['test_group']}
                  and {inventory[x]['group'] for x in sets['val']} == {fd['val_group']}
                  and {inventory[x]['group'] for x in sets['train']} == set(fd['train_groups']))
            all_test.extend(sets['test'])
        metric_path = phase / 'outputs/metrics' / f'{run}_test_metrics.json'
        metric = json.loads(metric_path.read_text())
        meta = json.loads((phase / 'outputs/logs' / f'{run}_run.json').read_text())
        check(f'{run}: recorded test count matches split', metric['n_images'] == len(sets['test']))
        check(f'{run}: recorded train/val counts match',
              meta['train_images'] == len(sets['train']) and meta['val_images'] == len(sets['val']))
        checkpoint = phase / 'outputs/checkpoints' / f'{run}_best.pth'
        check(f'{run}: nonempty best checkpoint', checkpoint.is_file() and checkpoint.stat().st_size > 1000000)
        for kind in ('training', 'validation'):
            history = list(csv.DictReader((phase / 'outputs/logs' / f'{run}_{kind}_history.csv').open()))
            check(f'{run}: {kind} history complete and finite',
                  len({int(r['epoch']) for r in history}) == meta['epochs'] and
                  all(math.isfinite(float(r['loss_total'])) for r in history))
        check(f'{run}: valid AP values', all(0 <= metric['results'][k]['AP'] <= 1 for k in ('bbox', 'segm')))
        results.append({'experiment': run, 'test_images': len(sets['test']),
                        'bbox_AP': metric['results']['bbox']['AP'],
                        'segm_AP': metric['results']['segm']['AP'],
                        'metrics_sha256': hashlib.sha256(metric_path.read_bytes()).hexdigest()})
    expected = {s for s, r in inventory.items() if r['view'] in ('V2', 'V2.1')}
    check('LOGO covers each solder image exactly once as test',
          len(all_test) == len(set(all_test)) and set(all_test) == expected)
    summary = json.loads((phase / 'outputs/metrics/P1_E02_solder_reproduction_logo_summary.json').read_text())
    aggregate = {}
    for key in ('bbox_AP', 'segm_AP'):
        values = [r[key] for r in results[1:]]
        aggregate[key] = {'mean': statistics.mean(values), 'sd': statistics.stdev(values)}
        for stat in ('mean', 'sd'):
            check(f'LOGO {key} {stat} agrees with saved summary',
                  abs(aggregate[key][stat] - summary['aggregate'][key][stat]) < 0.00015)
    return {'status': 'PASS' if all(c['passed'] for c in checks) else 'FAIL',
            'scope': 'Artifact and split audit; not a new inference run',
            'checks': checks, 'results': results, 'solder_aggregate': aggregate}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent / 'SolDef_AI_Research')
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results/phase12_audit.json')
    a = p.parse_args()
    report = audit(a.root)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(report['status'], len(report['checks']), 'checks;', a.output)
    for item in report['checks']:
        if not item['passed']:
            print('FAIL:', item['check'])
    raise SystemExit(report['status'] != 'PASS')
