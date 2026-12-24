"""Phase 3 Stage A: can ~150 training layouts per fold support a layout model at all?

    python Phase_3_AR_Layout_Model/src/stage_a.py            # all 7 folds, CPU is enough

Per LOGO fold, fit the shape codebook and models on the training groups only,
select the AR model on the validation group, and score the untouched test group.
Pass/fail rules are fixed in Phase_3_AR_Layout_Model/PROTOCOL.md before this runs.
"""
import argparse
import json
import statistics
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from ar_model import Factorised, ar_nll, sample_ar, train_ar, uniform_nll  # noqa: E402
from layouts import CLASSES, decode, fit_codebook, fold_sequences, inventory  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Phase_3_AR_Layout_Model/outputs'
COLORS = ['#2ca02c', '#1f77b4', '#ff7f0e', '#d62728']


def plausible(layout, width, height):
    """In frame, and any two joint boxes are disjoint or nested.

    Nesting is real: 40/200 annotated images carry a spike inside another joint's box.
    """
    boxes = [(p['polygon'].min(0), p['polygon'].max(0)) for p in layout]
    if any(lo[0] < 0 or lo[1] < 0 or hi[0] > width or hi[1] > height for lo, hi in boxes):
        return False
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (a0, a1), (b0, b1) = boxes[i], boxes[j]
            overlap = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None).prod()
            smaller = min((a1 - a0).prod(), (b1 - b0).prod())
            if 0 < overlap < 0.9 * smaller:
                return False
    return True


def draw(ax, image, layout, title):
    ax.imshow(image)
    for inst in layout:
        p = np.vstack([inst['polygon'], inst['polygon'][:1]])
        ax.plot(p[:, 0], p[:, 1], color=COLORS[inst['class_id'] - 1], lw=1.5)
    ax.set_title(title, fontsize=8)
    ax.axis('off')


def run_fold(fold, steps, n_samples, seed):
    inv = inventory(ROOT)
    train_stems = (ROOT / 'data/splits' / f'solder_logo{fold}_train.txt').read_text().split()
    codebook = fit_codebook(ROOT, train_stems, seed + fold)
    stems, seqs, dropped = fold_sequences(ROOT, fold, codebook, inv)
    tr, va, te = ([q for _, q in seqs[s]] for s in ('train', 'val', 'test'))
    model, history = train_ar(tr, va, steps, seed + fold)
    fact = Factorised(tr)
    nll = {'uniform': uniform_nll(te), 'factorised': fact.nll(te), 'ar': ar_nll(model, te)}
    train_set = {tuple(q) for q in tr}
    conditions = sorted({tuple(q[:2]) for q in te})
    samples = {'ar': [], 'factorised': []}
    for k, (c, v) in enumerate(conditions):
        samples['ar'] += sample_ar(model, c, v, n_samples, seed + 1000 * fold + k)
        samples['factorised'] += fact.sample(c, v, n_samples, seed + 1000 * fold + k)
    W, H = 2560, 1440
    report = {
        'fold': fold, 'n_sequences': {s: len(seqs[s]) for s in seqs},
        'dropped_images': dropped, 'ar_steps': steps, 'selected_step': min(history, key=lambda r: r['val_sequence_nll'])['step'],
        'test_sequence_nll_nats': {k: float(v.mean()) for k, v in nll.items()},
        'ar_minus_factorised_nll': float((nll['ar'] - nll['factorised']).mean()),
        'test_in_train_exact_rate': float(np.mean([tuple(q) in train_set for q in te])),
        'test_plausible_rate': float(np.mean([plausible(decode(q, codebook, W, H), W, H) for q in te])),
        'test_conditions': [list(c) for c in conditions], 'samples_per_condition': n_samples}
    for name, ss in samples.items():
        report[f'{name}_sample_exact_copy_rate'] = float(np.mean([tuple(q) in train_set for q in ss]))
        report[f'{name}_sample_distinct_rate'] = len({tuple(q) for q in ss}) / len(ss)
        report[f'{name}_sample_plausible_rate'] = float(np.mean([plausible(decode(q, codebook, W, H), W, H) for q in ss]))
        counts = np.bincount([i['class_id'] - 1 for q in ss for i in decode(q, codebook, W, H)], minlength=4)
        report[f'{name}_sample_class_counts'] = dict(zip(CLASSES, counts.tolist()))
    report['test_class_counts'] = dict(zip(CLASSES, np.bincount(
        [i['class_id'] - 1 for q in te for i in decode(q, codebook, W, H)], minlength=4).tolist()))
    (OUT / 'metrics').mkdir(parents=True, exist_ok=True)
    (OUT / 'metrics' / f'stage_a_fold{fold}.json').write_text(json.dumps(report, indent=2))
    (OUT / 'metrics' / f'stage_a_fold{fold}_history.json').write_text(json.dumps(history, indent=2))
    # Figure: one test image, its annotation, and layouts drawn for its own component/view.
    stem, q = seqs['test'][0]
    image = np.array(Image.open(ROOT / 'data/raw/SolDef_AI/Labeled' / f'{stem}.jpg').convert('RGB'))
    image = cv2.addWeighted(image, 0.6, np.full_like(image, 255), 0.4, 0)
    same = [s for s in samples['ar'] if s[:2] == q[:2]]
    same_f = [s for s in samples['factorised'] if s[:2] == q[:2]]
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.2))
    draw(axes[0], image, decode(q, codebook, W, H), f'fold {fold} test {stem}: annotation (quantised)')
    for ax, s, name in zip(axes[1:], same[:2] + same_f[:2], ['AR sample 1', 'AR sample 2', 'factorised 1', 'factorised 2']):
        draw(ax, image, decode(s, codebook, W, H), name)
    fig.tight_layout()
    (OUT / 'visualizations').mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'visualizations' / f'stage_a_fold{fold}.png', dpi=110)
    plt.close(fig)
    return report


def summarize(reports):
    delta = [r['ar_minus_factorised_nll'] for r in reports]
    wins = sum(d < 0 for d in delta)
    copy = statistics.mean(r['ar_sample_exact_copy_rate'] for r in reports)
    g3a = statistics.mean(delta) < 0 and wins >= 5
    g3b = copy <= 0.5
    lines = ['# Phase 3 Stage A — layout learnability (measured)', '',
             'Rules fixed in advance in `PROTOCOL.md`. NLL in nats per test image; lower is better.', '',
             '| fold | test imgs | uniform | factorised | AR | AR−fact | AR copy | fact copy | test-in-train | AR plausible | fact plausible | test plausible |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in reports:
        n = r['test_sequence_nll_nats']
        lines.append(f"| {r['fold']} | {r['n_sequences']['test']} | {n['uniform']:.2f} | {n['factorised']:.2f} | {n['ar']:.2f} | "
                     f"{r['ar_minus_factorised_nll']:+.2f} | {r['ar_sample_exact_copy_rate']:.2f} | "
                     f"{r['factorised_sample_exact_copy_rate']:.2f} | {r['test_in_train_exact_rate']:.2f} | "
                     f"{r['ar_sample_plausible_rate']:.2f} | {r['factorised_sample_plausible_rate']:.2f} | {r['test_plausible_rate']:.2f} |")
    lines += ['', f'AR − factorised: mean {statistics.mean(delta):+.3f} nats, sd {statistics.stdev(delta):.3f}, AR better in {wins}/7 folds.',
              f'Mean AR exact-copy rate: {copy:.3f}.', '',
              f'- G3a (AR learns structure beyond marginals): **{"PASS" if g3a else "FAIL"}**',
              f'- G3b (AR samples are not training copies, rate ≤ 0.5): **{"PASS" if g3b else "FAIL"}**', '',
              'A FAIL is a result: it means Stage B would be testing a layout model that has not learned layouts.']
    (OUT / 'STAGE_A_RESULTS.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'metrics' / 'stage_a_summary.json').write_text(json.dumps(
        {'ar_minus_factorised_mean': statistics.mean(delta), 'ar_minus_factorised_sd': statistics.stdev(delta),
         'ar_wins': wins, 'mean_ar_copy_rate': copy, 'G3a_pass': g3a, 'G3b_pass': g3b}, indent=2))
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folds', type=int, nargs='+', default=list(range(7)))
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--samples', type=int, default=200)
    p.add_argument('--seed', type=int, default=20260820)
    a = p.parse_args()
    reports = [run_fold(f, a.steps, a.samples, a.seed) for f in a.folds]
    if len(reports) == 7:
        summarize(reports)


if __name__ == '__main__':
    main()
