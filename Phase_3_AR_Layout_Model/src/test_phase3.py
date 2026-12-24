"""CPU checks on the real annotations: encoding, field-legal likelihoods, leakage."""
import math
import unittest
from pathlib import Path

import numpy as np
import torch

from ar_model import Factorised, LayoutAR, ar_nll, sample_ar
from layouts import EOS, OFFSET, SIZES, decode, field_at, fit_codebook, fold_sequences, inventory, read_instances

ROOT = Path(__file__).resolve().parents[2]


class Phase3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inv = inventory(ROOT)
        cls.train = (ROOT / 'data/splits/solder_logo0_train.txt').read_text().split()
        cls.codebook = fit_codebook(ROOT, cls.train, 0)
        cls.stems, cls.seqs, cls.dropped = fold_sequences(ROOT, 0, cls.codebook, cls.inv)

    def test_every_image_encoded_and_tokens_legal(self):
        self.assertFalse(any(self.dropped.values()))
        for _, s in self.seqs['train'] + self.seqs['test']:
            self.assertEqual(s[-1], OFFSET['cls'] + EOS)
            for p, t in enumerate(s):
                f = field_at(p)
                self.assertTrue(OFFSET[f] <= t < OFFSET[f] + SIZES[f])

    def test_decode_close_to_annotation(self):
        stem, s = self.seqs['train'][0]
        real, (W, H) = read_instances(ROOT, stem)
        dec = decode(s, self.codebook, W, H)
        self.assertEqual([d['class_id'] - 1 for d in dec], [r['cls'] for r in real])
        for d, r in zip(dec, real):
            centre = (d['polygon'].min(0) + d['polygon'].max(0)) / 2
            # Half a 32-bin cell is 40 px in x, 22.5 px in y.
            self.assertLess(abs(centre[0] - r['cx'] * W), 41)
            self.assertLess(abs(centre[1] - r['cy'] * H), 23)

    def test_codebook_uses_training_groups_only(self):
        self.assertFalse(set(self.train) & set(self.stems['test']))
        self.assertEqual(self.codebook.n_features_in_, 64)

    def test_factorised_is_normalised(self):
        fact = Factorised([s for _, s in self.seqs['train']])
        s = self.seqs['test'][0][1]
        for p in range(2, len(s)):
            f = field_at(p)
            total = sum(math.exp(fact.logp(s[:p] + [v], p)) for v in range(OFFSET[f], OFFSET[f] + SIZES[f]))
            self.assertAlmostEqual(total, 1.0, places=9)

    def test_ar_nll_and_sampling(self):
        torch.manual_seed(0)
        model = LayoutAR().eval()
        seqs = [s for _, s in self.seqs['test'][:5]]
        self.assertTrue(np.all(np.isfinite(ar_nll(model, seqs))))
        for s in sample_ar(model, seqs[0][0], seqs[0][1], 5, 1):
            self.assertNotEqual(s[2], OFFSET['cls'] + EOS)
            self.assertEqual(s[-1], OFFSET['cls'] + EOS)
            self.assertEqual((len(s) - 3) % 6, 0)


class ReplaceModeTests(unittest.TestCase):
    def test_replace_plan_and_render(self):
        import json
        import tempfile
        from PIL import Image
        from flow_matching import Velocity
        from layouts import CLASSES
        from stage_b import fill, plan_replace, render
        stem = (ROOT / 'data/splits/solder_logo0_train.txt').read_text().split()[0]
        existing, (W, H) = read_instances(ROOT, stem)
        # A layout that swaps every class and shrinks each joint to a small square.
        layout = [{'class_name': CLASSES[(e['cls'] + 1) % 4], 'class_id': (e['cls'] + 1) % 4 + 1,
                   'polygon': np.array([[0, 0], [40, 0], [40, 40], [0, 40]], float) + [e['cx'] * W, e['cy'] * H]}
                  for e in existing]
        plan, _ = plan_replace(existing, layout, W, H)
        self.assertTrue(plan)
        for j in plan:
            old = next(e for e in existing if e['index'] == j['shape_index'])
            self.assertFalse(np.any(fill(old['points'], W, H) & ~fill(np.array(j['polygon']), W, H)))
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            rows = render(0, [{'stem': stem, 'joints': plan}], Path(tmp), Velocity().eval(), 1, 'test',
                          device='cpu', solver_steps=1)
            doc = json.loads(Path(rows[0]['annotation']).read_text())
            original = json.loads((ROOT / 'data/raw/SolDef_AI/Labeled' / f'{stem}.json').read_text())
            self.assertEqual(len(doc['shapes']), len(original['shapes']))
            for j in plan:
                self.assertEqual(doc['shapes'][j['shape_index']]['label'], j['class_name'])
            self.assertEqual(Image.open(rows[0]['image']).size, (W, H))


if __name__ == '__main__':
    unittest.main()
