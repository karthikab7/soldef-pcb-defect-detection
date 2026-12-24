"""CPU checks for loss/ODE, geometry preservation and fold leakage protection."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import prepare, export_sample, export_coco
from flow_matching import Velocity, loss_for, tensors, sample
from experiment import GeneratedDataset


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        labeled = self.root / 'data/raw/SolDef_AI/Labeled'
        labeled.mkdir(parents=True)
        splits = self.root / 'data/splits'
        splits.mkdir()
        for name, stem in [('train', 'a'), ('val', 'b'), ('test', 'c')]:
            (splits / f'solder_logo0_{name}.txt').write_text(stem + '\n')
        image = np.full((160, 240, 3), 100, dtype=np.uint8)
        Image.fromarray(image).save(labeled / 'a.jpg')
        doc = {'shapes': [{'label': 'spike', 'points': [[70, 50], [100, 50], [100, 90], [70, 90]]}],
               'imageWidth': 240, 'imageHeight': 160}
        (labeled / 'a.json').write_text(json.dumps(doc))
        self.crops = self.root / 'crops'

    def tearDown(self):
        self.tmp.cleanup()

    def test_geometry_and_training_target(self):
        manifest = prepare(self.root, 0, self.crops, resolution=32)
        self.assertEqual(manifest['train_stems'], ['a'])
        row = manifest['rows'][0]
        result = export_sample(self.root, self.crops, row,
                               Image.new('RGB', (32, 32), (230, 10, 10)), self.root / 'generated', 1, 'test')
        self.assertEqual(result['outside_mask_changed_pixels'], 0)
        image, target = GeneratedDataset([result], 240)[0]
        self.assertEqual(tuple(image.shape), (3, 160, 240))
        self.assertEqual(target['labels'].tolist(), [4])
        self.assertGreater(target['masks'].sum().item(), 0)
        coco = export_coco([result], self.root / 'generated/coco.json')
        self.assertEqual(coco['annotations'][0]['category_id'], 4)
        self.assertEqual(coco['annotations'][0]['bbox'], [70., 50., 30., 40.])
        self.assertEqual(coco['annotations'][0]['area'], 1200.)

    def test_leakage_rejected(self):
        (self.root / 'data/splits/solder_logo0_test.txt').write_text('a\n')
        with self.assertRaisesRegex(ValueError, 'leakage'):
            prepare(self.root, 0, self.crops, resolution=32)

    def test_flow_backward_and_context_preservation(self):
        torch.set_num_threads(1)
        row = prepare(self.root, 0, self.crops, resolution=32)['rows'][0]
        model = Velocity(width=8)
        batch = [t.unsqueeze(0) for t in tensors(self.crops, row, 'cpu')]
        loss = loss_for(model, *batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(model.out.weight.grad.abs().sum().item(), 0)
        rendered = np.array(sample(model.eval(), self.crops, row, 42, steps=2, device='cpu'))
        context = np.array(Image.open(self.crops / row['context']))
        mask = np.array(Image.open(self.crops / row['mask'])) > 0
        np.testing.assert_array_equal(rendered[~mask], context[~mask])
        np.testing.assert_array_equal(rendered, np.array(sample(model, self.crops, row, 42, steps=2, device='cpu')))


if __name__ == '__main__':
    unittest.main()
