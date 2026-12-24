"""CPU checks that crossview and sameview pick the intended positives."""
import unittest

import torch
from torch import nn

from crossview import ViewContrast


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.roi_heads = nn.Identity()
        self.w = nn.Parameter(torch.zeros(1))


def stems(ext, group, view):
    return next(s for s, (g, v) in ext.meta.items() if g == group and v == view)


class Phase4Tests(unittest.TestCase):
    def run_mode(self, mode):
        ext = ViewContrast(mode, queue=0)
        model = Dummy()
        ext.attach(model)
        a, b = stems(ext, 'CS1/R0805', 0), stems(ext, 'CS1/R0805', 1)
        targets = [{'stem': a, 'labels': torch.tensor([2, 2]), 'boxes': torch.zeros(2, 4)},
                   {'stem': b, 'labels': torch.tensor([2]), 'boxes': torch.zeros(1, 4)}]
        emb = torch.randn(3, 1024, requires_grad=True)
        ext.embed = lambda *args: emb
        ext.cache = (None, None, targets)
        loss = ext.loss(model, targets)
        loss.backward()
        return ext.stats, emb.grad

    def test_crossview_positives(self):
        stats, grad = self.run_mode('crossview')
        # Every joint has a same-class partner in the other view.
        self.assertEqual(stats['anchors'], 3)
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_sameview_positives(self):
        stats, _ = self.run_mode('sameview')
        # Only the two V2 joints pair with each other.
        self.assertEqual(stats['anchors'], 2)

    def test_head_does_not_consume_global_rng(self):
        torch.manual_seed(1)
        expected = torch.rand(1)
        torch.manual_seed(1)
        ViewContrast('crossview').attach(Dummy())
        self.assertEqual(torch.rand(1).item(), expected.item())


if __name__ == '__main__':
    unittest.main()
