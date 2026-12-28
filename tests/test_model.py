"""python -m unittest discover -s tests -t ."""
import unittest

import numpy as np
import torch

from engine import bright_metrics, class_iou, confusion
from losses import BRIGHTLoss
from models import SAGERAD
from models.fusion.bs_attention import BSAttention
from sar_replacement_test import relative_change, replacement_mapping


class Tests(unittest.TestCase):
    def test_forward_loss_and_gradients(self):
        torch.manual_seed(0)
        model = SAGERAD()
        out = model(torch.rand(2, 3, 64, 96), torch.rand(2, 1, 64, 96))
        self.assertEqual(tuple(out["building_logits"].shape), (2, 2, 64, 96))
        self.assertEqual(tuple(out["damage_logits"].shape), (2, 3, 64, 96))
        loss = BRIGHTLoss()(out, torch.randint(0, 4, (2, 64, 96)))["total"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(model.sar_encoder.adapter[0].weight.grad.abs().sum().item(), 0)

    def test_sizes_that_are_not_a_multiple_of_32(self):
        with torch.no_grad():
            out = SAGERAD().eval()(torch.rand(1, 3, 35, 61), torch.rand(1, 1, 35, 61))
        self.assertEqual(tuple(out["damage_logits"].shape), (1, 3, 35, 61))

    def test_attention_stays_inside_its_window(self):
        torch.manual_seed(0)
        layer = BSAttention(8, 12, heads=2, window_size=4).eval()
        rgb, sar = torch.randn(1, 8, 8, 8), torch.randn(1, 12, 8, 8)
        changed = sar.clone()
        changed[:, :, 4:, 4:] = torch.randn(1, 12, 4, 4)
        with torch.no_grad():
            difference = (layer(rgb, sar) - layer(rgb, changed)).abs().sum(1)[0]
        self.assertGreater(difference[4:, 4:].min().item(), 0)
        difference[4:, 4:] = 0
        self.assertEqual(difference.max().item(), 0)

    def test_metrics(self):
        label = np.array([[0, 0, 1, 1], [2, 2, 3, 255]])
        self.assertTrue(np.allclose(class_iou(confusion(np.where(label == 255, 0, label), label)), 1, atol=1e-6))
        result = bright_metrics(confusion(np.array([[0, 1, 1, 1], [2, 1, 3, 3]]), label))
        self.assertAlmostEqual(result["IoU"]["intact"], 2 / 4, places=5)
        self.assertAlmostEqual(result["F1_loc"], 10 / 11, places=5)

    def test_replacement_mapping(self):
        ids = ["a_{:03d}".format(i) for i in range(9)] + ["b_{:03d}".format(i) for i in range(5)]
        mapping = replacement_mapping(ids, 3)
        self.assertEqual(sorted(mapping), sorted(mapping.values()))
        self.assertTrue(all(k != v and k[0] == v[0] for k, v in mapping.items()))
        self.assertEqual(mapping, replacement_mapping(ids[::-1], 3))

    def test_relative_change(self):
        paired, replaced = np.diag([10, 10, 10, 10]), np.diag([10, 10, 10, 5])
        replaced[3, 0] = 5
        change = relative_change({"paired": paired, "replaced": replaced})
        self.assertAlmostEqual(change["destroyed"], -50, places=4)
        self.assertAlmostEqual(change["intact"], 0, places=4)


if __name__ == "__main__":
    unittest.main()
