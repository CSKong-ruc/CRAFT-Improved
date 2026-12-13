"""检查负例数量对照实验的配对采样和损失。无需数据集及已有权重。"""

import unittest

import jittor as jt
import numpy as np

from ranker import _listwise_loss, _sample_candidates


class TrainingNegativesTest(unittest.TestCase):
    def test_one_negative_is_paired_with_original_sample(self):
        pool = np.arange(1, 9)
        targets = np.array([1, 2, 3, 4, 5, 1, 2])
        positives = [(0, [1, 2]), (3, [4, 5, 6])]
        full = _sample_candidates(np.random.default_rng(1917), pool, targets, positives)
        pairs = _sample_candidates(np.random.default_rng(1917), pool, targets, positives, 1)

        self.assertEqual(full.shape, (len(targets), 33))
        self.assertEqual(pairs.shape, (len(targets), 2))
        np.testing.assert_array_equal(pairs, full[:, :2])
        np.testing.assert_array_equal(pairs[:, 0], targets)
        self.assertTrue(np.all(full[:, 1:] != targets[:, None]))
        for row, blocked in positives:
            self.assertFalse(np.isin(full[row, 1:], blocked).any())

    def test_pair_loss_equals_bpr(self):
        scores = np.array([[2.0, 1.0], [-1.0, 3.0], [0., 0.], [80., -80.]], dtype=np.float32)
        expected = np.logaddexp(0., scores[:, 1] - scores[:, 0]).mean()
        self.assertAlmostEqual(float(_listwise_loss(jt.array(scores)).item()), float(expected), places=6)

    def test_no_negative_is_invalid(self):
        with self.assertRaises(ValueError):
            _sample_candidates(np.random.default_rng(0), np.arange(5), np.array([1]), [], 0)


if __name__ == "__main__":
    unittest.main()
