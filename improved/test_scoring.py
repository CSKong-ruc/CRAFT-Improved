"""用小矩阵检查融合、排名和选参，无需加载数据集或模型权重。"""

import unittest

import numpy as np

from evaluate import ALPHAS, VARIANTS, _control_ranks, _select_settings, _validation_positions
from scoring import fuse, ranks


class ScoringTest(unittest.TestCase):
    def test_fusion_preserves_candidate_order(self):
        sequence = np.array([[0.0, 2.0, 1.0], [4.0, 2.0, 1.0]])
        structure = np.array([[3.0, 0.0, 2.0], [-1.0, 1.0, 0.0]])
        np.testing.assert_array_equal(fuse(sequence, structure, 0.0), sequence)

        scores = fuse(sequence, structure, 0.5)
        np.testing.assert_array_equal(scores, [[1.5, 2.0, 2.0], [3.5, 2.5, 1.0]])
        order = [2, 0, 1]
        shuffled = fuse(sequence[:, order], structure[:, order], 0.5)
        np.testing.assert_array_equal(shuffled, scores[:, order])

    def test_reciprocal_ranks_use_average_ties(self):
        scores = np.array([[3, 3, 1], [2, 1, 3], [1, 2, 3]])
        np.testing.assert_allclose(ranks(scores), [1 / 1.5, 1 / 2, 1 / 3])

    def test_controls_use_their_own_validation_choices(self):
        # 三个最优项刻意放在不同的行和列。
        grid = np.zeros((len(VARIANTS), len(ALPHAS)))
        grid[0, 3] = 0.7  # 原版时序 + 结构
        grid[2, 0] = 0.6  # 仅混合采样
        grid[1, 5] = 0.8  # 联合选优
        choice = _select_settings(grid, count=30)
        self.assertEqual(choice["residual_alpha"], 0.5)
        self.assertEqual(choice["temporal_choice"], 2)
        self.assertEqual(choice["chosen"], 1)
        self.assertEqual((choice["decay"], choice["mix"], choice["alpha"]), (0.25, False, 2.0))

        sequences = {0: np.array([[0, 1, 2]]), 2: np.array([[1, 0, 2]])}
        controls = _control_ranks(sequences, np.array([[4, 0, 0]]), choice)
        self.assertEqual(controls["baseline"][0], 1 / 3)
        self.assertEqual(controls["temporal"][0], 1 / 2)
        self.assertEqual(controls["prior"][0], 1)
        self.assertAlmostEqual(controls["residual"][0], 1 / 1.5)

    def test_tied_grid_prefers_original_settings(self):
        grid = np.ones((len(VARIANTS), len(ALPHAS)))
        choice = _select_settings(grid, count=30)
        self.assertEqual((choice["decay"], choice["mix"], choice["alpha"]), (0.0, False, 0.0))

    def test_validation_rows_are_stable_and_ordered(self):
        rows = _validation_positions(100, 17)
        np.testing.assert_array_equal(rows, _validation_positions(100, 17))
        self.assertEqual(len(rows), 17)
        self.assertTrue(np.all(np.diff(rows) > 0))
        np.testing.assert_array_equal(_validation_positions(100, 0), np.arange(100))


if __name__ == "__main__":
    unittest.main()
