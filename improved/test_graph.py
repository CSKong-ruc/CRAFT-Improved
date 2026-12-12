"""用小型交互序列验证结构特征，无需下载数据集。"""

import unittest

import numpy as np

from features import DAY, FEATURES, StructuralIndex
from reproduce import TemporalIndex


def extract(events, bip, users, times, candidates):
    src, dst, stamps = np.asarray(events, dtype=np.float64).T
    history = TemporalIndex(src.astype(np.int32), dst.astype(np.int32), stamps.copy(), 30)
    index = StructuralIndex(history, bip)
    sources = np.array(users, np.int32)
    query = np.array(times, np.float64)
    targets = np.array(candidates, np.int32)
    features, last = index.extract(sources, query, targets)
    np.testing.assert_array_equal(last, history.last_seen(targets, query[:, None]))
    return features


class GraphTest(unittest.TestCase):
    def test_cutoff_and_direction(self):
        prev = [(1, 2, 1), (2, 3, 2), (4, 1, 3), (3, 4, 4)]
        extra = [(1, 3, 5), (5, 1, 5), (5, 3, 5), (3, 1, 6), (1, 2, 7)]
        c = [[2, 3, 4, 5, 6]]
        x = extract(prev, False, [1], [5], c)
        y = extract(prev + extra, False, [1], [5], c)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(x[0, 0, FEATURES.index("seen_out")], 1)
        self.assertEqual(x[0, 1, FEATURES.index("seen_out")], 0)
        self.assertEqual(x[0, 2, FEATURES.index("seen_reverse")], 1)
        self.assertAlmostEqual(x[0, 1, FEATURES.index("shared")], np.log(3.), places=5)
        self.assertAlmostEqual(x[0, 1, FEATURES.index("shared_in")], np.log(2.), places=5)
        self.assertAlmostEqual(x[0, 1, FEATURES.index("shared_out")], np.log(2.), places=5)
        self.assertTrue(np.isfinite(x).all())

    def test_bipartite_and_candidate_permutation(self):
        prev = [(8, 1, 1), (9, 1, 2), (9, 2, 3), (8, 3, 4)]
        full = prev + [(8, 2, 5), (10, 1, 5), (10, 4, 6)]
        c = np.array([[2, 1, 3, 4, 6]], dtype=np.int32)
        x = extract(prev, True, [8], [5], c)
        np.testing.assert_array_equal(x, extract(full, True, [8], [5], c))
        self.assertAlmostEqual(x[0, 0, FEATURES.index("shared")], np.log(2.), places=5)
        self.assertEqual(x[0, 2, FEATURES.index("shared")], 0)
        order = [3, 4, 2, 0, 1]
        y = extract(full, True, [8, 8], [1, 5], np.vstack([c, c[:, order]]))
        np.testing.assert_array_equal(y[0], 0)
        np.testing.assert_array_equal(y[1], x[0, order])

    def test_repeated_bipartite_matches(self):
        # 用户 8、9 共同接触物品 1、2。用户 9 又与候选物品 3 交互两次。
        events = [(8, 1, DAY), (8, 2, 2 * DAY), (9, 1, 3 * DAY),
                  (9, 2, 4 * DAY), (9, 3, 5 * DAY), (9, 3, 6 * DAY)]
        row = extract(events, True, [8], [7 * DAY], [[3]])[0, 0]
        # 同一个用户累积两份权重。两条命中记录使总和翻倍，最大值保持不变。
        strength = 2 / np.log(2 + 2)
        expected = np.log1p([2, 0, 2, 2, 1, 1, 2, 0, 2, 5, 0, 0, 0,
                             2, 2 * strength, strength, 0, 0])
        expected[FEATURES.index("recent_fraction")] = 1.0
        np.testing.assert_allclose(row, expected, rtol=1e-6)

    def test_window_boundaries_and_last_incoming(self):
        # 第 100 天查询。第 10、93 天分别落在两个窗口的左端点。
        days = [(2, 1, 9), (3, 1, 10), (4, 1, 92), (5, 1, 93),
                (1, 6, 99), (7, 1, 100)]
        events = [(u, v, day * DAY) for u, v, day in days]
        row = extract(events, False, [8], [100 * DAY], [[1]])[0, 0]
        # 最近一次入边与最近一次活动相隔 6 天。第 100 天的入边不可见。
        np.testing.assert_allclose(row[:7], np.log1p([4, 1, 1, 3, 7, 1, 91]), rtol=1e-6)
        self.assertEqual(row[FEATURES.index("recent_fraction")], 3 / 4)

    def test_query_marks_do_not_leak(self):
        # 切换到无历史节点，再回到更早的查询时刻。各行应与独立提取完全一致。
        events = [(2, 1, 1), (1, 2, 2), (2, 3, 3), (2, 1, 4)]
        users, times = [1, 4, 1, 1], [5, 5, 1, 5]
        candidates = [[2, 3]] * len(users)
        batch = extract(events, False, users, times, candidates)
        for i, (user, t) in enumerate(zip(users, times)):
            single = extract(events, False, [user], [t], [candidates[i]])
            np.testing.assert_array_equal(batch[i], single[0])


if __name__ == "__main__":
    unittest.main()
