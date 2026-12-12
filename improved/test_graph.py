"""Causality, directionality, candidate order and padding checks independent of the data files."""
import unittest
import numpy as np
from reproduce import TemporalIndex
from features import FEATURES, StructuralIndex


def extract(events, bip, users, times, candidates):
    s, d, t = np.asarray(events, dtype=np.float64).T
    h = TemporalIndex(s.astype(np.int32), d.astype(np.int32), t.copy(), 30)
    x = StructuralIndex(h, bip)
    u = np.array(users, np.int32)
    query = np.array(times, np.float64)
    c = np.array(candidates, np.int32)
    features, last = x.extract(u, query, c)
    np.testing.assert_array_equal(last, h.last_seen(c, query[:, None]))
    return features


class GraphTest(unittest.TestCase):
    def test_cutoff_and_direction(self):
        prev = [(1, 2, 1), (2, 3, 2), (4, 1, 3), (3, 4, 4)]
        extra = [(1, 3, 5), (5, 1, 5), (5, 3, 5), (3, 1, 6), (1, 2, 7)]
        c = [[2, 3, 4, 5, 6]]
        x = extract(prev, False, [1], [5], c)
        y = extract(prev+extra, False, [1], [5], c)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(x[0, 0, FEATURES.index("seen_out")], 1)
        self.assertEqual(x[0, 1, FEATURES.index("seen_out")], 0)
        self.assertEqual(x[0, 2, FEATURES.index("seen_reverse")], 1)
        self.assertAlmostEqual(x[0, 1, FEATURES.index("shared")], np.log(3.), places=5)
        self.assertAlmostEqual(x[0, 1, FEATURES.index("shared_in")], np.log(2.), places=5)
        self.assertTrue(np.isfinite(x).all())

    def test_bipartite_and_candidate_permutation(self):
        prev = [(8, 1, 1), (9, 1, 2), (9, 2, 3), (8, 3, 4)]
        full = prev+[(8, 2, 5), (10, 1, 5), (10, 4, 6)]
        c = np.array([[2, 1, 3, 4, 6]], dtype=np.int32)
        x = extract(prev, True, [8], [5], c)
        np.testing.assert_array_equal(x, extract(full, True, [8], [5], c))
        self.assertAlmostEqual(x[0, 0, FEATURES.index("shared")], np.log(2.), places=5)
        self.assertEqual(x[0, 2, FEATURES.index("shared")], 0)
        order = [3, 4, 2, 0, 1]
        y = extract(full, True, [8, 8], [1, 5], np.vstack([c, c[:, order]]))
        np.testing.assert_array_equal(y[0], 0)
        np.testing.assert_array_equal(y[1], x[0, order])


if __name__ == "__main__":
    unittest.main()
