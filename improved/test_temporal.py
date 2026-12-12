"""From the reproduction directory: bash run-python.sh improved/test_temporal.py"""

import unittest

import jittor as jt
import numpy as np

from reproduce import TemporalIndex
from temporal import CRAFT, TemporalCRAFT, source_history


class SamplingTest(unittest.TestCase):
    def test_strict_mixed_history(self):
        # The source's 50 past events are followed by two simultaneous events.
        ts = np.r_[np.arange(1., 51.), 100., 100., 101.]
        index = TemporalIndex(np.ones(len(ts), np.int32),
                              np.arange(2, len(ts) + 2, dtype=np.int32), ts, 60)
        t = np.array([1., 2., 20., 21., 22., 30., 31., 32., 100.])
        u = np.ones(len(t), np.int32)
        ref = index.source_history(u, t, 30)
        recent = source_history(index, u, t, 30)
        mixed = source_history(index, u, t, 30, mix=True)
        for i in (0, 1):
            np.testing.assert_array_equal(recent[i], ref[i])
            np.testing.assert_array_equal(mixed[i][:7], ref[i][:7])
        seq, times = mixed
        np.testing.assert_array_equal(np.count_nonzero(seq, axis=1), [0,1,19,20,21,29,30,30,30])
        np.testing.assert_array_equal(times[-1, :10], np.arange(2, 31, 3))
        np.testing.assert_array_equal(times[-1, 10:], np.arange(31, 51))
        self.assertTrue(np.all(times < t[:, None]))
        self.assertTrue(np.all(np.diff(times[-2:], axis=1) > 0))
        np.testing.assert_array_equal(seq[seq > 0], times[seq > 0] + 1)


class AttentionTest(unittest.TestCase):
    def test_mask_and_predictions(self):
        np.random.seed(13)
        jt.set_global_seed(13)
        opts = dict(n_layers=1, n_heads=2, hidden_size=8,
                    hidden_dropout_prob=0., attn_dropout_prob=0.,
                    hidden_act="gelu", layer_norm_eps=1e-12, initializer_range=0.02,
                    n_nodes=120, max_seq_length=3, loss_type="BPR", num_output_layer=2)
        original = CRAFT(**opts)
        model = TemporalCRAFT(**opts)
        self.assertEqual(set(model.state_dict()), set(original.state_dict()))
        model.load_state_dict(original.state_dict())
        for m in (model, original):
            m.eval()
            m.set_min_idx(1, 1)

        seq = np.array([[1, 2, 3], [3, 0, 0], [0, 0, 0]], np.int32)
        now = 1_600_000_000.
        t = np.array([[now-9, now-4, now-1], [now-2, 0., 0.], [0., 0., 0.]])

        def predict(m, n=3):
            dest = np.tile(np.arange(1, 102, dtype=np.int32), (n, 1))
            p, q = m.predict(jt.array(seq[:n]), jt.array(np.count_nonzero(seq[:n], axis=1), dtype="int32"),
                             jt.array(t[:n], dtype="float64"), jt.array(np.full(n, now), dtype="float64"),
                             jt.array(dest), jt.array(np.full(dest.shape, now-3), dtype="float64"))
            return np.column_stack((p.numpy().reshape(n, 1), q.numpy().reshape(n, 100)))

        with jt.no_grad():
            ref = predict(original)
            np.testing.assert_allclose(predict(model), ref, rtol=1e-5, atol=1e-5)
            model.scale = model.decay = 1.
            model._age = jt.array(now - t, dtype="float32")
            mask = model.get_attention_mask(jt.ones(3, 101), jt.array(seq) != 0).numpy()
            model._age = None
            self.assertEqual(mask.shape, (3, 1, 101, 3))
            np.testing.assert_allclose(mask[0, 0, 0], -np.log([10., 5., 2.]), atol=1e-5)
            np.testing.assert_array_equal(mask[2], -10000.)
            actual = predict(model)
            self.assertTrue(np.isfinite(actual).all())
            self.assertIsNone(model._age)
            np.testing.assert_allclose(actual[2], ref[2], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(actual[:1], predict(model, 1), rtol=1e-5, atol=1e-5)
            t[seq == 0] = now + 100.
            np.testing.assert_allclose(actual, predict(model), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
