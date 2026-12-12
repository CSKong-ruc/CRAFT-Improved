"""从项目根目录运行 bash run-python.sh improved/test_temporal.py。"""

import unittest

import jittor as jt
import numpy as np

from reproduce import TemporalIndex
from temporal import CRAFT, TemporalCRAFT, source_history

CANDIDATE_COUNT = 101


class SamplingTest(unittest.TestCase):
    def test_strict_mixed_history(self):
        """时间为 100 的查询应排除两条同刻记录和一条未来记录。"""
        event_times = np.r_[np.arange(1.0, 51.0), 100.0, 100.0, 101.0]
        sources = np.ones(len(event_times), np.int32)
        targets = np.arange(2, len(event_times) + 2, dtype=np.int32)
        index = TemporalIndex(sources, targets, event_times, 60)
        query_times = np.array([1., 2., 20., 21., 22., 30., 31., 32., 100.])
        nodes = np.ones(len(query_times), np.int32)

        baseline = index.source_history(nodes, query_times, 30)
        recent = source_history(index, nodes, query_times, 30)
        mixed = source_history(index, nodes, query_times, 30, mix=True)
        fits_window = query_times <= 31
        for original, unmodified, sampled in zip(baseline, recent, mixed):
            np.testing.assert_array_equal(unmodified, original)
            np.testing.assert_array_equal(sampled[fits_window], original[fits_window])

        neighbors, timestamps = mixed
        np.testing.assert_array_equal(
            np.count_nonzero(neighbors, axis=1), [0, 1, 19, 20, 21, 29, 30, 30, 30],
        )
        np.testing.assert_array_equal(timestamps[-1, :10], np.arange(2, 31, 3))
        np.testing.assert_array_equal(timestamps[-1, 10:], np.arange(31, 51))
        self.assertTrue(np.all(timestamps < query_times[:, None]))
        self.assertTrue(np.all(np.diff(timestamps[~fits_window], axis=1) > 0))
        valid = neighbors > 0
        np.testing.assert_array_equal(neighbors[valid], timestamps[valid] + 1)

    def test_even_bins_and_small_windows(self):
        """早期分段长度为偶数时取靠右的中点，窗口小于 3 时全部留给最近事件。"""
        sources = np.full(14, 15, dtype=np.int32)
        targets = np.arange(1, 15, dtype=np.int32)
        index = TemporalIndex(sources, targets, targets.astype(np.float64), 15)
        nodes = np.array([15, 15], dtype=np.int32)
        query_times = np.array([13.0, 4.0])
        neighbors, _ = source_history(index, nodes, query_times, 6, mix=True)
        np.testing.assert_array_equal(neighbors, [[3, 7, 9, 10, 11, 12], [1, 2, 3, 0, 0, 0]])
        recent, _ = source_history(index, nodes, query_times, 2, mix=True)
        np.testing.assert_array_equal(recent, [[11, 12], [2, 3]])
        with self.assertRaises(ValueError):
            source_history(index, nodes, query_times, 0, mix=True)


def _predict(model, neighbors, timestamps, now):
    """把 CRAFT 预测接口返回的正例和负例分数合并为候选分数矩阵。"""
    batch_size = len(neighbors)
    candidate_ids = np.arange(1, CANDIDATE_COUNT + 1, dtype=np.int32)
    candidates = np.tile(candidate_ids, (batch_size, 1))
    positive, negative = model.predict(
        src_neighb_seq=jt.array(neighbors),
        src_neighb_seq_len=jt.array(np.count_nonzero(neighbors, axis=1), dtype="int32"),
        src_neighb_interact_times=jt.array(timestamps, dtype="float64"),
        cur_pred_times=jt.array(np.full(batch_size, now), dtype="float64"),
        test_dst=jt.array(candidates),
        dst_last_update_times=jt.array(np.full(candidates.shape, now - 3), dtype="float64"),
    )
    return np.column_stack((
        positive.numpy().reshape(batch_size, 1),
        negative.numpy().reshape(batch_size, CANDIDATE_COUNT - 1),
    ))


class AttentionTest(unittest.TestCase):
    def test_mask_and_predictions(self):
        """用同一份权重检验关闭衰减、掩码广播、空历史及单条预测。"""
        np.random.seed(13)
        jt.set_global_seed(13)
        config = dict(
            n_layers=1, n_heads=2, hidden_size=8,
            hidden_dropout_prob=0.0, attn_dropout_prob=0.0,
            hidden_act="gelu", layer_norm_eps=1e-12, initializer_range=0.02,
            n_nodes=120, max_seq_length=3, loss_type="BPR", num_output_layer=2,
        )
        original = CRAFT(**config)
        model = TemporalCRAFT(**config)
        self.assertEqual(set(model.state_dict()), set(original.state_dict()))
        model.load_state_dict(original.state_dict())
        for network in (model, original):
            network.eval()
            network.set_min_idx(1, 1)

        # 同批构造完整、单条和空历史，使用较大的时间戳覆盖秒级差值问题。
        neighbors = np.array([[1, 2, 3], [3, 0, 0], [0, 0, 0]], np.int32)
        now = 1_600_000_000.0
        timestamps = np.array([
            [now - 9, now - 4, now - 1],
            [now - 2, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])

        with jt.no_grad():
            baseline = _predict(original, neighbors, timestamps, now)
            no_decay = _predict(model, neighbors, timestamps, now)
            np.testing.assert_allclose(no_decay, baseline, rtol=1e-5, atol=1e-5)

            # 以一秒为单位时，首行三条有效历史对应 -log(10)、-log(5)、-log(2)。
            model.scale = model.decay = 1.0
            model._age = jt.array(now - timestamps, dtype="float32")
            mask = model.get_attention_mask(
                jt.ones(3, CANDIDATE_COUNT), jt.array(neighbors) != 0,
            ).numpy()
            model._age = None
            self.assertEqual(mask.shape, (3, 1, CANDIDATE_COUNT, 3))
            np.testing.assert_allclose(mask[0, 0, 0], -np.log([10.0, 5.0, 2.0]), atol=1e-5)
            np.testing.assert_array_equal(mask[0, 0, 0], mask[0, 0, -1])
            np.testing.assert_array_equal(mask[2], -10000.0)

            scores = _predict(model, neighbors, timestamps, now)
            self.assertTrue(np.isfinite(scores).all())
            self.assertIsNone(model._age)
            np.testing.assert_allclose(scores[2], baseline[2], rtol=1e-5, atol=1e-5)
            single = _predict(model, neighbors[:1], timestamps[:1], now)
            np.testing.assert_allclose(scores[:1], single, rtol=1e-5, atol=1e-5)

            # 即使填充位填入未来时间，也不应参与衰减计算。
            timestamps[neighbors == 0] = now + 100.0
            changed_padding = _predict(model, neighbors, timestamps, now)
            np.testing.assert_allclose(scores, changed_padding, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
