"""Checkpoint-compatible temporal attention and deterministic mixed history."""

import math

import jittor as jt
import numpy as np
from jittor_geometric.nn.models.craft import CRAFT


class TemporalCRAFT(CRAFT):
    """Add -decay * log(1 + age / scale) before each attention softmax.

    Both tuning knobs are plain numbers, so no new checkpoint keys are needed.
    Input timestamps and scale must share the same unit (seconds for TGB-Seq).
    """

    decay = 0.0
    scale = 86400.0
    _age = None

    def forward(self, src_neighb_seq, src_neighb_seq_len, neighbors_interact_times,
                cur_times, test_dst=None, dst_last_update_times=None):
        if not math.isfinite(self.decay) or self.decay < 0:
            raise ValueError("decay must be finite and nonnegative")
        if self.decay:
            if not math.isfinite(self.scale) or self.scale <= 0:
                raise ValueError("scale must be finite and positive")
            # Subtract before casting to float32 to preserve short intervals.
            self._age = (cur_times.float64().reshape(-1, 1)
                         - neighbors_interact_times.float64()).float()
        try:
            return super().forward(src_neighb_seq, src_neighb_seq_len, neighbors_interact_times,
                                   cur_times, test_dst, dst_last_update_times)
        finally:
            self._age = None

    def get_attention_mask(self, mask_a, mask_b):
        mask = super().get_attention_mask(mask_a, mask_b)
        if self._age is None:
            return mask
        # Padded positions, including completely empty histories, retain CRAFT's mask.
        age = jt.where(mask_b, self._age, 0.0)
        bias = -self.decay * jt.log(1.0 + age / self.scale)
        return mask + bias.unsqueeze(1).unsqueeze(1)  # [B,1,1,K] over heads/candidates


def source_history(index, nodes, query_times, count, mix=False):
    """Keep K-K//3 recent events and sample K//3 older CSR entries by bin midpoint.

    No randomness or history beyond the strict temporal cutoff. For histories
    no longer than K, keep every event and right-pad exactly as in reproduce.py.
    """
    if count < 1:
        raise ValueError("count must be positive")
    older = count // 3
    if not mix or not older:
        return index.source_history(nodes, query_times, count)

    ends = index.before(nodes, query_times)
    starts = index.offsets[nodes]
    positions = np.maximum(starts, ends - count)[:, None] + np.arange(count)
    long_rows = ends - starts > count
    # Older block has at least 'older' entries, so bins cannot reuse entries.
    span = ends[long_rows] - starts[long_rows] - (count - older)
    midpoints = (2 * np.arange(older) + 1) * span[:, None] // (2 * older)
    positions[long_rows, :older] = starts[long_rows, None] + midpoints
    valid = positions < ends[:, None]
    positions[~valid] = 0
    return (np.where(valid, index.neighbors[positions], 0),
            np.where(valid, index.times[positions], 0))
