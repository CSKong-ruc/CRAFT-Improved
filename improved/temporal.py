"""复用 CRAFT 权重，按时间间隔调整注意力，按事件序号混合采样历史。"""

import math

import jittor as jt
import numpy as np
from jittor_geometric.nn.models.craft import CRAFT

SECONDS_PER_DAY = 86400.0


class TemporalCRAFT(CRAFT):
    """在每层交叉注意力的 softmax 前加入时间偏置。

    decay 和 scale 是推理参数，不增加权重文件中的字段。
    scale 与时间戳同单位。TGB-Seq 时间戳以秒计，默认按天计算衰减。
    """

    decay = 0.0
    scale = SECONDS_PER_DAY
    _age = None

    def forward(self, src_neighb_seq, src_neighb_seq_len, neighbors_interact_times,
                cur_times, test_dst=None, dst_last_update_times=None):
        """只在当前批次的 CRAFT 前向计算期间保存历史时间差。"""
        if not math.isfinite(self.decay) or self.decay < 0:
            raise ValueError("decay must be finite and nonnegative")
        if self.decay:
            if not math.isfinite(self.scale) or self.scale <= 0:
                raise ValueError("scale must be finite and positive")
            # Unix 时间戳较大。先用双精度相减，保留秒级差值，再转为单精度。
            query_times = cur_times.float64().reshape(-1, 1)
            self._age = (query_times - neighbors_interact_times.float64()).float()

        try:
            return super().forward(
                src_neighb_seq, src_neighb_seq_len, neighbors_interact_times,
                cur_times, test_dst, dst_last_update_times,
            )
        finally:
            self._age = None

    def get_attention_mask(self, mask_a, mask_b):
        """保留原始填充掩码，仅给有效历史添加衰减项。"""
        base_mask = super().get_attention_mask(mask_a, mask_b)
        if self._age is None:
            return base_mask

        # mask_b 标识有效历史。填充位的偏置为零，空历史也沿用原版行为。
        valid_age = jt.where(mask_b, self._age, 0.0)
        time_bias = -self.decay * jt.log(1.0 + valid_age / self.scale)
        # [批量, 1, 1, 历史长度]，同一查询的各注意力头和候选共享时间偏置。
        return base_mask + time_bias.unsqueeze(1).unsqueeze(1)


def _midpoint_offsets(lengths, sample_count):
    """将各行早期历史按事件序号等分，取每段中心对应的零基下标。"""
    # 第 j 段的中点为 (j + 0.5) * length / sample_count，整数除法向下取整。
    bin_numbers = np.arange(sample_count)
    return (2 * bin_numbers + 1) * lengths[:, None] // (2 * sample_count)


def source_history(index, nodes, query_times, count, mix=False):
    """返回严格早于查询时刻的邻居及时间戳，两者形状均为 [批量, count]。

    混合采样时为较早的记录预留 count // 3 个位置，其余保留最近记录。
    若历史不超过窗口长度，则保留全部记录并在右侧补零。
    """
    if count < 1:
        raise ValueError("count must be positive")
    older_count = count // 3
    if not mix or older_count == 0:
        return index.source_history(nodes, query_times, count)

    # 每行的 [starts, ends) 是当前可见的完整邻接区间，先构造最近窗口。
    ends = index.before(nodes, query_times)
    starts = index.offsets[nodes]
    positions = np.maximum(starts, ends - count)[:, None] + np.arange(count)

    # 仅替换超长历史的前几列。保留的最近记录不参与早期抽样。
    long_rows = ends - starts > count
    recent_count = count - older_count
    older_lengths = ends[long_rows] - starts[long_rows] - recent_count
    midpoints = _midpoint_offsets(older_lengths, older_count)
    positions[long_rows, :older_count] = starts[long_rows, None] + midpoints

    # np.where 会先计算两个分支，读取数组前须将补齐位置换成安全下标。
    valid = positions < ends[:, None]
    positions[~valid] = 0
    neighbors = np.where(valid, index.neighbors[positions], 0)
    timestamps = np.where(valid, index.times[positions], 0)
    return neighbors, timestamps
