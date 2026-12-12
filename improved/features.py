"""基于严格早于查询时刻的交互，计算候选节点的 18 个结构特征。"""

import numpy as np
from numba import njit

# 列顺序与已训练的 GraphHead 权重一致。
FEATURES = (
    "in_degree", "out_degree", "recent_in_7d", "recent_in_90d",
    "last_in_days", "last_active_days", "age_days", "recent_fraction",
    "src_degree", "src_gap_days", "seen_out", "seen_reverse", "reverse_days",
    "shared", "shared_weight", "strongest", "shared_in", "shared_out",
)
DAY = 86400.0
MISSING_TIME = -100000.0  # 仅传给 CRAFT，结构特征的缺失值用 0。

# 只限制路径搜索。度数、时间窗口和直接关系始终使用完整历史前缀。
BIPARTITE_SOURCE_LIMIT = 24
SOCIAL_SOURCE_LIMIT = 384
ITEM_LIMIT = 96
CANDIDATE_LIMIT = 128


@njit(cache=True)
def _left(stamps, lo, hi, t):
    """在节点的邻接区间 [lo, hi) 内定位首条时间 >= t 的记录。"""
    while lo < hi:
        mid = (lo + hi) // 2
        if stamps[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _prefix(offsets, outgoing):
    """按节点预计算截至当前位置（含）的累计入度和最近入边下标。"""
    indegree = np.zeros(outgoing.size, np.int32)
    last_in = np.empty(outgoing.size, np.int64)
    for node in range(offsets.size - 1):
        count, last = 0, -1
        for pos in range(offsets[node], offsets[node + 1]):
            if not outgoing[pos]:
                count += 1
                last = pos
            indegree[pos], last_in[pos] = count, last
    return indegree, last_in


@njit(cache=True)
def _mark_paths(source, t, start, end, bipartite, offsets, neighbors, stamps,
                tag, marked, strength):
    """为同一查询的所有候选预先标记可匹配的中间节点及其强度。"""
    limit = BIPARTITE_SOURCE_LIMIT if bipartite else SOCIAL_SOURCE_LIMIT
    for pos in range(max(start, end - limit), end):
        node = neighbors[pos]
        lo = offsets[node]
        hi = _left(stamps, lo, offsets[node + 1], t)
        weight = 1.0 / np.log(2.0 + hi - lo)
        if not bipartite:
            # 关注图中，源节点重复接触同一邻居只标记一次。
            if node != source:
                marked[node], strength[node] = tag, weight
            continue

        # 二部图中，经共同物品到达其他用户。每条匹配记录都累加强度。
        for index in range(max(lo, hi - ITEM_LIMIT), hi):
            user = neighbors[index]
            if user == source:
                continue
            if marked[user] != tag:
                marked[user], strength[user] = tag, 0.0
            strength[user] += weight


@njit(cache=True, inline="always")
def _write_activity(features, t, start, end, stamps, indegree, last_in):
    """填写第 1–8 列，并返回 CRAFT 需要的最近活动时间戳。"""
    if start == end:
        return MISSING_TIME

    last = end - 1
    received = indegree[last]
    features[0] = np.log1p(received)
    features[1] = np.log1p(end - start - received)
    features[5] = np.log1p((t - stamps[last]) / DAY)
    features[6] = np.log1p((t - stamps[start]) / DAY)
    if received > 0:
        # 窗口为 [t - 天数, t)，减去窗口左端点之前的累计入度。
        cut7 = _left(stamps, start, end, t - 7 * DAY)
        cut90 = _left(stamps, start, cut7, t - 90 * DAY)
        recent7 = received - (indegree[cut7 - 1] if cut7 > start else 0)
        recent90 = received - (indegree[cut90 - 1] if cut90 > start else 0)
        features[2] = np.log1p(recent7)
        features[3] = np.log1p(recent90)
        features[4] = np.log1p((t - stamps[last_in[last]]) / DAY)
        features[7] = recent90 / received
    return stamps[last]


@njit(cache=True, inline="always")
def _write_matches(features, start, end, bipartite, neighbors, outgoing,
                   tag, marked, strength, seen_out, seen_in):
    """填写第 14–18 列。候选端按命中的邻接记录计数，保留重复交互。"""
    matches, total, strongest = 0, 0.0, 0.0
    forward, backward = 0, 0
    for pos in range(max(start, end - CANDIDATE_LIMIT), end):
        node = neighbors[pos]
        if marked[node] != tag:
            continue
        matches += 1
        total += strength[node]
        strongest = max(strongest, strength[node])
        if not bipartite:
            # 额外区分源 → 中间节点 → 候选，以及反向的两跳路径。
            forward += int(seen_out[node] == tag and not outgoing[pos])
            backward += int(seen_in[node] == tag and outgoing[pos])
    features[13] = np.log1p(matches)
    features[14] = np.log1p(total)
    features[15] = np.log1p(strongest)
    features[16] = np.log1p(forward)
    features[17] = np.log1p(backward)


@njit(cache=True)
def _batch(src, times, cand, bip, offsets, neighbors, stamps, outgoing, indegree, last_in, nfeat):
    # 每行用不同的非零标记。仅在标记匹配时读取对应值，省去逐查询清空全图数组。
    size = len(offsets)
    seen_out = np.zeros(size, np.int32)
    seen_in = np.zeros(size, np.int32)
    reverse_time = np.empty(size, np.float64)
    marked = np.zeros(size, np.int32)
    strength = np.zeros(size, np.float32)
    out = np.zeros((len(src), cand.shape[1], nfeat), dtype=np.float32)
    last_activity = np.empty(cand.shape, dtype=np.float64)

    for row in range(len(src)):
        tag = row + 1
        source, t = src[row], times[row]
        start = offsets[source]
        end = _left(stamps, start, offsets[source + 1], t)
        degree = np.log1p(end - start)
        gap = np.log1p((t - stamps[end - 1]) / DAY) if end > start else 0.0
        for pos in range(start, end):
            node = neighbors[pos]
            if outgoing[pos]:
                seen_out[node] = tag
            else:
                seen_in[node], reverse_time[node] = tag, stamps[pos]
        _mark_paths(source, t, start, end, bip, offsets, neighbors, stamps,
                    tag, marked, strength)

        for col in range(cand.shape[1]):
            target = cand[row, col]
            features = out[row, col]
            lo = offsets[target]
            hi = _left(stamps, lo, offsets[target + 1], t)
            last_activity[row, col] = _write_activity(
                features, t, lo, hi, stamps, indegree, last_in)

            # 第 9–13 列为源节点活跃度和两个方向的直接关系。
            features[8], features[9] = degree, gap
            features[10] = int(seen_out[target] == tag)
            features[11] = int(seen_in[target] == tag)
            if seen_in[target] == tag:
                features[12] = np.log1p((t - reverse_time[target]) / DAY)
            _write_matches(features, lo, hi, bip, neighbors, outgoing,
                           tag, marked, strength, seen_out, seen_in)
    return out, last_activity


class StructuralIndex:
    def __init__(self, history, bipartite):
        self.h, self.bip = history, bipartite
        self.prefix = _prefix(history.offsets, history.outgoing)

    def extract(self, src, times, candidates):
        """返回 [查询数, 候选数, 18] 特征及 [查询数, 候选数] 最近活动时间。"""
        h = self.h
        return _batch(src, times, candidates, self.bip, h.offsets, h.neighbors,
                      h.times, h.outgoing, *self.prefix, len(FEATURES))
