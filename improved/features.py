"""Strict-prefix graph statistics. Numba accelerates CPU indexing only; learned scores use Jittor."""
import numpy as np
from numba import njit

FEATURES = (
    "in_degree", "out_degree", "recent_in_7d", "recent_in_90d",
    "last_in_days", "last_active_days", "age_days", "recent_fraction",
    "src_degree", "src_gap_days", "seen_out", "seen_reverse", "reverse_days",
    "shared", "shared_weight", "strongest", "shared_in", "shared_out",
)
DAY = 86400.0


@njit(cache=True)
def _left(stamps, lo, hi, t):
    while lo < hi:
        mid = (lo + hi) // 2
        if stamps[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _prefix(offsets, outgoing):
    # One extra zero is not needed: counts at position i INCLUDE entry i.
    count = np.zeros(outgoing.size, np.int32)
    last = np.empty(outgoing.size, np.int64)
    for v in range(offsets.size - 1):
        k, idx = 0, -1
        for j in range(offsets[v], offsets[v+1]):
            if not outgoing[j]:
                k += 1
                idx = j
            count[j], last[j] = k, idx
    return count, last


@njit(cache=True)
def _batch(src, times, cand, bip, offsets, ids, ts, outgoing, indegree, last_in, nfeat):
    # A row stamp avoids clearing O(number of nodes) scratch memory for every query.
    n = len(offsets)
    seen_out, seen_in = np.zeros(n, np.int32), np.zeros(n, np.int32)
    reverse = np.empty(n, np.float64)
    stamp = np.zeros(n, np.int32)
    strength = np.zeros(n, np.float32)
    out = np.zeros((len(src), cand.shape[1], nfeat), dtype=np.float32)
    last_activity = np.full(cand.shape, -100000.0, dtype=np.float64)
    for i in range(len(src)):
        tag = i + 1
        u, t = src[i], times[i]
        a = offsets[u]
        b = _left(ts, a, offsets[u+1], t)
        src_gap = np.log1p((t - ts[b-1])/DAY) if b > a else 0.
        for j in range(a, b):
            v = ids[j]
            if outgoing[j]:
                seen_out[v] = tag
            else:
                seen_in[v] = tag
                reverse[v] = ts[j]

        # Social: u--x--v. Bipartite: u--item--other user--v.
        # Limit the cost for hubs. All histories end strictly before the query.
        limit = 24 if bip else 384
        for j in range(max(a, b-limit), b):
            x = ids[j]
            lo = offsets[x]
            hi = _left(ts, lo, offsets[x+1], t)
            weight = 1. / np.log(2. + hi-lo)
            if bip:
                for k in range(max(lo, hi-96), hi):
                    w = ids[k]
                    if w == u:
                        continue
                    if stamp[w] != tag:
                        stamp[w], strength[w] = tag, 0.
                    strength[w] += weight
            elif x != u:
                stamp[x], strength[x] = tag, weight

        for col in range(cand.shape[1]):
            v = cand[i, col]
            f = out[i, col]
            lo = offsets[v]
            hi = _left(ts, lo, offsets[v+1], t)
            cnt = indegree[hi-1] if hi > lo else 0
            f[0], f[1] = np.log1p(cnt), np.log1p(hi-lo-cnt)
            if hi > lo:
                last_activity[i, col] = ts[hi-1]
                f[5] = np.log1p((t-ts[hi-1])/DAY)
                f[6] = np.log1p((t-ts[lo])/DAY)
            if cnt > 0:
                cut7 = _left(ts, lo, hi, t-7*DAY)
                cut90 = _left(ts, lo, cut7, t-90*DAY)
                c7 = cnt - (indegree[cut7-1] if cut7 > lo else 0)
                c90 = cnt - (indegree[cut90-1] if cut90 > lo else 0)
                f[2], f[3] = np.log1p(c7), np.log1p(c90)
                f[4] = np.log1p((t-ts[last_in[hi-1]])/DAY)
                f[7] = c90 / cnt
            f[8], f[9] = np.log1p(b-a), src_gap
            f[10], f[11] = int(seen_out[v] == tag), int(seen_in[v] == tag)
            if seen_in[v] == tag:
                f[12] = np.log1p((t-reverse[v])/DAY)
            shared, s, best, forward, backward = 0, 0., 0., 0, 0
            for k in range(max(lo, hi-128), hi):
                x = ids[k]
                if stamp[x] == tag:
                    shared += 1
                    s += strength[x]
                    best = max(best, strength[x])
                    if not bip:
                        forward += int(seen_out[x] == tag and not outgoing[k])
                        backward += int(seen_in[x] == tag and outgoing[k])
            f[13], f[14], f[15] = np.log1p(shared), np.log1p(s), np.log1p(best)
            f[16], f[17] = np.log1p(forward), np.log1p(backward)
    return out, last_activity


class StructuralIndex:
    def __init__(self, history, bipartite):
        self.h, self.bip = history, bipartite
        self.prefix = _prefix(history.offsets, history.outgoing)

    def extract(self, src, times, candidates):
        h = self.h
        return _batch(src, times, candidates, self.bip, h.offsets, h.neighbors,
                      h.times, h.outgoing, *self.prefix, len(FEATURES))
