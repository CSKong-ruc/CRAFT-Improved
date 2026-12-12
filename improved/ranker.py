"""An auxiliary listwise scorer trained exclusively on the official training split."""
from time import perf_counter
import numpy as np
import jittor as jt
from jittor import nn

from features import FEATURES


class GraphHead(nn.Module):
    def __init__(self):
        self.layers = nn.Sequential(nn.Linear(len(FEATURES), 48), nn.ReLU(),
                                    nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))

    def execute(self, x):
        return self.layers(x.reshape(-1, len(FEATURES))).reshape(x.shape[0], x.shape[1])


def train_examples(data, count, seed=1917):
    """Deterministic shared queries, not using CRAFT in-sample predictions as features."""
    rng = np.random.default_rng(seed)
    tr = data.groups[0]
    # Use the later half so the prefix graphs resemble a mature graph at evaluation.
    pool = np.unique(data.dst[tr] if data.bip else np.concatenate([data.src[tr], data.dst[tr]]))
    rows = np.sort(rng.choice(tr[len(tr)//2:], count, replace=False))
    src, times = data.src[rows], data.t[rows]
    c = rng.choice(pool, (count, 33))
    c[:, 0] = data.dst[rows]
    # Exclude positives at the same timestamp only when producing training labels.
    # This information is never passed to the graph feature extractor.
    neg = c[:, 1:]
    while (bad := (neg == c[:, :1])).any():
        neg[bad] = rng.choice(pool, int(bad.sum()))
    for i, pos in data.history.other_positives(src, times):
        if len(pos) <= 1:
            continue
        while (bad := np.isin(neg[i], pos)).any():
            neg[i, bad] = rng.choice(pool, int(bad.sum()))
    x, _ = data.index.extract(src, times, c)
    if not np.isfinite(x).all():
        raise RuntimeError("Non-finite training features")
    return x


def fit(x, seed, path, epochs=12):
    jt.sync_all()
    start = perf_counter()
    np.random.seed(seed)
    jt.set_global_seed(seed)
    rng = np.random.default_rng(seed)
    net = GraphHead()
    opt = nn.Adam(net.parameters(), lr=0.003)
    net.train()
    curve = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        loss_sum = 0.
        for i in range(0, len(x), 512):
            batch = x[order[i:i+512]]
            z = net(jt.array(batch))
            # Listwise softmax CE, positive at column zero for the loss only.
            centered = z - z.max(dim=1, keepdims=True).stop_grad()
            loss = (jt.log(jt.exp(centered).sum(dim=1)) - centered[:, 0]).mean()
            opt.step(loss)
            loss_sum += loss.item() * len(batch)
        curve.append(float(loss_sum / len(x)))
        if not np.isfinite(curve[-1]):
            raise RuntimeError("Non-finite training loss")
    jt.sync_all()
    seconds = perf_counter() - start
    jt.save(net.state_dict(), str(path))
    net.eval()
    return net, seconds, curve
