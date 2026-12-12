"""在训练集上独立训练结构打分网络，供推理时与 CRAFT 分数融合。"""

from time import perf_counter

import numpy as np
import jittor as jt
from jittor import nn

from features import FEATURES

TRAIN_QUERY_SEED = 1917
TRAIN_NEGATIVES = 32
TRAIN_EPOCHS = 12
TRAIN_BATCH_SIZE = 512
LEARNING_RATE = 0.003


class GraphHead(nn.Module):
    """对每个候选的结构特征应用同一套 MLP，输出未归一化的分数。"""

    def __init__(self):
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURES), 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def execute(self, x):
        """输入 [批量, 候选数, 特征数]，输出 [批量, 候选数]。"""
        candidate_features = x.reshape(-1, len(FEATURES))
        return self.layers(candidate_features).reshape(x.shape[0], x.shape[1])


def _candidate_pool(data, train_rows):
    """二部图只抽目标节点，关注图允许训练集中出现过的全部节点。"""
    destinations = data.dst[train_rows]
    if data.bip:
        return np.unique(destinations)
    return np.unique(np.concatenate([data.src[train_rows], destinations]))


def _sample_candidates(rng, pool, targets, other_positives):
    """将正例放在第 0 列，其余列有放回抽样，排除同源同时刻的所有正例。"""
    # 先抽满所有列再覆盖第 0 列，保持与已完成实验相同的随机数消耗顺序。
    candidates = rng.choice(pool, (len(targets), 1 + TRAIN_NEGATIVES))
    candidates[:, 0] = targets
    negatives = candidates[:, 1:]  # 视图，替换结果会写回 candidates。

    # 先批量排除目标本身，再逐行处理同一时刻存在多个正例的情况。
    while (invalid := negatives == candidates[:, :1]).any():
        negatives[invalid] = rng.choice(pool, int(invalid.sum()))
    for row, positives in other_positives:
        if len(positives) <= 1:
            continue
        while (invalid := np.isin(negatives[row], positives)).any():
            negatives[row, invalid] = rng.choice(pool, int(invalid.sum()))
    return candidates


def train_examples(data, count, seed=TRAIN_QUERY_SEED):
    """固定训练查询和候选，便于不同模型种子复用同一批样本。"""
    rng = np.random.default_rng(seed)
    train_rows = data.groups[0]
    pool = _candidate_pool(data, train_rows)

    # 从训练段后半段抽取查询，让源节点拥有较长的可用历史。
    later_rows = train_rows[len(train_rows) // 2:]
    rows = np.sort(rng.choice(later_rows, count, replace=False))
    sources, times = data.src[rows], data.t[rows]

    # 同时刻的标签仅用于过滤负例。结构特征只读取查询时间之前的交互。
    other_positives = data.history.other_positives(sources, times)
    candidates = _sample_candidates(rng, pool, data.dst[rows], other_positives)
    features, _ = data.index.extract(sources, times, candidates)
    if not np.isfinite(features).all():
        raise RuntimeError("Non-finite training features")
    return features


def _listwise_loss(scores):
    """对每行候选计算交叉熵，真实目标在第 0 列，列号不作为网络输入。"""
    # 每行先减去最大值，避免指数溢出，同时保持 softmax 概率不变。
    centered = scores - scores.max(dim=1, keepdims=True).stop_grad()
    log_normalizer = jt.log(jt.exp(centered).sum(dim=1))
    return (log_normalizer - centered[:, 0]).mean()


def _train_epoch(network, optimizer, features, rng):
    """按查询打乱顺序，返回按样本数加权的平均损失。"""
    order = rng.permutation(len(features))
    loss_sum = 0.0
    for start in range(0, len(features), TRAIN_BATCH_SIZE):
        batch = features[order[start:start + TRAIN_BATCH_SIZE]]
        scores = network(jt.array(batch))
        loss = _listwise_loss(scores)
        optimizer.step(loss)
        loss_sum += loss.item() * len(batch)
    return float(loss_sum / len(features))


def fit(x, seed, path, epochs=TRAIN_EPOCHS):
    """训练并保存结构网络，返回推理模式的模型、训练秒数和各轮损失。"""
    jt.sync_all()
    start = perf_counter()
    np.random.seed(seed)
    jt.set_global_seed(seed)
    rng = np.random.default_rng(seed)

    network = GraphHead()
    optimizer = nn.Adam(network.parameters(), lr=LEARNING_RATE)
    network.train()
    losses = []
    for _ in range(epochs):
        mean_loss = _train_epoch(network, optimizer, x, rng)
        if not np.isfinite(mean_loss):
            raise RuntimeError("Non-finite training loss")
        losses.append(mean_loss)

    # 等待 GPU 完成后停止计时，训练时间不含保存权重的耗时。
    jt.sync_all()
    seconds = perf_counter() - start
    jt.save(network.state_dict(), str(path))
    network.eval()
    return network, seconds, losses
