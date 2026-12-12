"""评测和单条预测共用的打分逻辑。两路分数都按输入候选的顺序返回。"""

import jittor as jt
import numpy as np

import reproduce as base
from temporal import TemporalCRAFT, source_history

# CPU 分块限制结构特征的内存占用，两个网络根据各自显存需求分批前向。
CHUNK = 4096
BATCH = 128
HEAD_BATCH = 512


def restore(net, path):
    """加载前检查参数名和形状，避免把不匹配的权重部分载入模型。"""
    state = jt.load(str(path))
    expected = net.state_dict()
    if state.keys() != expected.keys():
        raise ValueError(f"Incompatible model keys: {path}")
    for name, parameter in expected.items():
        if tuple(state[name].shape) != tuple(parameter.shape):
            raise ValueError(f"Incompatible shape for {name}: {path}")
    net.load_state_dict(state)
    net.eval()
    return net


def backbone(data, cfg, checkpoint):
    """按基线训练时的配置恢复 CRAFT，只在推理时调整采样和注意力。"""
    model = TemporalCRAFT(
        n_layers=cfg["layers"],
        n_heads=2,
        hidden_size=cfg["embedding_size"],
        max_seq_length=cfg["neighbors"],
        n_nodes=data.high - data.low + 1,
        hidden_dropout_prob=cfg["hidden_dropout"],
        attn_dropout_prob=cfg["attention_dropout"],
        emb_dropout_prob=cfg["embedding_dropout"],
        hidden_act="gelu",
        layer_norm_eps=1e-12,
        initializer_range=0.02,
        loss_type="BPR",
        use_pos=True,
        input_cat_time_intervals=False,
        output_cat_time_intervals=True,
        output_cat_repeat_times=False,
        num_output_layer=2,
        skip_connection=False,
    )
    model.set_min_idx(int(data.src.min()), data.low)
    return restore(model, checkpoint)


def _score_sequence_batch(model, neighbors, timestamps, times, candidates, last_active):
    """原版 predict 把首列和其余列分开返回，按输入顺序拼回一张分数表。"""
    lengths = np.count_nonzero(neighbors, axis=1)
    first, rest = model.predict(
        src_neighb_seq=jt.array(neighbors, dtype="int32"),
        src_neighb_seq_len=jt.array(lengths, dtype="int32"),
        src_neighb_interact_times=jt.array(timestamps, dtype="float64"),
        cur_pred_times=jt.array(times, dtype="float64"),
        test_dst=jt.array(candidates, dtype="int32"),
        dst_last_update_times=jt.array(last_active, dtype="float64"),
    )
    remaining_columns = candidates.shape[1] - 1
    return jt.concat((first.reshape(-1, 1), rest.reshape(-1, remaining_columns)), dim=1).numpy()


def craft_scores(model, data, src, t, c, last, variant):
    """返回序列分数。t 是查询时间，c 是候选矩阵，last 为各候选最近活跃时间。"""
    model.decay, mix = variant
    neighbors, timestamps = source_history(data.history, src, t, model.max_seq_length, mix=mix)
    if np.any((neighbors != 0) & (timestamps >= t[:, None])):
        raise AssertionError("Invalid temporal prefix")

    batches = []
    for start in range(0, len(c), BATCH):
        rows = slice(start, start + BATCH)
        scores = _score_sequence_batch(
            model, neighbors[rows], timestamps[rows], t[rows], c[rows], last[rows],
        )
        batches.append(scores)
    return np.vstack(batches)


def head_scores(net, x):
    """同一网络独立处理每个候选。列号不作为特征输入。"""
    return np.vstack([
        net(jt.array(x[start:start + HEAD_BATCH])).numpy()
        for start in range(0, len(x), HEAD_BATCH)
    ])


def fuse(sequence_scores, structure_scores, alpha):
    """两路使用同一候选顺序。alpha 调整原始分数的相对尺度，可以大于 1。"""
    return sequence_scores + alpha * structure_scores


def ranks(scores):
    """仅用于有标签的评测行，首列为正例。返回逐行的倒数排名。"""
    return base.reciprocal_ranks(scores[:, 0], scores[:, 1:])
