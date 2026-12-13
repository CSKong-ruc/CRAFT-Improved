"""构建时间索引和训练样本。每个随机种子单独训练结构分支，保留 CRAFT 权重。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jittor as jt
import numpy as np

import reproduce as base
from features import FEATURES, StructuralIndex
from ranker import TRAIN_EPOCHS, TRAIN_NEGATIVES, TRAIN_QUERY_SEED, fit, train_examples

TRAIN, VALIDATION, TEST = range(3)
CANDIDATE_COUNT = 1 + base.EVAL_NEGATIVES


class Data:
    """共享原版数据划分和节点编号。内部编号从 1 开始，0 用于填充。"""

    def __init__(self, name):
        self.name = name
        (
            self.src, self.dst, self.t, self.groups, node_count,
            self.shift, self.val_ns, self.test_ns,
        ) = base.load_data(Path("data"), name)
        self.bip = name in base.BIPARTITE
        self.history = base.TemporalIndex(self.src, self.dst, self.t, node_count)
        self.index = StructuralIndex(self.history, self.bip)

        # 二部图只允许物品作为候选。关注图中任一端的用户都可能成为目标。
        nodes = self.dst if self.bip else np.concatenate((self.src, self.dst))
        self.pool = np.unique(nodes)
        self.low = int(self.pool[0]) if self.bip else 1
        self.high = int(self.pool[-1]) if self.bip else node_count

    def candidates(self, part, positions, vseed):
        """把划分内的位置映射到全局行号，返回源节点、时间和正例在首列的候选。"""
        rows = self.groups[part][positions]
        sources, times, targets = self.src[rows], self.t[rows], self.dst[rows]
        stored_negatives = self.val_ns if part == VALIDATION else self.test_ns
        if stored_negatives is None:
            # 只有验证集允许按全局行号生成负例，抽取子集不会改变同一行的候选。
            if part != VALIDATION:
                raise ValueError("Missing official test negatives")
            negatives = base.validation_negatives(
                vseed, rows, self.pool, targets, self.history.other_positives(sources, times),
            )
        else:
            negatives = stored_negatives[positions].astype(np.int64) + self.shift

        if negatives.shape != (len(rows), base.EVAL_NEGATIVES):
            raise ValueError(f"Unexpected negative sample shape: {negatives.shape}")
        if negatives.min() < self.low or negatives.max() > self.high:
            raise ValueError("Negative destination outside the embedding vocabulary")
        candidates = np.column_stack((targets, negatives)).astype(np.int32)
        return sources, times, candidates


def options(description=__doc__):
    """训练与评测使用相同的数据集、目录和随机种子参数。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=list(base.PAPER_CONFIG), required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return parser


def _extract_training_features(data, count, train_negatives=TRAIN_NEGATIVES):
    # 先用四条记录触发 Numba 编译，避免把首次编译计入特征提取时间。
    warmup = data.groups[TRAIN][-4:]
    targets = data.dst[warmup].reshape(-1, 1).copy()
    data.index.extract(data.src[warmup], data.t[warmup], targets)

    start = perf_counter()
    features = train_examples(data, count, train_negatives=train_negatives)
    if features.shape != (count, 1 + train_negatives, len(FEATURES)):
        raise ValueError(f"Unexpected training feature shape: {features.shape}")
    return features, perf_counter() - start


def _train_seed(args, seed, features, feature_seconds):
    folder = args.root / f"{args.dataset}-seed{seed}"
    folder.mkdir(exist_ok=False, parents=True)
    with base.GpuMemory(True) as gpu:
        _, runtime, losses = fit(features, seed, folder / "head.pkl", args.epochs)

    metadata = {
        "dataset": args.dataset,
        "seed": seed,
        "train_count": len(features),
        "epochs": args.epochs,
        "query_seed": TRAIN_QUERY_SEED,
        "negatives": features.shape[1] - 1,
        "sampling_policy": "first_valid_of_32" if features.shape[1] == 2 else "all_32",
        "graph_features": FEATURES,
        "feature_seconds": feature_seconds,
        "head_seconds": runtime,
        "loss": losses,
        "peak_gpu_memory_mib": gpu.peak_mib,
        "jittor": jt.__version__,
    }
    (folder / "head.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(args.dataset, seed, "loss", losses[0], "->", losses[-1], "time", runtime, flush=True)


def main():
    parser = options()
    parser.add_argument("--train-count", type=int, default=65_536)
    parser.add_argument(
        "--train-negatives", type=int, choices=(1, TRAIN_NEGATIVES), default=TRAIN_NEGATIVES,
        help="每条训练查询使用的负例数，默认 32。验证和测试仍使用 100 个负例。",
    )
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    args = parser.parse_args()
    if args.train_count < 1 or args.epochs < 1:
        parser.error("Use a positive train-count and epochs")

    jt.flags.use_cuda = 1
    data = Data(args.dataset)
    print("Data ready", args.dataset, flush=True)
    features, seconds = _extract_training_features(data, args.train_count, args.train_negatives)
    print(f"Head training sample {features.shape}, extraction {seconds:.3f}s", flush=True)
    for seed in args.seeds:
        _train_seed(args, seed, features, seconds)


if __name__ == "__main__":
    main()
