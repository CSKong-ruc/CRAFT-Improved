"""加载已经选定的模型，支持单条查询、候选顺序检查和完整测试集复测。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jittor as jt
import numpy as np

from prepare import CANDIDATE_COUNT, TEST, VALIDATION, Data
from ranker import GraphHead
from scoring import CHUNK, backbone, craft_scores, fuse, head_scores, ranks, restore


class Predictor:
    """每次加载一个数据集、一个种子的权重和验证配置，预测时不重新选参。"""

    def __init__(self, dataset, seed=0, root=Path("improved/exp01")):
        self.seed = seed
        self.data = Data(dataset)
        key = f"{dataset}-seed{seed}"
        folder = Path(root) / key
        original = Path("runs") / key
        self.choice = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        config = json.loads((original / "metrics.json").read_text(encoding="utf-8"))["config"]
        self.model = backbone(self.data, config, original / "best.pkl")
        self.net = restore(GraphHead(), folder / "head.pkl")

    def score(self, src, times, candidates):
        """批量打分，输入使用内部编号。输出与候选矩阵同形，不要求正例在首列。"""
        with jt.no_grad():
            features, last_active = self.data.index.extract(src, times, candidates)
            structure = head_scores(self.net, features)
            variant = self.choice["decay"], self.choice["mix"]
            sequence = craft_scores(
                self.model, self.data, src, times, candidates, last_active, variant,
            )
            return fuse(sequence, structure, self.choice["alpha"])

    def query(self, src, time, candidates):
        """单条查询使用原始数据集编号，按调用方传入的候选顺序返回分数。"""
        data = self.data
        targets = np.asarray(candidates)
        if targets.shape != (CANDIDATE_COUNT,) or targets.dtype.kind not in "iu":
            raise ValueError(f"Expected {CANDIDATE_COUNT} integer destination IDs")
        if not isinstance(src, int) or not np.isfinite(time):
            raise ValueError("Expected an integer source ID and a finite timestamp")

        source = src + data.shift
        if not 1 <= source < len(data.history.offsets) - 1:
            raise ValueError("Source ID not in the graph")
        if data.bip and not np.any(data.src == source):
            raise ValueError("Not a source in this bipartite graph")
        if int(targets.min()) + data.shift < data.low or int(targets.max()) + data.shift > data.high:
            raise ValueError("Destination ID outside the embedding vocabulary")

        # 只在接口边界转换一次编号。后续两个分支共享相同的内部编号。
        targets = (targets.astype(np.int64) + data.shift).astype(np.int32)
        return self.score(
            np.array([source], dtype=np.int32),
            np.array([time], dtype=np.float64),
            targets[None, :],
        )[0]


def _check_permutation(predictor):
    """打乱候选列后，每个节点的分数应该保持不变。"""
    data = predictor.data
    sources, times, candidates = data.candidates(VALIDATION, np.array([0]), 24601)
    source = int(sources[0]) - data.shift
    targets = candidates[0] - data.shift
    order = np.random.default_rng(13).permutation(CANDIDATE_COUNT)
    original = predictor.query(source, times[0], targets.tolist())
    shuffled = predictor.query(source, times[0], targets[order].tolist())
    np.testing.assert_allclose(original[order], shuffled, rtol=1e-5, atol=1e-5)
    print(f"{CANDIDATE_COUNT} candidate scores verified under permutation")


def _replay_test(predictor):
    """沿用官方测试负例，仅在计算倒数排名时使用正例的位置。"""
    data = predictor.data
    positions = np.arange(len(data.groups[TEST]))
    rank_sum = 0.0
    timer = perf_counter()
    for start in range(0, len(positions), CHUNK):
        rows = positions[start:start + CHUNK]
        sources, times, candidates = data.candidates(TEST, rows, vseed=0)
        scores = predictor.score(sources, times, candidates)
        rank_sum += ranks(scores).sum()

    return {
        "dataset": data.name,
        "seed": predictor.seed,
        "count": len(positions),
        "mrr": rank_sum / len(positions),
        "seconds": perf_counter() - timer,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=Path("improved/exp01"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--query", type=Path, help="JSON with src, time, candidates in original dataset IDs")
    action.add_argument("--test", action="store_true", help="Full fixed test with saved hyperparameters")
    action.add_argument("--check", action="store_true", help="Check candidate order on a validation query")
    args = parser.parse_args()

    jt.flags.use_cuda = 1
    predictor = Predictor(args.dataset, args.seed, args.root)
    if args.check:
        _check_permutation(predictor)
    elif args.test:
        print(json.dumps(_replay_test(predictor)))
    else:
        query = json.loads(args.query.read_text(encoding="utf-8"))
        scores = predictor.query(**query)
        order = np.argsort(-scores, kind="stable")
        ranked = [{"dst": int(query["candidates"][i]), "score": float(scores[i])} for i in order]
        print(json.dumps(ranked))


if __name__ == "__main__":
    main()
