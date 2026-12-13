"""先用验证集选参并保存配置，再在相同测试候选上比较五种方法。"""

import json
from pathlib import Path
from time import perf_counter

import jittor as jt
import numpy as np

import reproduce as base
from prepare import CANDIDATE_COUNT, TEST, VALIDATION, Data, options
from ranker import GraphHead
from scoring import CHUNK, backbone, craft_scores, fuse, head_scores, ranks, restore

# 已保存的配置按下标引用这里的行和列。首行是原版时序，首列关闭结构分支。
VARIANTS = [(0.0, False), (0.25, False), (0.0, True), (0.25, True)]  # (衰减, 混合采样)
ALPHAS = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
VALIDATION_ROW_SEED = 25843
REPLAY_TOLERANCE = 1e-5


def _validation_positions(size, count):
    """不同的模型种子共用同一组验证行，保留原始时间顺序。"""
    if 0 < count < size:
        rng = np.random.default_rng(VALIDATION_ROW_SEED)
        return np.sort(rng.choice(size, count, replace=False))
    return np.arange(size)


def _select_settings(grid, count):
    """全表、首行、首列分别决定联合模型、仅加结构、仅改时序的设置。"""
    row, column = map(int, np.unravel_index(grid.argmax(), grid.shape))
    decay, mix = VARIANTS[row]
    return {
        "validation_count": count,
        "row_seed": VALIDATION_ROW_SEED,
        "validation_mrr": float(grid[row, column]),
        "validation_grid": grid.tolist(),
        "variants": VARIANTS,
        "alphas": ALPHAS,
        "chosen": row,
        "decay": decay,
        "mix": mix,
        "alpha": ALPHAS[column],
        "residual_alpha": ALPHAS[int(grid[0].argmax())],
        "temporal_choice": int(grid[:, 0].argmax()),
    }


def tune(data, model, net, seed, count):
    """在相同的验证候选上计算每种配置的 MRR。seed 只用于生成验证负例。"""
    positions = _validation_positions(len(data.groups[VALIDATION]), count)
    rank_sums = np.zeros((len(VARIANTS), len(ALPHAS)), dtype=np.float64)
    for start in range(0, len(positions), CHUNK):
        rows = positions[start:start + CHUNK]
        sources, times, candidates = data.candidates(VALIDATION, rows, seed)
        features, last_active = data.index.extract(sources, times, candidates)
        structure = head_scores(net, features)

        # 每块只算一次结构分数。每组时序分数可复用于全部融合权重。
        for row, variant in enumerate(VARIANTS):
            sequence = craft_scores(model, data, sources, times, candidates, last_active, variant)
            for column, alpha in enumerate(ALPHAS):
                rank_sums[row, column] += ranks(fuse(sequence, structure, alpha)).sum()

    return _select_settings(rank_sums / len(positions), len(positions))


def _control_ranks(sequence_scores, structure, config):
    """对照组沿用验证集选定的参数，与联合模型逐行配对。"""
    baseline = sequence_scores[0]
    temporal = sequence_scores[config["temporal_choice"]]
    return {
        "baseline": ranks(baseline),
        "prior": ranks(structure),
        "temporal": ranks(temporal),
        "residual": ranks(fuse(baseline, structure, config["residual_alpha"])),
    }


def test(data, model, net, seed, config, limit):
    """测试阶段只读配置。计时包括候选读取、图查询、两路打分和排名。"""
    positions = np.arange(len(data.groups[TEST]))
    if limit:
        positions = positions[:limit]
    selected = config["chosen"]
    rank_sums = dict.fromkeys(["baseline", "prior", "temporal", "residual", "improved"], 0.0)
    elapsed = squared_diff = 0.0
    wins = losses = 0
    jt.sync_all()

    for start in range(0, len(positions), CHUNK):
        timer = perf_counter()
        rows = positions[start:start + CHUNK]
        sources, times, candidates = data.candidates(TEST, rows, seed)
        features, last_active = data.index.extract(sources, times, candidates)
        structure = head_scores(net, features)
        sequence = craft_scores(model, data, sources, times, candidates, last_active, VARIANTS[selected])
        improved = ranks(fuse(sequence, structure, config["alpha"]))
        jt.sync_all()
        elapsed += perf_counter() - timer

        # 对照组不计入推理耗时。只补算尚未用过的时序设置。
        sequences = {selected: sequence}
        for variant_id in {0, config["temporal_choice"]}:
            if variant_id not in sequences:
                sequences[variant_id] = craft_scores(
                    model, data, sources, times, candidates, last_active, VARIANTS[variant_id],
                )
        controls = _control_ranks(sequences, structure, config)
        for name, values in controls.items():
            rank_sums[name] += values.sum()
        rank_sums["improved"] += improved.sum()

        difference = improved - controls["baseline"]
        squared_diff += np.square(difference).sum()
        wins += np.count_nonzero(difference > 0)
        losses += np.count_nonzero(difference < 0)
        if start % (CHUNK * 25) == 0:
            print(f"test {start + len(rows)}/{len(positions)}", flush=True)

    count = len(positions)
    return {
        **{f"{name}_mrr": float(total / count) for name, total in rank_sums.items()},
        "test_count": count,
        "test_inference_seconds": elapsed,
        "rank_improved": int(wins),
        "rank_worse": int(losses),
        "paired_squared_diff_sum": float(squared_diff),
    }


def run(args, data, seed):
    key = f"{args.dataset}-seed{seed}"
    folder = args.root / key
    original = Path("runs") / key
    baseline = json.loads((original / "metrics.json").read_text(encoding="utf-8"))
    head = json.loads((folder / "head.json").read_text(encoding="utf-8"))
    cfg = baseline["config"]
    if baseline["smoke_test"] or cfg["dataset"] != data.name or cfg["seed"] != seed:
        raise ValueError("Wrong baseline or incomplete splits")

    smoke = bool(args.limit_test)
    result_path = folder / ("smoke.json" if smoke else "metrics.json")
    choice_path = folder / ("smoke_selection.json" if smoke else "selection.json")
    if result_path.exists():
        raise FileExistsError(result_path)

    np.random.seed(seed)
    jt.set_global_seed(seed)
    negative_seed = cfg["validation_negative_seed"]
    with base.GpuMemory(True) as gpu, jt.no_grad():
        model = backbone(data, cfg, original / "best.pkl")
        net = restore(GraphHead(), folder / "head.pkl")
        start = perf_counter()
        choice = tune(data, model, net, negative_seed, args.val_count)
        choice["selection_seconds"] = perf_counter() - start

        # 先落盘固定参数，测试集不能参与模型选择。
        choice_path.write_text(json.dumps(choice, indent=2), encoding="utf-8")
        print(key, "locked", choice, flush=True)
        scores = test(data, model, net, negative_seed, choice, args.limit_test)

    replay_difference = abs(scores["baseline_mrr"] - baseline["test_mrr"])
    if not smoke and replay_difference > REPLAY_TOLERANCE:
        raise RuntimeError(f"Base replay differs: {scores['baseline_mrr']} vs {baseline['test_mrr']}")

    result = {
        "dataset": data.name,
        "seed": seed,
        "smoke_test": smoke,
        "original_mrr": baseline["test_mrr"],
        "train_seconds": baseline["train_seconds"],
        "extra_train_seconds": head["feature_seconds"] + head["head_seconds"],
        "peak_gpu_memory_mib": max(
            gpu.peak_mib or 0, head["peak_gpu_memory_mib"] or 0, baseline["peak_gpu_memory_mib"] or 0,
        ),
        "eval_peak_mib": gpu.peak_mib,
        "base_metrics": str(original / "metrics.json"),
        "candidate_count": CANDIDATE_COUNT,
        "train_negatives": head["negatives"],
        "jittor": jt.__version__,
        **choice,
        **scores,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(key, scores, "replay_difference", replay_difference, flush=True)


def main():
    parser = options(__doc__)
    parser.add_argument("--val-count", type=int, default=16_384, help="0 for all validation rows")
    parser.add_argument("--limit-test", type=int, default=0, help="Nonzero only for smoke tests")
    args = parser.parse_args()
    if min(args.limit_test, args.val_count) < 0:
        parser.error("Counts must be nonnegative")
    jt.flags.use_cuda = 1
    data = Data(args.dataset)
    for seed in args.seeds:
        run(args, data, seed)


if __name__ == "__main__":
    main()
