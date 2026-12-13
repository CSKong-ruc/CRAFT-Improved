"""配对比较结构分支训练时每条查询用 32 个或 1 个负例的完整实验。"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def read_runs(root, negatives):
    """同时检查训练配置和测试记录，避免将冒烟测试或其他训练策略混入结果。"""
    runs = {}
    for path in sorted(root.glob("*/metrics.json")):
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        head = json.loads(path.with_name("head.json").read_text(encoding="utf-8-sig"))
        key = result["dataset"], result["seed"]
        if key in runs or key != (head["dataset"], head["seed"]):
            raise ValueError(f"Repeated or mismatched run: {path}")
        if head["negatives"] != negatives or result.get("train_negatives", negatives) != negatives:
            raise ValueError(f"Expected {negatives} training negatives: {path}")
        if result["smoke_test"] or result["candidate_count"] != 101:
            raise ValueError(f"Expected a full 101-candidate test: {path}")
        runs[key] = (head, result)
    if not runs:
        raise ValueError(f"No results under {root}")
    return runs


def compare_pair(key, full, pair):
    """对照同一数据集、同一模型种子。所有差值均是单负例组减去参照组。"""
    full_head, many = full
    pair_head, one = pair
    for field in ("train_count", "epochs", "query_seed", "graph_features"):
        if full_head[field] != pair_head[field]:
            raise ValueError(f"{key}: different training setting {field}")
    for field in ("test_count", "validation_count", "row_seed", "variants", "alphas"):
        if many[field] != one[field]:
            raise ValueError(f"{key}: different evaluation setting {field}")

    # 关闭结构分支时，两组应重放相同的时序预测。
    for field in ("original_mrr", "baseline_mrr", "temporal_mrr"):
        if not math.isclose(many[field], one[field], abs_tol=1e-5):
            raise ValueError(f"{key}: failed replay of {field}")
    row = {
        "dataset": key[0], "seed": key[1], "test_count": one["test_count"],
        "baseline_mrr": one["baseline_mrr"],
        "mrr_1": one["improved_mrr"], "mrr_32": many["improved_mrr"],
        "delta_1_vs_base": one["improved_mrr"] - one["baseline_mrr"],
        "delta_1_vs_32": one["improved_mrr"] - many["improved_mrr"],
    }
    for field in ("prior_mrr", "residual_mrr", "validation_mrr", "alpha", "decay", "mix",
                  "extra_train_seconds", "test_inference_seconds", "peak_gpu_memory_mib"):
        row[f"{field}_1"] = one[field]
        row[f"{field}_32"] = many[field]
    return row


def compare(root_32, root_1):
    full = read_runs(root_32, 32)
    pairs = read_runs(root_1, 1)
    if full.keys() != pairs.keys():
        raise ValueError(f"Unpaired runs: {sorted(full.keys() ^ pairs.keys())}")
    return [compare_pair(key, full[key], pairs[key]) for key in sorted(full)]


def print_means(rows):
    fields = ("baseline_mrr", "mrr_1", "mrr_32", "delta_1_vs_base", "delta_1_vs_32")
    print(f"{'dataset':<16}", *(f"{field:>16}" for field in fields))
    averages = []
    for name in sorted({row["dataset"] for row in rows}):
        group = [row for row in rows if row["dataset"] == name]
        values = [mean(row[field] for row in group) for field in fields]
        averages.append(values)
        print(f"{name:<16}", *(f"{v:16.6f}" for v in values))
    print(f"{'macro':<16}", *(f"{mean(col):16.6f}" for col in zip(*averages)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_32", type=Path)
    parser.add_argument("root_1", type=Path)
    parser.add_argument("--csv", type=Path, help="可选的逐种子对照表输出路径")
    args = parser.parse_args()
    rows = compare(args.root_32, args.root_1)
    print_means(rows)
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
