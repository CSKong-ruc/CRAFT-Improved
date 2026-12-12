"""Usage: python improved/summarize.py <runroot>"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


# 列表顺序决定 CSV 列顺序。超参数只写入明细，不跨种子求平均。
MRR = [
    "baseline_mrr", "original_mrr", "improved_mrr", "prior_mrr",
    "temporal_mrr", "residual_mrr", "validation_mrr",
]
RESOURCES = [
    "train_seconds", "extra_train_seconds", "total_train_seconds",
    "test_inference_seconds", "peak_gpu_memory_mib",
]
DELTAS = ["paired_delta", "delta_vs_original"]
DETAIL = ["dataset", "seed", *MRR, *DELTAS, "alpha", "decay", "mix", *RESOURCES, "test_count"]
SUMMARY_METRICS = [*MRR, *DELTAS, *RESOURCES, "test_count"]


def _add_run_metrics(row):
    """同一随机种子下，分别与本次重跑的基线和历史记录比较。"""
    improved = row["improved_mrr"]
    row["paired_delta"] = improved - row["baseline_mrr"]
    if row.get("original_mrr") is not None:
        row["delta_vs_original"] = improved - row["original_mrr"]

    # 任一阶段缺少耗时记录时，不能把它当作零秒。
    base_seconds = row.get("train_seconds")
    extra_seconds = row.get("extra_train_seconds")
    if base_seconds is not None and extra_seconds is not None:
        row["total_train_seconds"] = base_seconds + extra_seconds


def load_runs(root):
    """跳过冒烟测试，每个数据集和种子只保留最新的正式结果。"""
    # 按修改时间从旧到新读取。同一时间写入的文件按路径排序，保证结果可重复。
    paths = sorted(root.glob("*/metrics.json"), key=lambda p: (p.stat().st_mtime_ns, str(p)))
    latest_runs = {}
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        if row.get("smoke_test"):
            continue

        row["seed"] = int(row["seed"])
        key = (row["dataset"], row["seed"])
        if key in latest_runs:
            print(f"Duplicate {key}, using {path}", file=sys.stderr)
        _add_run_metrics(row)
        latest_runs[key] = row

    return [latest_runs[key] for key in sorted(latest_runs)]


def summarize(dataset, rows):
    """按指标忽略缺失值。有效种子不足两个时，样本标准差留空。"""
    result = {"dataset": dataset, "n_seeds": len(rows)}
    for field in SUMMARY_METRICS:
        values = [row[field] for row in rows if row.get(field) is not None]
        result[f"{field}_mean"] = statistics.mean(values) if values else None
        result[f"{field}_std"] = statistics.stdev(values) if len(values) > 1 else None
    return result


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(summary):
    print(
        f"{'dataset':<18} {'seeds':>5} {'baseline_mrr':>13} {'improved_mrr':>13} "
        f"{'paired_delta':>13} {'delta_std':>11}"
    )
    for row in summary:
        delta_std = row["paired_delta_std"]
        std_label = "-" if delta_std is None else f"{delta_std:.6f}"
        print(
            f"{row['dataset']:<18} {row['n_seeds']:>5} {row['baseline_mrr_mean']:>13.6f} "
            f"{row['improved_mrr_mean']:>13.6f} {row['paired_delta_mean']:>+13.6f} {std_label:>11}"
        )
    print("paired_delta = improved_mrr - baseline_mrr (same seed). Sample std is blank for n < 2.")


def main(root):
    runs = load_runs(root)
    if not runs:
        raise SystemExit(f"No non-smoke runs found in {root}/*/metrics.json")

    runs_by_dataset = {}
    for run in runs:
        runs_by_dataset.setdefault(run["dataset"], []).append(run)
    summary = [summarize(dataset, rows) for dataset, rows in runs_by_dataset.items()]

    write_csv(root / "detail.csv", DETAIL, runs)
    write_csv(root / "summary.csv", list(summary[0]), summary)
    _print_summary(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runroot", type=Path)
    main(parser.parse_args().runroot)
