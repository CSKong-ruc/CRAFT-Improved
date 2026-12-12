"""Usage: python improved/summarize.py <runroot>"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


MRR = "baseline_mrr original_mrr improved_mrr prior_mrr temporal_mrr residual_mrr validation_mrr".split()
RESOURCES = "train_seconds extra_train_seconds total_train_seconds test_inference_seconds peak_gpu_memory_mib".split()
DELTAS = ["paired_delta", "delta_vs_original"]
DETAIL = ["dataset", "seed", *MRR, *DELTAS, "alpha", "decay", "mix", *RESOURCES, "test_count"]


def load_runs(root):
    # Keep the most recently written non-smoke run for each dataset and seed.
    runs = {}
    for path in sorted(root.glob("*/metrics.json"), key=lambda p: (p.stat().st_mtime_ns, str(p))):
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        if row.get("smoke_test"):
            continue
        row["seed"] = int(row["seed"])
        key = row["dataset"], row["seed"]
        if key in runs:
            print(f"Duplicate {key}, using {path}", file=sys.stderr)
        row["paired_delta"] = row["improved_mrr"] - row["baseline_mrr"]
        if row.get("original_mrr") is not None:
            row["delta_vs_original"] = row["improved_mrr"] - row["original_mrr"]
        if row.get("train_seconds") is not None and row.get("extra_train_seconds") is not None:
            row["total_train_seconds"] = row["train_seconds"] + row["extra_train_seconds"]
        runs[key] = row
    return [runs[key] for key in sorted(runs)]


def summarize(dataset, rows):
    result = {"dataset": dataset, "n_seeds": len(rows)}
    for field in MRR + DELTAS + RESOURCES + ["test_count"]:
        values = [row[field] for row in rows if row.get(field) is not None]
        result[field + "_mean"] = statistics.mean(values) if values else None
        result[field + "_std"] = statistics.stdev(values) if len(values) > 1 else None
    return result


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    rows = load_runs(root)
    if not rows:
        raise SystemExit(f"No non-smoke runs found in {root}/*/metrics.json")
    groups = {}
    for row in rows:
        groups.setdefault(row["dataset"], []).append(row)
    summary = [summarize(dataset, group) for dataset, group in groups.items()]
    write_csv(root / "detail.csv", DETAIL, rows)
    write_csv(root / "summary.csv", list(summary[0]), summary)

    print(f"{'dataset':<18} {'seeds':>5} {'baseline_mrr':>13} {'improved_mrr':>13} {'paired_delta':>13} {'delta_std':>11}")
    for row in summary:
        std = row["paired_delta_std"]
        spread = "-" if std is None else f"{std:.6f}"
        print(f"{row['dataset']:<18} {row['n_seeds']:>5} {row['baseline_mrr_mean']:>13.6f} "
              f"{row['improved_mrr_mean']:>13.6f} {row['paired_delta_mean']:>+13.6f} {spread:>11}")
    print("paired_delta = improved_mrr - baseline_mrr (same seed). Sample std is blank for n < 2.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runroot", type=Path)
    main(parser.parse_args().runroot)
