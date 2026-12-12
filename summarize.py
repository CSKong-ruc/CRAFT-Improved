"""Collect finished CRAFT benchmark runs into a CSV."""

import argparse
import csv
import json
from pathlib import Path


PAPER_MRR = {"GoogleLocal": 0.6235, "YouTube": 0.5892, "Flickr": 0.6234, "ML-20M": 0.3591}
FIELDS = [
    "dataset", "seed", "best_epoch", "best_validation_mrr", "test_mrr", "paper_mrr",
    "train_seconds", "test_inference_seconds", "peak_gpu_memory_mib", "metrics_path",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    results = {}
    for path in sorted(args.run_root.glob("*/metrics.json"), key=lambda file: file.stat().st_mtime):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["smoke_test"]:
            continue
        dataset = result["config"]["dataset"]
        seed = result["config"]["seed"]
        numbers = {field: result[field] for field in FIELDS if field in result}
        results[dataset, seed] = dict(numbers, dataset=dataset, seed=seed,
                                     paper_mrr=PAPER_MRR[dataset], metrics_path=str(path))

    temp = args.output.with_suffix(".tmp.csv")
    with temp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, FIELDS)
        writer.writeheader()
        writer.writerows(results[key] for key in sorted(results))
    temp.replace(args.output)


if __name__ == "__main__":
    main()
