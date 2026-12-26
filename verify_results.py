"""Verify archived CRAFT scores without downloading data or changing the checkout."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
NAMES = ("GoogleLocal", "ML-20M", "YouTube", "Flickr")


def check(ok, context):
    if not ok:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(x, y, context):
    check(math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12), context)


def verify_inputs():
    imp = ROOT / "improved"
    base = {(r["dataset"], int(r["seed"])): r for r in rows(ROOT / "baseline-results.csv")}
    pairs = {(r["dataset"], int(r["seed"])): r for r in rows(imp / "exp02-neg1/comparison.csv")}
    for name in NAMES:
        graph = read(imp / "graph_only" / (name + ".json"))
        check(len(graph["features"]) == 18 and len(graph["mrr"]) == 19, name)
        for seed in range(3):
            key = f"{name}-seed{seed}"
            lock = read(imp / "sensitivity/locks" / (key + ".json"))
            profile = read(imp / "course_full/measurements" / (key + ".json"))
            check(graph["sha256"] == profile["query_fingerprint"], key + " test candidates")
            check(graph["n"] == profile["count"], key + " test size")
            check(graph["weights"][seed] == lock["weights"]["32"], key + " graph weights")
            close(graph["mrr"][0][seed], pairs[name, seed]["prior_mrr_32"], key + " graph score")
            close(base[name, seed]["test_mrr"], profile["results"]["Baseline"]["test_mrr"], key)
            for label, folder in [("32", "exp01"), ("1", "exp02-neg1")]:
                path = imp / folder / key / "head.pkl"
                check(hashlib.sha256(path.read_bytes()).hexdigest() == lock["weights"][label], str(path))
                config = read(path.with_name("head.json"))
                check(config["negatives"] == int(label) and config["graph_features"] == graph["features"], key)
            replay = read(imp / "training_curves" / f"4-{name}-{seed}.json")
            check(replay["validation_sha256"] == lock["validation_fingerprint"], key + " validation rows")
    print("Verified candidate fingerprints, 24 heads and 12 paired test runs.")


def rebuild():
    """Regenerate tables in isolation. Avoid comparing OS-specific line endings."""
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        src, dst = ROOT / "improved", work / "improved"
        for folder in ("course_full", "graph_only", "training_curves", "sensitivity", "exp01", "exp02-neg1"):
            for file in (src / folder).rglob("*"):
                if file.suffix in (".py", ".json", ".pkl"):
                    copy = dst / file.relative_to(src)
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, copy)
        for script, *extra in [
            ("course_full/report.py",), ("course_full/export_data.py",),
            ("course_full/plots.py",), ("course_full/ablation_figure.py",),
            ("course_full/web_report.py",), ("graph_only/analysis.py",),
            ("training_curves/stats.py", "4"), ("training_curves/draw.py",)
        ]:
            subprocess.run([sys.executable, "-X", "utf8", "-B", str(dst / script), *extra],
                           cwd=work, check=True, stdout=subprocess.DEVNULL)
        for folder in ("course_full", "graph_only", "training_curves"):
            for file in sorted((src / folder).glob("*.csv")):
                copy = dst / file.relative_to(src)
                expected, actual = rows(file), rows(copy)
                check(len(expected) == len(actual), file.name)
                for i, (a, b) in enumerate(zip(expected, actual)):
                    check(a.keys() == b.keys(), file.name)
                    for key, value in a.items():
                        if value != b[key]:
                            close(value, b[key], f"{file}:{i+2} {key}")
        grid = rows(dst / "course_full/validation.csv")
        scores = rows(dst / "course_full/test_runs.csv")
        check(len(grid) == 2112 and len(scores) == 132, "table sizes")
        check(len(rows(dst / "graph_only/effects.csv")) == 72, "feature table size")
        for group in ("Baseline", "A", "ABC", "Joint176"):
            values = [float(r["test_mrr"]) for r in scores if r["group"] == group]
            check(len(values) == 12, group)
            print(f"{group:10s} {statistics.mean(values):.6f}")


if __name__ == "__main__":
    verify_inputs()
    rebuild()
    print("OK: 2112 validation cells, 132 test rows, 72 feature comparisons and 144 epochs.")
