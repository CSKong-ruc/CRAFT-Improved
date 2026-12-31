"""Optional, post-test comparison to archived MRRs. No training module imports this file."""
import argparse
from pathlib import Path
from statistics import mean

from fresh import read
from fresh_env import sha

IMP = Path("improved")
OLD_LABEL = {"Baseline":"base", "A":"C", "B":"A", "C":"B", "AB":"AC", "AC":"BC", "BC":"AB", "ABC":"ABC"}


def compare(folder, strict):
    v = read(folder / "validation.json")
    t = read(folder / "test.json")
    if t["smoke"] or v["smoke"] or t["validation_sha256"] != sha(folder/"validation.json"):
        raise ValueError("Use a complete run with its own validation lock")
    name, seed = t["dataset"], t["seed"]
    key = f"{name}-seed{seed}"
    old = IMP / "sensitivity"
    lock = read(old/"locks"/(key+".json"))
    legacy = read(old/"test"/(key+".json"))
    fixed = read(old/"factorial"/"runs"/(key+".json"))["mrr"]
    main = read(IMP/"course_full"/"measurements"/(key+".json"))
    graph = read(IMP/"graph_only"/(name+".json"))
    if (v["fingerprint"] != lock["validation_fingerprint"] or
            t["fingerprint"] != main["query_fingerprint"] or t["fingerprint"] != graph["sha256"]):
        raise ValueError(f"{key} candidate fingerprints changed")
    if t["weights"] != v["weights"] or (strict and t["weights"] != lock["weights"]):
        raise ValueError(f"{key} weight mismatch")

    validation = {}
    tests = {(0,"Temporal216"): legacy["mrr"]["temporal"]}
    for n,source in [(1,"exp02-neg1"), (32,"exp01")]:
        h = lock["heads"][str(n)]
        for i,(d,mix) in enumerate(lock["variants"]):
            for j,a in enumerate(lock["alphas"]):
                validation[n,a,d,mix] = h["validation_grid"][i][j]
        tests[n,"GraphHead"] = read(IMP/source/key/"metrics.json")["prior_mrr"]
        tests[n,"Joint36"] = legacy["mrr"][f"old_{n}"]
        tests[n,"Joint216"] = legacy["mrr"][f"new_{n}"]
        for method,tag in OLD_LABEL.items():
            if method.startswith("A"):
                tests[n,method] = fixed[f"fixed_{n}"][tag]
                tests[n,"Selected"+method] = fixed[f"reference_{n}"][tag]
            else:
                tests[0,method] = fixed[f"fixed_{n}"][tag]
    tests[32,"Joint176"] = main["results"]["Joint176"]["test_mrr"]
    additions = read(IMP/"course_full"/"validation"/(key+".json"))["added"]
    validation.update({(32,a,d,m):x for a,d,m,x in additions})
    fresh = {(r["negatives"],r["alpha"],r["decay"],r["mix"]):r["mrr"] for r in v["cells"]}
    actual = {(r["negatives"],r["method"]):r["mrr"] for r in t["results"] + [t["temporal_only"]]}
    # Joint176 with one training negative is new and has no published test reference.
    if (len(fresh) != 504 or len(validation) != 468 or set(actual) != set(tests) | {(1,"Joint176")}
            or sorted(r["index"] for r in t["features"]) != list(range(1,19))):
        raise ValueError(f"{key} incomplete comparison")
    errors = {
        "validation": [abs(fresh[k]-x) for k,x in validation.items()],
        "test": [abs(actual[k]-x) for k,x in tests.items()],
        "interventions": [abs(r["mrr"]-graph["mrr"][r["index"]][seed]) for r in t["features"]],
    }
    print(key, f"Joint176 {actual[32,'Joint176']:.6f}, archived {tests[32,'Joint176']:.6f}")
    for label, values in errors.items():
        print(f"  {label} n={len(values)}, mean absolute difference={mean(values):.8g}, max={max(values):.8g}")
        if strict and max(values) > 1e-5:
            raise ValueError(f"{key} {label} outside replay tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Experiment root containing config.json")
    parser.add_argument("--strict", action="store_true", help="Require original hashes and MRR within 1e-5")
    args = parser.parse_args()
    config = read(args.output/"config.json")
    for dataset in config["datasets"]:
        for seed in config["seeds"]:
            compare(args.output/f"{dataset}-seed{seed}", args.strict)
