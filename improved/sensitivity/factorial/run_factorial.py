"""Fixed 2 x 2 x 2 CRAFT ablation. Launch from the project root with run-python.sh.
The primary grid uses lambda=.25 and alpha=1 when enabled. The reference
grid fixes the historic, validation-only residual alpha across all four
temporal conditions. Neither grid selects anything using test scores.
"""
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from validate import (
    PROJECT, HEADS, DATASETS, SEEDS, LOCKS, TESTS, TOL,
    models, Data, batches, craft_scores, fuse, ranks,
    jt, read, save, digest,
)
from prepare import TEST
from test_locked import check_manifest

# A = mixed history, B = extra decay, C = add GraphHead to CRAFT.
TIMES = {"base": (0.0, False), "A": (0.0, True), "B": (0.25, False), "AB": (0.25, True)}
CONTROLS = {"base": "baseline", "A": "mix", "B": "decay025", "AB": "both025"}
FIXED_ALPHA = 1.0


def protocol():
    locks = check_manifest()
    selections = {}
    for filename in locks:
        key = Path(filename).stem
        selections[key] = {}
        for k, folder in HEADS.items():
            path = PROJECT / folder / key / "selection.json"
            old = read(path)
            # Only the original temporal row contributes to this legacy alpha.
            a = old["alphas"][int(np.argmax(old["validation_grid"][0]))]
            if not a > 0 or old["variants"][0] != [0., False] or a != old["residual_alpha"]:
                raise ValueError("Unexpected reference alpha " + str(path))
            selections[key][str(k)] = a
    return {"primary_alpha": FIXED_ALPHA, "temporal_variants": {t:list(v) for t,v in TIMES.items()},
            "reference_alpha": selections, "locks": locks,
            "code": {p.name: digest(p) for p in [Path(__file__), ROOT.parent / "validate.py",
                     PROJECT / "features.py", PROJECT / "scoring.py", PROJECT / "temporal.py"]}}


def compare(positive, reference, dest):
    delta = positive - reference
    dest["up"] += int(np.count_nonzero(delta > 0))
    dest["down"] += int(np.count_nonzero(delta < 0))
    dest["rr_delta_sum"] += float(delta.sum())


def evaluate(data, seed, plan):
    key = f"{data.name}-seed{seed}"
    path = ROOT / "runs" / f"{key}.json"
    saved_hash = digest(ROOT / "protocol.json")
    if path.exists():
        if read(path)["protocol_sha256"] != saved_hash:
            raise ValueError("Output from another protocol")
        return
    start = perf_counter()
    lock = read(LOCKS / path.name)
    if digest(LOCKS / path.name) != plan["locks"][path.name]:
        raise RuntimeError("Lock mismatch")
    vseed, model, heads, hashes = models(data, seed)
    if hashes != lock["weights"] or vseed != lock["validation_seed"]:
        raise RuntimeError("Different model or validation seed")
    alphas = plan["reference_alpha"][key]
    conditions = {f"{method}_{k}": (k, weight)
                  for k in heads for method, weight in (("fixed", FIXED_ALPHA), ("reference", alphas[str(k)]))}
    rows = np.arange(len(data.groups[TEST]))
    fingerprint = hashlib.sha256()
    sums = {group: defaultdict(float) for group in conditions}
    pairs = {group: defaultdict(lambda: dict(up=0, down=0, rr_delta_sum=0.)) for group in conditions}
    count = 0
    print("Start", key, len(rows), "queries", flush=True)
    for inputs, graph in batches(data, TEST, rows, vseed, heads):
        for arr in inputs[:3]:
            fingerprint.update(arr.tobytes())
        # Shared query history and candidates for each on/off intervention.
        rr = {group: {} for group in conditions}
        for label, variant in TIMES.items():
            seq = craft_scores(model, data, *inputs, variant)
            seq_ranks = ranks(seq)
            graph_label = ("C" if label == "base" else label + "C")
            for group, (k, alpha) in conditions.items():
                rr[group][label] = seq_ranks
                rr[group][graph_label] = ranks(fuse(seq, graph[k], alpha))
        for group, block in rr.items():
            for tag, ranks_now in block.items():
                sums[group][tag] += float(ranks_now.sum())
                if tag != "base":
                    compare(ranks_now, block["base"], pairs[group][tag + "-base"])
            for reduced in ("BC", "AC", "AB"):
                compare(block["ABC"], block[reduced], pairs[group]["ABC-" + reduced])
        count += len(inputs[0])
        if count % (4096 * 32) == 0:
            print(key, count, round(perf_counter() - start, 1), flush=True)
    previous = read(TESTS / path.name)
    if count != len(rows) or previous["test_count"] != count or fingerprint.hexdigest() != previous["test_fingerprint"]:
        raise RuntimeError("Different test candidates or count")
    mrr = {group: {tag: v / count for tag, v in values.items()} for group, values in sums.items()}
    errors = {}
    for group, values in mrr.items():
        if len(values) != 8:
            raise RuntimeError("Missing contrasts")
        for label, old in CONTROLS.items():
            errors[label] = max(errors.get(label, 0), abs(values[label] - previous["mrr"][old]))
        for contrast, p in pairs[group].items():
            left, right = contrast.split("-")
            if abs(p["rr_delta_sum"] / count - (values[left] - values[right])) > 1e-12:
                raise RuntimeError("Contrast totals disagree")
    for k, folder in HEADS.items():
        old = read(PROJECT / folder / key / "metrics.json")
        errors[f"reference_C_{k}"] = abs(mrr[f"reference_{k}"]["C"] - old["residual_mrr"])
    if max(errors.values()) > TOL:
        raise RuntimeError(f"Original MRR changed: {errors}")
    elapsed = perf_counter() - start
    save(path, dict(dataset=data.name, seed=seed, count=count, test_fingerprint=fingerprint.hexdigest(),
                    protocol_sha256=saved_hash, weights=hashes, reference_alpha=alphas, mrr=mrr,
                    paired=pairs, replay_error=errors, combined_seconds=elapsed))
    print("Verified", key, "max error", max(errors.values()), "seconds", round(elapsed, 1), flush=True)


def main():
    plan = protocol()
    path = ROOT / "protocol.json"
    if not path.exists():
        save(path, plan)
    if read(path) != plan:
        raise RuntimeError("Refusing to mix protocols")
    print("Protocol locked", digest(path), flush=True)
    jt.flags.use_cuda = 1
    with jt.no_grad():
        for name in DATASETS:
            data = Data(name)
            for seed in SEEDS:
                evaluate(data, seed, plan)
            del data
            jt.gc()
    print("ALL 12 VERIFIED", flush=True)


if __name__ == "__main__":
    main()
