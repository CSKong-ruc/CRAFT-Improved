"""Test predeclared contrasts and locked winners, never optimize on test."""
from collections import defaultdict
import hashlib
from time import perf_counter

import numpy as np

from validate import (
    HERE, PROJECT, LOCKS, TESTS, DATASETS, HEADS, SEEDS, TOL, VARIANTS, ALPHAS,
    Data, models, batches, craft_scores, ranks, fuse, jt, read, save, digest,
)
from prepare import TEST


def check_manifest():
    manifest = read(HERE / "locked.json")
    if set(manifest) != {f"{name}-seed{seed}.json" for name in DATASETS for seed in SEEDS}:
        raise ValueError("Incomplete lock manifest")
    for filename, expected in manifest.items():
        p = LOCKS / filename
        if digest(p) != expected:
            raise ValueError("Lock file changed: " + filename)
        lock = read(p)
        if lock["variants"] != [list(v) for v in VARIANTS] or lock["alphas"] != list(ALPHAS):
            raise ValueError("Grid changed since validation")
        for h in lock["heads"].values():
            g = np.array(h["validation_grid"])
            i, j = map(int, np.unravel_index(g.argmax(), g.shape))
            if (h["decay"], h["mix"]) != VARIANTS[i] or h["alpha"] != ALPHAS[j]:
                raise ValueError("Unverified settings")
            if h["temporal_choice"] != int(g[:, 0].argmax()):
                raise ValueError("Unverified temporal-only choice")
    return manifest


def settings(lock):
    """(decay, mixed history, structural weight, head). Zero weight disables both heads."""
    configs = dict(baseline=(0., False, 0., 0), decay025=(.25, False, 0., 0),
                   mix=(0., True, 0., 0), both025=(.25, True, 0., 0))
    temporal = lock["heads"]["32"]["temporal_choice"]
    if temporal != lock["heads"]["1"]["temporal_choice"]:
        raise ValueError("Temporal-only selection must be identical")
    configs["temporal"] = (*VARIANTS[temporal], 0., 0)
    for n, h in lock["heads"].items():
        for name, c in (("old", h["old"]), ("new", h)):
            configs[f"{name}_{n}"] = (c["decay"], c["mix"], c["alpha"], int(n))
    return configs


def run(data, seed, expected):
    key = f"{data.name}-seed{seed}"
    dest = TESTS / (key + ".json")
    lockpath = LOCKS / dest.name
    if digest(lockpath) != expected:
        raise RuntimeError("Lock changed")
    if dest.exists():
        if read(dest)["lock_sha256"] != expected:
            raise ValueError(str(dest))
        return
    start = perf_counter()
    lock = read(lockpath)
    plan = settings(lock)
    vseed, net, heads, hashes = models(data, seed)
    if hashes != lock["weights"] or vseed != lock["validation_seed"]:
        raise RuntimeError("Model or validation seed changed")
    queries = np.arange(len(data.groups[TEST]))
    n = len(queries)
    query_hash = hashlib.sha256()
    sums = defaultdict(float)
    paired = {str(k): dict(up=0, down=0, squared_difference=0.) for k in HEADS}
    done = 0
    print("Start", key, n, "rows", len({v[:2] for v in plan.values()}), "temporal variants", flush=True)
    for inputs, structures in batches(data, TEST, queries, vseed, heads):
        for arr in inputs[:3]:
            query_hash.update(arr.tobytes())
        # All methods share candidates. Compute each distinct CRAFT forward pass once.
        sequences, rr = {}, {}
        for name, (decay, mix, alpha, k) in plan.items():
            key2 = (decay, mix)
            if key2 not in sequences:
                sequences[key2] = craft_scores(net, data, *inputs, key2)
            seq = sequences[key2]
            rr[name] = ranks(fuse(seq, structures[k], alpha) if k else seq)
            sums[name] += float(rr[name].sum())
        for k, counts in paired.items():
            diff = rr["new_" + k] - rr["old_" + k]
            counts["up"] += int((diff > 0).sum())
            counts["down"] += int((diff < 0).sum())
            counts["squared_difference"] += float(diff @ diff)
        done += len(inputs[0])
        if done % (4096 * 32) == 0:
            print(key, done, "of", n, round(perf_counter() - start, 1), "s", flush=True)
    if done != n:
        raise RuntimeError("Partial test")
    mrr = {label: total / n for label, total in sums.items()}
    errors = {}
    for k, path in HEADS.items():
        prior = read(PROJECT / path / key / "metrics.json")
        if prior["test_count"] != n or prior["smoke_test"] or prior["candidate_count"] != 101:
            raise ValueError("Different test task")
        errors[str(k)] = max(abs(mrr["baseline"] - prior["baseline_mrr"]),
                             abs(mrr[f"old_{k}"] - prior["improved_mrr"]))
        if errors[str(k)] > TOL:
            raise RuntimeError(f"Replay mismatch {key} {errors}")
    elapsed = perf_counter() - start
    save(dest, dict(dataset=data.name, seed=seed, test_count=done, configs=plan, mrr=mrr,
                    paired_new_vs_old=paired, replay_error=errors, lock_sha256=expected,
                    test_fingerprint=query_hash.hexdigest(), joint_wall_seconds=elapsed))
    print("Verified", key, round(elapsed, 1), "s", errors, flush=True)


def main():
    manifest = check_manifest()
    jt.flags.use_cuda = 1
    with jt.no_grad():
        for name in DATASETS:
            if all((TESTS / f"{name}-seed{s}.json").exists() for s in SEEDS):
                continue
            data = Data(name)
            for seed in SEEDS:
                run(data, seed, manifest[f"{name}-seed{seed}.json"])
            del data
            jt.gc()
    print("ALL TESTS VERIFIED", flush=True)


if __name__ == "__main__":
    main()
