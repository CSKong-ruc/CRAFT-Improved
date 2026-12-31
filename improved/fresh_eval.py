"""从本轮训练的三份权重独立计算验证网格，锁参后另起进程测试。"""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import jittor as jt
import numpy as np

import reproduce as base
from evaluate import REPLAY_TOLERANCE, VALIDATION_ROW_SEED, _validation_positions
from features import FEATURES
from fresh_grid import HEADS, grid_keys, locked_plan, score_key, validation_cells
from prepare import CANDIDATE_COUNT, TEST, VALIDATION, Data
from ranker import GraphHead
from scoring import CHUNK, backbone, craft_scores, fuse, head_scores, ranks, restore

PERMUTATION_SEED = 261216
SMOKE_COUNT = 256
VALIDATION_COUNT = 16_384


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, record):
    """同一目录内原子发布，不覆盖已有锁或上一次实验。"""
    stream = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.link(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def load_inputs(args):
    directory = args.run_dir
    original = directory / "backbone"
    metrics = read(original / "metrics.json")
    cfg = metrics["config"]
    if (cfg["dataset"], cfg["seed"], metrics["smoke_test"]) != (args.dataset, args.seed, args.smoke):
        raise ValueError("Wrong CRAFT checkpoint or split limits")
    paths = {"backbone": original / "best.pkl"}
    records = {}
    for n in HEADS:
        folder = directory / f"head{n}"
        record = read(folder / "head.json")
        if (record["dataset"], record["seed"], record["negatives"]) != (args.dataset, args.seed, n):
            raise ValueError(f"Wrong GraphHead record: {folder}")
        if record.get("smoke_test", False) != args.smoke:
            raise ValueError(f"Wrong GraphHead mode: {folder}")
        if tuple(record["graph_features"]) != FEATURES:
            raise ValueError(f"Feature order changed: {folder}")
        paths[str(n)] = folder / "head.pkl"
        records[n] = record
    if records[1].get("paired_fingerprint") != records[32].get("paired_fingerprint"):
        raise ValueError("The training queries and first negatives must be paired")
    metadata = dict(
        dataset=args.dataset, seed=args.seed, smoke=args.smoke,
        weights={k: sha(path) for k, path in paths.items()},
        validation_seed=cfg["validation_negative_seed"], row_seed=VALIDATION_ROW_SEED,
        candidate_count=CANDIDATE_COUNT, chunk=CHUNK,
    )
    for n in HEADS:
        if records[n].get("weights_sha256", metadata["weights"][str(n)]) != metadata["weights"][str(n)]:
            raise ValueError(f"GraphHead checkpoint changed: {n}")
    return metrics, records, paths, metadata


class Timer:
    """所有前向函数均返回 CPU NumPy 数组。只计一次共享阶段的实际耗时。"""

    def __init__(self):
        self.seconds = defaultdict(float)

    def run(self, label, fn, *args):
        start = perf_counter()
        value = fn(*args)
        self.seconds[label] += perf_counter() - start
        return value


def blocks(data, split, positions, vseed, fingerprint, timer):
    for offset in range(0, len(positions), CHUNK):
        rows = positions[offset:offset + CHUNK]
        src, times, candidates = timer.run("read", data.candidates, split, rows, vseed)
        if candidates.shape != (len(rows), 101):
            raise ValueError("Each query needs 1 positive and 100 negatives")
        for array in (src, times, candidates):
            fingerprint.update(array.tobytes())
        yield src, times, candidates
        if offset % (CHUNK * 32) == 0:
            print(f"Evaluated {offset + len(rows)}/{len(positions)}", flush=True)


def by_variant(keys):
    """先按 (λ, mix) 分组，每种时序分数只计算一次，同时用于两个头的所有 α。"""
    variants = defaultdict(list)
    for n, alpha, decay, mix in dict.fromkeys(keys):
        variants[decay, mix].append((n, alpha))
    return variants


def rank_sum(sequence, graph, alpha):
    scores = fuse(sequence, graph, alpha) if alpha else sequence
    return float(ranks(scores).sum())


def validate(data, model, heads, positions, vseed, fingerprint, timer):
    sums = defaultdict(float)
    variants = by_variant(grid_keys())
    for src, times, cand in blocks(data, VALIDATION, positions, vseed, fingerprint, timer):
        x, last = timer.run("features", data.index.extract, src, times, cand)
        graph = {n: timer.run(f"head_{n}", head_scores, net, x) for n, net in heads.items()}
        for (d, m), group in variants.items():
            seq = timer.run("sequence", craft_scores, model, data, src, times, cand, last, (d, m))
            for n, a in group:
                sums[n, a, d, m] += timer.run("rank", rank_sum, seq, graph.get(n), a)

    cells = validation_cells({key: value / len(positions) for key, value in sums.items()})
    return dict(cells=cells, plan=locked_plan(cells), distinct_temporal_passes=len(variants))


def intervene(net, x, original_sum, rng, sums, changed):
    """按查询共享一次候选置换，源节点的两列为共享量，改用置零干预。"""
    candidate_order = np.broadcast_to(np.arange(CANDIDATE_COUNT), x.shape[:2])
    permutation = rng.permuted(candidate_order, axis=1)
    for k in range(len(FEATURES)):
        column = x[:, :, k].copy()
        altered = np.zeros_like(column) if k in (8, 9) else np.take_along_axis(column, permutation, axis=1)
        count = int(np.any(column != altered, axis=1).sum())
        changed[k] += count
        if count:
            x[:, :, k] = altered
            sums[k] += float(ranks(head_scores(net, x)).sum())
            x[:, :, k] = column
        else:
            sums[k] += original_sum


def method_key(row):
    n = row["negatives"]
    if row["method"] == "GraphHead":
        return (n,)
    return score_key(n, row["alpha"], row["decay"], row["mix"])


def profile(row, costs, sums, count):
    """单方法耗时按独立运行所需阶段相加，排除其他组合及特征干预。"""
    key = method_key(row)
    n = key[0]
    pieces = dict(
        read_s=costs["read"],
        features_s=costs["features"] if n else 0.,
        head_s=costs[f"head_{n}"] if n else 0.,
        last_s=0. if n else costs["last"],
        sequence_s=costs[f"seq_{key[2]}_{int(key[3])}"] if len(key) == 4 else 0.,
        rank_s=costs["rank_" + "_".join(map(str, key))],
    )
    return {**row, **pieces, "mrr": sums[key] / count, "inference_s": sum(pieces.values())}


def test(data, model, heads, positions, fingerprint, timer, plan):
    keys = [method_key(row) for row in plan]
    variants = by_variant(key for key in keys if len(key) == 4)
    sums = defaultdict(float)
    rng = np.random.default_rng(PERMUTATION_SEED)
    perturbed = np.zeros(len(FEATURES))
    changed = np.zeros(len(FEATURES), dtype=np.int64)

    # 预热只用验证查询，不接触任何测试标签或测试候选。
    u, t, c = data.candidates(VALIDATION, np.arange(128), 24601)
    x, last = data.index.extract(u, t, c)
    for net in heads.values():
        head_scores(net, x)
    for dm in variants:
        craft_scores(model, data, u, t, c, last, dm)
    jt.sync_all()

    for src, times, cand in blocks(data, TEST, positions, 0, fingerprint, timer):
        last_plain = timer.run("last", data.history.last_seen, cand, times[:, None])
        x, last = timer.run("features", data.index.extract, src, times, cand)
        if not np.array_equal(last, last_plain):
            raise ValueError("Structural and temporal histories disagree")
        graph = {}
        for n, net in heads.items():
            graph[n] = timer.run(f"head_{n}", head_scores, net, x)
            total = timer.run(f"rank_{n}", rank_sum, graph[n], None, 0.)
            sums[(n,)] += total
            if n == 32:
                timer.run("intervene", intervene, net, x, total, rng, perturbed, changed)

        for (d, m), group in variants.items():
            seq = timer.run(f"seq_{d}_{int(m)}", craft_scores, model, data, src, times, cand, last, (d, m))
            for n, a in group:
                stage = f"rank_{n}_{a}_{d}_{m}"
                sums[n, a, d, m] += timer.run(stage, rank_sum, seq, graph.get(n), a)

    count = len(positions)
    rows = [profile(row, timer.seconds, sums, count) for row in plan]
    temporal = next(row for row in rows if row["method"] == "Temporal216")
    features = [
        dict(index=k + 1, name=name, mrr=float(perturbed[k] / count), changed=int(changed[k]))
        for k, name in enumerate(FEATURES)
    ]
    return dict(
        results=[row for row in rows if row is not temporal], temporal_only=temporal,
        features=features, permutation_seed=PERMUTATION_SEED, distinct_temporal_passes=len(variants),
    )


def check_lock(lock, metadata, expected_fingerprint, val_count):
    if any(lock.get(k) != value for k, value in metadata.items()):
        raise ValueError("Validation metadata or model weights changed")
    if lock["count"] != val_count or (expected_fingerprint and lock["fingerprint"] != expected_fingerprint):
        raise ValueError("Validation candidates changed")
    if locked_plan(lock["cells"]) != lock["plan"]:
        raise ValueError("Locked test plan changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=base.PAPER_CONFIG, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("validation", "test"), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    destination = args.run_dir / (args.phase + ".json")
    if destination.exists():
        raise FileExistsError(destination)
    metrics, records, paths, metadata = load_inputs(args)
    val_count = SMOKE_COUNT if args.smoke else VALIDATION_COUNT
    expected = records[32].get("validation_fingerprint")
    if args.phase == "test":
        lock_path = args.run_dir / "validation.json"
        lock = read(lock_path)
        check_lock(lock, metadata, expected, val_count)
        metadata["validation_sha256"] = sha(lock_path)

    jt.flags.use_cuda = 1
    jt.set_global_seed(args.seed)
    np.random.seed(args.seed)
    data = Data(args.dataset)
    if metadata["validation_seed"] != 24601:
        raise ValueError("Expected validation-negative seed 24601")
    if data.val_ns is not None:
        raise ValueError("Expected fixed seeded validation negatives, found *_val_ns.npy")
    if args.phase == "validation":
        positions = _validation_positions(len(data.groups[VALIDATION]), val_count)
        if len(positions) != val_count:
            raise ValueError("Incomplete validation sample")
    else:
        count = SMOKE_COUNT if args.smoke else len(data.groups[TEST])
        if count != metrics["evaluated_split_counts"]["test"]:
            raise ValueError("The test split differs from the CRAFT run")
        positions = np.arange(count)

    timer = Timer()
    fingerprint = hashlib.sha256()
    with base.GpuMemory(True) as gpu, jt.no_grad():
        model = backbone(data, metrics["config"], paths["backbone"])
        heads = {n: restore(GraphHead(), paths[str(n)]) for n in HEADS}
        start = perf_counter()
        if args.phase == "validation":
            result = validate(data, model, heads, positions, metadata["validation_seed"], fingerprint, timer)
            if expected and fingerprint.hexdigest() != expected:
                raise ValueError("GraphHead curves and selection used different candidates")
        else:
            result = test(data, model, heads, positions, fingerprint, timer, lock["plan"])
            baseline = next(r for r in result["results"] if r["method"] == "Baseline")
            difference = abs(baseline["mrr"] - metrics["test_mrr"])
            if difference > REPLAY_TOLERANCE:
                raise ValueError(f"CRAFT test MRR changed by {difference:.8f}")
            result["baseline_replay_error"] = difference
        jt.sync_all()
        seconds = perf_counter() - start

    publish(destination, dict(
        **metadata, **result, count=len(positions), fingerprint=fingerprint.hexdigest(),
        seconds=seconds, stage_seconds=dict(timer.seconds), peak_mib=gpu.peak_mib,
        peak_scope="shared_process", jittor=jt.__version__,
    ))
    print(f"Wrote {destination} ({len(positions)} queries, {seconds:.2f}s)")


if __name__ == "__main__":
    main()
