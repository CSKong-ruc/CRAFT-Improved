"""Run JittorGeometric CRAFT on fixed TGB-Seq temporal splits."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
from pathlib import Path
from time import perf_counter

import numpy as np


PAPER_CONFIG = {
    # History length, layer count, training batch, embedding, hidden/attention/embedding dropout.
    "GoogleLocal": (60, 2, 200, 128, 0.2, 0.1, 0.2),
    "YouTube": (90, 2, 400, 128, 0.2, 0.2, 0.2),
    "Flickr": (90, 1, 400, 128, 0.1, 0.1, 0.2),
    "ML-20M": (60, 1, 400, 128, 0.2, 0.2, 0.2),
}
BIPARTITE = {"GoogleLocal", "ML-20M"}
EVAL_NEGATIVES = 100


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PAPER_CONFIG, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-negative-seed", type=int, default=24601)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--limit-train", type=int, default=0, help="Smoke test: limit training queries")
    parser.add_argument("--limit-val", type=int, default=0, help="Smoke test: limit validation queries")
    parser.add_argument("--limit-test", type=int, default=0, help="Smoke test: limit test queries")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--resume-every", type=int, default=0,
                        help="Save and resume local training snapshots every N epochs (0 disables)")
    config_names = (
        "neighbors", "layers", "batch_size", "embedding_size",
        "hidden_dropout", "attention_dropout", "embedding_dropout",
    )
    for name in config_names:
        value_type = float if name.endswith("dropout") else int
        parser.add_argument(f"--{name.replace('_', '-')}", type=value_type)
    args = parser.parse_args()
    for name, default in zip(config_names, PAPER_CONFIG[args.dataset]):
        if getattr(args, name) is None:
            setattr(args, name, default)
    for name in ("epochs", "patience", "eval_batch_size", "log_every", *config_names[:4]):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    for name in ("limit_train", "limit_val", "limit_test", "seed", "validation_negative_seed", "resume_every"):
        if getattr(args, name) < 0:
            parser.error(f"{name} must be nonnegative")
    if args.embedding_size % 2:
        parser.error("embedding_size must be divisible by the two attention heads")
    return args


class TemporalIndex:
    """Undirected CSR of history, with stable edge order within a timestamp."""

    def __init__(self, src, dst, times, node_count):
        nodes = np.column_stack((src, dst)).ravel()
        neighbors = np.column_stack((dst, src)).ravel()
        order = np.argsort(nodes, kind="stable")
        self.neighbors = neighbors[order]
        self.times = times[order // 2]
        self.outgoing = (order % 2) == 0
        self.offsets = np.zeros(node_count + 2, dtype=np.int64)
        self.offsets[1:] = np.cumsum(np.bincount(nodes, minlength=node_count + 1))

    def before(self, nodes, query_times):
        """Vectorized left binary search bounded to each node's CSR range."""
        lower = self.offsets[nodes].copy()
        upper = self.offsets[nodes + 1].copy()
        while (active := lower < upper).any():
            mid = lower + (upper - lower) // 2
            stamps = self.times[np.minimum(mid, self.times.size - 1)]
            older = stamps < query_times
            lower = np.where(active & older, mid + 1, lower)
            upper = np.where(active & ~older, mid, upper)
        return lower

    def source_history(self, nodes, query_times, count):
        ends = self.before(nodes, query_times)
        starts = np.maximum(self.offsets[nodes], ends - count)
        pos = starts[:, None] + np.arange(count, dtype=np.int64)
        valid = pos < ends[:, None]
        pos = np.minimum(pos, self.times.size - 1)
        return np.where(valid, self.neighbors[pos], 0), np.where(valid, self.times[pos], 0)

    def last_seen(self, nodes, query_times):
        pos = self.before(nodes, query_times) - 1
        valid = pos >= self.offsets[nodes]
        return np.where(valid, self.times[np.maximum(pos, 0)], -100000.0)

    def other_positives(self, nodes, query_times):
        starts = self.before(nodes, query_times)
        ends = self.before(nodes, np.nextafter(query_times, np.inf))
        for row in np.flatnonzero(ends - starts > 1):
            interval = slice(starts[row], ends[row])
            yield row, self.neighbors[interval][self.outgoing[interval]]


def load_data(root, name):
    import pandas as pd

    folder = root / name
    csv_path = folder / f"{name}.csv"
    if not csv_path.is_file():
        folder = root
        csv_path = folder / f"{name}.csv"
    table = pd.read_csv(csv_path, usecols=["src", "dst", "time", "split"],
                        dtype={"src": "int64", "dst": "int64", "time": "float64", "split": "int8"})
    src = table["src"].to_numpy()
    dst = table["dst"].to_numpy()
    times = table["time"].to_numpy()
    split = table["split"].to_numpy()
    groups = [np.flatnonzero(split == split_id) for split_id in range(3)]
    if sum(group.size for group in groups) != src.size or any(not group.size for group in groups):
        raise ValueError("Expected all interactions in official train/validation/test splits 0/1/2")
    if not np.isfinite(times).all() or np.any(times[1:] < times[:-1]) or np.any(split[1:] < split[:-1]):
        raise ValueError("Expected finite chronological timestamps and splits in CSV order")

    id_shift = 1 - min(int(src.min()), int(dst.min()))
    node_count = max(int(src.max()), int(dst.max())) + id_shift
    if node_count >= np.iinfo(np.int32).max:
        raise ValueError("Node IDs exceed int32 range")
    src = (src + id_shift).astype(np.int32)
    dst = (dst + id_shift).astype(np.int32)
    test_path = folder / f"{name}_test_ns.npy"
    test_neg = np.load(test_path, mmap_mode="r", allow_pickle=False)
    if test_neg.shape != (groups[2].size, EVAL_NEGATIVES) or not np.issubdtype(test_neg.dtype, np.integer):
        raise ValueError(f"Expected integer test negatives of shape ({groups[2].size}, 100); got {test_neg.shape}")
    val_path = folder / f"{name}_val_ns.npy"
    val_neg = None
    if val_path.is_file():
        val_neg = np.load(val_path, mmap_mode="r", allow_pickle=False)
        if val_neg.shape != (groups[1].size, EVAL_NEGATIVES) or not np.issubdtype(val_neg.dtype, np.integer):
            raise ValueError(f"Expected integer validation negatives of shape ({groups[1].size}, 100)")
    return src, dst, times, groups, node_count, id_shift, val_neg, test_neg


def training_negatives(rng, pool, positives):
    values = rng.choice(pool, (positives.size, 1))
    while (invalid := values[:, 0] == positives).any():
        values[invalid, 0] = rng.choice(pool, int(invalid.sum()))
    return values


def candidate_hash(counter):
    """SplitMix64 finalizer for deterministic sampling keyed by query and candidate slot."""
    counter = (counter ^ (counter >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    counter = (counter ^ (counter >> 27)) * np.uint64(0x94D049BB133111EB)
    return counter ^ (counter >> 31)


def validation_negatives(seed, rows, pool, positives, other_positives):
    if pool.size <= EVAL_NEGATIVES:
        raise ValueError("The destination pool cannot provide 100 distinct validation negatives")
    blocked = list(other_positives)
    for _, destinations in blocked:
        if destinations.size + EVAL_NEGATIVES > pool.size:
            if np.unique(destinations).size + EVAL_NEGATIVES > pool.size:
                raise ValueError("A validation query has fewer than 100 available negative destinations")
    counter = rows[:, None].astype(np.uint64) * EVAL_NEGATIVES + np.arange(EVAL_NEGATIVES, dtype=np.uint64)
    counter ^= np.uint64(seed)
    values = pool[candidate_hash(counter) % np.uint64(pool.size)]
    while True:
        invalid = values == positives[:, None]
        for row, destinations in blocked:
            invalid[row] |= np.isin(values[row], destinations)
        order = np.argsort(values, kind="stable", axis=1)
        sorted_values = np.take_along_axis(values, order, axis=1)
        duplicates, columns = np.nonzero(sorted_values[:, 1:] == sorted_values[:, :-1])
        invalid[duplicates, order[duplicates, columns + 1]] = True
        if not invalid.any():
            return values
        counter[invalid] += np.uint64(0x9E3779B97F4A7C15)
        values[invalid] = pool[candidate_hash(counter[invalid]) % np.uint64(pool.size)]


def reciprocal_ranks(positive, negative):
    positive = positive.reshape(-1, 1)
    if not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise ValueError("Non-finite prediction score")
    average_rank = 1 + 0.5 * ((negative > positive).sum(axis=1) + (negative >= positive).sum(axis=1))
    return 1.0 / average_rank


class GpuMemory:
    """Sample process GPU memory as reported by nvidia-smi."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.peak_mib = None
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.pids = {os.getpid()}
        proc_status = Path("/proc/self/status")
        if proc_status.is_file():
            for line in proc_status.read_text().splitlines():
                if line.startswith("NSpid:"):
                    self.pids.update(int(pid) for pid in line.split()[1:])

    def __enter__(self):
        if self.enabled:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopping.set()
        if self.enabled:
            self.thread.join()

    def monitor(self):
        while not self.stopping.is_set():
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True,
                )
            except (OSError, subprocess.SubprocessError):
                return
            for row in result.stdout.splitlines():
                fields = [field.strip() for field in row.split(",")]
                if len(fields) == 2 and all(field.isdecimal() for field in fields):
                    pid, used_mib = map(int, fields)
                    if pid in self.pids:
                        self.peak_mib = max(self.peak_mib or 0, used_mib)
            self.stopping.wait(0.25)


def main():
    args = parse_args()
    import jittor as jt
    from jittor_geometric.nn.models.craft import CRAFT

    jt.flags.use_cuda = int(args.device == "cuda")
    np.random.seed(args.seed)
    jt.set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = perf_counter()
    src, dst, times, groups, node_count, id_shift, val_neg, test_neg = load_data(args.data_root, args.dataset)
    history = TemporalIndex(src, dst, times, node_count)
    official_counts = [int(group.size) for group in groups]
    train_pool = np.unique(dst[groups[0]])
    if train_pool.size < 2:
        raise ValueError("The training split cannot provide distinct negative destinations")
    destination_pool = np.unique(dst if args.dataset in BIPARTITE else np.concatenate((src, dst)))
    limits = (args.limit_train, args.limit_val, args.limit_test)
    train, val, test = (group[:limit] if limit else group for group, limit in zip(groups, limits))
    dst_min = int(destination_pool[0]) if args.dataset in BIPARTITE else 1
    dst_max = int(destination_pool[-1]) if args.dataset in BIPARTITE else node_count
    print(f"{args.dataset}: official splits={official_counts}; active splits={[len(train), len(val), len(test)]}; "
          f"history built in {perf_counter() - start:.2f}s", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "best.pkl"
    progress_path = args.output / "epochs.jsonl"
    resume = args.output / "resume.pkl"
    restoring = bool(args.resume_every and resume.is_file())
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if (args.output / "metrics.json").exists() or (
        not restoring and (checkpoint.exists() or progress_path.exists() or resume.exists())
    ):
        raise FileExistsError(f"Use a fresh run directory: {args.output}")

    def inputs(rows, negatives):
        query_times = times[rows]
        seq, neighbor_times = history.source_history(src[rows], query_times, args.neighbors)
        candidates = np.concatenate((dst[rows, None], negatives), axis=1).astype(np.int32, copy=False)
        latest = history.last_seen(candidates, query_times[:, None])
        return {
            "src_neighb_seq": jt.array(seq, dtype="int32"),
            "src_neighb_seq_len": jt.array(np.count_nonzero(seq, axis=1), dtype="int32"),
            "src_neighb_interact_times": jt.array(neighbor_times, dtype="float64"),
            "cur_pred_times": jt.array(query_times, dtype="float64"),
            "test_dst": jt.array(candidates, dtype="int32"),
            "dst_last_update_times": jt.array(latest, dtype="float64"),
        }

    def evaluate(rows, fixed_neg, label):
        model.eval()
        jt.sync_all()
        begin = perf_counter()
        mrr_sum = 0.0
        with jt.no_grad():
            for offset in range(0, len(rows), args.eval_batch_size):
                batch = rows[offset:offset + args.eval_batch_size]
                if fixed_neg is None:
                    negatives = validation_negatives(
                        args.validation_negative_seed, batch, destination_pool, dst[batch],
                        history.other_positives(src[batch], times[batch]),
                    )
                else:
                    negatives = fixed_neg[offset:offset + len(batch)].astype(np.int64) + id_shift
                    if negatives.min() < dst_min or negatives.max() > dst_max:
                        raise ValueError(f"{label} negative IDs outside the embedding vocabulary at row {offset}")
                positive, negative = model.predict(**inputs(batch, negatives))
                mrr_sum += reciprocal_ranks(positive.numpy(), negative.numpy().reshape(-1, EVAL_NEGATIVES)).sum()
        jt.sync_all()
        return float(mrr_sum / len(rows)), perf_counter() - begin

    with GpuMemory(args.device == "cuda") as gpu_memory:
        model = CRAFT(
            n_layers=args.layers, n_heads=2, hidden_size=args.embedding_size,
            hidden_dropout_prob=args.hidden_dropout, attn_dropout_prob=args.attention_dropout,
            hidden_act="gelu", layer_norm_eps=1e-12, initializer_range=0.02,
            n_nodes=dst_max - dst_min + 1, max_seq_length=args.neighbors,
            loss_type="BPR", use_pos=True, input_cat_time_intervals=False,
            output_cat_time_intervals=True, output_cat_repeat_times=False,
            num_output_layer=2, emb_dropout_prob=args.embedding_dropout, skip_connection=False,
        )
        model.set_min_idx(int(src.min()), dst_min)
        optimizer = jt.nn.Adam(list(model.parameters()), lr=args.lr)
        best_mrr, best_epoch, total_train = -1.0, 0, 0.0
        resumed_epoch = 0
        if args.resume_every:
            from training_checkpoint import restore_snapshot, snapshot
            if restoring:
                resumed_epoch, best_mrr, best_epoch, total_train = restore_snapshot(
                    jt, args.output, config, model, optimizer, rng, gpu_memory,
                )
        for epoch in range(resumed_epoch + 1, args.epochs + 1):
            if epoch - 1 - best_epoch >= args.patience:
                break
            model.train()
            rows = rng.permutation(train)
            weighted_loss = 0.0
            jt.sync_all()
            begin = perf_counter()
            for step, offset in enumerate(range(0, len(rows), args.batch_size), 1):
                batch = rows[offset:offset + args.batch_size]
                negatives = training_negatives(rng, train_pool, dst[batch])
                loss, _, _ = model.calculate_loss(**inputs(batch, negatives))
                optimizer.step(loss)
                loss_value = float(loss.item())
                if not np.isfinite(loss_value):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {step}")
                weighted_loss += loss_value * len(batch)
                if step == 1 or step % args.log_every == 0:
                    print(f"epoch={epoch} step={step} queries={offset + len(batch)}/{len(rows)} "
                          f"loss={loss_value:.6f}", flush=True)
            jt.sync_all()
            train_seconds = perf_counter() - begin
            total_train += train_seconds
            val_mrr, val_seconds = evaluate(val, val_neg, "validation")
            improved = val_mrr > best_mrr
            if improved:
                best_mrr, best_epoch = val_mrr, epoch
                temp_checkpoint = checkpoint.with_suffix(".tmp.pkl")
                jt.save(model.state_dict(), str(temp_checkpoint))
                temp_checkpoint.replace(checkpoint)
            progress = dict(epoch=epoch, mean_loss=weighted_loss / len(rows), train_seconds=train_seconds,
                            validation_mrr=val_mrr, validation_seconds=val_seconds, best_epoch=best_epoch)
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(progress) + "\n")
            print(json.dumps(progress), flush=True)
            stopping = epoch - best_epoch >= args.patience
            if args.resume_every and (epoch % args.resume_every == 0 or stopping or epoch == args.epochs):
                snapshot(jt, args.output, config, model, optimizer, rng, gpu_memory.peak_mib)
            if stopping:
                break

        model.load_state_dict(jt.load(str(checkpoint)))
        test_mrr, test_seconds = evaluate(test, test_neg, "test")

    result = {
        "config": config,
        "resumed_epoch": resumed_epoch,
        "framework": "Jittor/JittorGeometric",
        "jittor_version": jt.__version__,
        "official_split_counts": dict(zip(("train", "validation", "test"), official_counts)),
        "evaluated_split_counts": dict(train=len(train), validation=len(val), test=len(test)),
        "smoke_test": any(limits),
        "candidate_count": EVAL_NEGATIVES + 1,
        "training_negatives": "one uniform destination from the training split, excluding the positive",
        "validation_negatives": "official val npy" if val_neg is not None else (
            "fixed seeded unique samples from destinations (bipartite) or all nodes (non-bipartite), "
            "excluding observed positive destinations for the source and timestamp"
        ),
        "test_negatives": "official TGB-Seq test npy",
        "strict_history": "history timestamp < query timestamp",
        "best_epoch": best_epoch,
        "best_validation_mrr": best_mrr,
        "test_mrr": test_mrr,
        "train_seconds": total_train,
        "test_inference_seconds": test_seconds,
        "peak_gpu_memory_mib": gpu_memory.peak_mib,
        "gpu_memory_measurement": "nvidia-smi process memory polls every 0.25s" if args.device == "cuda" else None,
    }
    metrics_temp = args.output / "metrics.tmp.json"
    metrics_temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    metrics_temp.replace(args.output / "metrics.json")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
