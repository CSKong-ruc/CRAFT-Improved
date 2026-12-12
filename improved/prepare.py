"""Train the graph head, keeping the previous CRAFT weights read-only."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import jittor as jt

import reproduce as base
from features import StructuralIndex, FEATURES
from ranker import train_examples, fit


class Data:
    def __init__(self, name):
        self.name = name
        (self.src, self.dst, self.t, self.groups, n, self.shift,
         self.val_ns, self.test_ns) = base.load_data(Path("data"), name)
        self.bip = name in base.BIPARTITE
        self.history = base.TemporalIndex(self.src, self.dst, self.t, n)
        self.pool = np.unique(self.dst if self.bip else np.concatenate((self.src, self.dst)))
        self.low = int(self.pool[0]) if self.bip else 1
        self.high = int(self.pool[-1]) if self.bip else n
        self.index = StructuralIndex(self.history, self.bip)

    def candidates(self, part, positions, vseed):
        rows = self.groups[part][positions]
        ns = self.val_ns if part == 1 else self.test_ns
        if ns is None:
            assert part == 1
            neg = base.validation_negatives(vseed, rows, self.pool, self.dst[rows],
                         self.history.other_positives(self.src[rows], self.t[rows]))
        else:
            neg = ns[positions].astype(np.int64) + self.shift
        if neg.shape != (len(rows), 100) or neg.min() < self.low or neg.max() > self.high:
            raise ValueError("Candidate mismatch")
        c = np.column_stack((self.dst[rows], neg)).astype(np.int32)
        return self.src[rows], self.t[rows], c


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(base.PAPER_CONFIG), required=True)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return p


def main():
    p = options()
    p.add_argument("--train-count", type=int, default=65536)
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()
    if args.train_count < 1 or args.epochs < 1:
        p.error("Use a positive train-count and epochs")
    jt.flags.use_cuda = 1
    data = Data(args.dataset)
    print("Data ready", args.dataset, flush=True)
    # Exclude Numba compile time, just as the base excludes graph construction.
    tr = data.groups[0][-4:]
    data.index.extract(data.src[tr], data.t[tr], data.dst[tr].reshape(-1, 1).copy())
    start = perf_counter()
    x = train_examples(data, args.train_count)
    seconds = perf_counter() - start
    print(f"Head training sample {x.shape}, extraction {seconds:.3f}s", flush=True)
    for seed in args.seeds:
        folder = args.root / f"{args.dataset}-seed{seed}"
        folder.mkdir(exist_ok=False, parents=True)
        with base.GpuMemory(True) as gpu:
            net, runtime, curve = fit(x, seed, folder / "head.pkl", args.epochs)
        meta = dict(dataset=args.dataset, seed=seed, train_count=len(x), epochs=args.epochs,
                    query_seed=1917, negatives=x.shape[1]-1, graph_features=FEATURES,
                    feature_seconds=seconds, head_seconds=runtime, loss=curve,
                    peak_gpu_memory_mib=gpu.peak_mib, jittor=jt.__version__)
        (folder/"head.json").write_text(json.dumps(meta, indent=2))
        print(args.dataset, seed, "loss", curve[0], "->", curve[-1], "time", runtime, flush=True)


if __name__ == "__main__":
    main()
