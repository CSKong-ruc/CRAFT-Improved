"""Score supplied candidate IDs or replay a locked checkpoint without any model selection."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import jittor as jt
from prepare import Data
from ranker import GraphHead
from evaluate import backbone, restore, craft_scores, head_scores, ranks, CHUNK


class Predictor:
    def __init__(self, dataset, seed=0, root=Path("improved/exp01")):
        self.data = Data(dataset)
        key = f"{dataset}-seed{seed}"
        folder = Path(root)/key
        self.choice = json.loads((folder/"selection.json").read_text())
        old = Path("runs")/key
        cfg = json.loads((old/"metrics.json").read_text())["config"]
        self.model = backbone(self.data, cfg, old/"best.pkl")
        self.net = restore(GraphHead(), folder/"head.pkl")

    def score(self, src, times, candidates):
        """Internal IDs (after Data.shift). No label or positive-column assumption."""
        with jt.no_grad():
            x, last = self.data.index.extract(src, times, candidates)
            prior = head_scores(self.net, x)
            mode = self.choice["decay"], self.choice["mix"]
            scores = craft_scores(self.model, self.data, src, times, candidates, last, mode)
            return scores + self.choice["alpha"] * prior

    def query(self, src, time, candidates):
        """One raw-ID query; return scores in the same order as the input candidates."""
        data = self.data
        seq = np.asarray(candidates)
        if seq.shape != (101,) or seq.dtype.kind not in "iu":
            raise ValueError("Expected 101 integer destination IDs")
        if not isinstance(src, int) or not np.isfinite(time):
            raise ValueError("Expected an integer source ID and a finite timestamp")
        u = src + data.shift
        if u < 1 or u >= len(data.history.offsets)-1:
            raise ValueError("Source ID not in the graph")
        if data.bip and not np.any(data.src == u):
            raise ValueError("Not a source in this bipartite graph")
        if min(candidates)+data.shift < data.low or max(candidates)+data.shift > data.high:
            raise ValueError("Destination ID outside the embedding vocabulary")
        c = (seq.astype(np.int64) + data.shift).astype(np.int32).reshape(1, 101)
        return self.score(np.array([u], np.int32), np.array([time], np.float64), c)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=Path("improved/exp01"))
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--query", type=Path, help="JSON with src, time, candidates in original dataset IDs")
    g.add_argument("--test", action="store_true", help="Full fixed test with saved hyperparameters")
    g.add_argument("--check", action="store_true", help="Check score permutation equivariance on a validation query")
    args = parser.parse_args()
    jt.flags.use_cuda = 1
    p = Predictor(args.dataset, args.seed, args.root)
    if args.query:
        query = json.loads(args.query.read_text())
        scores = p.query(**query)
        print(json.dumps([{"dst": int(query["candidates"][j]), "score": float(scores[j])}
                          for j in np.argsort(-scores, kind="stable")]))
    elif args.check:
        u, t, c = p.data.candidates(1, np.array([0]), 24601)
        shuffle = np.random.default_rng(13).permutation(101)
        a = p.query(int(u[0])-p.data.shift, t[0], (c[0]-p.data.shift).tolist())
        b = p.query(int(u[0])-p.data.shift, t[0], (c[0, shuffle]-p.data.shift).tolist())
        np.testing.assert_allclose(a[shuffle], b, rtol=1e-5, atol=1e-5)
        print("101 candidate scores verified under permutation")
    else:
        ids = np.arange(len(p.data.groups[2]))
        s = 0.
        start = perf_counter()
        for offset in range(0, len(ids), CHUNK):
            batch = p.data.candidates(2, ids[offset:offset+CHUNK], 0)
            s += ranks(p.score(*batch)).sum()
        print(json.dumps(dict(dataset=args.dataset, seed=args.seed, count=len(ids),
                              mrr=s / len(ids), seconds=perf_counter()-start)))


if __name__ == "__main__":
    main()
