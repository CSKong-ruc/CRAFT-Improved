"""Extended CRAFT validation grid. Run from the repository root using run-python.sh."""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
import jittor as jt
from evaluate import _validation_positions, VALIDATION_ROW_SEED
from prepare import Data, VALIDATION, CANDIDATE_COUNT
from ranker import GraphHead
from scoring import backbone, restore, craft_scores, head_scores, ranks, fuse, CHUNK

DATASETS = ("GoogleLocal", "ML-20M", "YouTube", "Flickr")
SEEDS = (0, 1, 2)
HEADS = {32: "exp01", 1: "exp02-neg1"}
DECAYS = (0., .025, .05, .1, .15, .25, .5, 1., 2.)
ALPHAS = (0., .125, .25, .5, .75, 1., 1.5, 2., 3., 4., 8., 16.)
VARIANTS = [(d, mix) for mix in (False, True) for d in DECAYS]
COUNT = 16384
TOL = 1e-5
LOCKS = HERE / "locks"
TESTS = HERE / "test"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def models(data, seed):
    key = f"{data.name}-seed{seed}"
    root = Path("runs") / key
    metadata = read(root / "metrics.json")
    cfg = metadata["config"]
    if metadata["smoke_test"] or cfg["dataset"] != data.name or cfg["seed"] != seed:
        raise ValueError(key)
    np.random.seed(seed)
    jt.set_global_seed(seed)
    net = backbone(data, cfg, root / "best.pkl")
    hashes = {"backbone": digest(root / "best.pkl")}
    heads = {}
    for k, folder in HEADS.items():
        path = PROJECT / folder / key
        head = read(path / "head.json")
        if (head["dataset"], head["seed"], head["negatives"]) != (data.name, seed, k):
            raise ValueError(str(path))
        heads[k] = restore(GraphHead(), path / "head.pkl")
        hashes[str(k)] = digest(path / "head.pkl")
    return cfg["validation_negative_seed"], net, heads, hashes


def batches(data, split, rows, vseed, heads):
    for start in range(0, len(rows), CHUNK):
        u, t, cand = data.candidates(split, rows[start:start + CHUNK], vseed)
        x, last = data.index.extract(u, t, cand)
        scores = {k: head_scores(net, x) for k, net in heads.items()}
        yield (u, t, cand, last), scores


def summarize(grid, key, k):
    """Compare all 36 old cells, then select using validation data only."""
    old = read(PROJECT / HEADS[k] / key / "selection.json")
    if old["validation_count"] != COUNT or old["row_seed"] != VALIDATION_ROW_SEED:
        raise ValueError("Different validation rows")
    ii = [VARIANTS.index(tuple(v)) for v in old["variants"]]
    jj = [ALPHAS.index(a) for a in old["alphas"]]
    overlap = grid[np.ix_(ii, jj)]
    error = float(np.max(np.abs(overlap - old["validation_grid"])))
    if error > TOL or overlap.size != 36 or not np.isfinite(grid).all():
        raise RuntimeError(f"{key} {k} old-grid mismatch: {error}")
    i, j = map(int, np.unravel_index(grid.argmax(), grid.shape))
    return {"negatives": k, "validation_grid": grid.tolist(),
            "old_max_error": error, "validation_mrr": float(grid[i, j]),
            "chosen": i, "decay": VARIANTS[i][0], "mix": VARIANTS[i][1],
            "alpha": ALPHAS[j], "temporal_choice": int(grid[:, 0].argmax()),
            "old": {p: old[p] for p in ("decay", "mix", "alpha", "validation_mrr")}}


def validate(data, seed):
    key = f"{data.name}-seed{seed}"
    dest = LOCKS / (key + ".json")
    if dest.exists():
        read(dest)
        return
    timer = perf_counter()
    vseed, net, heads, hashes = models(data, seed)
    rows = _validation_positions(len(data.groups[VALIDATION]), COUNT)
    if len(rows) != COUNT or CANDIDATE_COUNT != 101:
        raise ValueError(key)
    sums = {k: np.zeros((len(VARIANTS), len(ALPHAS)), np.float64) for k in heads}
    query_hash = hashlib.sha256()
    for inputs, structures in batches(data, VALIDATION, rows, vseed, heads):
        for arr in inputs[:3]:
            query_hash.update(arr.tobytes())
        for i, variant in enumerate(VARIANTS):
            seq = craft_scores(net, data, *inputs, variant)
            for k, graph in structures.items():
                for j, alpha in enumerate(ALPHAS):
                    sums[k][i, j] += ranks(fuse(seq, graph, alpha)).sum()
    if not np.array_equal(sums[1][:, 0], sums[32][:, 0]):
        raise RuntimeError("Temporal-only predictions differ")
    results = {str(k): summarize(grid / COUNT, key, k) for k, grid in sums.items()}
    record = dict(dataset=data.name, seed=seed, validation_count=COUNT,
                  validation_seed=vseed, row_seed=VALIDATION_ROW_SEED,
                  validation_fingerprint=query_hash.hexdigest(), weights=hashes,
                  variants=VARIANTS, alphas=ALPHAS, heads=results,
                  wall_seconds=perf_counter() - timer)
    save(dest, record)
    print(key, "locked", [(k, h["decay"], h["mix"], h["alpha"], h["old_max_error"])
                          for k, h in results.items()], round(record["wall_seconds"], 1), flush=True)


def main():
    jt.flags.use_cuda = 1
    with jt.no_grad():
        for name in DATASETS:
            if all((LOCKS / f"{name}-seed{s}.json").exists() for s in SEEDS):
                continue
            print("Loading", name, flush=True)
            data = Data(name)
            for seed in SEEDS:
                validate(data, seed)
            del data
            jt.gc()
    # A manifest across all 24 choices must be present before testing.
    manifest = {}
    for name in DATASETS:
        for seed in SEEDS:
            p = LOCKS / f"{name}-seed{seed}.json"
            record = read(p)
            if record["dataset"] != name or record["seed"] != seed:
                raise ValueError(str(p))
            manifest[p.name] = digest(p)
    save(HERE / "locked.json", manifest)
    print("ALL LOCKED", len(manifest), flush=True)


if __name__ == "__main__":
    main()
