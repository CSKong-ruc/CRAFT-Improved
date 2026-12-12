"""Validation-only model selection and paired full-test replay with fixed negatives."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import jittor as jt

import reproduce as base
from prepare import Data, options
from ranker import GraphHead
from temporal import TemporalCRAFT, source_history

# Fixed before any test execution. The first setting exactly replays CRAFT.
VARIANTS = [(0., False), (.25, False), (0., True), (.25, True)]
ALPHAS = [0., .125, .25, .5, 1., 2., 4., 8., 16.]
CHUNK, BATCH = 4096, 128


def ranks(scores):
    return base.reciprocal_ranks(scores[:, 0], scores[:, 1:])


def restore(net, path):
    state = jt.load(str(path))
    ref = net.state_dict()
    if set(ref) != set(state) or any(tuple(state[k].shape) != tuple(ref[k].shape) for k in ref):
        raise ValueError(f"Incompatible model: {path}")
    net.load_state_dict(state)
    net.eval()
    return net


def backbone(data, cfg, checkpoint):
    model = TemporalCRAFT(
        n_layers=cfg["layers"], n_heads=2, hidden_size=cfg["embedding_size"],
        hidden_dropout_prob=cfg["hidden_dropout"], attn_dropout_prob=cfg["attention_dropout"],
        hidden_act="gelu", layer_norm_eps=1e-12, initializer_range=0.02,
        n_nodes=data.high-data.low+1, max_seq_length=cfg["neighbors"], loss_type="BPR",
        use_pos=True, input_cat_time_intervals=False, output_cat_time_intervals=True,
        output_cat_repeat_times=False, num_output_layer=2,
        emb_dropout_prob=cfg["embedding_dropout"], skip_connection=False)
    model.set_min_idx(int(data.src.min()), data.low)
    return restore(model, checkpoint)


def craft_scores(model, data, src, t, c, last, variant):
    model.decay, mix = variant
    seq, stamps = source_history(data.history, src, t, model.max_seq_length, mix=mix)
    if np.any((seq != 0) & (stamps >= t[:, None])):
        raise AssertionError("Invalid temporal prefix")
    out = []
    for i in range(0, len(c), BATCH):
        sl = slice(i, i+BATCH)
        pos, neg = model.predict(
            src_neighb_seq=jt.array(seq[sl], dtype="int32"),
            src_neighb_seq_len=jt.array(np.count_nonzero(seq[sl], axis=1), dtype="int32"),
            src_neighb_interact_times=jt.array(stamps[sl], dtype="float64"),
            cur_pred_times=jt.array(t[sl], dtype="float64"),
            test_dst=jt.array(c[sl], dtype="int32"),
            dst_last_update_times=jt.array(last[sl], dtype="float64"))
        out.append(jt.concat((pos.reshape(-1, 1), neg.reshape(-1, 100)), dim=1).numpy())
    return np.vstack(out)


def head_scores(net, x):
    # Candidate-wise logits. No positional indicator for the true target.
    return np.vstack([net(jt.array(x[i:i+512])).numpy() for i in range(0, len(x), 512)])


def tune(data, model, net, seed, count):
    n = len(data.groups[1])
    if 0 < count < n:
        ids = np.sort(np.random.default_rng(25843).choice(n, count, replace=False))
    else:
        ids = np.arange(n)
    sums = np.zeros((len(VARIANTS), len(ALPHAS)), dtype=np.float64)
    for i in range(0, len(ids), CHUNK):
        src, t, c = data.candidates(1, ids[i:i+CHUNK], seed)
        x, last = data.index.extract(src, t, c)
        delta = head_scores(net, x)
        for j, v in enumerate(VARIANTS):
            score = craft_scores(model, data, src, t, c, last, v)
            for k, alpha in enumerate(ALPHAS):
                sums[j, k] += ranks(score + alpha * delta).sum()
    scores = sums / len(ids)
    j, k = map(int, np.unravel_index(scores.argmax(), scores.shape))
    return dict(validation_count=len(ids), row_seed=25843, validation_mrr=float(scores[j, k]),
                validation_grid=scores.tolist(), variants=VARIANTS, alphas=ALPHAS,
                chosen=j, decay=VARIANTS[j][0], mix=VARIANTS[j][1], alpha=ALPHAS[k],
                residual_alpha=ALPHAS[int(scores[0].argmax())],
                temporal_choice=int(scores[:, 0].argmax()))


def test(data, model, net, seed, config, limit):
    ids = np.arange(len(data.groups[2]))
    if limit:
        ids = ids[:limit]
    total = dict.fromkeys(["baseline", "prior", "temporal", "residual", "improved"], 0.)
    elapsed = sq = wins = losses = 0.
    jt.sync_all()
    for i in range(0, len(ids), CHUNK):
        # Only the selected model, including its CPU indexing and ranking, is timed.
        start = perf_counter()
        src, t, c = data.candidates(2, ids[i:i+CHUNK], seed)
        x, last = data.index.extract(src, t, c)
        delta = head_scores(net, x)
        selected = config["chosen"]
        z = craft_scores(model, data, src, t, c, last, VARIANTS[selected])
        rr = ranks(z + config["alpha"] * delta)
        jt.sync_all()
        elapsed += perf_counter() - start
        # Reuse identical scores for paired diagnostic arms; never tune on test.
        cache = {selected: z}
        for j in {0, config["temporal_choice"]}:
            if j not in cache:
                cache[j] = craft_scores(model, data, src, t, c, last, VARIANTS[j])
        ref = ranks(cache[0])
        total["baseline"] += ref.sum()
        total["prior"] += ranks(delta).sum()
        total["temporal"] += ranks(cache[config["temporal_choice"]]).sum()
        total["residual"] += ranks(cache[0] + config["residual_alpha"] * delta).sum()
        total["improved"] += rr.sum()
        sq += np.square(rr-ref).sum()
        wins += np.sum(rr > ref)
        losses += np.sum(rr < ref)
        if i % (CHUNK * 25) == 0:
            print(f"test {i+len(src)}/{len(ids)}", flush=True)
    result = {key+"_mrr": float(value/len(ids)) for key, value in total.items()}
    result.update(test_count=len(ids), test_inference_seconds=elapsed,
                  rank_improved=int(wins), rank_worse=int(losses),
                  paired_squared_diff_sum=float(sq))
    return result


def run(args, data, seed):
    key = f"{args.dataset}-seed{seed}"
    path, old = args.root / key, Path("runs") / key
    base_info = json.loads((old/"metrics.json").read_text())
    head = json.loads((path/"head.json").read_text())
    cfg = base_info["config"]
    if base_info["smoke_test"] or cfg["dataset"] != data.name or cfg["seed"] != seed:
        raise ValueError("Wrong baseline or incomplete splits")
    result_path = path / ("smoke.json" if args.limit_test else "metrics.json")
    if result_path.exists():
        raise FileExistsError(result_path)
    np.random.seed(seed)
    jt.set_global_seed(seed)
    with base.GpuMemory(True) as gpu, jt.no_grad():
        model = backbone(data, cfg, old / "best.pkl")
        net = restore(GraphHead(), path / "head.pkl")
        vs = cfg["validation_negative_seed"]
        start = perf_counter()
        choice = tune(data, model, net, vs, args.val_count)
        choice["selection_seconds"] = perf_counter()-start
        # Persist all choices before evaluating even one test query.
        locked = path/("smoke_selection.json" if args.limit_test else "selection.json")
        locked.write_text(json.dumps(choice, indent=2))
        print(key, "locked", choice, flush=True)
        scores = test(data, model, net, vs, choice, args.limit_test)
    replay_difference = abs(scores["baseline_mrr"]-base_info["test_mrr"])
    if not args.limit_test and replay_difference > 1e-5:
        raise RuntimeError(f"Base replay differs: {scores['baseline_mrr']} vs {base_info['test_mrr']}")
    result = dict(dataset=data.name, seed=seed, smoke_test=bool(args.limit_test),
                  original_mrr=base_info["test_mrr"], train_seconds=base_info["train_seconds"],
                  extra_train_seconds=head["feature_seconds"]+head["head_seconds"],
                  peak_gpu_memory_mib=max(gpu.peak_mib or 0, head["peak_gpu_memory_mib"] or 0,
                                          base_info["peak_gpu_memory_mib"] or 0),
                  eval_peak_mib=gpu.peak_mib, base_metrics=str(old/"metrics.json"),
                  candidate_count=101, jittor=jt.__version__, **choice, **scores)
    result_path.write_text(json.dumps(result, indent=2))
    print(key, scores, "replay_difference", replay_difference, flush=True)


if __name__ == "__main__":
    p = options()
    p.add_argument("--val-count", type=int, default=16384, help="0 for all validation rows")
    p.add_argument("--limit-test", type=int, default=0, help="Nonzero only for smoke tests")
    args = p.parse_args()
    if min(args.limit_test, args.val_count) < 0:
        p.error("Counts must be nonnegative")
    jt.flags.use_cuda = 1
    data = Data(args.dataset)
    for seed in args.seeds:
        run(args, data, seed)
