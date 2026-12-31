"""在独立目录训练一个 GraphHead。32 负例组用本次训练的参数绘制逐轮验证曲线。"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import jittor as jt
import numpy as np

import reproduce as base
from evaluate import VALIDATION_ROW_SEED, _validation_positions
from features import FEATURES
from prepare import CANDIDATE_COUNT, VALIDATION, Data
from ranker import (
    LEARNING_RATE, TRAIN_BATCH_SIZE, TRAIN_EPOCHS, TRAIN_NEGATIVES, TRAIN_QUERY_SEED,
    fit, training_candidates,
)
from scoring import CHUNK, head_scores, ranks

VALIDATION_NEGATIVE_SEED = 24601


def training_batch(data, count, negatives):
    """两组均记录正例和首个负例的指纹，便于在评测前检查配对。"""
    src, times, candidates = training_candidates(data, count, train_negatives=negatives)
    pair = hashlib.sha256()
    for array in (src, times, candidates[:, :2]):
        pair.update(array.tobytes())
    features, _ = data.index.extract(src, times, candidates)
    if features.shape != (count, 1 + negatives, len(FEATURES)) or not np.isfinite(features).all():
        raise ValueError("Invalid GraphHead training features")
    return features, pair.hexdigest()


def validation_curve(data, count, model, snapshots, losses):
    """训练结束后才评测。每块候选共用同一份特征，验证不参与优化或早停。"""
    positions = _validation_positions(len(data.groups[VALIDATION]), count)
    if len(positions) != count or len(snapshots) != len(losses):
        raise ValueError("Incomplete validation sample or epoch history")
    fingerprint = hashlib.sha256()
    val_loss = np.zeros(len(losses))
    val_mrr = np.zeros(len(losses))
    with jt.no_grad():
        for start in range(0, count, CHUNK):
            rows = positions[start:start + CHUNK]
            src, times, candidates = data.candidates(VALIDATION, rows, VALIDATION_NEGATIVE_SEED)
            for array in (src, times, candidates):
                fingerprint.update(array.tobytes())
            features, _ = data.index.extract(src, times, candidates)
            for i, state in enumerate(snapshots):
                model.load_state_dict(state)
                scores = head_scores(model, features)
                if scores.shape != (len(rows), CANDIDATE_COUNT):
                    raise ValueError("Unexpected validation score shape")
                log_norm = np.logaddexp.reduce(scores.astype(np.float64), axis=1)
                val_loss[i] += (log_norm - scores[:, 0]).sum()
                val_mrr[i] += ranks(scores).sum()
    curves = [
        dict(epoch=i + 1, train_loss=loss, val_loss=float(val_loss[i] / count),
             val_mrr=float(val_mrr[i] / count))
        for i, loss in enumerate(losses)
    ]
    return {
        "curves": curves,
        "validation_count": count,
        "validation_row_seed": VALIDATION_ROW_SEED,
        "validation_negative_seed": VALIDATION_NEGATIVE_SEED,
        "validation_fingerprint": fingerprint.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=base.PAPER_CONFIG)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--negatives", required=True, type=int, choices=(1, TRAIN_NEGATIVES))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    count, epochs = (1024, 2) if args.smoke else (65_536, TRAIN_EPOCHS)
    folder = args.run_dir / f"head{args.negatives}"
    folder.mkdir(parents=True, exist_ok=False)
    jt.flags.use_cuda = 1
    data = Data(args.dataset)

    # 和原实验一样，先触发 Numba 编译，避免把首次编译计入训练特征提取时间。
    warm = data.groups[0][-4:]
    data.index.extract(data.src[warm], data.t[warm], data.dst[warm, None])
    start = perf_counter()
    features, paired = training_batch(data, count, args.negatives)
    feature_seconds = perf_counter() - start
    snapshots = [] if args.negatives == TRAIN_NEGATIVES else None
    checkpoint = folder / "head.pkl"
    with base.GpuMemory(True) as gpu:
        model, seconds, losses = fit(features, args.seed, checkpoint, epochs, snapshots=snapshots)
    del features
    metadata = {
        "dataset": args.dataset, "seed": args.seed, "smoke_test": args.smoke,
        "train_count": count, "epochs": epochs, "query_seed": TRAIN_QUERY_SEED,
        "negatives": args.negatives, "paired_fingerprint": paired,
        "sampling_policy": "first_valid_of_32" if args.negatives == 1 else "all_32",
        "graph_features": FEATURES, "optimizer": "Adam",
        "batch_size": TRAIN_BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "feature_seconds": feature_seconds, "head_seconds": seconds,
        "loss": losses, "peak_gpu_memory_mib": gpu.peak_mib, "jittor": jt.__version__,
        "weights_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    if snapshots is not None:
        start = perf_counter()
        metadata.update(validation_curve(data, 256 if args.smoke else 16_384, model, snapshots, losses))
        metadata["curve_seconds"] = perf_counter() - start
    temp = folder / "head.tmp.json"
    temp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(folder / "head.json")
    print(f"{folder} loss {losses[0]:.6f} -> {losses[-1]:.6f}", flush=True)


if __name__ == "__main__":
    main()
