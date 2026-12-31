"""Crash-safe CRAFT training snapshots for the fresh runner (trusted local files only)."""
import json


def snapshot(jt, directory, config, model, optimizer, rng, peak_mib):
    # Saving just the best weights would silently lose Adam moments and early stopping.
    # Do not pickle the optimizer's gradient cache or a second reference to the parameters.
    moments = [
        {name: [v.numpy().copy() for v in group[name]] for name in ("m", "values")}
        for group in optimizer.param_groups
    ]
    state = {
        "config": config,
        "history": (directory / "epochs.jsonl").read_text(encoding="utf8"),
        "best": (directory / "best.pkl").read_bytes(),
        "model": {key: value.numpy().copy() for key, value in model.state_dict().items()},
        "adam": {"defaults": {"n_step": optimizer.n_step, "param_groups": moments}},
        "rng": rng.bit_generator.state,
        "peak_mib": peak_mib,
    }
    temporary = directory / "resume.tmp.pkl"
    jt.save(state, str(temporary))
    temporary.replace(directory / "resume.pkl")


def restore_snapshot(jt, directory, config, model, optimizer, rng, gpu):
    state = jt.load(str(directory / "resume.pkl"))
    if state["config"] != config:
        raise ValueError("Training arguments changed. Choose a new output directory.")
    rows = [json.loads(line) for line in state["history"].splitlines()]
    if [r["epoch"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Non-contiguous epoch history")
    best = max(rows, key=lambda r: r["validation_mrr"])
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["adam"])
    rng.bit_generator.state = state["rng"]
    # Jittor does not expose the previous dropout stream in the optimizer snapshot.
    # Use a distinct reproducible stream after resuming, never rewind to epoch 1.
    jt.set_global_seed(config["seed"] + len(rows) * 100003)
    gpu.peak_mib = max(gpu.peak_mib or 0, state["peak_mib"] or 0) or None
    (directory / "best.pkl").write_bytes(state["best"])
    (directory / "epochs.jsonl").write_text(state["history"], encoding="utf8")
    print(f"Restored model, Adam and sampler after epoch {len(rows)}", flush=True)
    return len(rows), best["validation_mrr"], best["epoch"], sum(r["train_seconds"] for r in rows)
