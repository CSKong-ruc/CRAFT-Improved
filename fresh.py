"""Run the CRAFT report from raw data. Use bash run-experiments.sh --help."""
import argparse
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import strftime
from uuid import uuid4

from fresh_env import check_data, sha
from improved.fresh_report import build

DATASETS = ("GoogleLocal", "ML-20M", "YouTube", "Flickr")
SEEDS = (0, 1, 2)
SOURCES = (
    "reproduce.py", "training_checkpoint.py", "run-python.sh", "fresh.py", "fresh_env.py",
    "improved/prepare.py", "improved/evaluate.py", "improved/features.py", "improved/temporal.py",
    "improved/ranker.py", "improved/scoring.py", "improved/fresh_grid.py", "improved/fresh_eval.py",
    "improved/fresh_train.py",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "smoke", "single", "full"),
                   help="Preflight only, reduced end-to-end, one complete run, or four datasets x three seeds")
    p.add_argument("--dataset", choices=DATASETS, help="Default GoogleLocal, check defaults to all")
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--output", type=Path, help="New experiment directory or an interrupted run")
    p.add_argument("--backbones", type=Path, help="Optional trusted directory of complete CRAFT runs")
    p.add_argument("--published-heads", action="store_true", help="Reuse published heads, omit epoch validation")
    p.add_argument("--offline", action="store_true", help="Do not download missing dataset files")
    args = p.parse_args()
    if args.mode == "full" and (args.dataset or args.seed is not None):
        p.error("full always uses all datasets and seeds. Use single to select one.")
    if args.mode in ("check", "smoke") and (args.backbones or args.published_heads):
        p.error("Reusing weights requires single or full.")
    if args.mode == "check" and (args.output or args.seed is not None):
        p.error("check does not train or write experiment files.")
    return args


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def backup(path):
    """Quarantine partial outputs rather than overwriting the previous attempt."""
    if path.exists():
        dest = path.with_name(f"{path.name}.previous-{uuid4().hex[:8]}")
        path.rename(dest)
        print(f"Preserved incomplete output in {dest}", flush=True)


def environment():
    # The driver never holds a CUDA context while a child is running.
    result = subprocess.run([sys.executable, "fresh_env.py"], text=True, stdout=subprocess.PIPE, check=True)
    line = next(s for s in result.stdout.splitlines() if s.startswith("ENVIRONMENT "))
    return json.loads(line.removeprefix("ENVIRONMENT "))


def sources(args, keys):
    """Hash only explicitly requested external weights. Default runs require no archived files."""
    assets = {}
    if args.backbones:
        for name, seed in keys:
            key = f"{name}-seed{seed}"
            src = args.backbones / key
            meta = read(src / "metrics.json")
            cfg = meta["config"]
            expected = dict(dataset=name, seed=seed, epochs=200, patience=15,
                            validation_negative_seed=24601, eval_batch_size=128, lr=0.0001)
            from reproduce import PAPER_CONFIG
            expected.update(zip(("neighbors", "layers", "batch_size", "embedding_size",
                                 "hidden_dropout", "attention_dropout", "embedding_dropout"), PAPER_CONFIG[name]))
            if (meta["smoke_test"] or meta["candidate_count"] != 101
                    or meta["evaluated_split_counts"] != meta["official_split_counts"]
                    or not 0 < meta["test_mrr"] <= 1
                    or any(cfg.get(k) != v for k, v in expected.items())):
                raise ValueError(f"Incomplete or incompatible CRAFT model: {src}")
            assets[key + "/backbone"] = {
                filename: sha(src / filename) for filename in ("best.pkl", "metrics.json", "epochs.jsonl")
                if filename != "epochs.jsonl" or (src / filename).exists()
            }
    if args.published_heads:
        known = {p: digest for digest,p in (line.split() for line in Path("published-heads.sha256").read_text().splitlines())}
        for name, seed in keys:
            key = f"{name}-seed{seed}"
            for n, folder in [(1, "exp02-neg1"), (32, "exp01")]:
                files = {}
                for f in ("head.json", "head.pkl"):
                    src = Path("improved", folder, key, f)
                    files[f] = sha(src)
                    if files[f] != known[src.as_posix()]:
                        raise ValueError(f"Different published weights or metadata: {src}")
                assets[f"{key}/head{n}"] = files
    return assets


def protect_run(output, config):
    """A repeat invocation can resume this exact experiment, never adopt an unrelated directory."""
    path = output / "config.json"
    if path.exists():
        old = read(path)
        if config != old:
            changed = sorted(k for k in set(config) | set(old) if config.get(k) != old.get(k))
            raise ValueError(f"Inputs changed ({', '.join(changed)}). Use a new --output.")
    else:
        if any(p.name != ".lock" for p in output.iterdir()):
            raise ValueError(f"Refusing nonempty output without config.json: {output}")
        write(path, config)


def stage(job, name, artifact, filenames, inputs, action):
    """The completion receipt binds upstream inputs and every required file."""
    receipt = job / (name + ".done.json")
    def digests():
        paths = [artifact / p for p in filenames] if filenames else [artifact]
        if any(not p.is_file() or not p.stat().st_size for p in paths):
            raise ValueError(f"Incomplete {name} in {job}. Check the logs.")
        return {p.name: sha(p) for p in paths}

    if receipt.exists():
        prior = read(receipt)
        if prior["inputs"] != inputs or prior["outputs"] != digests():
            raise ValueError(f"Changed {name} artifacts in {job}. Restore the originals or use a new --output.")
        print(f"Verified {job.name} {name}, skipping", flush=True)
        return sha(receipt)

    if name == "backbone" and (artifact / "resume.pkl").is_file():
        # A parent process can be interrupted after the worker writes metrics but
        # before the receipt is durable. Keep its last snapshot, only replay evaluation.
        backup(artifact / "metrics.json")
    else:
        backup(artifact)
    print(f"[{strftime('%H:%M:%S')}] {job.name} {name}", flush=True)
    action()
    write(receipt, dict(inputs=inputs, outputs=digests()))
    if name == "backbone":
        (artifact / "resume.pkl").unlink(missing_ok=True)
    return sha(receipt)


def execute(job, name, script, *args):
    command = [sys.executable, "-u", script, *map(str,args)]
    with (job / f"{name}.log").open("a", encoding="utf8") as log:
        print("Command:", *command, file=log, flush=True)
        with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              errors="replace") as child:
            for line in child.stdout:
                log.write(line)
                log.flush()
                if not line.startswith(("[i ", "[w ", "Compiling Operators")) and line.strip():
                    print(line, end="", flush=True)
            if child.wait():
                raise RuntimeError(f"{name} failed. See {log.name}, fix the cause and repeat the same command.")


def copy_weights(src, dst, hashes):
    dst.mkdir()
    for filename, expected in hashes.items():
        shutil.copyfile(src / filename, dst / filename)
        if sha(dst / filename) != expected:
            raise RuntimeError(f"Weight source changed during copy: {src}")


def train(args, job, common, assets, config_hash):
    smoke = args.mode == "smoke"
    checkpoint = job / "backbone"
    base_options = ["--data-root", "data", "--output", checkpoint,
                    "--patience", 15, "--epochs", 2 if smoke else 200,
                    "--resume-every", 1 if smoke else 5]
    if smoke:
        base_options += ["--limit-train", 800, "--limit-val", 256, "--limit-test", 256]
    jobs = [("backbone", ["metrics.json", "best.pkl", "epochs.jsonl"], args.backbones)]
    jobs += [(f"head{n}", ["head.pkl","head.json"], Path("improved", folder) if args.published_heads else None)
             for n,folder in [(1,"exp02-neg1"), (32,"exp01")]]
    completed = {}
    for name, files, src in jobs:
        artifact = job / name
        if src:
            hashes = assets[f"{job.name}/{name}"]
            files = list(hashes)
            action = partial(copy_weights, src / job.name, artifact, hashes)
        elif name == "backbone":
            action = partial(execute, job, name, "reproduce.py", *common, *base_options)
        else:
            action = partial(execute, job, name, "improved/fresh_train.py", *common,
                             "--negatives", name[4:], "--run-dir", job, *(["--smoke"] if smoke else []))
        completed[name] = stage(job, name, artifact, files, {"config":config_hash}, action)
    return completed


def run(args, output, keys, config):
    protect_run(output, config)
    smoke = args.mode == "smoke"
    cfg_hash = sha(output / "config.json")
    dirs = []
    locks = {}
    for dataset, seed in keys:
        job = output / f"{dataset}-seed{seed}"
        dirs.append(job)
        job.mkdir(exist_ok=True)
        common = ["--dataset", dataset, "--seed", seed]
        inputs = train(args, job, common, config["assets"], cfg_hash)
        opts = [*common, "--run-dir", job] + (["--smoke"] if smoke else [])
        locks[job.name] = stage(
            job, "validation", job/"validation.json", [], inputs,
            lambda: execute(job, "validation", "improved/fresh_eval.py", *opts, "--phase", "validation"),
        )
    # All validation choices must be fixed before evaluating the fused candidates.
    for (dataset, seed), job in zip(keys, dirs):
        opts = ["--dataset", dataset, "--seed", seed, "--run-dir", job]
        if smoke:
            opts.append("--smoke")
        stage(job, "test", job/"test.json", [], {"validation":locks[job.name]},
              lambda: execute(job, "test", "improved/fresh_eval.py", *opts, "--phase", "test"))
        if read(job/"test.json")["validation_sha256"] != sha(job/"validation.json"):
            raise ValueError(f"Test is not bound to the current validation file: {job}")
    summary = output/"summary"
    pending = Path(tempfile.mkdtemp(prefix=".summary-", dir=output))
    build(dirs, pending, smoke)
    if (summary.is_dir() and sorted(summary.iterdir()) == sorted(summary / p.name for p in pending.iterdir())
            and all(sha(summary/p.name) == sha(p) for p in pending.iterdir())):
        shutil.rmtree(pending)
    else:
        backup(summary)
        pending.rename(summary)
    print(f"Report: {summary/'REPORT.md'}", flush=True)


def main():
    import fcntl
    args = parse_args()
    names = DATASETS if args.mode=="full" or (args.mode=="check" and not args.dataset) else (args.dataset or DATASETS[0],)
    seeds = SEEDS if args.mode=="full" else (args.seed or 0,)
    keys = [(name, seed) for name in names for seed in seeds]
    print("Checking environment and dataset hashes...", flush=True)
    env = environment()
    data = check_data(names, download=not args.offline)
    if args.mode == "check":
        print(env)
        print(f"Verified {len(data)} input files")
        return
    label = "full" if args.mode == "full" else f"{args.mode}-{names[0]}-seed{seeds[0]}"
    output = args.output or Path("replay-output", label)
    output.mkdir(parents=True, exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(mode=args.mode, datasets=list(names), seeds=list(seeds), data=data,
                      validation_row_seed=25843, validation_negative_seed=24601,
                      permutation_seed=261216, candidates=101, environment=env,
                      code={p:sha(p) for p in SOURCES}, assets=sources(args,keys))
        run(args,output,keys,config)


if __name__ == "__main__":
    main()
