"""Preflight for the report experiments. Run from the checkout root."""
import hashlib
import importlib.metadata as packages
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

# These are the two key files in the pinned upstream checkout, after the PReLU fix.
UPSTREAM = {
    "models/craft.py": "2b0f73406bb63a03a63dc66bf59bf5046be3225d2d88c73d359a6d31e41d65fb",
    "dense/MLP.py": "7b4c3b2a62e61d424890dbca844e836290430d5e0f2cb75adbf71be679ea924f",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_data(names, download=False):
    """Never let an untracked validation candidate file override the seeded policy."""
    for name in names:
        extra = Path("data") / name / f"{name}_val_ns.npy"
        if extra.exists():
            raise ValueError(f"Unexpected {extra}. Move it aside for the report protocol (seed 24601).")
    if download:
        subprocess.run(["bash", "download-data.sh", *names], check=True)
    fingerprints = {}
    for line in Path("data.sha256").read_text().splitlines():
        expected, path = line.split()
        if Path(path).parent.name not in names:
            continue
        if not Path(path).is_file() or sha(path) != expected:
            raise ValueError(f"Missing or modified {path}. Back it up and run bash download-data.sh.")
        fingerprints[path] = expected
    if len(fingerprints) != 2 * len(names):
        raise ValueError("Incomplete data.sha256")
    return fingerprints


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def check_system():
    """Keep GPU imports out of the experiment driver and its CPU-only tests."""
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        raise RuntimeError("Use Python 3.12 on Linux as specified in SETUP.md.")
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal():
        raise ValueError("Choose a single GPU, e.g. CUDA_VISIBLE_DEVICES=0")
    for tool in ("nvidia-smi", "/usr/bin/g++", "./cuda/bin/nvcc"):
        if not shutil.which(tool):
            raise RuntimeError(f"Missing {tool}. See bash setup.sh and CUDA_HOME.")
    for folder in ("include", "lib"):
        if not Path("cuda/targets/x86_64-linux", folder).is_dir():
            raise RuntimeError(f"Missing CUDA Toolkit {folder} directory")
    for file, expected in UPSTREAM.items():
        path = Path("JittorGeometric/jittor_geometric/nn") / file
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError(f"Check {path} against upstream-commit.txt and jittor-prelu-compat.patch.")
    mismatched = []
    for spec in Path("requirements.lock").read_text().splitlines():
        name, expected = spec.split("==")
        try:
            version = packages.version(name)
        except packages.PackageNotFoundError:
            version = "missing"
        if version != expected:
            mismatched.append(f"{name} {version} (expected {expected})")
    if mismatched:
        raise RuntimeError("Install requirements.lock with env/bin/python -m pip install -r requirements.lock. "
                           + ", ".join(mismatched))
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    import jittor as jt
    from jittor_geometric.nn.models.craft import CRAFT
    jt.flags.use_cuda = 1
    if jt.ones((1,)).item() != 1 or not CRAFT:
        raise RuntimeError("Jittor GPU check failed")
    return {
        "python": platform.python_version(), "jittor": jt.__version__,
        "upstream": Path("upstream-commit.txt").read_text().strip(),
        "requirements_sha256": sha("requirements.lock"),
        "g++": output("/usr/bin/g++", "-dumpfullversion"),
        "nvcc": output("cuda/bin/nvcc", "--version").splitlines()[-2:],
        "gpu": output("nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                      "--query-gpu=name,driver_version", "--format=csv,noheader"),
    }


if __name__ == "__main__":
    print("ENVIRONMENT " + json.dumps(check_system()))
