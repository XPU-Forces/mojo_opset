"""Collect one isolated msprof trace per shape and unprofiled A/B wall controls."""

import argparse
import json
import shutil
import socket
import subprocess
import sys

from pathlib import Path

from . import SHAPES
from . import check_counts
from .report import calibration
from .report import profiler_flush_bytes


def logged(cmd, path):
    with path.open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new evidence directory")
    parser.add_argument("--suite", type=Path, required=True, help="unmodified PR559 --perf-output JSON")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--provider", choices=("mojo", "upstream"), default="mojo")
    args = parser.parse_args()
    check_counts(args.warmup, args.repeats)
    env, host, _, _ = calibration(args.suite)
    flush_bytes = profiler_flush_bytes(args.suite)
    if host != socket.gethostname():
        raise ValueError("Run on the same host as the bandwidth fixture")
    if not shutil.which("msprof") or not shutil.which("npu-smi"):
        raise RuntimeError("Source CANN and check msprof and npu-smi on PATH")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.suite, root / "suite.json")
    logged(["npu-smi", "info"], root / "npu-smi.txt")
    logged(["git", "rev-parse", "HEAD"], root / "revision.txt")
    logged(["git", "status", "--porcelain"], root / "status.txt")
    for label, shape in SHAPES.items():
        print(f"Measuring {label} on NPU {env['device_index']}", flush=True)
        directory = root / label
        directory.mkdir()
        worker = [sys.executable, "-m", "scripts.compressor.worker"]
        config = [str(directory), label, str(env["device_index"]), str(args.warmup), str(args.repeats), args.provider]
        cmd = [
            "msprof",
            f"--output={directory / 'raw'}",
            "--type=text",
            "--task-time=on",
            "--ai-core=off",
            *worker,
            "profile",
            *config,
            "--flush-bytes",
            str(flush_bytes),
        ]
        (directory / "command.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
        logged(cmd, directory / "msprof.log")
        if not (directory / "profile.json").is_file():
            raise RuntimeError(f"{label}: incomplete worker, see {directory / 'msprof.log'}")
        if "pool" in shape.references:
            logged([*worker, "wall", *config], directory / "wall.log")
    logged(["npu-smi", "info"], root / "npu-smi-after.txt")


if __name__ == "__main__":
    main()
