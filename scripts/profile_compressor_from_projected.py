"""Collect the C2 acceptance matrix with CANN msprof and the supplied copy probe."""

import argparse
import ast
import csv
import json
import os
import subprocess
import sys

from pathlib import Path
from statistics import mean
from time import perf_counter_ns
from types import ModuleType

from tests.performance.functions.test_compressor_from_projected import MATRIX
from tests.performance.functions.test_compressor_from_projected import copy_bandwidth

WARMUP = 3
REPEATS = 7
KERNELS = ("_pool_kernel", "_cache_update_kernel")


def upstream_operator(path, torch):
    import triton
    import triton.language as tl

    names = {"_pooled_blocked", *KERNELS, "compressor_from_projected"}
    source = ast.parse(path.read_text(), filename=str(path))
    source.body = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in source.body} != names:
        raise ValueError("The source needs the four projected compressor functions from vllm-ascend fc871e304")
    module = ModuleType("_vllm_projected_baseline")
    module.__file__ = str(path)
    vars(module).update(torch=torch, triton=triton, tl=tl, STATE_RING_ROWS=32)
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), "exec"), vars(module))
    return module.compressor_from_projected


def workload(torch, operator, requests, used, dim, cores):
    generator = torch.Generator().manual_seed(7)
    tokens = requests * used
    kv = torch.randn(tokens, dim, generator=generator).npu()
    scores = (torch.randn(tokens, dim, generator=generator) * 3).npu()
    state = torch.randn(requests + 2, 32, 2 * dim, generator=generator).npu()
    out = torch.empty(tokens, dim, dtype=torch.bfloat16, device="npu")
    metadata = torch.zeros(5, requests, dtype=torch.int32)
    metadata[1] = used
    metadata[3] = torch.arange(requests, dtype=torch.int32) * used
    metadata[4] = torch.arange(1, requests + 1, dtype=torch.int32)
    controls = metadata.npu()
    rows = min(used, 32)
    offsets = torch.arange(used - rows, used)
    sources = ((torch.arange(requests) * used)[:, None] + offsets).flatten().npu()
    destinations = ((torch.arange(1, requests + 1) * 32)[:, None] + offsets % 32).flatten().npu()
    prepared = torch.cat((kv[sources], scores[sources]), dim=1)
    used_pairs = used // 2 * 2
    pairs_k = kv.view(requests, used, dim)[:, :used_pairs].reshape(requests, -1, 2, dim)
    pairs_s = scores.view(requests, used, dim)[:, :used_pairs].reshape(requests, -1, 2, dim)
    complete = out.view(requests, used, dim)[:, 1:used_pairs:2]
    state_rows = state.view(-1, 2 * dim)

    def triton_call():
        return operator(
            kv,
            scores,
            state,
            controls,
            out,
            max_query_len=used,
            num_cores=cores,
            prev_rows=None,
            prev_row_indices=None,
        )

    def torch_pool():
        out.zero_()
        complete.copy_((pairs_s.softmax(dim=2) * pairs_k).sum(dim=2).to(torch.bfloat16))

    def torch_ring():
        state_rows.index_copy_(0, destinations, prepared)

    def torch_full():
        torch_pool()
        state_rows.index_copy_(0, destinations, torch.cat((kv[sources], scores[sources]), dim=1))

    return triton_call, torch_pool, torch_ring, torch_full


def durations(torch, function):
    for _ in range(WARMUP):
        function()
    torch.npu.synchronize()
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(REPEATS)]
    elapsed = []
    for start, end in events:
        start.record()
        before = perf_counter_ns()
        function()
        end.record()
        torch.npu.synchronize()
        elapsed.append((perf_counter_ns() - before) / 1_000)
    return {
        "event_us": mean(start.elapsed_time(end) * 1000 for start, end in events),
        "e2e_us": mean(elapsed),
    }


def run(args):
    import torch
    import torch_npu  # noqa: F401

    from mojo_opset.functions import compressor_from_projected

    torch.npu.set_device(args.device)
    properties = torch.npu.get_device_properties(args.device)
    cores = getattr(properties, "vector_core_num", None) or properties.multi_processor_count
    operator = upstream_operator(args.baseline_source, torch) if args.mode == "vllm" else compressor_from_projected
    if args.phase == "collect" and args.mode != "torch":
        # Measured runs reuse the cache populated by the separate warm process.
        def no_ccec(event, arguments):
            if event == "subprocess.Popen" and Path(arguments[0]).name == "ccec":
                raise RuntimeError("A measured process attempted to run ccec")

        sys.addaudithook(no_ccec)

    rows = {}
    if args.mode == "torch":
        bandwidth = inspect_copy_bandwidth()
        rows["copy_bytes_per_second"] = bandwidth
    for label, requests, used, dim, _ in MATRIX:
        call, pool, ring, full = workload(torch, operator, requests, used, dim, cores)
        if args.mode == "torch":
            rows[label] = {
                "pool": durations(torch, pool),
                "ring": durations(torch, ring),
                "full": durations(torch, full),
            }
        elif args.mode == "torch-ring":
            rows[label] = durations(torch, ring)
        else:
            if args.phase == "warm":
                for _ in range(WARMUP):
                    call()
                torch.npu.synchronize()
            else:
                rows[label] = durations(torch, call)
        print(label, rows.get(label, "warm"), flush=True)
    if args.phase in {"collect", "timing"}:
        kind = "profile-events" if args.phase == "collect" else "events"
        (args.output / f"{args.mode}-{kind}.json").write_text(json.dumps(rows, indent=2) + "\n")


def inspect_copy_bandwidth():
    # Call the very same calibration function as the supplied pytest fixture.
    # The fixture only consumes the target element of perf_environment.
    return copy_bandwidth.__wrapped__((None, None, "npu", None))


def kernel_rows(path, names):
    records = {name: [] for name in names}
    files = sorted(path.rglob("op_summary*.csv"))
    if not files:
        raise ValueError(f"No msprof op_summary CSV in {path}")
    for file in files:
        with file.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                op = row.get("Op Name", "")
                for name in names:
                    if op.startswith(name) or (name == "IndexCopy" and name.lower() in op.lower()):
                        records[name].append(row)
    for name, rows in records.items():
        expected = len(MATRIX) * (WARMUP + REPEATS)
        if len(rows) != expected:
            raise ValueError(f"{path}: expected {expected} launches of {name}, got {len(rows)}")
        rows.sort(key=lambda row: float(row["Task Start Time(us)"]))
    return records


def summarize(args):
    readings = {mode: kernel_rows(args.output / mode, KERNELS) for mode in ("mojo", "vllm")}
    index_copy = kernel_rows(args.output / "torch-ring", ("IndexCopy",))["IndexCopy"]
    events = {mode: json.loads((args.output / f"{mode}-events.json").read_text()) for mode in ("mojo", "vllm", "torch")}
    bandwidth = events["torch"]["copy_bytes_per_second"]
    summary = []
    for case, (label, requests, used, dim, k2_line) in enumerate(MATRIX):
        start = case * (WARMUP + REPEATS) + WARMUP
        stop = start + REPEATS
        times = {}
        for mode in readings:
            pool, ring = (readings[mode][name][start:stop] for name in KERNELS)
            times[mode] = {
                "k2_us": mean(float(row["Task Duration(us)"]) for row in pool),
                "k3_us": mean(float(row["Task Duration(us)"]) for row in ring),
                **events[mode][label],
            }
        # All performance cases start at an even position, so residual is zero.
        k2_bytes = 10 * requests * used * dim
        k3_bytes = 8 * dim * requests * min(used, 32)
        mojo = times["mojo"]
        torch_times = events["torch"][label]
        k2_mbu = k2_bytes / (mojo["k2_us"] * 1e-6 * bandwidth)
        k3_mbu = k3_bytes / (mojo["k3_us"] * 1e-6 * bandwidth)
        if k2_line is None:
            k2_pass = (
                mojo["k2_us"] <= torch_times["pool"]["event_us"] and mojo["e2e_us"] <= torch_times["full"]["e2e_us"]
            )
        else:
            k2_pass = k2_mbu >= k2_line
        index_copy_us = mean(float(row["Task Duration(us)"]) for row in index_copy[start:stop])
        k3_pass = k3_mbu >= 0.60 if k3_bytes >= 16_000_000 else mojo["k3_us"] <= index_copy_us
        summary.append(
            {
                "configuration": label,
                "k2_bytes": k2_bytes,
                "k3_bytes": k3_bytes,
                "k2_mbu": k2_mbu,
                "k3_mbu": k3_mbu,
                "k2_pass": k2_pass,
                "k3_pass": k3_pass,
                **times,
                "torch": {**torch_times, "index_copy_us": index_copy_us},
            }
        )
    if args.a2_report:
        reference_cases = json.loads(args.a2_report.read_text())["cases"]
        a2_by_shape = {case["configuration"]: case for case in reference_cases}
        for row in summary:
            a2 = a2_by_shape[row["configuration"]]
            if (row["k2_bytes"], row["k3_bytes"]) != (a2["k2_bytes"], a2["k3_bytes"]):
                raise ValueError(f"A2 workload byte counts differ for {row['configuration']}")
            row["a2"] = {name: a2["mojo"][name] for name in ("k2_us", "k3_us")}
            row["speedup_over_a2"] = {name: value / row["mojo"][name] for name, value in row["a2"].items()}

    report = {"copy_bytes_per_second": bandwidth, "warmup": WARMUP, "samples": REPEATS, "cases": summary}
    (args.output / "kernel-report.json").write_text(json.dumps(report, indent=2) + "\n")
    for row in summary:
        print(row["configuration"], row["k2_pass"], row["k3_pass"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("all", "warm", "collect", "timing", "summary"))
    parser.add_argument("--mode", choices=("mojo", "vllm", "torch", "torch-ring"))
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-source", required=True, type=Path)
    parser.add_argument("--a2-report", type=Path, help="Compare per-kernel times against the verified A2 report")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.baseline_source = args.baseline_source.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "all":
        cache = Path(os.environ.setdefault("TRITON_CACHE_DIR", str(args.output / "triton-cache")))
        base = [
            sys.executable,
            "-m",
            "scripts.profile_compressor_from_projected",
            "--device",
            str(args.device),
            "--output",
            str(args.output),
            "--baseline-source",
            str(args.baseline_source),
        ]
        cache_report = {}
        for mode in ("mojo", "vllm"):
            command = base + ["--mode", mode]
            before = set(cache.glob("*/__grp__*.json"))
            subprocess.run(command + ["--phase", "warm"], check=True)
            warmed = set(cache.glob("*/__grp__*.json"))
            subprocess.run(
                [
                    "msprof",
                    f"--output={args.output / mode}",
                    "--task-time=on",
                    "--ai-core=off",
                    "--ascendcl=off",
                    *command,
                    "--phase",
                    "collect",
                ],
                check=True,
            )
            profiled = set(cache.glob("*/__grp__*.json"))
            cache_report[mode] = {
                "new_entries_during_warmup": sorted(str(path.relative_to(cache)) for path in warmed - before),
                "new_entries_during_profiling": sorted(str(path.relative_to(cache)) for path in profiled - warmed),
            }
            subprocess.run(command + ["--phase", "timing"], check=True)
        (args.output / "jit-cache.json").write_text(json.dumps(cache_report, indent=2) + "\n")
        subprocess.run(base + ["--mode", "torch", "--phase", "timing"], check=True)
        subprocess.run(
            [
                "msprof",
                f"--output={args.output / 'torch-ring'}",
                "--task-time=on",
                "--ai-core=off",
                "--ascendcl=off",
                *base,
                "--mode",
                "torch-ring",
                "--phase",
                "collect",
            ],
            check=True,
        )
        summarize(args)
    elif args.phase == "summary":
        summarize(args)
    else:
        if args.mode is None:
            parser.error("--mode is required for warm and collect phases")
        run(args)


if __name__ == "__main__":
    main()
