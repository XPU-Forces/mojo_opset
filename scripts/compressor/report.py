"""Reduce A5 msprof captures into separate K2/K3 gates. Also usable on a CPU host."""

import argparse
import hashlib
import json

from pathlib import Path

from . import SHAPES
from . import check_counts
from .op_summary import extract
from .op_summary import positive
from .op_summary import timings


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def profiler_flush_bytes(path):
    """Mirror the profiler policy recorded by the benchmark fixture."""
    try:
        size = read(path)["measurement"]["cache"]["profiler"]["flush_bytes"]
    except KeyError as exc:
        raise ValueError(f"{path}: missing suite profiler cache policy") from exc
    if type(size) is not int or size < 0 or size % 4:
        raise ValueError(f"{path}: invalid profiler flush size")
    return size


def calibration(path):
    """Read the suite fixture result, never a hand-entered bandwidth or span."""
    report = read(path)
    env = report["environment"]
    if (
        report["exitstatus"] != 0
        or report["skipped"]
        or not env["target"].startswith("npu.a5")
        or not env["device_name"].replace(" ", "").startswith("Ascend950")
    ):
        raise ValueError(f"{path}: expected a successful, unskipped Ascend 950 run")
    bandwidths = set()
    shapes = set()
    spans = {}
    for case in report["cases"]:
        p = case["parameters"]
        if p["op"] != "compressor_from_projected" or p["implementation"] != "triton":
            raise ValueError(f"{path}: unexpected operation or implementation")
        key = (p["requests"], p["used"], p["dim"])
        label = next(name for name, s in SHAPES.items() if key == (s.requests, s.used, s.dim))
        shape = SHAPES[label]
        if label in shapes or p["tokens"] != shape.tokens or p["io_bytes"] != sum(shape.io_bytes()):
            raise ValueError(f"{path}: duplicate shape or invalid accounting for {label}")
        shapes.add(label)
        bandwidths.add(positive(p["copy_bandwidth_bytes_per_s"]))
        spans[label] = case["metrics"].get("profiler_span_us", {}).get("median")
    if len(bandwidths) != 1 or shapes != SHAPES.keys():
        raise ValueError(f"{path}: require all eight cases with one copy_bandwidth measurement")
    return env, report["host"], bandwidths.pop(), spans


def grade(shape, samples, bandwidth):
    """Only Task Duration means enter MBU. Small K2 additionally requires wall time."""
    gates = {}
    for stage, name, moved, line in zip(("K2", "K3"), ("pool", "index_copy"), shape.io_bytes(), shape.limits):
        mean = positive(samples[stage]["mean_us"])
        ideal = moved * 1e6 / positive(bandwidth)
        mbu = ideal / mean
        budget = ideal / line if line is not None else positive(samples[name]["mean_us"])
        gates[stage] = dict(bytes=moved, mean_us=mean, mbu=mbu, line=line, budget_us=budget, passed=mean <= budget)
    if "pool" in shape.references:
        speed = positive(samples["candidate"]["mean_us"])
        eager = positive(samples["eager"]["mean_us"])
        gates["E2E"] = dict(mean_us=speed, budget_us=eager, passed=speed <= eager)
        gates["K2"]["passed"] &= gates["E2E"]["passed"]
    return gates


def reduce_capture(root):
    env, host, bandwidth, spans = calibration(root / "suite.json")
    flush_bytes = profiler_flush_bytes(root / "suite.json")
    if not (root / "npu-smi.txt").read_text(encoding="utf-8").strip():
        raise ValueError("Missing npu-smi information")
    rows = {}
    run = None
    for label, shape in SHAPES.items():
        directory = root / label
        info = read(directory / "profile.json")
        if info["flush_bytes"] != flush_bytes:
            raise ValueError(f"{label}: profiler cache policy differs from the suite")
        warmup, repeats = info["warmup"], info["repeats"]
        check_counts(warmup, repeats)
        identity = {
            k: info[k]
            for k in (
                "host",
                "device_name",
                "device_index",
                "torch",
                "triton",
                "cores",
                "provider",
                "kernel_sha256",
                "warmup",
                "repeats",
            )
        }
        if (
            info["label"] != label
            or info["host"] != host
            or any(info[k] != env[k] for k in ("device_name", "device_index", "torch"))
            or (run and identity != run)
        ):
            raise ValueError(f"{label}: inconsistent capture, build or calibration environment")
        run = identity
        if any(event["iteration"] >= warmup for event in info["jit"]):
            raise ValueError(f"{label}: compilation or cache lookup inside measured samples")
        files = list((directory / "raw").rglob("op_summary*.csv"))
        if len(files) != 1:
            raise ValueError(f"{label}: expected one op_summary CSV, found {len(files)}")
        path = files[0]
        samples = extract(path, warmup, repeats, shape.references)
        if "pool" in shape.references:
            wall = read(directory / "wall.json")
            if wall["label"] != label or any(wall[k] != v for k, v in identity.items()):
                raise ValueError(f"{label}: E2E environment differs from msprof")
            for name in ("candidate", "eager"):
                samples[name] = timings(wall["wall_us"][name], warmup, repeats)
        gates = grade(shape, samples, bandwidth)
        rows[label] = dict(
            gates=gates,
            passed=all(g["passed"] for g in gates.values()),
            csv=str(path.relative_to(root)),
            csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            profiler_span_us_reference_only=spans[label] if info["provider"] == "mojo" else None,
            samples=samples,
            jit=info["jit"],
            flush_bytes=info["flush_bytes"],
        )
    return dict(run=run, bandwidth_bytes_per_s=bandwidth, rows=rows, passed=all(r["passed"] for r in rows.values()))


def compare(after, before):
    for key in ("host", "device_name", "device_index", "torch", "triton", "cores", "warmup", "repeats"):
        if after["run"][key] != before["run"][key]:
            raise ValueError(f"Incomparable runs, different {key}")
    for label, row in after["rows"].items():
        original = before["rows"][label]
        if row["flush_bytes"] != original["flush_bytes"]:
            raise ValueError(f"{label}: different cache policy")
        row["before"] = original["gates"]
    after["before"] = before["run"]
    after["before_bandwidth_bytes_per_s"] = before["bandwidth_bytes_per_s"]


def markdown(result):
    run = result["run"]
    flush_bytes = next(iter(result["rows"].values()))["flush_bytes"]
    lines = [
        "# compressor_from_projected on Ascend 950",
        "",
        f"{run['device_name']} · {run['provider']} · {run['cores']} vector cores · "
        f"{run['warmup']} warmup + {run['repeats']} measured calls per shape.",
        f"BF16 copy bandwidth {result['bandwidth_bytes_per_s'] / 1e9:.4f} GB/s (5 + 30). "
        f"Profiler flush per call {flush_bytes} bytes.",
        "K2 and K3 use mean Task Duration in µs. Relative limits use the sum of torch device tasks.",
        "",
        "| Shape | Stage | Bytes | Before µs | Mean µs | Speedup | MBU | Gate | Limit µs | Result |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for label, row in result["rows"].items():
        for key, gate in row["gates"].items():
            old = row.get("before", {}).get(key, {}).get("mean_us")
            prior = f"{old:.4f}" if old else "—"
            speedup = f"{old / gate['mean_us']:.3f}×" if old else "—"
            mbu = f"{gate['mbu']:.2%}" if key != "E2E" else "—"
            rule = f"{gate['line']:.0%}" if gate.get("line") else {"K2": "A + E2E", "K3": "B", "E2E": "torch"}[key]
            verdict = "PASS" if gate["passed"] else "FAIL"
            lines.append(
                f"| {label} | {key} | {gate.get('bytes', '—')} | {prior} | {gate['mean_us']:.4f} | "
                f"{speedup} | {mbu} | {rule} | {gate['budget_us']:.4f} | {verdict} |"
            )
    lines.extend(["", "## Capture checks", ""])
    for label, row in result["rows"].items():
        misses = sum(not x["cache_hit"] for x in row["jit"] if x["phase"] == "candidate")
        excess = [
            f"{name} +{g['mean_us'] - g['budget_us']:.4f} µs"
            for name, g in row["gates"].items()
            if g["mean_us"] > g["budget_us"]
        ]
        lines.append(
            f"- [{label}]({row['csv']}) · {misses} candidate compiler cache misses · "
            + (", ".join(excess) if excess else "within limits")
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    result = reduce_capture(args.capture)
    if args.before:
        compare(result, reduce_capture(args.before))
    text = markdown(result)
    (args.capture / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.capture / "report.md").write_text(text, encoding="utf-8")
    print(text)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
