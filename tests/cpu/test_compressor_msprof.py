"""Synthetic input only. Also runs with python -m unittest and no torch installed."""

import csv
import json
import tempfile
import unittest

from pathlib import Path

from scripts.compressor import SHAPES
from scripts.compressor.op_summary import BOUNDARY
from scripts.compressor.op_summary import POOL
from scripts.compressor.op_summary import UPDATE
from scripts.compressor.op_summary import extract
from scripts.compressor.report import calibration
from scripts.compressor.report import compare
from scripts.compressor.report import grade
from scripts.compressor.report import markdown
from scripts.compressor.report import profiler_flush_bytes
from scripts.compressor.report import reduce_capture

HEADER = ["Device_id", "Stream ID", "Op Name", "Task Start Time(us)", " Task Duration (us) "]


def trace(references=()):
    tasks = []
    for i in range(7):
        tasks.extend([("zero", 1000), ("scope/" + POOL, 999 if i < 2 else i), (UPDATE, 1)])
    for label in references:
        for _ in range(7):
            tasks.extend([("flush", 1000), (BOUNDARY, 1000), (label, 2), ("copy", 3), (BOUNDARY, 1000)])
    return [[0, 1, name, f"1700000000000000.{i:03d}\t", us] for i, (name, us) in enumerate(tasks)]


def write_csv(path, rows, header=HEADER):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def fixture(root, flush_bytes=4096):
    env = dict(target="npu.a5.950pr", device_name="Ascend950PR_test", device_index=0, torch="test")
    cases = []
    for label, shape in SHAPES.items():
        p = dict(
            requests=shape.requests,
            used=shape.used,
            tokens=shape.tokens,
            dim=shape.dim,
            op="compressor_from_projected",
            io_bytes=sum(shape.io_bytes()),
            implementation="triton",
            copy_bandwidth_bytes_per_s=1e11,
        )
        cases.append(dict(parameters=p, metrics={"profiler_span_us": {"median": 1e9}, "mbu_pass": False}))
        directory = root / label
        (directory / "raw").mkdir(parents=True)
        data = dict(
            env,
            label=label,
            host="test",
            cores=56,
            provider="mojo",
            kernel_sha256="test",
            jit=[],
            triton="test",
            warmup=2,
            repeats=5,
            flush_bytes=flush_bytes,
        )
        (directory / "profile.json").write_text(json.dumps(data))
        write_csv(directory / "raw" / "op_summary_0.csv", trace(shape.references))
        if "pool" in shape.references:
            data["wall_us"] = {"candidate": [8] * 7, "eager": [9] * 7}
            (directory / "wall.json").write_text(json.dumps(data))
    suite = dict(exitstatus=0, skipped=[], cases=cases, environment=env, host="test")
    suite["measurement"] = {"cache": {"profiler": {"flush_bytes": flush_bytes}}}
    (root / "npu-smi.txt").write_text("unit-test stub")
    (root / "suite.json").write_text(json.dumps(suite))
    return suite


class CompressorProfileTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.csv = self.root / "op_summary.csv"

    def test_formula(self):
        self.assertEqual(SHAPES["8x8-decode"].io_bytes(), (81920, 65536))
        self.assertEqual(SHAPES["64x63-tail"].io_bytes(), (20643840, 8388608))
        self.assertEqual(SHAPES["512x128-narrow"].io_bytes(1), (84410368, 16777216))
        self.assertEqual(SHAPES["64x63-tail"].limits, (0.50, None))
        self.assertEqual(SHAPES["256x128-requests"].limits, (0.60, 0.60))
        self.assertEqual(sum("pool" in s.references for s in SHAPES.values()), 2)
        self.assertEqual(sum("index_copy" in s.references for s in SHAPES.values()), 6)

    def test_time_order_warmup_and_reference_boundaries(self):
        refs = ["pool", "index_copy"]
        rows = trace(refs)
        rows[19][-1] = 12
        write_csv(self.csv, reversed(rows))
        data = extract(self.csv, 2, 5, refs)
        self.assertEqual(data["K2"]["mean_us"], 5.2)
        self.assertEqual(data["K2"]["warmup_us"], [999, 999])
        self.assertEqual(data["K3"]["samples_us"], [1] * 5)
        for ref in refs:
            self.assertEqual(data[ref]["samples_us"], [5] * 5)

    def test_rejects_invalid_captures(self):
        rows = trace()
        for bad in (rows[:-1], rows + rows, rows[:1] + [rows[2]] + rows[2:]):
            write_csv(self.csv, bad)
            with self.assertRaises(ValueError):
                extract(self.csv, 2, 5)
        for field, value in [
            (0, 2),
            (1, 2),
            (2, "not" + POOL),
            (3, rows[2][3]),
            (-1, "nan"),
            (-1, 0),
            (-1, -1),
            (-1, "inf"),
        ]:
            rows = trace()
            rows[1][field] = value
            write_csv(self.csv, rows)
            with self.assertRaises(ValueError):
                extract(self.csv, 2, 5)
        write_csv(self.csv, trace(), HEADER[:-1] + ["Task Duration(ms)"])
        with self.assertRaises(ValueError):
            extract(self.csv, 2, 5)
        write_csv(self.csv, trace())
        for warm, valid in [(1, 6), (3, 4), (2, 6)]:
            with self.assertRaises(ValueError):
                extract(self.csv, warm, valid)
        with self.assertRaises(ValueError):
            extract(self.csv, 2, 5, ["pool"])

    def test_individual_relative_limits(self):
        shape = SHAPES["8x8-decode"]
        for failing in ["K2", "K3", "candidate"]:
            data = {k: {"mean_us": 1} for k in ("K2", "K3", "pool", "index_copy", "candidate", "eager")}
            data[failing]["mean_us"] = 1.01
            result = grade(shape, data, 1e9)
            self.assertEqual(result["K2"]["passed"], failing == "K3")
            self.assertEqual(result["K3"]["passed"], failing != "K3")
            self.assertEqual(result["E2E"]["passed"], failing != "candidate")

    def test_individual_mbu_limits(self):
        shape = SHAPES["256x128-requests"]
        for failing in ("K2", "K3"):
            data = {k: {"mean_us": n * 1e6 / 1e11 / 0.60} for k, n in zip(("K2", "K3"), shape.io_bytes())}
            data[failing]["mean_us"] *= 1.001
            gates = grade(shape, data, 1e11)
            self.assertFalse(gates[failing]["passed"])
            self.assertEqual(sum(g["passed"] for g in gates.values()), 1)

    def test_full_report_ignores_profiler_span(self):
        fixture(self.root)
        result = reduce_capture(self.root)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["rows"]), 8)
        compare(result, reduce_capture(self.root))
        self.assertIn("1.000×", markdown(result))
        failed = trace()
        failed[-1][-1] = 1e8
        write_csv(self.root / "512x128-narrow/raw/op_summary_0.csv", failed)
        self.assertFalse(reduce_capture(self.root)["passed"])

    def test_profile_cache_policy(self):
        fixture(self.root)
        cold = reduce_capture(self.root)
        warm = self.root / "warm"
        suite = fixture(warm, flush_bytes=0)
        continuous = reduce_capture(warm)
        self.assertIn("Profiler flush per call 0 bytes", markdown(continuous))
        with self.assertRaisesRegex(ValueError, "different cache policy"):
            compare(cold, continuous)
        path = warm / "suite.json"
        for invalid in (None, -4, 5, False, "0"):
            suite["measurement"]["cache"]["profiler"]["flush_bytes"] = invalid
            path.write_text(json.dumps(suite))
            with self.assertRaises(ValueError):
                profiler_flush_bytes(path)
        suite["measurement"]["cache"]["profiler"]["flush_bytes"] = 4096
        path.write_text(json.dumps(suite))
        with self.assertRaisesRegex(ValueError, "differs from the suite"):
            reduce_capture(warm)
        del suite["measurement"]
        path.write_text(json.dumps(suite))
        with self.assertRaisesRegex(ValueError, "missing suite profiler"):
            profiler_flush_bytes(path)

    def test_rejects_inconsistent_evidence(self):
        suite = fixture(self.root)
        path = self.root / "suite.json"
        suite["cases"][-1]["parameters"]["copy_bandwidth_bytes_per_s"] *= 2
        path.write_text(json.dumps(suite))
        with self.assertRaises(ValueError):
            calibration(path)
        suite["cases"].pop()
        path.write_text(json.dumps(suite))
        with self.assertRaises(ValueError):
            calibration(path)
