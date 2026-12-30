"""Strict single-shape reader for CANN msprof op_summary CSVs (standard library only)."""

import argparse
import csv
import json
import math

from decimal import Decimal
from pathlib import Path
from statistics import fmean

from . import check_counts

POOL = "_pool_kernel"
UPDATE = "_cache_update_kernel"
BOUNDARY = "_torch_boundary"


def positive(value):
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"Expected positive finite measurement, got {value!r}")
    return float(value)


def timings(values, warmup, repeats):
    check_counts(warmup, repeats)
    if len(values) != warmup + repeats:
        raise ValueError(f"Expected {warmup + repeats} samples, got {len(values)}")
    values = [positive(v) for v in values]
    return {"warmup_us": values[:warmup], "samples_us": values[warmup:], "mean_us": fmean(values[warmup:])}


def _header(key):
    return "".join(key.lower().split()).replace("_", "").replace("μ", "u").replace("µ", "u")


def _rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = [_header(k) for k in reader.fieldnames or ()]
        if not {"opname", "taskduration(us)"} <= set(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"{path}: require unambiguous Op Name and Task Duration(us)")
        reader.fieldnames = fields
        rows = []
        for record in reader:
            if None in record or None in record.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed CSV row")
            record = {k: v.strip() for k, v in record.items()}
            record["line"] = reader.line_num
            record["name"] = record["opname"].rsplit("/", 1)[-1]
            rows.append(record)
    if "taskstarttime(us)" in fields:
        for row in rows:
            start = Decimal(row["taskstarttime(us)"])
            if not start.is_finite() or start < 0:
                raise ValueError(f"{path}:{row['line']}: invalid task start")
            row["start"] = start
        rows.sort(key=lambda row: row["start"])
    return rows


def extract(path, warmup, repeats, references=()):
    """Parse complete K2/K3 pairs, then bracketed torch references if requested.

    Each bracket encloses one eager operation or composition. Add only device
    task durations inside it. The two delimiters and gaps never enter the sum.
    """
    check_counts(warmup, repeats)
    count = warmup + repeats
    rows = _rows(path)
    pairs = [row for row in rows if row["name"] in (POOL, UPDATE)]
    if [r["name"] for r in pairs] != [POOL, UPDATE] * count:
        raise ValueError(f"{path}: expected {count} ordered K2/K3 pairs, got {len(pairs)} matching tasks")
    samples = {
        name: timings([r["taskduration(us)"] for r in pairs[offset::2]], warmup, repeats)
        for offset, name in enumerate(("K2", "K3"))
    }
    selected = pairs.copy()
    if references:
        marks = [i for i, r in enumerate(rows) if r["name"] == BOUNDARY]
        if len(marks) != len(references) * count * 2 or marks[0] <= rows.index(pairs[-1]):
            raise ValueError(f"{path}: missing, extra or interleaved torch boundaries")
        selected.extend(rows[i] for i in marks)
        for position, label in enumerate(references):
            groups = []
            for i in range(position * count, (position + 1) * count):
                tasks = rows[marks[2 * i] + 1 : marks[2 * i + 1]]
                if not tasks or any(not r["name"] for r in tasks):
                    raise ValueError(f"{path}: empty or unnamed task in {label} sample")
                selected.extend(tasks)
                groups.append([(r["opname"], positive(r["taskduration(us)"])) for r in tasks])
            samples[label] = timings([math.fsum(t for _, t in group) for group in groups], warmup, repeats)
            samples[label]["tasks"] = groups

    for key in ("deviceid", "streamid"):
        if key in pairs[0] and (not pairs[0][key] or len({r[key] for r in selected}) != 1):
            raise ValueError(f"{path}: mixed or missing {key}")
    if "start" in pairs[0] and len({r["start"] for r in selected}) != len(selected):
        raise ValueError(f"{path}: ambiguous timestamps on one stream")
    samples["source_lines"] = [row["line"] for row in pairs]
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.csv, args.warmup, args.repeats), indent=2, allow_nan=False))
