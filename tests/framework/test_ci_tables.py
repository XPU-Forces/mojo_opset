"""Validate CI test selection tables, path rules, job targets and public/private boundaries."""

import fnmatch
import re

from functools import lru_cache
from importlib import import_module
from pathlib import Path, PurePosixPath

import pytest
import yaml

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
ROOT = Path(__file__).resolve().parents[2]
HARDWARE = ("910b", "950")
IMPLEMENTATIONS = ("triton", "torch_npu", "native", "unic")
DISTRIBUTED_IMPLEMENTATIONS = ("dist", "hccl")
DISTRIBUTED_SUITES = ("distributed_accuracy", "distributed_performance")
VALID_JOBS = {"950/tla"} | {
    f"{hw}/{job}" for hw in HARDWARE for job in (*IMPLEMENTATIONS, "performance", *DISTRIBUTED_SUITES)
}
TEST_PREFIXES = {
    "accuracy": ("tests/functions/", "tests/modules/"),
    "performance": ("tests/performance/functions/", "tests/performance/modules/"),
    "distributed_accuracy": ("tests/distributed/",),
    "distributed_performance": ("tests/performance/distributed/",),
}


def _job_suite(job: str) -> str:
    kind = job.split("/", 1)[1]
    return kind if kind in TEST_PREFIXES else "accuracy"


@lru_cache(maxsize=None)
def _compile_pattern(pattern: str):
    pure = PurePosixPath(pattern)
    if not pattern or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Invalid path pattern: {pattern!r}")
    if not any(ch in pattern for ch in "*?[") and pure.as_posix() == pattern:
        return None
    parts = pure.parts
    regexes = tuple(None if part == "**" else re.compile(fnmatch.translate(part)) for part in parts)
    return parts, regexes


def _match_pattern(path: str, pattern: str) -> bool:
    """Match repository-relative paths; * matches one component, ** matches directories."""
    compiled = _compile_pattern(pattern)
    if compiled is None:
        return path == pattern
    pat_parts, regexes = compiled
    path_parts = PurePosixPath(path).parts

    def match(pi: int, qi: int) -> bool:
        if qi == len(pat_parts):
            return pi == len(path_parts)
        if regexes[qi] is None:
            return match(pi, qi + 1) or (pi < len(path_parts) and match(pi + 1, qi))
        if pi < len(path_parts) and regexes[qi].match(path_parts[pi]) is not None:
            return match(pi + 1, qi + 1)
        return False

    return match(0, 0)


def _expand_jobs(pattern: str) -> set[str]:
    parts = pattern.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Invalid job key: {pattern!r}")
    matched = {
        job
        for job in VALID_JOBS
        if fnmatch.fnmatchcase(job.split("/")[0], parts[0])
        and fnmatch.fnmatchcase(job.split("/")[1], parts[1])
    }
    if not matched:
        raise ValueError(f"Job key matches no known CI jobs: {pattern!r}")
    return matched


def _validate_rule(
    rule,
    *,
    scope: str,
    owner: str,
    tracked: set[str],
    blocked: set[str],
    pattern_hits: dict[str, list[str]],
    allow_empty_all: bool = False,
):
    if not isinstance(rule, dict) or set(rule) != {"paths", "jobs"}:
        raise ValueError(f"{scope}:{owner}: rule must contain only 'paths' and 'jobs'")
    paths, jobs = rule["paths"], rule["jobs"]
    if (
        not isinstance(paths, list)
        or not paths
        or any(not isinstance(p, str) for p in paths)
        or len(paths) != len(set(paths))
    ):
        raise ValueError(f"{scope}:{owner}: paths must be a non-empty list of unique strings")
    for pattern in paths:
        if _compile_pattern(pattern) is None:
            hits = [pattern] if pattern in tracked else []
        else:
            hits = pattern_hits.get(pattern)
            if hits is None:
                hits = [path for path in tracked if _match_pattern(path, pattern)]
                pattern_hits[pattern] = hits
        if not hits:
            raise ValueError(f"{scope}:{owner}: pattern matches no tracked files: {pattern!r}")
        if scope == "public":
            leaked = sorted(set(hits) & blocked)
            if leaked:
                raise ValueError(f"{scope}:{owner}: public pattern {pattern!r} matches private files: {leaked}")
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError(f"{scope}:{owner}: jobs must be a non-empty mapping")
    for job_key, target_value in jobs.items():
        if not isinstance(job_key, str):
            raise ValueError(f"{scope}:{owner}: job key must be a string")
        expanded = _expand_jobs(job_key)
        if target_value == "full":
            continue
        if not isinstance(target_value, list) or any(not isinstance(f, str) for f in target_value):
            raise ValueError(f"{scope}:{owner}:{job_key}: job value must be 'full' or a list of test files")
        if not target_value:
            if allow_empty_all:
                continue
            raise ValueError(f"{scope}:{owner}:{job_key}: job file list must not be empty")
        if len(target_value) != len(set(target_value)):
            raise ValueError(f"{scope}:{owner}:{job_key}: duplicate test files in job")
        for job in expanded:
            suite = _job_suite(job)
            prefixes = TEST_PREFIXES[suite]
            for test_file in target_value:
                if not test_file.startswith(prefixes) or test_file not in tracked:
                    raise ValueError(f"{scope}:{owner}:{job}: invalid or untracked test file {test_file!r}")
                if scope == "public" and test_file in blocked:
                    raise ValueError(f"{scope}:{owner}:{job}: public rule selects private test file {test_file!r}")


def _validate_table_text(text: str, *, scope: str, tracked: set[str], blocked: set[str]):
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if any(ch in stripped for ch in "[]{}") and not stripped.endswith((": []", ": {}")):
            raise ValueError(f"{scope} line {lineno}: use block '-' style instead of inline brackets: {line}")
    data = yaml.load(text, Loader=_YAML_LOADER)
    if not isinstance(data, dict) or set(data) != {"common", "operators"}:
        raise ValueError(f"{scope}: table must define only 'common' and 'operators'")
    common, operators = data["common"], data["operators"]
    if not isinstance(common, list) or not isinstance(operators, dict) or not operators:
        raise ValueError(f"{scope}: 'common' must be a list and 'operators' a non-empty mapping")
    pattern_hits: dict[str, list[str]] = {}
    for rule in common:
        _validate_rule(rule, scope=scope, owner="common", tracked=tracked, blocked=blocked, pattern_hits=pattern_hits)
    for op, entry in operators.items():
        if not isinstance(op, str) or not op:
            raise ValueError(f"{scope}: operator name must be a non-empty string")
        allowed_keys = {"rules", "ci_skip"} if scope == "private" else {"rules"}
        if not isinstance(entry, dict) or "rules" not in entry or not set(entry) <= allowed_keys:
            raise ValueError(f"{scope}:{op}: operator entry must contain only 'rules'")
        ci_skip = entry.get("ci_skip", False)
        if not isinstance(ci_skip, bool):
            raise ValueError(f"{scope}:{op}: 'ci_skip' must be a boolean")
        rules = entry["rules"]
        if not isinstance(rules, list) or not rules:
            raise ValueError(f"{scope}:{op}: operator rules must be a non-empty list")
        for rule in rules:
            _validate_rule(
                rule,
                scope=scope,
                owner=op,
                tracked=tracked,
                blocked=blocked,
                pattern_hits=pattern_hits,
                allow_empty_all=ci_skip,
            )
    return data


def test_ci_tables_schema_and_public_boundary(repo_visibility):
    entries, blocked_set = repo_visibility
    tracked = set(entries)
    blocked = set(blocked_set)
    public_path = ROOT / "tests/ci/test_selection_public.yaml"
    private_path = ROOT / "tests/ci/test_selection_private.yaml"
    assert "tests/ci/test_selection_public.yaml" in tracked - blocked
    _validate_table_text(public_path.read_text(encoding="utf-8"), scope="public", tracked=tracked, blocked=blocked)
    if private_path.is_file():
        assert "tests/ci/test_selection_private.yaml" in blocked
        _validate_table_text(
            private_path.read_text(encoding="utf-8"), scope="private", tracked=tracked, blocked=blocked
        )


def test_ci_tables_cover_all_npu_operator_bindings():
    from mojo_opset import functions
    from mojo_opset.functions._dispatch import _PROVIDERS
    from mojo_opset.kernels.torch import OPS as torch_ops
    from mojo_opset.utils._exports import additions

    public = yaml.load((ROOT / "tests/ci/test_selection_public.yaml").read_text(encoding="utf-8"), Loader=_YAML_LOADER)
    private_path = ROOT / "tests/ci/test_selection_private.yaml"
    private = (
        yaml.load(private_path.read_text(encoding="utf-8"), Loader=_YAML_LOADER) if private_path.is_file() else None
    )
    public_ops = set(public["operators"])
    private_ops = set(private["operators"]) if private is not None else set()

    private_functions = additions("mojo_opset.functions")
    private_function_names = set(private_functions.__all__) if private_functions is not None else set()
    all_functions = set(functions.__all__)
    assert public_ops | private_ops <= all_functions
    assert public_ops | private_ops <= set(torch_ops)
    assert not (public_ops & private_function_names)

    expected_public_ops, expected_private_ops = set(), set()
    dist_ops_by_hw = {hw: set() for hw in HARDWARE}
    for (arch, impl), package in _PROVIDERS.items():
        if not arch.startswith("npu."):
            continue
        hw = "910b" if arch.startswith("npu.a2") else "950"
        is_dist = impl in DISTRIBUTED_IMPLEMENTATIONS
        acc_job = f"{hw}/distributed_accuracy" if is_dist else f"{hw}/{impl}"
        perf_job = f"{hw}/distributed_performance" if is_dist else f"{hw}/performance"
        provider = import_module(package)
        extension = additions(package)
        ext_ops = getattr(extension, "OPS", {}) if extension is not None else {}
        ext_overrides = getattr(extension, "OVERRIDES", {}) if extension is not None else {}
        for target, bindings in ((None, provider.OPS), *getattr(provider, "OVERRIDES", {}).items()):
            hidden_bindings = ext_ops if target is None else ext_overrides.get(target, {})
            for op, module in bindings.items():
                if is_dist:
                    dist_ops_by_hw[hw].add(op)
                is_private = op in private_function_names or op in hidden_bindings
                (expected_private_ops if is_private else expected_public_ops).add(op)
                table = private if is_private else public
                assert table is not None, f"Unexpected private operator {op!r} without private CI table"
                op_entry = table["operators"].get(op, {})
                ci_skip = bool(op_entry.get("ci_skip", False)) if is_private else False
                rules = op_entry.get("rules", [])
                impl_path = f"{package.replace('.', '/')}/{module.replace('.', '/')}.py"
                matching_rules = [rule for rule in rules if any(_match_pattern(impl_path, pat) for pat in rule["paths"])]
                assert matching_rules, ("private" if is_private else "public", package, op, impl_path)
                matched_jobs = {
                    job
                    for rule in matching_rules
                    for job_key, target_value in rule["jobs"].items()
                    if target_value or ci_skip
                    for job in _expand_jobs(job_key)
                }
                if package == "mojo_opset.kernels.npu_torch_npu":
                    assert any(job.endswith("/torch_npu") for job in matched_jobs), (
                        "private" if is_private else "public",
                        op,
                        impl_path,
                        "missing */torch_npu",
                    )
                else:
                    assert acc_job in matched_jobs, (
                        "private" if is_private else "public",
                        op,
                        impl_path,
                        f"missing {acc_job}",
                    )
                if acc_job in matched_jobs:
                    assert perf_job in matched_jobs, (
                        "private" if is_private else "public",
                        op,
                        impl_path,
                        f"missing {perf_job}",
                    )

    assert public_ops == expected_public_ops
    assert expected_private_ops <= private_ops

    tables = [("public", public)] + ([("private", private)] if private is not None else [])
    for scope, table in tables:
        for op, entry in table["operators"].items():
            if scope == "private" and op in public_ops:
                continue
            func_module = import_module(getattr(functions, op).__module__)
            func_path = Path(func_module.__file__).resolve().relative_to(ROOT).as_posix()
            ref_path = f"mojo_opset/kernels/torch/{torch_ops[op].replace('.', '/')}.py"
            for required_path in (func_path, ref_path):
                matching_rules = [
                    rule for rule in entry["rules"] if any(_match_pattern(required_path, pat) for pat in rule["paths"])
                ]
                assert matching_rules, (scope, op, required_path)
                ci_skip = bool(entry.get("ci_skip", False)) if scope == "private" else False
                matched_jobs = {
                    job
                    for rule in matching_rules
                    for job_key, target_value in rule["jobs"].items()
                    if target_value or ci_skip
                    for job in _expand_jobs(job_key)
                }
                for hw in HARDWARE:
                    if any(f"{hw}/{impl}" in matched_jobs for impl in IMPLEMENTATIONS):
                        assert f"{hw}/performance" in matched_jobs, (
                            scope,
                            op,
                            required_path,
                            f"missing {hw}/performance",
                        )
                    if op in dist_ops_by_hw[hw] and f"{hw}/distributed_accuracy" in matched_jobs:
                        assert f"{hw}/distributed_performance" in matched_jobs, (
                            scope,
                            op,
                            required_path,
                            f"missing {hw}/distributed_performance",
                        )


@pytest.mark.parametrize(
    ("text", "scope", "match"),
    [
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths: [tests/functions/test_silu.py]\n        jobs:\n          910b/triton:\n            - tests/functions/test_silu.py\n",
            "public",
            "block '-' style",
        ),
        (
            "common: []\noperators: {}\n",
            "public",
            "non-empty mapping",
        ),
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths:\n          - mojo_opset/does_not_exist.py\n        jobs:\n          910b/triton:\n            - tests/functions/test_silu.py\n",
            "public",
            "matches no tracked files",
        ),
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths:\n          - tests/functions/test_hidden_op.py\n        jobs:\n          910b/triton:\n            - tests/functions/test_silu.py\n",
            "public",
            "matches private files",
        ),
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths:\n          - tests/functions/test_silu.py\n        jobs:\n          910b/unknown:\n            - tests/functions/test_silu.py\n",
            "public",
            "matches no known CI jobs",
        ),
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths:\n          - tests/functions/test_silu.py\n        jobs: {}\n",
            "public",
            "jobs must be a non-empty mapping",
        ),
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths:\n          - tests/functions/test_silu.py\n        jobs:\n          910b/triton: []\n",
            "public",
            "job file list must not be empty",
        ),
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths:\n          - tests/functions/test_silu.py\n        jobs:\n          910b/performance: []\n",
            "public",
            "job file list must not be empty",
        ),
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths:\n          - tests/functions/test_silu.py\n        jobs:\n          910b/triton:\n            - tests/performance/functions/test_activation.py\n",
            "public",
            "invalid or untracked test file",
        ),
        (
            "common: []\noperators:\n  silu:\n    rules:\n      - paths:\n          - tests/functions/test_silu.py\n        jobs:\n          910b/triton:\n            - tests/functions/test_hidden_op.py\n",
            "public",
            "selects private test file",
        ),
        (
            "common: []\noperators:\n  silu:\n    ci_skip: true\n    rules:\n      - paths:\n          - tests/functions/test_silu.py\n        jobs:\n          910b/triton: []\n",
            "public",
            "operator entry must contain only 'rules'",
        ),
    ],
)
def test_ci_table_validation_rejects_invalid_entries(text, scope, match):
    tracked = {
        "tests/functions/test_silu.py",
        "tests/functions/test_hidden_op.py",
        "tests/performance/functions/test_activation.py",
    }
    blocked = {"tests/functions/test_hidden_op.py"}
    with pytest.raises(ValueError, match=match):
        _validate_table_text(text, scope=scope, tracked=tracked, blocked=blocked)
