"""Resolve the test files a CI job must run from the declarative selection tables.

The runner compares a change against its base revision, matches the changed
repository-relative paths against the rule tables in tests/ci/ and returns the
union of test files the job should run. Jobs marked "full" override the selected
files for the same job, and changed files under the source roots that no rule
registers force a full run so new files cannot silently skip CI.
"""

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys

from collections import namedtuple
from functools import lru_cache
from pathlib import Path
from pathlib import PurePosixPath

import yaml

HARDWARE = ("910b", "950")
IMPLEMENTATIONS = ("triton", "torch_npu", "native", "unic")
JOBS = frozenset(f"{hardware}/{name}" for hardware in HARDWARE for name in (*IMPLEMENTATIONS, "performance"))
FULL = "full"
FILES = "files"
EMPTY = "empty"
DEFAULT_TARGETS = ("tests/functions", "tests/modules")
TABLES = ("test_selection_public.yaml", "test_selection_private.yaml")

# Unregistered changes under these roots (or these exact paths) force a full run.
FALLBACK_PREFIXES = ("mojo_opset/", "native/", "tests/functions/", "tests/modules/")
FALLBACK_FILES = (
    ".github/scripts/ci_selection.py",
    ".github/scripts/npu_pytest.py",
    ".github/workflows/npu-910b.yml",
    "_packaging.py",
    "build.sh",
    "packaging.json",
    "pytest.ini",
    "pyproject.toml",
    "setup.py",
    "tests/conftest.py",
)


class SelectionError(Exception):
    """Raised when changed files or selection rules cannot be resolved."""


class Selection(namedtuple("Selection", ("mode", "files", "reason", "changed"))):
    """Resolved targets for one CI job: FULL, FILES with a file list, or EMPTY."""

    @property
    def targets(self):
        return list(DEFAULT_TARGETS if self.mode == FULL else self.files)


@lru_cache(maxsize=None)
def _compile_pattern(pattern):
    pure = PurePosixPath(pattern)
    if not pattern or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Invalid path pattern: {pattern!r}")
    if not any(ch in pattern for ch in "*?[") and pure.as_posix() == pattern:
        return None
    parts = pure.parts
    regexes = tuple(None if part == "**" else re.compile(fnmatch.translate(part)) for part in parts)
    return parts, regexes


def match_pattern(path, pattern):
    """Match repository-relative paths; * matches one component, ** matches directories."""
    compiled = _compile_pattern(pattern)
    if compiled is None:
        return path == pattern
    pat_parts, regexes = compiled
    path_parts = PurePosixPath(path).parts

    def match(pi, qi):
        if qi == len(pat_parts):
            return pi == len(path_parts)
        if regexes[qi] is None:
            return match(pi, qi + 1) or (pi < len(path_parts) and match(pi + 1, qi))
        if pi < len(path_parts) and regexes[qi].match(path_parts[pi]) is not None:
            return match(pi + 1, qi + 1)
        return False

    return match(0, 0)


def expand_jobs(job_key):
    """Expand a job key such as '910b/triton' or '950/*' to concrete CI job names."""
    parts = job_key.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Invalid job key: {job_key!r}")
    matched = {
        job
        for job in JOBS
        if fnmatch.fnmatchcase(job.split("/")[0], parts[0]) and fnmatch.fnmatchcase(job.split("/")[1], parts[1])
    }
    if not matched:
        raise ValueError(f"Job key matches no known CI jobs: {job_key!r}")
    return matched


def _iter_rules(root):
    for name in TABLES:
        path = root / "tests" / "ci" / name
        if not path.is_file():
            if name == TABLES[0]:
                raise SelectionError(f"missing selection table {path}")
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise SelectionError(f"invalid selection table {path}")
        for rule in data.get("common") or []:
            if isinstance(rule, dict):
                yield rule
        for entry in (data.get("operators") or {}).values():
            if isinstance(entry, dict):
                for rule in entry.get("rules") or ():
                    yield rule


def _registered(path, patterns):
    return any(match_pattern(path, pattern) for pattern in patterns)


def _forces_full(path):
    return path in FALLBACK_FILES or path.startswith(FALLBACK_PREFIXES) or path.startswith("tests/_")


def _summarize(paths, limit=3):
    summary = ", ".join(paths[:limit])
    if len(paths) > limit:
        summary += f", ... and {len(paths) - limit} more"
    return summary


def select_tests(job, changed, root):
    """Select the test files a job runs for the given repository-relative changed paths."""
    if job not in JOBS:
        raise ValueError(f"Unknown CI job: {job!r}")
    rules = list(_iter_rules(root))
    patterns = tuple(pattern for rule in rules for pattern in rule["paths"])
    unregistered = [path for path in changed if not _registered(path, patterns)]
    forcing = [path for path in unregistered if _forces_full(path)]
    if forcing:
        reason = f"unregistered source change forces a full run: {_summarize(forcing)}"
        return Selection(FULL, (), reason, changed)
    files, full = set(), False
    for rule in rules:
        if not any(_registered(path, rule["paths"]) for path in changed):
            continue
        for job_key, target in rule["jobs"].items():
            if job not in expand_jobs(job_key):
                continue
            if target == FULL:
                full = True
            elif isinstance(target, list):
                files.update(target)
    if full:
        return Selection(FULL, (), "a matching rule marks the job full", changed)
    retired = sorted(path for path in files if not (root / path).is_file())
    if retired:
        return Selection(FULL, (), f"table selects missing files: {', '.join(retired)}", changed)
    if files:
        return Selection(FILES, sorted(files), f"{len(files)} selected test files", changed)
    return Selection(EMPTY, (), "no rule maps this change onto the job", changed)


def base_revision(event, event_name):
    """The revision a change is compared against, or None when unavailable."""
    pull = event.get("pull_request") if event_name == "pull_request" else None
    if isinstance(pull, dict):
        revision = (pull.get("base") or {}).get("sha")
        if isinstance(revision, str) and revision:
            return revision
    if event_name == "push":
        before, after = event.get("before"), event.get("after")
        if isinstance(before, str) and before and set(before) != {"0"} and after:
            return before
    return None


def _git(root, *arguments):
    result = subprocess.run(("git", *arguments), cwd=str(root), capture_output=True, text=True)
    if result.returncode != 0:
        raise SelectionError("git " + " ".join(arguments) + ": " + (result.stderr.strip() or "failed"))
    return result.stdout


def changed_paths(base, root):
    """Repository-relative paths changed between base and HEAD, including deletions."""
    try:
        merge_base = _git(root, "merge-base", base, "HEAD").strip()
    except SelectionError:
        _git(root, "fetch", "--quiet", "origin", base)
        merge_base = _git(root, "merge-base", base, "HEAD").strip()
    if not merge_base:
        raise SelectionError(f"git merge-base {base} HEAD: no common ancestor")
    output = _git(root, "diff", "--name-only", "-z", "--no-renames", merge_base, "HEAD")
    return [path for path in output.split("\0") if path]


def resolve(job, root=Path("."), environ=None):
    """Resolve the selection for a job from the GitHub event in the environment."""
    environ = os.environ if environ is None else environ
    event_path = environ.get("GITHUB_EVENT_PATH", "")
    event_name = environ.get("GITHUB_EVENT_NAME", "")
    if not event_path or not Path(event_path).is_file():
        return Selection(FULL, (), f"no {event_name or 'CI'} event context", ())
    try:
        event = json.loads(Path(event_path).read_text(encoding="utf-8"))
        base = base_revision(event, event_name)
        if base is None:
            return Selection(FULL, (), f"a {event_name} event has no comparable revision", ())
        changed = changed_paths(base, root)
    except (OSError, ValueError, SelectionError) as error:
        return Selection(FULL, (), f"cannot resolve changed files: {error}", ())
    if not changed:
        return Selection(FULL, (), "the change set is empty", ())
    return select_tests(job, changed, root)


def main():
    parser = argparse.ArgumentParser(description="Resolve the CI test selection for a job.")
    parser.add_argument("--job", required=True, help="CI job key such as 910b/triton")
    parser.add_argument("--root", default=".", help="repository root")
    parser.add_argument("--changed", help="read changed paths from a file instead of git")
    parser.add_argument("--base", help="compare against this revision instead of the GitHub event")
    args = parser.parse_args()
    root = Path(args.root)
    if args.changed:
        paths = [line.strip() for line in Path(args.changed).read_text(encoding="utf-8").splitlines() if line.strip()]
        selection = select_tests(args.job, paths, root)
    elif args.base:
        selection = select_tests(args.job, changed_paths(args.base, root), root)
    else:
        selection = resolve(args.job, root)
    reason = f" ({selection.reason})" if selection.reason else ""
    print(f"{args.job}: {selection.mode}{reason}")
    for path in selection.files:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
