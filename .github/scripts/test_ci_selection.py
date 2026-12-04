"""Validate CI test selection without an NPU: rules, fallbacks and end-to-end resolution."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

from ci_selection import EMPTY
from ci_selection import FILES
from ci_selection import FULL
from ci_selection import JOBS
from ci_selection import base_revision
from ci_selection import changed_paths
from ci_selection import expand_jobs
from ci_selection import match_pattern
from ci_selection import resolve
from ci_selection import select_tests

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]

PUBLIC_TABLE = """\
common:
  - paths:
      - native/src/npu_a2/common/torch_utils.h
    jobs:
      910b/native: full
      910b/performance: full
operators:
  gelu:
    rules:
      - paths:
          - mojo_opset/kernels/npu_a2_triton/gelu.py
        jobs:
          910b/performance:
            - tests/performance/functions/test_activation.py
          910b/triton:
            - tests/functions/test_gelu.py
      - paths:
          - mojo_opset/kernels/npu_a2_triton/silu.py
          - mojo_opset/modules/sampling.py
        jobs:
          910b/triton:
            - tests/functions/test_silu.py
"""

STALE_TABLE = """\
common: []
operators:
  gelu:
    rules:
      - paths:
          - mojo_opset/kernels/npu_a2_triton/gelu.py
        jobs:
          910b/triton:
            - tests/functions/test_retired.py
"""

PRIVATE_TABLE = """\
common: []
operators:
  sampling:
    rules:
      - paths:
          - mojo_opset/modules/sampling.py
        jobs:
          910b/triton:
            - tests/functions/test_sampling.py
"""


def git(directory, *arguments):
    subprocess.run(("git", *arguments), cwd=str(directory), check=True, capture_output=True, text=True)


def commit(directory, message):
    git(directory, "-c", "user.name=CI", "-c", "user.email=ci@example.com", "add", "-A")
    git(directory, "-c", "user.name=CI", "-c", "user.email=ci@example.com", "commit", "--quiet", "-m", message)


def make_repository(
    directory, table=PUBLIC_TABLE, private=None, files=("tests/functions/test_gelu.py", "tests/functions/test_silu.py")
):
    (directory / "tests/ci").mkdir(parents=True)
    (directory / "tests/ci/test_selection_public.yaml").write_text(table, encoding="utf-8")
    if private is not None:
        (directory / "tests/ci/test_selection_private.yaml").write_text(private, encoding="utf-8")
    for name in files:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    git(directory, "init", "--quiet")
    commit(directory, "base")
    return directory


class PatternTests(unittest.TestCase):
    def test_exact_paths_and_component_wildcards(self):
        self.assertTrue(match_pattern("mojo_opset/a.py", "mojo_opset/a.py"))
        self.assertFalse(match_pattern("mojo_opset/a.py", "mojo_opset/b.py"))
        self.assertTrue(match_pattern("native/src/npu_a2/fa_fwd/host.cpp", "native/src/npu_a2/fa_fwd/**"))
        self.assertTrue(match_pattern("native/src/npu_a2/fa_fwd/a/b/host.cpp", "native/src/npu_a2/fa_fwd/**"))
        self.assertFalse(match_pattern("native/src/npu_a2/fa_bwd/host.cpp", "native/src/npu_a2/fa_fwd/**"))
        self.assertTrue(match_pattern("native/src/npu_a2/fa_fwd/a/b/host.cpp", "native/src/*/fa_fwd/**"))
        self.assertTrue(match_pattern("native/src/a.py", "native/src/**"))
        self.assertTrue(match_pattern("native/b.py", "native/*.py"))
        self.assertFalse(match_pattern("native/sub/b.py", "native/*.py"))
        self.assertFalse(match_pattern("native/b.py", "native/sub/*.py"))

    def test_invalid_patterns_are_rejected(self):
        for pattern in ("", "/absolute.py", "../escape.py", "a/../../b.py"):
            with self.assertRaises(ValueError):
                match_pattern("a.py", pattern)


class JobKeyTests(unittest.TestCase):
    def test_keys_expand_to_concrete_jobs(self):
        self.assertEqual(expand_jobs("910b/triton"), {"910b/triton"})
        self.assertEqual(expand_jobs("9*/triton"), {"910b/triton", "950/triton"})
        self.assertEqual(expand_jobs("910b/*"), {job for job in JOBS if job.startswith("910b/")})

    def test_unknown_jobs_are_rejected(self):
        for key in ("910b", "910b/unknown", "", "a/b/c", "/"):
            with self.assertRaises(ValueError):
                expand_jobs(key)


class BaseRevisionTests(unittest.TestCase):
    def test_events_provide_the_compared_revision(self):
        self.assertEqual(base_revision({"pull_request": {"base": {"sha": "base"}}}, "pull_request"), "base")
        self.assertEqual(base_revision({"before": "base", "after": "head"}, "push"), "base")

    def test_events_without_a_range_are_not_comparable(self):
        self.assertIsNone(base_revision({}, "workflow_dispatch"))
        self.assertIsNone(base_revision({"pull_request": {}}, "pull_request"))
        self.assertIsNone(base_revision({"before": "0" * 40, "after": "head"}, "push"))
        self.assertIsNone(base_revision({"before": "base", "after": ""}, "push"))


class SelectionRuleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        make_repository(self.root)

    def tearDown(self):
        self.directory.cleanup()

    def test_registered_change_selects_its_test_files(self):
        selection = select_tests("910b/triton", ["mojo_opset/kernels/npu_a2_triton/gelu.py"], self.root)
        self.assertEqual(selection.mode, FILES)
        self.assertEqual(selection.files, ["tests/functions/test_gelu.py"])

    def test_overlapping_rules_select_the_union(self):
        changed = ["mojo_opset/kernels/npu_a2_triton/gelu.py", "mojo_opset/modules/sampling.py"]
        selection = select_tests("910b/triton", changed, self.root)
        self.assertEqual(selection.files, ["tests/functions/test_gelu.py", "tests/functions/test_silu.py"])

    def test_full_rules_override_selected_files(self):
        changed = ["native/src/npu_a2/common/torch_utils.h", "mojo_opset/kernels/npu_a2_triton/gelu.py"]
        self.assertEqual(select_tests("910b/native", changed, self.root).mode, FULL)

    def test_other_jobs_select_nothing(self):
        self.assertEqual(
            select_tests("910b/torch_npu", ["mojo_opset/kernels/npu_a2_triton/gelu.py"], self.root).mode, EMPTY
        )

    def test_unregistered_source_changes_run_the_full_suite(self):
        for path in (
            "mojo_opset/functions/new_operator.py",
            "native/src/npu_a2/new_kernel/host.cpp",
            "tests/functions/test_new.py",
            "tests/conftest.py",
            "tests/_fixtures.py",
            "pytest.ini",
        ):
            with self.subTest(path=path):
                self.assertEqual(select_tests("910b/triton", [path], self.root).mode, FULL)

    def test_unregistered_changes_outside_the_sources_select_nothing(self):
        for path in (
            "docs/guide.md",
            "README.md",
            "examples/basic.py",
            ".github/workflows/other.yml",
            "tests/framework/test_ci_tables.py",
            "tests/performance/conftest.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(select_tests("910b/triton", [path], self.root).mode, EMPTY)

    def test_rules_selecting_retired_files_run_the_full_suite(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            make_repository(root, table=STALE_TABLE, files=())
            selection = select_tests("910b/triton", ["mojo_opset/kernels/npu_a2_triton/gelu.py"], root)
            self.assertEqual(selection.mode, FULL)

    def test_private_tables_extend_the_public_rules(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            files = ("tests/functions/test_gelu.py", "tests/functions/test_silu.py", "tests/functions/test_sampling.py")
            make_repository(root, private=PRIVATE_TABLE, files=files)
            selection = select_tests("910b/triton", ["mojo_opset/modules/sampling.py"], root)
            self.assertEqual(selection.files, ["tests/functions/test_sampling.py", "tests/functions/test_silu.py"])


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        make_repository(self.root)

    def tearDown(self):
        self.directory.cleanup()

    def base_sha(self):
        return subprocess.run(
            ("git", "rev-parse", "HEAD~1"), cwd=str(self.root), check=True, capture_output=True, text=True
        ).stdout.strip()

    def change(self, name, content="# change\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        commit(self.root, "change")

    def environment(self, event=None, name="pull_request"):
        if event is None:
            event = {"pull_request": {"base": {"sha": self.base_sha()}}}
        path = self.root / "event.json"
        path.write_text(json.dumps(event), encoding="utf-8")
        return {"GITHUB_EVENT_PATH": str(path), "GITHUB_EVENT_NAME": name}

    def test_pull_request_changes_select_the_registered_tests(self):
        self.change("mojo_opset/kernels/npu_a2_triton/gelu.py")
        selection = resolve("910b/triton", self.root, self.environment())
        self.assertEqual(selection.mode, FILES)
        self.assertEqual(selection.files, ["tests/functions/test_gelu.py"])
        self.assertEqual(selection.changed, ["mojo_opset/kernels/npu_a2_triton/gelu.py"])

    def test_documentation_only_changes_select_nothing(self):
        self.change("docs/guide.md", "guide\n")
        self.assertEqual(resolve("910b/triton", self.root, self.environment()).mode, EMPTY)

    def test_missing_event_context_runs_the_full_suite(self):
        self.assertEqual(resolve("910b/triton", self.root, {}).mode, FULL)

    def test_dispatch_events_have_no_comparable_revision(self):
        self.assertEqual(
            resolve("910b/triton", self.root, self.environment(event={}, name="workflow_dispatch")).mode, FULL
        )

    def test_unresolvable_revisions_run_the_full_suite(self):
        self.change("mojo_opset/kernels/npu_a2_triton/gelu.py")
        environment = self.environment(event={"pull_request": {"base": {"sha": "f" * 40}}})
        selection = resolve("910b/triton", self.root, environment)
        self.assertEqual(selection.mode, FULL)
        self.assertIn("cannot resolve changed files", selection.reason)

    def test_changed_paths_include_deletions(self):
        (self.root / "tests/functions/test_silu.py").unlink()
        commit(self.root, "delete")
        self.assertIn("tests/functions/test_silu.py", changed_paths(self.base_sha(), self.root))


class RunnerTests(unittest.TestCase):
    def test_the_runner_skips_unselected_jobs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            make_repository(root)
            (root / "docs").mkdir()
            (root / "docs/guide.md").write_text("guide\n", encoding="utf-8")
            commit(root, "docs")
            base = subprocess.run(
                ("git", "rev-parse", "HEAD~1"), cwd=str(root), check=True, capture_output=True, text=True
            ).stdout.strip()
            event = root / "event.json"
            event.write_text(json.dumps({"pull_request": {"base": {"sha": base}}}), encoding="utf-8")
            environment = dict(os.environ, GITHUB_EVENT_PATH=str(event), GITHUB_EVENT_NAME="pull_request")
            result = subprocess.run(
                [sys.executable, str(SCRIPTS / "npu_pytest.py"), "--implementation", "triton", "--cards", "1"],
                cwd=str(root),
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Test selection for 910b/triton: empty", result.stdout)
            self.assertIn("No tests selected for this job", result.stdout)


class RepositoryTableTests(unittest.TestCase):
    """The checked-in selection table must stay consumable by the runner."""

    def test_registered_kernel_selects_its_accuracy_files(self):
        selection = select_tests("910b/triton", ["mojo_opset/kernels/npu_a2_triton/gelu.py"], ROOT)
        self.assertEqual(selection.mode, FILES)
        self.assertIn("tests/functions/test_gelu.py", selection.files)

    def test_the_common_helper_forces_native_full(self):
        selection = select_tests("910b/native", ["native/src/npu_a2/common/torch_utils.h"], ROOT)
        self.assertEqual(selection.mode, FULL)

    def test_unregistered_sources_cannot_skip_the_suite(self):
        selection = select_tests("910b/triton", ["mojo_opset/functions/unregistered.py"], ROOT)
        self.assertEqual(selection.mode, FULL)


if __name__ == "__main__":
    unittest.main()
