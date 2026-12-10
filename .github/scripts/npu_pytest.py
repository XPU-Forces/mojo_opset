"""Thin GitHub CI entrypoint delegating to tests._runner (defaulting to npu.a2)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests._runner import GroupedShard  # noqa: E402, F401
from tests._runner import MAX_GROUP_CASES  # noqa: E402, F401
from tests._runner import main  # noqa: E402

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--target" not in argv:
        argv = ["--target", "npu.a2", *argv]
    sys.exit(main(argv))
