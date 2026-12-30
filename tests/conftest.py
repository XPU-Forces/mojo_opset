import argparse
import os
import pwd

from pathlib import Path

_orig_getpwuid = pwd.getpwuid


def _safe_getpwuid(uid: int) -> pwd.struct_passwd:
    try:
        return _orig_getpwuid(uid)
    except KeyError:
        name = os.environ.get("USER") or os.environ.get("LOGNAME") or f"uid_{uid}"
        return pwd.struct_passwd((name, "x", uid, os.getgid(), "", "/tmp", "/bin/bash"))


if getattr(pwd.getpwuid, "__name__", "") != "_safe_getpwuid":
    pwd.getpwuid = _safe_getpwuid

import pytest
import torch

from mojo_opset.utils.target import detect_target


@pytest.fixture(autouse=True)
def deterministic_algorithms():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def pytest_configure(config):
    ref_device = config.getoption("--mojo-ref-device", default=None)
    if ref_device:
        os.environ["MOJO_REF_DEVICE"] = ref_device
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        rank = os.environ["LOCAL_RANK"]
        for option in ("xmlpath", "perf_output"):
            if value := getattr(config.option, option, None):
                path = Path(value)
                setattr(config.option, option, str(path.with_name(f"{path.stem}-rank{rank}{path.suffix}")))


def pytest_addoption(parser):
    group = parser.getgroup("mojo accuracy")
    group.addoption(
        "--check",
        choices=("accuracy", "bitwise", "all"),
        default="all",
        help="Operator checks to run; framework/performance tests are unaffected.",
    )
    group.addoption(
        "--mojo-implementation",
        default=None,
        help="Implementation to test (for example, triton); defaults to target configuration.",
    )
    group.addoption(
        "--mojo-target",
        default=None,
        help="Exact hardware target to test (for example, npu.a2).",
    )
    group.addoption(
        "--mojo-ref-device",
        choices=("cpu", "device"),
        default=os.environ.get("MOJO_REF_DEVICE", "cpu"),
        help="Reference device for accuracy checks: 'cpu' (default, CI dual-ref) or 'device' (local fast single-ref).",
    )
    perf = parser.getgroup("mojo performance")
    perf.addoption(
        "--perf-output", default="tests/performance/results/current.json", help="Machine-readable performance report."
    )
    perf.addoption("--perf-timers", default="profiler,e2e", help="Comma-separated profiler,event,e2e.")
    perf.addoption("--perf-instances", type=int, default=2, help="Independent input instances for E2E rotation.")
    perf.addoption("--perf-warmup", type=int, default=10)
    perf.addoption("--perf-repeats", type=int, default=20)
    perf.addoption("--perf-device", type=int, default=0)
    perf.addoption(
        "--perf-regime",
        choices=("peak", "sustained"),
        default="peak",
        help="Adaptive Event timing regime: 'peak' (unthrottled clock) or 'sustained' (continuous TDP).",
    )
    perf.addoption(
        "--perf-flush-l2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flush L2 cache before each measured sample for Event and Profiler timers (default: enabled).",
    )
    perf.addoption(
        "--perf-warmup-ms",
        type=float,
        default=1_000.0,
        help="Warmup duration in ms for Event 'sustained' regime.",
    )
    perf.addoption(
        "--perf-rep-ms",
        type=float,
        default=5_000.0,
        help="Measurement duration in ms for Event 'sustained' regime.",
    )


def pytest_ignore_collect(collection_path, config):
    for root in (Path(__file__).parent / "performance", Path(__file__).parent / "distributed"):
        if collection_path == root:
            # Explicit paths (including files / node IDs) opt in; ordinary pytest excludes benchmarks and distributed tests.
            return not any(
                (Path(config.invocation_params.dir) / str(arg).split("::", 1)[0]).resolve().is_relative_to(root)
                for arg in config.args
            )
    return None


def pytest_collection_modifyitems(config, items):
    check = config.getoption("--check")
    if check == "all":
        return
    operator_roots = (
        Path(__file__).parent / "functions",
        Path(__file__).parent / "modules",
        Path(__file__).parent / "distributed",
    )
    deselected = [
        item
        for item in items
        if any(item.path.is_relative_to(root) for root in operator_roots) and not item.get_closest_marker(check)
    ]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        excluded = set(deselected)
        items[:] = [item for item in items if item not in excluded]


@pytest.fixture(scope="session", autouse=True)
def _distributed_session_teardown():
    yield
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        import torch.distributed as dist

        try:
            if hasattr(torch, "npu") and getattr(torch.npu, "is_initialized", lambda: False)():
                torch.npu.synchronize()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


@pytest.fixture(scope="session")
def accuracy_backend(pytestconfig):
    explicit_target = pytestconfig.getoption("--mojo-target")
    if int(os.getenv("WORLD_SIZE", "1")) > 1 and (explicit_target is None or explicit_target.startswith("npu.")):
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            if explicit_target is not None:
                raise
        else:
            torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    detected = detect_target(explicit_target)
    target = detected.key

    hardware = detected.platform
    devices = {"npu": "npu", "ilu": "cuda", "mlu": "mlu"}
    if hardware not in devices:
        if explicit_target:
            pytest.fail(f"Unsupported accelerator target: {target}")
        pytest.skip("accuracy tests require an accelerator target")

    device = devices[hardware]
    if device == "cuda" and not torch.cuda.is_available():
        if explicit_target:
            pytest.fail("the requested accelerator is unavailable")
        pytest.skip("the requested accelerator is unavailable")
    if device != "cuda" and not hasattr(torch, device):
        if explicit_target:
            pytest.fail(f"PyTorch has no {device!r} device backend")
        pytest.skip(f"PyTorch has no {device!r} device backend")
    if device != "cuda" and not getattr(torch, device).is_available():
        pytest.fail(f"Requested device {device!r} is unavailable")

    implementation = pytestconfig.getoption("--mojo-implementation")
    return implementation, target, device


@pytest.fixture(scope="session")
def ep_group(accuracy_backend):
    implementation, target, _ = accuracy_backend
    if not target.startswith(("npu.a2", "npu.a5")) or implementation not in (None, "dist"):
        pytest.skip("EP tests require A2 or A5 dist")
    from mojo_opset import Target
    from mojo_opset.functions._dispatch import resolve_implementation

    if (implementation or resolve_implementation("moe_dispatch", Target.parse(target))) != "dist":
        pytest.skip("EP tests require the selected dist provider")
    allowed_world_sizes = (2, 4, 8, 16) if target.startswith("npu.a2") else (2, 4)
    if int(os.getenv("WORLD_SIZE", "1")) not in allowed_world_sizes:
        pytest.skip(f"launch EP tests with torchrun --nproc_per_node in {allowed_world_sizes}")
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    yield dist.group.WORLD
    if dist.is_initialized():
        dist.destroy_process_group()


@pytest.fixture(scope="session")
def _ep_context_cache():
    cache = [None, None]
    try:
        yield cache
    finally:
        if cache[1] is not None:
            cache[1].close()
            cache[:] = [None, None]


@pytest.fixture(scope="module")
def ep_context(ep_group, _ep_context_cache, request):
    import torch.distributed as dist

    from mojo_opset.comm import EPContext
    from mojo_opset.comm.ep import _runtime

    hidden, experts, topk, capacity = getattr(request, "param", (128, 16, 2, 33))
    layer = int(os.getenv("MOJO_EP_TEST_LAYER", "0"))
    key = (layer, hidden, experts, topk, capacity)
    if _ep_context_cache[0] != key or _ep_context_cache[1] is None:
        ctx = _ep_context_cache[1]
        if ctx is not None and not getattr(ctx, "_closed", False) and ctx.info.get("layer") == layer:
            try:
                ctx.reconfigure_moe(hidden=hidden, num_experts=experts, num_topk=topk, capacity=capacity)
                _ep_context_cache[0] = key
                return ctx
            except (RuntimeError, ValueError):
                ctx.close()
                _ep_context_cache[:] = [None, None]
        elif ctx is not None:
            ctx.close()
            _ep_context_cache[:] = [None, None]

        configs = {(hidden, experts, topk, capacity)}
        for item in getattr(request.session, "items", ()):
            if "ep_context" in getattr(item, "fixturenames", ()):
                callspec = getattr(item, "callspec", None)
                param = callspec.params.get("ep_context") if callspec is not None else None
                if isinstance(param, tuple) and len(param) == 4:
                    configs.add(param)
                else:
                    configs.add((128, 16, 2, 33))

        num_ranks = ep_group.size()
        native = _runtime()
        max_workspace, max_buffer = 0, 0
        for cfg_h, cfg_e, cfg_k, cfg_cap in sorted(configs):
            try:
                plan = native.ep_moe_plan(num_ranks, cfg_h, cfg_e, cfg_k, cfg_cap, 60)
                max_workspace = max(max_workspace, int(plan[1]))
                max_buffer = max(max_buffer, int(plan[2]))
            except (RuntimeError, TypeError, ValueError):
                pass

        sizes = [None] * num_ranks
        dist.all_gather_object(sizes, (max_workspace, max_buffer), group=ep_group)
        if len(set(sizes)) == 1 and max_workspace > 0 and max_buffer > 0:
            ctx = EPContext(ep_group, layer=layer, workspace_bytes=max_workspace, buffer_bytes=max_buffer)
            try:
                ctx.reconfigure_moe(hidden=hidden, num_experts=experts, num_topk=topk, capacity=capacity)
            except Exception:
                ctx.close()
                raise
        else:
            ctx = EPContext.create(
                ep_group, layer=layer, hidden=hidden, num_experts=experts, num_topk=topk, capacity=capacity
            )
        _ep_context_cache[1] = ctx
        _ep_context_cache[0] = key
    return _ep_context_cache[1]


@pytest.fixture
def ep_inputs(ep_context):
    hidden, experts, topk, _ = ep_context.moe_config
    rank = ep_context.group.rank()

    def make(tokens, case="uniform"):
        rng = torch.Generator(device="cpu").manual_seed(2468 + rank)
        x = (torch.randn(tokens, hidden, generator=rng) / 8).bfloat16()
        x[:, 0] = rank
        x[:, 1] = torch.arange(tokens) % 128
        x[:, 2] = torch.arange(tokens) // 128
        routes = torch.rand(tokens, experts, generator=rng).topk(topk, dim=1).indices
        if case == "hotspot":
            routes[:] = torch.arange(topk)
        elif case in ("local", "remote"):
            owner = (rank + (case == "remote")) % ep_context.num_ranks
            routes[:] = owner * (experts // ep_context.num_ranks) + torch.arange(topk)
        elif case == "masked":
            routes[:, 1::2] = -1
        elif case == "all_masked":
            routes.fill_(-1)
        return x, routes, torch.rand(tokens, topk, generator=rng)

    return make


@pytest.fixture
def ep_check(ep_group):
    import torch.distributed as dist

    def check(assertion):
        # Propagate assertion failures before any rank enters the next collective.
        error = None
        try:
            assertion()
        except AssertionError as exc:
            error = str(exc)
        errors = [None] * ep_group.size()
        dist.all_gather_object(errors, error, group=ep_group)
        assert not any(errors), errors

    return check
