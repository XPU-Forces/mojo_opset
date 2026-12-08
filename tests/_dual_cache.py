"""Optional cross-backend CPU dual-reference cache keyed by input tensor bytes."""

from functools import partial
import hashlib
import os
import types
import uuid

import torch

_CACHE_VERSION = b"mojo_dual_ref_v1"
_CACHE_MAX_BYTES = 256 * 1024 * 1024


class _UncacheableError(Exception):
    pass


def _hash_value(hasher, value):
    if value is None:
        hasher.update(b"N;")
    elif isinstance(value, bool):
        hasher.update(b"B1;" if value else b"B0;")
    elif isinstance(value, int):
        hasher.update(f"I{value};".encode())
    elif isinstance(value, float):
        hasher.update(f"F{repr(value)};".encode())
    elif isinstance(value, str):
        raw = value.encode("utf-8")
        hasher.update(f"S{len(raw)}:".encode())
        hasher.update(raw)
    elif isinstance(value, bytes):
        hasher.update(f"Y{len(value)}:".encode())
        hasher.update(value)
    elif isinstance(value, torch.dtype):
        hasher.update(f"D{value};".encode())
    elif isinstance(value, torch.Tensor):
        t = value.detach().cpu().contiguous()
        hasher.update(f"T{tuple(t.shape)}:{t.dtype}:".encode())
        hasher.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, (tuple, list)):
        hasher.update(f"L{type(value).__name__}:{len(value)}[".encode())
        for item in value:
            _hash_value(hasher, item)
        hasher.update(b"]")
    elif isinstance(value, dict):
        hasher.update(f"M{len(value)}{{".encode())
        for k in sorted(value, key=repr):
            _hash_value(hasher, k)
            _hash_value(hasher, value[k])
        hasher.update(b"}")
    elif isinstance(value, partial):
        hasher.update(b"P(")
        _hash_value(hasher, value.func)
        _hash_value(hasher, value.args)
        _hash_value(hasher, value.keywords)
        hasher.update(b")")
    elif isinstance(value, types.CodeType):
        hasher.update(b"K(")
        _hash_value(hasher, value.co_code)
        _hash_value(hasher, value.co_consts)
        _hash_value(hasher, value.co_names)
        _hash_value(hasher, value.co_varnames)
        hasher.update(b")")
    elif isinstance(value, (types.FunctionType, types.BuiltinFunctionType)):
        hasher.update(f"C{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', '')}:".encode())
        if isinstance(value, types.FunctionType):
            _hash_value(hasher, value.__code__)
            _hash_value(hasher, value.__defaults__)
            _hash_value(hasher, value.__kwdefaults__)
            if value.__closure__:
                for cell in value.__closure__:
                    try:
                        cell_val = cell.cell_contents
                    except ValueError:
                        hasher.update(b"<empty>")
                        continue
                    _hash_value(hasher, cell_val)
    else:
        raise _UncacheableError(type(value).__name__)


def cache_path_for(
    *,
    run_baseline,
    run_golden,
    baseline_inputs,
    baseline_kwargs,
    target_golden_dtype,
    backward,
    gradient_scale,
    upstream_seed,
):
    cache_dir = os.environ.get("MOJO_DUAL_REF_CACHE_DIR", "").strip()
    if not cache_dir:
        return None
    try:
        hasher = hashlib.sha256(_CACHE_VERSION)
        test_id = os.environ.get("PYTEST_CURRENT_TEST", "").split(" (", 1)[0]
        for part in (
            test_id,
            target_golden_dtype,
            bool(backward),
            float(gradient_scale),
            int(upstream_seed),
            run_baseline,
            run_golden,
            baseline_inputs,
            baseline_kwargs,
        ):
            _hash_value(hasher, part)
        return os.path.join(cache_dir, f"{hasher.hexdigest()}.pt")
    except _UncacheableError:
        return None


def load_cache(cache_path):
    if cache_path is None or not os.path.isfile(cache_path):
        return None
    try:
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("version") != _CACHE_VERSION:
            return None
        return payload
    except Exception:
        return None


def _detach_cpu_tuple(values):
    return tuple(t.detach().to("cpu", copy=True) if isinstance(t, torch.Tensor) else t for t in values)


def _tuple_nbytes(values):
    return sum(t.numel() * t.element_size() for t in values if isinstance(t, torch.Tensor))


def save_cache(cache_path, baseline, golden, baseline_grads, golden_grads, diff_indices):
    if cache_path is None:
        return
    total_bytes = sum(_tuple_nbytes(v) for v in (baseline, golden, baseline_grads, golden_grads))
    if total_bytes > _CACHE_MAX_BYTES:
        return
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        payload = {
            "version": _CACHE_VERSION,
            "baseline": _detach_cpu_tuple(baseline),
            "golden": _detach_cpu_tuple(golden),
            "baseline_grads": _detach_cpu_tuple(baseline_grads),
            "golden_grads": _detach_cpu_tuple(golden_grads),
            "diff_indices": tuple(diff_indices),
        }
        tmp_path = f"{cache_path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, cache_path)
    except Exception:
        return
