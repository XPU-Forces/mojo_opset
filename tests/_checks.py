"""Reference accuracy, pure-CPU dual-reference (Tier 1 / Tier 2), and repeatability checks."""

import copy
from functools import partial
import math
import os
import types

import torch

from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_map

from tests._dual_cache import cache_path_for
from tests._dual_cache import load_cache
from tests._dual_cache import save_cache

_FLOAT8_E4M3_DTYPES = tuple(
    getattr(torch, name) for name in ("float8_e4m3fn", "float8_e4m3fnuz") if hasattr(torch, name)
)
_FLOAT8_E5M2_DTYPES = tuple(
    getattr(torch, name) for name in ("float8_e5m2", "float8_e5m2fnuz") if hasattr(torch, name)
)
_LOW_PRECISION_DTYPES = (*_FLOAT8_E5M2_DTYPES, *_FLOAT8_E4M3_DTYPES, torch.bfloat16, torch.float16)

# Dtype means the computation/input precision, not simply the output dtype:
# BF16 operators can expose FP32 outputs or accumulate FP32 parameter gradients.
# Note: raw FP8 payloads intentionally omit TOLERANCES entries so single-reference
# assert_close defaults to exact (0, 0) comparison on quantized codewords.
TOLERANCES = {
    torch.float64: (1e-7, 1e-9),
    torch.float32: (1e-4, 1e-4),
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-2, 1e-2),
}

_DUAL_TOLERANCES = {
    **TOLERANCES,
    **{dt: (1.25e-1, 1.25e-1) for dt in _FLOAT8_E4M3_DTYPES},
    **{dt: (2.5e-1, 2.5e-1) for dt in _FLOAT8_E5M2_DTYPES},
}

DUAL_TIERS = {
    1: {"peak_floor": 1.8, "max_factor": 2.5, "rmse_factor": 2.0, "bias_factor": 5.0},
    2: {"peak_floor": 2.5, "max_factor": 4.5, "rmse_factor": 3.5, "bias_factor": 5.0},
}

RMSE_FLOOR_RATIO = 0.20
BIAS_FLOOR_RATIO = 0.05
_CHUNK_SIZE = 4_194_304
_UNSET = object()

_GOLDEN_DTYPE_ALIASES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "torch.float32": torch.float32,
    "float64": torch.float64,
    "fp64": torch.float64,
    "torch.float64": torch.float64,
}


def is_device_ref() -> bool:
    return os.environ.get("MOJO_REF_DEVICE", "cpu").strip().lower() == "device"


def comparison_dtype(tensors):
    dtypes = {t.dtype for t in tensors if isinstance(t, torch.Tensor) and t.is_floating_point()}
    for dtype in (*_LOW_PRECISION_DTYPES, torch.float32, torch.float64):
        if dtype in dtypes:
            return dtype
    raise ValueError("accuracy comparison requires floating-point inputs")


def resolve_golden_dtype(dtype, golden_dtype="auto"):
    """Select the CPU golden dtype (+1 precision tier when ``golden_dtype='auto'``)."""
    if golden_dtype in ("auto", None):
        if dtype in _LOW_PRECISION_DTYPES:
            return torch.float32
        if dtype in (torch.float32, torch.float64):
            return torch.float64
        raise ValueError(f"Unsupported floating-point budget dtype for auto golden: {dtype}")
    if isinstance(golden_dtype, str):
        if golden_dtype not in _GOLDEN_DTYPE_ALIASES:
            raise ValueError(f"Unsupported golden_dtype={golden_dtype!r}; expected 'auto', float32, or float64")
        golden_dtype = _GOLDEN_DTYPE_ALIASES[golden_dtype]
    if golden_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"golden_dtype must be 'auto', torch.float32, or torch.float64, got {golden_dtype}")
    return golden_dtype


def _resolve_tier_params(tier, peak_floor, max_factor, rmse_factor, bias_factor):
    if tier not in DUAL_TIERS:
        raise ValueError(f"tier must be 1 or 2, got {tier!r}")
    defaults = DUAL_TIERS[tier]
    pf = defaults["peak_floor"] if peak_floor is None else float(peak_floor)
    mf = defaults["max_factor"] if max_factor is None else float(max_factor)
    rf = defaults["rmse_factor"] if rmse_factor is None else float(rmse_factor)
    bf = defaults["bias_factor"] if bias_factor is _UNSET else bias_factor
    if pf < 0 or mf < 0 or rf < 0:
        raise ValueError("dual-reference amplification factors and peak_floor must be nonnegative")
    if bf is not None and bf < 0:
        raise ValueError("dual-reference bias_factor must be nonnegative or None")
    return pf, mf, rf, bf


def _valid_golden_dtypes(budget_dtype, *, allow_fp32_golden=True):
    if allow_fp32_golden and budget_dtype in _LOW_PRECISION_DTYPES:
        return (torch.float32, torch.float64)
    return (torch.float64,)


def _widen_floating_dtype(src_dtype, min_golden_dtype):
    if min_golden_dtype == torch.float64 or src_dtype == torch.float64:
        return torch.float64
    return torch.float32


def clone_with_grad(tensors):
    return tuple(t.detach().clone().requires_grad_(True) for t in tensors)


def _unravel_index(flat_index, shape):
    coord = []
    for size in reversed(shape):
        coord.append(flat_index % size)
        flat_index //= size
    return tuple(reversed(coord))


def _to_cpu(tensor):
    return tensor.detach().to("cpu", copy=True)


def _cpu_copy(value, *, golden_dtype=None, requires_grad=False, _seen=None):
    """Deep-relocate tensors, callables, modules, and custom containers to CPU."""
    seen = {} if _seen is None else _seen

    def convert(item, *, leaf_grad=requires_grad):
        vid = id(item)
        if vid in seen:
            return seen[vid]
        if isinstance(item, torch.Tensor):
            t = _to_cpu(item)
            if golden_dtype is not None and t.is_floating_point():
                t = t.to(dtype=_widen_floating_dtype(t.dtype, golden_dtype))
            if leaf_grad and t.is_floating_point():
                t.requires_grad_(True)
            seen[vid] = t
            return t
        if isinstance(item, torch.nn.Module):
            module = copy.deepcopy(item).to(device="cpu")
            if golden_dtype is not None:
                for tensor in list(module.parameters()) + list(module.buffers()):
                    if tensor.is_floating_point():
                        tensor.data = tensor.data.to(dtype=_widen_floating_dtype(tensor.dtype, golden_dtype))
            seen[vid] = module
            return module
        if isinstance(item, partial):
            fn = convert(item.func, leaf_grad=False)
            args = tuple(convert(a, leaf_grad=False) for a in item.args)
            kw = {k: convert(v, leaf_grad=False) for k, v in (item.keywords or {}).items()}
            rebuilt = partial(fn, *args, **kw)
            seen[vid] = rebuilt
            return rebuilt
        if isinstance(item, types.FunctionType):
            if not item.__closure__ and not item.__defaults__ and not item.__kwdefaults__:
                return item
            changed = False
            new_cells = []
            for cell in item.__closure__ or ():
                try:
                    orig = cell.cell_contents
                except ValueError:
                    new_cells.append(cell)
                    continue
                relocated = convert(orig, leaf_grad=False)
                changed = changed or (relocated is not orig)
                new_cells.append(types.CellType(relocated))
            defaults = item.__defaults__
            if defaults is not None:
                new_defaults = convert(defaults, leaf_grad=False)
                changed = changed or (new_defaults is not defaults)
                defaults = new_defaults
            if not changed and not item.__kwdefaults__:
                seen[vid] = item
                return item
            rebuilt = types.FunctionType(
                item.__code__, item.__globals__, name=item.__name__, argdefs=defaults, closure=tuple(new_cells)
            )
            if item.__kwdefaults__:
                rebuilt.__kwdefaults__ = convert(item.__kwdefaults__, leaf_grad=False)
            seen[vid] = rebuilt
            return rebuilt
        if isinstance(item, tuple) and hasattr(item, "_fields"):
            rebuilt = type(item)(*(convert(v, leaf_grad=leaf_grad) for v in item))
            seen[vid] = rebuilt
            return rebuilt
        if isinstance(item, tuple):
            return tuple(convert(v, leaf_grad=leaf_grad) for v in item)
        if isinstance(item, list):
            return [convert(v, leaf_grad=leaf_grad) for v in item]
        if isinstance(item, dict):
            return {k: convert(v, leaf_grad=leaf_grad) for k, v in item.items()}
        if hasattr(item, "__dict__") and not isinstance(item, (type, types.ModuleType)):
            rebuilt = copy.copy(item)
            seen[vid] = rebuilt
            changed = False
            for k, v in vars(item).items():
                nv = convert(v, leaf_grad=False)
                if nv is not v:
                    object.__setattr__(rebuilt, k, nv)
                    changed = True
            if not changed:
                seen[vid] = item
                return item
            return rebuilt
        return item

    return convert(value)


_relocate_callable = _cpu_copy


def assert_close(actual, expected, dtype=None, *, name="tensor", max_print=5, rtol=None, atol=None):
    """Compare tensors or result trees with dtype-keyed tolerances and rich failure diagnostics."""
    if isinstance(actual, (tuple, list, dict)) or isinstance(expected, (tuple, list, dict)):
        actual_leaves, actual_spec = tree_flatten(actual)
        expected_leaves, expected_spec = tree_flatten(expected)
        assert actual_spec == expected_spec, f"{name}: result structures differ"
        for index, (a, e) in enumerate(zip(actual_leaves, expected_leaves)):
            assert_close(a, e, dtype, name=f"{name}[{index}]", max_print=max_print, rtol=rtol, atol=atol)
        return
    if actual is None or expected is None:
        assert actual is None and expected is None, f"{name}: mismatched None results"
        return
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=False)
        return
    assert actual.shape == expected.shape, f"{name}: shapes differ: {tuple(actual.shape)} vs {tuple(expected.shape)}"
    assert actual.dtype == expected.dtype, f"{name}: dtypes differ: {actual.dtype} vs {expected.dtype}"

    default_rtol, default_atol = TOLERANCES.get(actual.dtype if dtype is None else dtype, (0.0, 0.0))
    rtol = default_rtol if rtol is None else rtol
    atol = default_atol if atol is None else atol

    a, e = _to_cpu(actual), _to_cpu(expected)
    if a.is_floating_point():
        cmp_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
        af, ef = a.to(cmp_dtype), e.to(cmp_dtype)
        diff = (af - ef).abs()
        allowed = atol + rtol * ef.abs()
        finite_ok = torch.isfinite(af) & torch.isfinite(ef) & (diff <= allowed)
        inf_ok = torch.isinf(af) & torch.isinf(ef) & (af == ef)
        bad = ~(finite_ok | inf_ok)
    else:
        diff = (a.to(torch.int64) - e.to(torch.int64)).abs()
        allowed = torch.full_like(diff, atol)
        bad = diff > allowed
    if not bad.any():
        return

    bad_indices = bad.reshape(-1).nonzero().flatten()
    a_flat, e_flat = a.reshape(-1), e.reshape(-1)
    diff_flat, allowed_flat = diff.reshape(-1), allowed.reshape(-1)
    details = [f"{name}: Mismatched elements: {bad_indices.numel()} / {a.numel()} (rtol={rtol:g}, atol={atol:g}, dtype={a.dtype})"]
    for flat_index in bad_indices[:max_print].tolist():
        coord = _unravel_index(flat_index, a.shape)
        details.append(
            f"{name}{coord}: actual={a_flat[flat_index].item()}, reference={e_flat[flat_index].item()}, "
            f"abs_error={diff_flat[flat_index].item():.6g}, allowed={allowed_flat[flat_index].item():.6g}"
        )
    raise AssertionError("\n".join(details))


def _collect_dual_stats(a_raw, b_raw, g_raw, actual_dtype, work_dtype, rtol_val, atol_val, max_fac_val, max_print):
    total_numel = a_raw.numel()
    zero_tol = atol_val == 0.0 and rtol_val == 0.0
    nonfinite_mismatches = 0
    bad_nonfinite_indices = []
    n_finite = 0
    base_ratio = cand_ratio = 0.0
    zero_tau_failed = False
    sum_sq_a = sum_sq_b = sum_sq_g = sum_sq_tau = 0.0
    sum_diff_a = sum_diff_b = 0.0

    for start in range(0, total_numel, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, total_numel)
        ac = a_raw[start:end].to(work_dtype)
        bc = b_raw[start:end].to(work_dtype)
        gc = g_raw[start:end].to(work_dtype)

        has_nan = torch.isnan(ac) | torch.isnan(bc) | torch.isnan(gc)
        nonfinite = has_nan | ~torch.isfinite(ac) | ~torch.isfinite(bc) | ~torch.isfinite(gc)
        if nonfinite.any():
            g_target = gc[nonfinite].to(actual_dtype).to(work_dtype)
            valid_inf = (
                ~has_nan[nonfinite]
                & torch.isinf(g_target)
                & (ac[nonfinite] == bc[nonfinite])
                & (ac[nonfinite] == g_target)
            )
            bad_nf = ~valid_inf
            if bad_nf.any():
                bad_pos = nonfinite.nonzero().flatten()[bad_nf]
                nonfinite_mismatches += int(bad_pos.numel())
                if len(bad_nonfinite_indices) < max_print:
                    bad_nonfinite_indices.extend((start + bad_pos[: max_print - len(bad_nonfinite_indices)]).tolist())

        finite = ~nonfinite
        if finite.any():
            af, bf, gf = ac[finite], bc[finite], gc[finite]
            diff_a, diff_b = af - gf, bf - gf
            err_a, err_b = diff_a.abs(), diff_b.abs()
            tau = atol_val + rtol_val * gf.abs()
            if zero_tol:
                zero_tau_failed = zero_tau_failed or bool((err_a > max_fac_val * err_b).any())
            else:
                pos = tau > 0
                if pos.any():
                    base_ratio = max(base_ratio, float((err_b[pos] / tau[pos]).max().item()))
                    cand_ratio = max(cand_ratio, float((err_a[pos] / tau[pos]).max().item()))
                if not pos.all():
                    z = ~pos
                    zero_tau_failed = zero_tau_failed or bool((err_a[z] > max_fac_val * err_b[z]).any())

            n_finite += af.numel()
            sum_sq_a += float(err_a.to(torch.float64).square().sum().item())
            sum_sq_b += float(err_b.to(torch.float64).square().sum().item())
            sum_sq_g += float(gf.to(torch.float64).square().sum().item())
            sum_sq_tau += float(tau.to(torch.float64).square().sum().item())
            sum_diff_a += float(diff_a.sum(dtype=torch.float64).item())
            sum_diff_b += float(diff_b.sum(dtype=torch.float64).item())

    return {
        "nonfinite_mismatches": nonfinite_mismatches,
        "bad_nonfinite_indices": bad_nonfinite_indices,
        "n_finite": n_finite,
        "base_ratio": base_ratio,
        "cand_ratio": cand_ratio,
        "zero_tau_failed": zero_tau_failed,
        "sum_sq_a": sum_sq_a,
        "sum_sq_b": sum_sq_b,
        "sum_sq_g": sum_sq_g,
        "sum_sq_tau": sum_sq_tau,
        "sum_diff_a": sum_diff_a,
        "sum_diff_b": sum_diff_b,
    }


def _format_dual_failure(
    *,
    name,
    shape,
    tier,
    budget_dtype,
    golden_dtype,
    a_raw,
    b_raw,
    g_raw,
    work_dtype,
    rtol_val,
    atol_val,
    max_fac_val,
    scale,
    max_print,
    stats,
    pointwise_failed,
    rmse_failed,
    bias_failed,
    rmse_a,
    rmse_b,
    allowed_rmse,
    bias_a,
    signed_bias_a,
    signed_bias_b,
    allowed_bias,
):
    total_numel = a_raw.numel()
    zero_tol = atol_val == 0.0 and rtol_val == 0.0
    sample_entries = [
        (
            idx,
            float(a_raw[idx].to(torch.float64).item()),
            float(b_raw[idx].to(torch.float64).item()),
            float(g_raw[idx].to(torch.float64).item()),
            0.0,
        )
        for idx in stats["bad_nonfinite_indices"][:max_print]
    ]
    pointwise_mismatches = 0
    if pointwise_failed or (len(sample_entries) < max_print and max_print > 0):
        top_errors = []
        for start in range(0, total_numel, _CHUNK_SIZE):
            end = min(start + _CHUNK_SIZE, total_numel)
            ac, bc, gc = a_raw[start:end].to(work_dtype), b_raw[start:end].to(work_dtype), g_raw[start:end].to(work_dtype)
            finite = torch.isfinite(ac) & torch.isfinite(bc) & torch.isfinite(gc)
            if not finite.any():
                continue
            err_a = torch.where(finite, (ac - gc).abs(), torch.tensor(-1.0, dtype=work_dtype))
            err_b = torch.where(finite, (bc - gc).abs(), torch.tensor(0.0, dtype=work_dtype))
            tau = atol_val + rtol_val * gc.abs()
            allowed_pt = max_fac_val * err_b if zero_tol else torch.where(tau > 0, scale * tau, max_fac_val * err_b)
            if pointwise_failed:
                bad_pt = (
                    finite & (err_a > allowed_pt)
                    if zero_tol
                    else finite & torch.where(tau > 0, (err_a / tau) > scale, err_a > allowed_pt)
                )
                if bad_pt.any():
                    bad_pos = bad_pt.nonzero().flatten()
                    pointwise_mismatches += int(bad_pos.numel())
                    for local_idx in bad_pos[: max(0, max_print - len(sample_entries))].tolist():
                        sample_entries.append((
                            start + local_idx,
                            float(ac[local_idx].item()),
                            float(bc[local_idx].item()),
                            float(gc[local_idx].item()),
                            float(allowed_pt[local_idx].item()),
                        ))
            elif max_print > 0 and not sample_entries:
                vals, idxs = err_a.topk(min(max_print, ac.numel()))
                for v, local_idx in zip(vals.tolist(), idxs.tolist()):
                    top_errors.append((
                        v,
                        start + local_idx,
                        float(ac[local_idx].item()),
                        float(bc[local_idx].item()),
                        float(gc[local_idx].item()),
                        float(allowed_pt[local_idx].item()),
                    ))
                top_errors = sorted(top_errors, key=lambda x: x[0], reverse=True)[:max_print]
        if not sample_entries and top_errors:
            sample_entries = [item[1:] for item in top_errors]

    reasons = []
    if stats["nonfinite_mismatches"] > 0:
        reasons.append(f"nonfinite_mismatches={stats['nonfinite_mismatches']}/{total_numel}")
    if pointwise_mismatches > 0:
        reasons.append(f"pointwise_mismatches={pointwise_mismatches}/{total_numel} (scale={scale:.4g})")
    if rmse_failed:
        reasons.append(f"rmse={rmse_a:.6g} > allowed={allowed_rmse:.6g} (baseline_rmse={rmse_b:.6g})")
    if bias_failed:
        reasons.append(
            f"mean_bias={bias_a:.6g} > allowed={allowed_bias:.6g} "
            f"(signed={signed_bias_a:+.6g}, baseline_signed={signed_bias_b:+.6g})"
        )

    lines = [
        f"{name} [dual-reference tier={tier} failed: {', '.join(reasons)}; "
        f"dtype={budget_dtype}, golden_dtype={golden_dtype}, rtol={rtol_val:g}, atol={atol_val:g}]"
    ]
    for flat_index, av, bv, gv, allow_v in sample_entries[:max_print]:
        coord = _unravel_index(flat_index, shape)
        lines.append(
            f"{name}{coord}: actual={av:.8g}, baseline={bv:.8g}, golden={gv:.10g}, "
            f"abs_error={abs(av - gv):.8g}, base_error={abs(bv - gv):.8g}, allowed={allow_v:.8g}"
        )
    return "\n".join(lines)


def assert_dual_close(
    actual,
    baseline,
    golden,
    dtype=None,
    *,
    tier=1,
    name="tensor",
    max_print=5,
    rtol=None,
    atol=None,
    peak_floor=None,
    max_factor=None,
    rmse_rtol=None,
    rmse_atol=None,
    rmse_factor=None,
    bias_rtol=None,
    bias_atol=None,
    bias_factor=_UNSET,
    allow_fp32_golden=True,
):
    """Compare candidate against CPU same-precision baseline and +1-tier CPU golden (Tier 1 / Tier 2)."""
    if any(isinstance(x, (tuple, list, dict)) for x in (actual, baseline, golden)):
        a_leaves, a_spec = tree_flatten(actual)
        b_leaves, b_spec = tree_flatten(baseline)
        g_leaves, g_spec = tree_flatten(golden)
        assert a_spec == b_spec == g_spec, f"{name}: result structures differ"
        for index, (a, b, g) in enumerate(zip(a_leaves, b_leaves, g_leaves)):
            assert_dual_close(
                a, b, g, dtype, tier=tier, name=f"{name}[{index}]", max_print=max_print,
                rtol=rtol, atol=atol, peak_floor=peak_floor, max_factor=max_factor,
                rmse_rtol=rmse_rtol, rmse_atol=rmse_atol, rmse_factor=rmse_factor,
                bias_rtol=bias_rtol, bias_atol=bias_atol, bias_factor=bias_factor,
                allow_fp32_golden=allow_fp32_golden,
            )
        return
    if actual is None or baseline is None or golden is None:
        assert actual is None and baseline is None and golden is None, f"{name}: mismatched None results"
        return
    if not all(isinstance(x, torch.Tensor) for x in (actual, baseline, golden)):
        torch.testing.assert_close(actual, golden, rtol=rtol, atol=atol, equal_nan=False)
        return
    assert actual.shape == baseline.shape == golden.shape, (
        f"{name}: shapes differ: actual={tuple(actual.shape)}, baseline={tuple(baseline.shape)}, golden={tuple(golden.shape)}"
    )
    assert actual.dtype == baseline.dtype, f"{name}: dtypes differ: actual={actual.dtype}, baseline={baseline.dtype}"
    if not actual.is_floating_point():
        assert_close(_to_cpu(actual), _to_cpu(baseline), rtol=0, atol=0, name=name, max_print=max_print)
        if golden.dtype == baseline.dtype:
            assert_close(_to_cpu(actual), _to_cpu(golden), rtol=0, atol=0, name=name, max_print=max_print)
        return

    budget_dtype = actual.dtype if dtype is None else dtype
    valid_golden = _valid_golden_dtypes(budget_dtype, allow_fp32_golden=allow_fp32_golden)
    assert golden.dtype in valid_golden, (
        f"{name}: golden tensor for {budget_dtype} must have dtype in {valid_golden}, got {golden.dtype}"
    )
    pf_val, max_fac_val, rmse_fac_val, bias_fac_val = _resolve_tier_params(
        tier, peak_floor, max_factor, rmse_factor, bias_factor
    )
    if actual.numel() == 0:
        return

    a_raw, b_raw, g_raw = _to_cpu(actual).reshape(-1), _to_cpu(baseline).reshape(-1), _to_cpu(golden).reshape(-1)
    work_dtype = torch.float64
    default_rtol, default_atol = _DUAL_TOLERANCES.get(budget_dtype, (0.0, 0.0))
    rtol_val = default_rtol if rtol is None else float(rtol)
    atol_val = default_atol if atol is None else float(atol)
    zero_tol = atol_val == 0.0 and rtol_val == 0.0

    stats = _collect_dual_stats(
        a_raw, b_raw, g_raw, actual.dtype, work_dtype, rtol_val, atol_val, max_fac_val, max_print
    )
    scale = 0.0 if zero_tol else max(pf_val, max_fac_val * stats["base_ratio"])
    pointwise_failed = stats["zero_tau_failed"] or (not zero_tol and stats["cand_ratio"] > scale)

    n = stats["n_finite"]
    rmse_a = rmse_b = allowed_rmse = signed_bias_a = signed_bias_b = bias_a = 0.0
    allowed_bias = None
    rmse_failed = bias_failed = False
    if n > 0:
        rmse_a = math.sqrt(stats["sum_sq_a"] / n)
        rmse_b = math.sqrt(stats["sum_sq_b"] / n)
        rms_g = math.sqrt(stats["sum_sq_g"] / n)
        tau_rms = math.sqrt(stats["sum_sq_tau"] / n)
        bulk_rmse = (
            (0.0 if rmse_atol is None else float(rmse_atol)) + (0.0 if rmse_rtol is None else float(rmse_rtol)) * rms_g
            if (rmse_rtol is not None or rmse_atol is not None)
            else RMSE_FLOOR_RATIO * tau_rms
        )
        rmse_floor = max(tau_rms / math.sqrt(n), bulk_rmse)
        allowed_rmse = max(rmse_floor, rmse_fac_val * rmse_b)
        rmse_failed = rmse_a > allowed_rmse

        signed_bias_a, signed_bias_b = stats["sum_diff_a"] / n, stats["sum_diff_b"] / n
        bias_a, bias_b = abs(signed_bias_a), abs(signed_bias_b)
        if bias_fac_val is not None or bias_rtol is not None or bias_atol is not None:
            eff_bias_fac = DUAL_TIERS[tier]["bias_factor"] if bias_fac_val is None else float(bias_fac_val)
            bias_floor = (
                max(
                    tau_rms / n,
                    (0.0 if bias_atol is None else float(bias_atol))
                    + (0.0 if bias_rtol is None else float(bias_rtol)) * rms_g,
                )
                if (bias_rtol is not None or bias_atol is not None)
                else max(tau_rms / n, 4.0 * rmse_floor / math.sqrt(n), BIAS_FLOOR_RATIO * tau_rms)
            )
            allowed_bias = max(bias_floor, eff_bias_fac * bias_b)
            bias_failed = bias_a > allowed_bias

    if stats["nonfinite_mismatches"] > 0 or pointwise_failed or rmse_failed or bias_failed:
        raise AssertionError(
            _format_dual_failure(
                name=name, shape=actual.shape, tier=tier, budget_dtype=budget_dtype, golden_dtype=golden.dtype,
                a_raw=a_raw, b_raw=b_raw, g_raw=g_raw, work_dtype=work_dtype,
                rtol_val=rtol_val, atol_val=atol_val, max_fac_val=max_fac_val, scale=scale, max_print=max_print,
                stats=stats, pointwise_failed=pointwise_failed, rmse_failed=rmse_failed, bias_failed=bias_failed,
                rmse_a=rmse_a, rmse_b=rmse_b, allowed_rmse=allowed_rmse,
                bias_a=bias_a, signed_bias_a=signed_bias_a, signed_bias_b=signed_bias_b, allowed_bias=allowed_bias,
            )
        )


def _resolve_grad_override(spec):
    if spec is None:
        return {}
    if isinstance(spec, dict):
        return dict(spec)
    if isinstance(spec, tuple) and len(spec) == 2:
        return {"rtol": spec[0], "atol": spec[1]}
    raise ValueError("grad_tolerances values must be (rtol, atol) tuples or keyword override dicts")


def _as_tuple(value):
    return (value,) if isinstance(value, torch.Tensor) else value


def _make_upstream(shape, dtype, seed, scale):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, dtype=dtype, device="cpu", generator=gen) * scale


def check_dual_reference(
    function,
    inputs,
    *,
    implementation,
    tier=1,
    golden_dtype="auto",
    golden_fn=None,
    baseline_fn=None,
    backward=True,
    gradient_scale=1.0,
    upstream_seed=20260401,
    rtol=None,
    atol=None,
    peak_floor=None,
    max_factor=None,
    rmse_rtol=None,
    rmse_atol=None,
    rmse_factor=None,
    bias_rtol=None,
    bias_atol=None,
    bias_factor=_UNSET,
    grad_tolerances=None,
    **kwargs,
):
    """Run candidate on accelerator against CPU same-precision baseline and +1-tier CPU golden."""
    _resolve_tier_params(tier, peak_floor, max_factor, rmse_factor, bias_factor)
    grad_tolerances = {} if grad_tolerances is None else grad_tolerances
    if not set(grad_tolerances) <= set(range(len(inputs))):
        raise ValueError("grad_tolerances keys must be input indices")
    grad_indices = [i for i, t in enumerate(inputs) if isinstance(t, torch.Tensor) and t.is_floating_point()]
    if not grad_indices:
        raise ValueError("accuracy comparison requires floating-point inputs")
    floating_inputs = tuple(inputs[i] for i in grad_indices)
    target_golden_dtype = resolve_golden_dtype(comparison_dtype(floating_inputs), golden_dtype)

    actual_inputs = tuple(
        t.detach().clone().requires_grad_(backward and t.is_floating_point()) if isinstance(t, torch.Tensor) else t
        for t in inputs
    )
    if is_device_ref():
        ref_inputs = tuple(
            t.detach().clone().requires_grad_(backward and t.is_floating_point()) if isinstance(t, torch.Tensor) else t
            for t in inputs
        )
        run_ref = partial(function, implementation="torch") if baseline_fn is None else baseline_fn
        with (torch.enable_grad if backward else torch.no_grad)():
            actual = _as_tuple(function(*actual_inputs, implementation=implementation, **kwargs))
            expected = _as_tuple(run_ref(*ref_inputs, **kwargs))
        assert len(actual) == len(expected), "output tuple lengths differ across candidate/reference"
        actual_outs, ref_outs, actual_up, ref_up = [], [], [], []
        for index, (a, e) in enumerate(zip(actual, expected)):
            if e is None:
                assert a is None
                continue
            out_dtype = comparison_dtype((*floating_inputs, a)) if isinstance(a, torch.Tensor) and a.is_floating_point() else None
            assert_close(a, e, out_dtype, rtol=rtol, atol=atol, name=f"output[{index}]")
            if backward and isinstance(e, torch.Tensor) and e.requires_grad:
                assert isinstance(a, torch.Tensor) and a.requires_grad
                u_cpu = _make_upstream(e.shape, e.dtype, int(upstream_seed) + index, gradient_scale)
                actual_outs.append(a)
                ref_outs.append(e)
                actual_up.append(u_cpu.to(device=a.device, dtype=a.dtype))
                ref_up.append(u_cpu.to(device=e.device, dtype=e.dtype))
        if not backward:
            return None
        if not actual_outs:
            raise ValueError("Backward reference checks require differentiable outputs")
        actual_grads = torch.autograd.grad(actual_outs, [actual_inputs[i] for i in grad_indices], actual_up, allow_unused=True)
        ref_grads = torch.autograd.grad(ref_outs, [ref_inputs[i] for i in grad_indices], ref_up, allow_unused=True)
        has_any_grad = False
        for idx, a, e in zip(grad_indices, actual_grads, ref_grads):
            if a is None or e is None:
                assert a is None and e is None, f"grad[{idx}]: mismatched None gradients across candidate/reference"
                continue
            has_any_grad = True
            grad_ov = _resolve_grad_override(grad_tolerances.get(idx))
            assert_close(
                a, e, comparison_dtype((*floating_inputs, a)),
                rtol=grad_ov.get("rtol", rtol), atol=grad_ov.get("atol", atol), name=f"grad[{idx}]",
            )
        if not has_any_grad:
            raise ValueError("Backward reference checks produced no gradients")
        return None
    baseline_inputs = _cpu_copy(inputs, golden_dtype=None, requires_grad=backward)
    golden_inputs = _cpu_copy(inputs, golden_dtype=target_golden_dtype, requires_grad=backward)
    baseline_kwargs = _cpu_copy(kwargs, golden_dtype=None, requires_grad=False)
    golden_kwargs = _cpu_copy(kwargs, golden_dtype=target_golden_dtype, requires_grad=False)

    run_baseline = (
        partial(_cpu_copy(function, golden_dtype=None), implementation="torch")
        if baseline_fn is None
        else _cpu_copy(baseline_fn, golden_dtype=None)
    )
    run_golden = (
        partial(_cpu_copy(function, golden_dtype=target_golden_dtype), implementation="torch")
        if golden_fn is None
        else _cpu_copy(golden_fn, golden_dtype=target_golden_dtype)
    )
    shared_options = dict(
        tier=tier, rtol=rtol, atol=atol, peak_floor=peak_floor, max_factor=max_factor,
        rmse_rtol=rmse_rtol, rmse_atol=rmse_atol, rmse_factor=rmse_factor,
        bias_rtol=bias_rtol, bias_atol=bias_atol, bias_factor=bias_factor,
        allow_fp32_golden=(target_golden_dtype == torch.float32),
    )

    cpath = cache_path_for(
        run_baseline=run_baseline, run_golden=run_golden,
        baseline_inputs=baseline_inputs, baseline_kwargs=baseline_kwargs,
        target_golden_dtype=target_golden_dtype, backward=backward,
        gradient_scale=gradient_scale, upstream_seed=upstream_seed,
    )
    cached = load_cache(cpath)

    with (torch.enable_grad if backward else torch.no_grad)():
        actual = _as_tuple(function(*actual_inputs, implementation=implementation, **kwargs))
        if cached is None:
            baseline = _as_tuple(run_baseline(*baseline_inputs, **baseline_kwargs))
            golden = _as_tuple(run_golden(*golden_inputs, **golden_kwargs))
        else:
            baseline, golden = cached["baseline"], cached["golden"]
    assert len(actual) == len(baseline) == len(golden), "output tuple lengths differ across candidate/baseline/golden"

    diff_set = set(cached["diff_indices"]) if cached is not None else None
    actual_outs, base_outs, gold_outs = [], [], []
    actual_up, base_up, gold_up = [], [], []
    diff_indices = []
    for index, (a, b, g) in enumerate(zip(actual, baseline, golden)):
        if b is None:
            assert a is None and g is None
            continue
        out_dtype = comparison_dtype((*floating_inputs, a)) if isinstance(a, torch.Tensor) and a.is_floating_point() else None
        assert_dual_close(a, b, g, out_dtype, name=f"output[{index}]", **shared_options)
        is_diff = (index in diff_set) if diff_set is not None else (isinstance(b, torch.Tensor) and b.requires_grad)
        if backward and is_diff:
            assert isinstance(a, torch.Tensor) and a.requires_grad
            if cached is None:
                assert isinstance(g, torch.Tensor) and g.requires_grad
            diff_indices.append(index)
            u_cpu = _make_upstream(b.shape, b.dtype, int(upstream_seed) + index, gradient_scale)
            actual_outs.append(a)
            actual_up.append(u_cpu.to(device=a.device, dtype=a.dtype))
            if cached is None:
                base_outs.append(b)
                gold_outs.append(g)
                base_up.append(u_cpu)
                gold_up.append(u_cpu.to(dtype=g.dtype))

    if not backward:
        if cached is None:
            save_cache(cpath, baseline, golden, (), (), ())
        return None
    if not actual_outs:
        raise ValueError("Backward dual-reference checks require differentiable outputs")

    actual_grads = torch.autograd.grad(actual_outs, [actual_inputs[i] for i in grad_indices], actual_up, allow_unused=True)
    if cached is None:
        baseline_grads = torch.autograd.grad(base_outs, [baseline_inputs[i] for i in grad_indices], base_up, allow_unused=True)
        golden_grads = torch.autograd.grad(gold_outs, [golden_inputs[i] for i in grad_indices], gold_up, allow_unused=True)
        save_cache(cpath, baseline, golden, baseline_grads, golden_grads, diff_indices)
    else:
        baseline_grads, golden_grads = cached["baseline_grads"], cached["golden_grads"]

    has_any_grad = False
    for idx, a, b, g in zip(grad_indices, actual_grads, baseline_grads, golden_grads):
        if a is None or b is None or g is None:
            assert a is None and b is None and g is None, f"grad[{idx}]: mismatched None gradients across candidate/baseline/golden"
            continue
        has_any_grad = True
        grad_options = {**shared_options, **_resolve_grad_override(grad_tolerances.get(idx))}
        assert_dual_close(a, b, g, comparison_dtype((*floating_inputs, a)), name=f"grad[{idx}]", **grad_options)
    if not has_any_grad:
        raise ValueError("Backward dual-reference checks produced no gradients")
    return None


def _snapshot(value):
    return tree_map(lambda x: x.detach().to("cpu", copy=True) if isinstance(x, torch.Tensor) else x, value)


def assert_bitwise_equal(actual, expected, *, phase="output"):
    actual_leaves, actual_spec = tree_flatten(actual)
    expected_leaves, expected_spec = tree_flatten(expected)
    assert actual_spec == expected_spec, f"{phase}: result structures differ"
    for index, (a, e) in enumerate(zip(actual_leaves, expected_leaves)):
        label = f"{phase}[{index}]"
        if isinstance(a, torch.Tensor) and isinstance(e, torch.Tensor):
            assert a.shape == e.shape and a.dtype == e.dtype, f"{label}: shape/dtype differ"
            a_flat = a.detach().view(-1) if a.is_contiguous() else a.detach().contiguous().view(-1)
            e_flat = e.detach().view(-1) if e.is_contiguous() else e.detach().contiguous().view(-1)
            same_device = a_flat.device == e_flat.device
            different = 0
            total_bytes = a_flat.numel() * a_flat.element_size()
            for start in range(0, a_flat.numel(), _CHUNK_SIZE):
                end = min(start + _CHUNK_SIZE, a_flat.numel())
                a_chunk = a_flat[start:end]
                e_chunk = e_flat[start:end]
                if not same_device:
                    a_chunk = a_chunk.cpu()
                    e_chunk = e_chunk.cpu()
                different += int((a_chunk.view(torch.uint8) != e_chunk.view(torch.uint8)).sum().item())
            assert different == 0, f"{label}: {different}/{total_bytes} bytes differ between runs"
        else:
            assert a is None and e is None, f"{label}: expected matching tensors or None"


def assert_repeatable(function, inputs, *, parameters=(), backward=True):
    """Run twice with the same inputs/parameters/upstream; never change RNG or determinism policy."""
    targets = tuple(t for t in (*inputs, *parameters) if t.requires_grad)
    upstream = first_outputs = first_grads = None
    for iteration in range(2):
        output = function(*inputs)
        frozen_output = _snapshot(output)
        if iteration == 1:
            assert_bitwise_equal(frozen_output, first_outputs, phase="forward")
        grads = ()
        if backward:
            leaves, _ = tree_flatten(output)
            outputs = tuple(t for t in leaves if isinstance(t, torch.Tensor) and t.requires_grad)
            if not outputs or not targets:
                raise ValueError("Backward bitwise checks require differentiable outputs and gradient targets")
            if upstream is None:
                upstream = tuple(torch.randn_like(t) for t in outputs)
            grads = torch.autograd.grad(outputs, targets, grad_outputs=upstream)
        frozen_grads = _snapshot(grads)
        if iteration == 0:
            first_outputs, first_grads = frozen_output, frozen_grads
        else:
            assert_bitwise_equal(frozen_grads, first_grads, phase="backward")


def _clone_preserving_layout(tensor, device, requires_grad=False):
    if not isinstance(tensor, torch.Tensor):
        return tensor
    src = tensor.detach()
    if src.is_contiguous():
        out = src.to(device=device, copy=True)
    else:
        out = torch.empty_strided(src.shape, src.stride(), dtype=src.dtype, device=device)
        out.copy_(src.to(device=device))
    return out.requires_grad_(requires_grad)


def _invoke_with_optional_backward(function, inputs, *, backward=False, upstream_seeds=None):
    output = function(*inputs)
    leaves, _ = tree_flatten(output)
    tensor_outputs = tuple(t for t in leaves if isinstance(t, torch.Tensor))
    if not backward:
        return tensor_outputs, tensor_outputs
    grad_inputs = tuple(t for t in inputs if isinstance(t, torch.Tensor) and t.requires_grad)
    diff_outputs = tuple(t for t in tensor_outputs if t.requires_grad)
    if upstream_seeds is None:
        upstream = tuple(torch.full_like(t, 0.125) for t in diff_outputs)
    else:
        upstream = tuple(s.to(device=t.device, dtype=t.dtype, copy=True) for s, t in zip(upstream_seeds, diff_outputs))
    grads = torch.autograd.grad(diff_outputs, grad_inputs, grad_outputs=upstream)
    grad_tensors = tuple(g for g in grads if isinstance(g, torch.Tensor))
    return (*tensor_outputs, *grad_tensors, *upstream), (*tensor_outputs, *grad_tensors)


def check_nondefault_stream_lifetime(function, inputs, *, backward=False):
    """Scenario 1: verify non-default stream execution and internal temporary/workspace tensor lifetime."""
    device = next(t.device for t in inputs if isinstance(t, torch.Tensor))
    grad_flags = tuple(isinstance(t, torch.Tensor) and t.requires_grad for t in inputs)
    seeds = tuple(_clone_preserving_layout(t, "cpu", False) for t in inputs)

    warm_inputs = tuple(_clone_preserving_layout(s, device, req) for s, req in zip(seeds, grad_flags))
    _, ref_outputs = _invoke_with_optional_backward(function, warm_inputs, backward=backward)
    expected = tuple(t.detach().cpu().clone() for t in ref_outputs)
    del warm_inputs, ref_outputs
    torch.npu.synchronize()

    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):
        live_inputs = tuple(_clone_preserving_layout(s, device, req) for s, req in zip(seeds, grad_flags))
        specs = [(t.shape, t.dtype) for t in live_inputs if isinstance(t, torch.Tensor) and t.numel() > 0]
        _, actual_outputs = _invoke_with_optional_backward(function, live_inputs, backward=backward)
        actual = tuple(t.detach().clone() for t in actual_outputs)
        del live_inputs, actual_outputs
        # Poison same-shape contiguous and FP32 buffers on the same stream before synchronize()
        # so any uncaptured .contiguous()/.to(kFloat)/workspace temporary gets overwritten.
        poison = []
        for shape, dtype in specs:
            fill_val = float("nan") if dtype.is_floating_point else -127
            poison.append(torch.full(shape, fill_val, device=device, dtype=dtype))
            if dtype != torch.float32:
                poison.append(torch.full(shape, float("nan"), device=device, dtype=torch.float32))
    stream.synchronize()
    del poison
    assert_bitwise_equal(tuple(t.cpu() for t in actual), expected, phase="nondefault_stream_lifetime")


def check_interleaved_streams(function, inputs_a, inputs_b=None, *, backward=False, iterations=6):
    """Scenario 2: verify stream capture isolation across interleaved non-default streams."""
    if inputs_b is None:
        inputs_b = inputs_a
    device = next(t.device for t in inputs_a if isinstance(t, torch.Tensor))
    cases_seeds = [
        tuple(_clone_preserving_layout(t, "cpu", False) for t in case) for case in (inputs_a, inputs_b)
    ]
    cases_grads = [
        tuple(isinstance(t, torch.Tensor) and t.requires_grad for t in case) for case in (inputs_a, inputs_b)
    ]

    expected = []
    for seeds, grads in zip(cases_seeds, cases_grads):
        live = tuple(_clone_preserving_layout(s, device, req) for s, req in zip(seeds, grads))
        _, outs = _invoke_with_optional_backward(function, live, backward=backward)
        torch.npu.synchronize()
        expected.append(tuple(t.detach().cpu().clone() for t in outs))
        del live, outs

    streams = [torch.npu.Stream(device=device), torch.npu.Stream(device=device)]
    current = torch.npu.current_stream(device)
    for s in streams:
        s.wait_stream(current)
    results = []
    for iteration in range(iterations):
        i = iteration % 2
        with torch.npu.stream(streams[i]):
            live = tuple(
                _clone_preserving_layout(s, device, req) for s, req in zip(cases_seeds[i], cases_grads[i])
            )
            _, outs = _invoke_with_optional_backward(function, live, backward=backward)
            results.append((i, tuple(t.detach().clone() for t in outs)))
            del live, outs
    for s in streams:
        s.synchronize()
    for i, outs in results:
        assert_bitwise_equal(tuple(t.cpu() for t in outs), expected[i], phase=f"interleaved_stream[{i}]")


def check_queued_storage_resize(function, inputs, *, backward=False, nondefault_stream=True):
    """Scenario 3: verify FSDP untyped_storage().resize_(0) immediately after async enqueue does not pass nullptr."""
    device = next(t.device for t in inputs if isinstance(t, torch.Tensor))
    grad_flags = tuple(isinstance(t, torch.Tensor) and t.requires_grad for t in inputs)
    seeds = tuple(t.detach().contiguous().cpu().clone() if isinstance(t, torch.Tensor) else t for t in inputs)
    delay_a = torch.ones((2048, 2048), device=device, dtype=torch.bfloat16)
    delay_b = torch.ones_like(delay_a)
    delay_out = torch.empty_like(delay_a)
    torch.npu.synchronize()

    def run(release):
        live = tuple(
            s.to(device=device, copy=True).requires_grad_(req) if isinstance(s, torch.Tensor) else s
            for s, req in zip(seeds, grad_flags)
        )
        if release:
            for _ in range(16):
                torch.mm(delay_a, delay_b, out=delay_out)
        all_tensors, outs = _invoke_with_optional_backward(function, live, backward=backward)
        snapshots = tuple(t.detach().clone() for t in outs)
        if release:
            for value in live:
                if isinstance(value, torch.Tensor) and value.numel() > 0:
                    value.untyped_storage().resize_(0)
            for _ in range(4):
                for s in seeds:
                    if isinstance(s, torch.Tensor) and s.numel() > 0:
                        torch.empty(s.shape, dtype=s.dtype, device=device).fill_(37)
        del live, all_tensors, outs
        return snapshots

    expected = tuple(t.cpu() for t in run(release=False))
    torch.npu.synchronize()
    stream = torch.npu.Stream(device=device) if nondefault_stream else torch.npu.current_stream(device)
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):
        actual = run(release=True)
    stream.synchronize()
    assert_bitwise_equal(tuple(t.cpu() for t in actual), expected, phase="queued_storage_resize")


def check_stream_storage_retirement(function, inputs, *, backward=False, handoff="same"):
    """Scenario 4: verify removing recordStream leaves zero pending-free bytes and reuses freed storage immediately."""
    import time

    device = next(t.device for t in inputs if isinstance(t, torch.Tensor))
    grad_flags = tuple(isinstance(t, torch.Tensor) and t.requires_grad for t in inputs)
    seeds = tuple(_clone_preserving_layout(t, "cpu", False) for t in inputs)

    warm_inputs = tuple(_clone_preserving_layout(s, device, req) for s, req in zip(seeds, grad_flags))
    _, warm_outs = _invoke_with_optional_backward(function, warm_inputs, backward=backward)
    torch.npu.synchronize()
    expected = tuple(t.detach().cpu().clone() for t in warm_outs)
    saved_outputs = tuple(torch.empty_like(t, device=device) for t in warm_outs)
    del warm_inputs, warm_outs

    left = torch.ones((2048, 2048), device=device, dtype=torch.bfloat16)
    right = torch.ones_like(left)
    tail_out = torch.empty_like(left)
    torch.mm(left, right, out=tail_out)
    torch.npu.synchronize()
    torch.npu.empty_cache()

    consumer = torch.npu.current_stream(device)
    producer = consumer if handoff == "same" else torch.npu.Stream(device=device)
    producer.wait_stream(consumer)
    base_stats = torch.npu.memory_stats(device)
    base_allocated = base_stats["allocated_bytes.all.current"]
    base_pending = base_stats["active_bytes.all.current"] - base_allocated

    with torch.npu.stream(producer):
        live_inputs = tuple(_clone_preserving_layout(s, device, req) for s, req in zip(seeds, grad_flags))
        tensor_inputs = [t for t in live_inputs if isinstance(t, torch.Tensor) and t.numel() > 0]
        input_specs = [(t.untyped_storage().nbytes(), t.dtype) for t in tensor_inputs]
        old_ptrs = {t.untyped_storage().data_ptr() for t in tensor_inputs}

    consumer.wait_stream(producer)
    with torch.npu.stream(consumer):
        all_tensors, result_tensors = _invoke_with_optional_backward(function, live_inputs, backward=backward)
        output_specs = [(t.untyped_storage().nbytes(), t.dtype) for t in all_tensors if t.numel() > 0]
        old_ptrs.update(t.untyped_storage().data_ptr() for t in all_tensors if t.numel() > 0)
        for dst, src in zip(saved_outputs, result_tensors):
            dst.copy_(src.detach())
        for _ in range(32):
            torch.mm(left, right, out=tail_out)

    producer.wait_stream(consumer)
    del live_inputs, tensor_inputs, all_tensors, result_tensors

    # Wait briefly for the background OpCommand queue thread to run payload->reset()
    # while the NPU hardware is still executing the 32 trailing 2048x2048 GEMMs.
    deadline = time.perf_counter() + 0.05
    while torch.npu.memory_stats(device)["allocated_bytes.all.current"] > base_allocated:
        if time.perf_counter() >= deadline:
            break
        time.sleep(0.0002)

    specs = input_specs + output_specs
    with torch.npu.stream(producer):
        input_replacements = [
            torch.zeros(nbytes // dtype.itemsize, device=device, dtype=dtype) for nbytes, dtype in input_specs
        ]
    with torch.npu.stream(consumer):
        # Allocate a small batch matching input/output block sizes so that even if the operator
        # freed internal workspace blocks of the same size bin, LIFO freelist pops reach old_ptrs.
        output_replacements = [
            torch.zeros(nbytes // dtype.itemsize, device=device, dtype=dtype)
            for _ in range(4)
            for nbytes, dtype in specs
        ]
    stats = torch.npu.memory_stats(device)
    pending_bytes = stats["active_bytes.all.current"] - stats["allocated_bytes.all.current"]
    assert pending_bytes <= base_pending, f"unexpected pending-free bytes ({pending_bytes - base_pending}) for handoff={handoff}"
    new_ptrs = {
        t.untyped_storage().data_ptr() for t in (*input_replacements, *output_replacements) if t.numel() > 0
    }
    assert old_ptrs & new_ptrs, "expected freed storage to be reusable immediately"
    torch.npu.synchronize()
    del input_replacements, output_replacements
    assert_bitwise_equal(tuple(t.cpu() for t in saved_outputs), expected, phase="stream_storage_retirement")


def check_forward_backward(function, inputs, *, implementation, gradient_scale=1.0, grad_tolerances=None, **kwargs):
    """Run candidate/reference forward and backward, then check outputs and gradients.

    Retained for tests that have not migrated to ``check_dual_reference`` yet.
    """
    dtype = comparison_dtype(inputs)
    grad_tolerances = {} if grad_tolerances is None else grad_tolerances
    if not set(grad_tolerances) <= set(range(len(inputs))):
        raise ValueError("grad_tolerances keys must be input indices")
    actual_inputs = clone_with_grad(inputs)
    reference_inputs = clone_with_grad(inputs)
    actual = function(*actual_inputs, implementation=implementation, **kwargs)
    expected = function(*reference_inputs, implementation="torch", **kwargs)
    actual = (actual,) if isinstance(actual, torch.Tensor) else actual
    expected = (expected,) if isinstance(expected, torch.Tensor) else expected
    assert len(actual) == len(expected)
    outputs, references, upstream = [], [], []
    for index, (a, e) in enumerate(zip(actual, expected)):
        if e is None:
            assert a is None
            continue
        assert_close(a, e, dtype, name=f"output[{index}]")
        if e.requires_grad:
            outputs.append(a)
            references.append(e)
            upstream.append(torch.randn_like(e) * gradient_scale)
    actual_grads = torch.autograd.grad(outputs, actual_inputs, upstream)
    expected_grads = torch.autograd.grad(references, reference_inputs, upstream)
    for index, (a, e) in enumerate(zip(actual_grads, expected_grads)):
        rtol, atol = grad_tolerances.get(index, (None, None))
        assert_close(a, e, dtype, name=f"grad[{index}]", rtol=rtol, atol=atol)

