from functools import lru_cache
import math

from typing import Optional
from typing import Tuple

import torch

from mojo_opset.utils.target import detect_target

from ._extension import _ACTIVE
from ._extension import _CUSTOM_OP_TAGS
from ._extension import _LIBRARY
from ._extension import _LIBRARY_950PR
from ._extension import _check_dispatch_device
from ._extension import load_ops
from ._extension import register_lazy

for _lib in (_LIBRARY, _LIBRARY_950PR):
    _lib.define(
        "native_swa_infer(Tensor q, Tensor k, Tensor v, Tensor cu_q_lens, Tensor cu_k_lens, "
        "bool is_causal, SymInt? local_window_size, SymInt? global_window_size, "
        "float softmax_scale, bool gqa_interleave) -> Tensor",
        tags=_CUSTOM_OP_TAGS,
    )
    _lib.define(
        "swa_infer(Tensor q, Tensor k, Tensor v, Tensor cu_q_lens, Tensor cu_k_lens, "
        "bool is_causal, SymInt? local_window_size, SymInt? global_window_size, "
        "float softmax_scale, bool gqa_interleave, float softcap=0.0) -> Tensor",
        tags=_CUSTOM_OP_TAGS,
    )
    _lib.define(
        "swa_fwd(Tensor q, Tensor k, Tensor v, Tensor cu_q_lens, Tensor cu_k_lens, "
        "bool is_causal, SymInt? local_window_size, SymInt? global_window_size, "
        "float softmax_scale, bool gqa_interleave, bool output_f32, float softcap=0.0) -> (Tensor, Tensor, Tensor)",
        tags=_CUSTOM_OP_TAGS,
    )
    _lib.define(
        "swa_bwd(Tensor grad_output, Tensor q, Tensor k, Tensor v, Tensor output, Tensor softmax_lse, "
        "Tensor cu_q_lens, Tensor cu_k_lens, SymInt local_window_size, bool gqa_interleave, "
        "SymInt global_window_size, float softmax_scale, float softcap=0.0) -> (Tensor, Tensor, Tensor)",
        tags=_CUSTOM_OP_TAGS,
    )


@lru_cache(maxsize=None)
def _ops(symbols=("native_swa_infer",)):
    try:
        return load_ops("npu_a5", "mojo_npu_native_a5", symbols)
    except ImportError as shared_error:
        target = detect_target()
        if target.platform == "npu" and target.sku != "950pr":
            raise ImportError(
                f"Native shared A5 SWA extension is unavailable for {target}: "
                f"{shared_error}. Build and install bash build.sh --native npu_a5; "
                "the public 950PR provider cannot serve this runtime."
            ) from shared_error
        try:
            return load_ops("npu_a5/sku_950pr", "mojo_npu_native_a5_950pr", symbols)
        except ImportError as sku_error:
            raise ImportError(
                "Native A5 SWA extension could not be loaded from either "
                "mojo_opset_lib.npu_a5._native or "
                "mojo_opset_lib.npu_a5.sku_950pr._native. Build and install "
                "the provider for your runtime: bash build.sh --native npu_a5 "
                f"or bash build.sh --native npu_a5/sku_950pr. Shared import failed: {shared_error}"
            ) from sku_error


def _bind_resolved_ops(symbols, ops):
    global _native_swa_infer_op, _swa_infer_op, _swa_fwd_op, _swa_bwd_op
    if "native_swa_infer" in symbols:
        _native_swa_infer_op = ops.native_swa_infer.default
    if "swa_infer" in symbols:
        _swa_infer_op = ops.swa_infer.default
    if "swa_fwd" in symbols:
        _swa_fwd_op = ops.swa_fwd.default
    if "swa_bwd" in symbols:
        _swa_bwd_op = ops.swa_bwd.default


def _register_swa_op(name: str, fake_fn, symbols=None):
    required_symbols = (name,) if symbols is None else symbols
    qualname = f"mojo_npu_native_a5::{name}"
    qualname_950pr = f"mojo_npu_native_a5_950pr::{name}"
    torch.library.register_fake(qualname)(fake_fn)
    torch.library.register_fake(qualname_950pr)(fake_fn)
    register_lazy(name, provider="npu_a5/sku_950pr", namespace="mojo_npu_native_a5_950pr")

    @torch.library.impl(qualname, "CompositeExplicitAutograd")
    def _lazy(*args, **kwargs):
        active = getattr(_ACTIVE, "ops", None)
        if active is None:
            active = _ACTIVE.ops = set()
        if qualname in active:
            raise NotImplementedError(
                f"Could not dispatch '{qualname}' to registered 'PrivateUse1' kernel."
            )
        ops = _ops(required_symbols)
        _check_dispatch_device(qualname, "PrivateUse1", args, kwargs)
        _bind_resolved_ops(required_symbols, ops)
        active.add(qualname)
        try:
            return getattr(ops, name).default(*args, **kwargs)
        finally:
            active.discard(qualname)

    return getattr(torch.ops.mojo_npu_native_a5, name).default


def _normalize_windows(
    k: torch.Tensor,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
) -> Tuple[int, int]:
    if local_window_size is not None and local_window_size < 0:
        raise ValueError("AscendC SWA requires a non-negative local_window_size")
    full_causal = local_window_size is None and global_window_size is None
    global_window_size = 0 if global_window_size is None else global_window_size
    if local_window_size is None:
        # The native launcher uses -1 for disabled, preserving explicit radius 0.
        local_window_size = k.shape[0] if full_causal else -1
    return local_window_size, global_window_size


def _validate_training_options(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
    output_f32: bool,
    softcap: float = 0.0,
) -> None:
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("AscendC SWA requires BF16 q, k, and v")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("AscendC SWA requires contiguous q, k, and v")
    if q.shape[-1] not in (128, 256) or k.shape[-1] != q.shape[-1] or v.shape[-1] != q.shape[-1]:
        raise ValueError("AscendC SWA requires matching head_dim in (128, 256)")
    if q.shape[1] <= 0 or k.shape[1] <= 0 or q.shape[1] % k.shape[1] != 0:
        raise ValueError("AscendC SWA requires Hq to be divisible by positive Hkv")
    if not is_causal:
        raise ValueError("AscendC SWA supports causal attention only")
    if local_window_size is None or local_window_size < -1:
        raise ValueError("AscendC SWA requires a local radius or disabled sentinel")
    if global_window_size is None or global_window_size < 0:
        raise ValueError("AscendC SWA requires a non-negative global_window_size")
    if local_window_size < 0 and global_window_size == 0:
        raise ValueError("AscendC SWA requires a local or global window")
    if not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("AscendC SWA requires a finite positive softmax_scale")
    if not math.isfinite(softcap) or softcap < 0.0:
        raise ValueError("AscendC SWA requires a finite non-negative softcap")


def _native_swa_infer_fake(
    q, k, v, cu_q_lens, cu_k_lens, is_causal, local_window_size, global_window_size, softmax_scale, gqa_interleave
):
    if local_window_size is None or global_window_size is None:
        raise ValueError("AscendC SWA requires explicit local and global window sizes")
    return torch.empty_like(q)


def _swa_infer_fake(
    q,
    k,
    v,
    cu_q_lens,
    cu_k_lens,
    is_causal,
    local_window_size,
    global_window_size,
    softmax_scale,
    gqa_interleave,
    softcap=0.0,
):
    return torch.empty_like(q)


def _swa_fwd_fake(
    q,
    k,
    v,
    cu_q_lens,
    cu_k_lens,
    is_causal,
    local_window_size,
    global_window_size,
    softmax_scale,
    gqa_interleave,
    output_f32,
    softcap=0.0,
):
    output_cache = q.new_empty(q.shape, dtype=torch.float32) if output_f32 else q.new_empty((0,), dtype=torch.float32)
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32), output_cache


def _swa_bwd_fake(
    grad_output,
    q,
    k,
    v,
    output,
    softmax_lse,
    cu_q_lens,
    cu_k_lens,
    local_window_size,
    gqa_interleave,
    global_window_size,
    softmax_scale,
    softcap=0.0,
):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


_DEFAULT_NATIVE_SWA_INFER_OP = _register_swa_op("native_swa_infer", _native_swa_infer_fake)
_DEFAULT_SWA_INFER_OP = _register_swa_op("swa_infer", _swa_infer_fake)
_DEFAULT_SWA_FWD_OP = _register_swa_op("swa_fwd", _swa_fwd_fake, symbols=("swa_fwd", "swa_bwd"))
_DEFAULT_SWA_BWD_OP = _register_swa_op("swa_bwd", _swa_bwd_fake, symbols=("swa_fwd", "swa_bwd"))
_native_swa_infer_op = _DEFAULT_NATIVE_SWA_INFER_OP
_swa_infer_op = _DEFAULT_SWA_INFER_OP
_swa_fwd_op = _DEFAULT_SWA_FWD_OP
_swa_bwd_op = _DEFAULT_SWA_BWD_OP

_orig_ops_cache_clear = _ops.cache_clear


def _clear_ops_cache():
    global _native_swa_infer_op, _swa_infer_op, _swa_fwd_op, _swa_bwd_op
    _orig_ops_cache_clear()
    _native_swa_infer_op = _DEFAULT_NATIVE_SWA_INFER_OP
    _swa_infer_op = _DEFAULT_SWA_INFER_OP
    _swa_fwd_op = _DEFAULT_SWA_FWD_OP
    _swa_bwd_op = _DEFAULT_SWA_BWD_OP


_ops.cache_clear = _clear_ops_cache


def native_swa_infer_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
) -> torch.Tensor:
    return _native_swa_infer_op(
        q,
        k,
        v,
        cu_q_lens,
        cu_k_lens,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
    )


def swa_infer_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
    *,
    softcap: float = 0.0,
) -> torch.Tensor:
    local_window_size, global_window_size = _normalize_windows(k, local_window_size, global_window_size)
    _validate_training_options(
        q,
        k,
        v,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        False,
        softcap=softcap,
    )
    return _swa_infer_op(
        q,
        k,
        v,
        cu_q_lens,
        cu_k_lens,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        softcap,
    )


def swa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
    output_f32: bool = False,
    *,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    return_lse: bool = False,
):
    if dropout_p:
        raise NotImplementedError("AscendC SWA does not implement dropout_p > 0")
    if return_lse:
        raise NotImplementedError("AscendC SWA does not support return_lse=True because backward dlse is unsupported")
    del dropout_mask
    local_window_size, global_window_size = _normalize_windows(k, local_window_size, global_window_size)
    _validate_training_options(
        q,
        k,
        v,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        output_f32,
        softcap=softcap,
    )
    output, softmax_lse, output_cache = _swa_fwd_op(
        q,
        k,
        v,
        cu_q_lens,
        cu_k_lens,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        output_f32,
        softcap,
    )
    return output, softmax_lse, output_cache if output_f32 else None


def swa_bwd(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
    *,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    dlse: Optional[torch.Tensor] = None,
):
    if dropout_p:
        raise NotImplementedError("AscendC SWA does not implement dropout_p > 0")
    if dlse is not None:
        raise NotImplementedError("AscendC SWA backward does not support dlse")
    del dropout_mask
    local_window_size, global_window_size = _normalize_windows(k, local_window_size, global_window_size)
    _validate_training_options(
        q,
        k,
        v,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        False,
        softcap=softcap,
    )
    grad_q, grad_k, grad_v = _swa_bwd_op(
        grad_output,
        q,
        k,
        v,
        output,
        softmax_lse,
        cu_q_lens,
        cu_k_lens,
        local_window_size,
        gqa_interleave,
        global_window_size,
        softmax_scale,
        softcap,
    )
    return grad_q, grad_k, grad_v
