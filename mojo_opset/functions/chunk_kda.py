"""Eager Kimi Delta Attention prefill and training."""

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def _run(
    op_id,
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    lower_bound=None,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    cp_context=None,
    *,
    A_log=None,
    dt_bias=None,
    chunk_size=64,
    transpose_state_layout=None,
    implementation=None,
):
    if op_id == "chunk_kda_infer":
        _require_inference(op_id, q, k, v, g, beta, initial_state, A_log, dt_bias)
    if cp_context is not None or return_intermediate_states or chunk_size != 64:
        raise ValueError("Mojo KDA supports single-device, 64-token chunks and public outputs only.")
    if transpose_state_layout is not None:
        if state_v_first:
            raise ValueError("Pass only one of state_v_first and transpose_state_layout.")
        state_v_first = transpose_state_layout
    if q.ndim != 4 or any(t.shape != q.shape for t in (k, v, g)) or beta.shape != q.shape[:3]:
        raise ValueError("Expected equal-head q, k, v, g [B,T,H,D] and beta [B,T,H].")
    batch, time, heads, dim = q.shape
    if not (batch and time and heads) or dim not in (64, 128):
        raise ValueError("KDA requires nonempty inputs with head dimension 64 or 128.")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k and v must have the same dtype.")
    if not q.is_floating_point() or not g.is_floating_point() or not beta.is_floating_point():
        raise TypeError("KDA requires floating-point inputs.")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("Unsupported KDA input dtype.")
    if cu_seqlens is not None:
        if (
            batch != 1
            or cu_seqlens.ndim != 1
            or not cu_seqlens.is_contiguous()
            or cu_seqlens.numel() < 2
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Packed sequences need batch=1 and a 1D integer offset tensor.")
        if cu_seqlens_cpu is not None and (
            cu_seqlens_cpu.device.type != "cpu"
            or cu_seqlens_cpu.shape != cu_seqlens.shape
            or cu_seqlens_cpu.dtype != cu_seqlens.dtype
        ):
            raise ValueError("cu_seqlens_cpu must be a CPU copy of cu_seqlens.")
        bounds = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
        if bounds.device.type == "cpu":
            offsets = bounds.tolist()
            if offsets[0] != 0 or offsets[-1] != time or any(a >= b for a, b in zip(offsets, offsets[1:])):
                raise ValueError("Packed offsets must strictly increase from 0 to T.")
    elif cu_seqlens_cpu is not None:
        raise ValueError("cu_seqlens_cpu requires cu_seqlens.")
    count = batch if cu_seqlens is None else cu_seqlens.numel() - 1
    if initial_state is not None and (
        initial_state.shape != (count, heads, dim, dim)
        or initial_state.dtype != (torch.float64 if q.dtype == torch.float64 else torch.float32)
    ):
        raise ValueError("Expected FP32 initial_state [sequences,H,D,D].")
    if use_gate_in_kernel:
        gate_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        if A_log is None or A_log.shape not in ((heads,), (1, 1, heads, 1)) or A_log.dtype != gate_dtype:
            raise ValueError("Fused gate requires A_log [H] or [1,1,H,1] in the state dtype.")
        if dt_bias is not None and (dt_bias.shape != (heads * dim,) or dt_bias.dtype != gate_dtype):
            raise ValueError("dt_bias must have shape [H*D] and the state dtype.")
        if safe_gate and (lower_bound is None or not -5 <= lower_bound < 0):
            raise ValueError("Safe gating requires a lower bound in [-5, 0).")
        if not safe_gate and lower_bound is not None:
            raise ValueError("lower_bound requires safe_gate=True.")
    elif A_log is not None or dt_bias is not None or lower_bound is not None:
        raise ValueError("Gate parameters require use_gate_in_kernel=True.")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("allow_neg_eigval requires a fused beta sigmoid.")
    if any(t is not None and t.device != q.device for t in (k, v, g, beta, initial_state, A_log, dt_bias, cu_seqlens)):
        raise ValueError("All KDA tensors except cu_seqlens_cpu must share the input device.")

    # The provider's own Function.apply saves the backward binding in its graph.
    # Resolving it again in backward would allow a config change to split a pair.
    forward, _ = load_impl(op_id, implementation, require_backward=op_id == "chunk_kda")
    return forward(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )


def chunk_kda(
    q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False, *, implementation=None, **kwargs
):
    """Apply chunked KDA and return (output, final_state or None).

    q, k, v and g have shape [B,T,H,D], beta [B,T,H]. Use D=64 or 128.
    g is a log decay unless use_gate_in_kernel=True, which takes raw g, A_log
    and optional dt_bias. safe_gate selects bounded sigmoid with lower_bound.
    use_qk_l2norm_in_kernel and use_beta_sigmoid_in_kernel control preprocessing.
    With cu_seqlens, pack sequences into batch 1 and supply strictly increasing
    offsets from 0 to T. Optional cu_seqlens_cpu must contain the same offsets.
    Callers must keep both tensors immutable. Device offsets are not copied
    back for validation. The NPU accepts FP16/BF16 q, k and v, FP32 gate
    parameters A_log [H] or [1,1,H,1] and optional dt_bias [H*D].
    FP32 state is [sequences,H,K,V], or [sequences,H,V,K] for state_v_first.
    The Ascend training path retains upstream gradient precision limitations.
    """
    return _run(
        "chunk_kda", q, k, v, g, beta, scale, initial_state, output_final_state, implementation=implementation, **kwargs
    )


def chunk_kda_infer(
    q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False, *, implementation=None, **kwargs
):
    """Run prefill without autograd, with the same inputs and outputs as chunk_kda."""
    return _run(
        "chunk_kda_infer",
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        implementation=implementation,
        **kwargs,
    )
