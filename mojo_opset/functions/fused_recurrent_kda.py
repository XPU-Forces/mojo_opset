"""Single-token Kimi Delta Attention with a paged recurrent state."""

import torch

from ._checks import _require_inference
from ._checks import _tensors_overlap
from ._dispatch import load_impl


def fused_recurrent_kda_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state: torch.Tensor,
    scale: float | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    lower_bound: float | None = None,
    implementation=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode one token per sequence and update the selected state slots in place.

    Q, K, V and G are packed [1, B, H, D] with D=64 or 128. The NPU
    implementation accepts FP16/BF16 Q, K, V and preactivated beta [1, B, H].
    G contains log decay unless use_gate_in_kernel selects the raw gate.
    Return (output, initial_state) with the original FP32 [slots, H, D, D] pool.

    Callers must supply cu_seqlens=[0, ..., B] and B distinct slot indices
    in [0, slots). These device values are not read back to the host.
    Only contiguous inputs on one device are supported. Inference only.
    """
    if output_final_state or not inplace_final_state or num_accepted_tokens is not None:
        raise ValueError("paged KDA requires a single in-place update per sequence")
    if q.ndim != 4 or q.size(0) != 1 or min(q.shape) < 1 or q.size(-1) not in (64, 128):
        raise ValueError("q must be [1, B, H, D] with positive B, H and D in {64, 128}")
    _, batch, heads, dim = q.shape
    if any(t.shape != q.shape for t in (k, v, g)) or beta.shape != q.shape[:-1]:
        raise ValueError("k, v and g must match q's shape and beta must be [1, B, H]")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or any(t.dtype != q.dtype for t in (k, v, beta)):
        raise ValueError("q, k, v and beta must share a supported floating-point dtype")
    if g.dtype not in (q.dtype, torch.float32):
        raise ValueError("g must have q's dtype or be FP32")
    if (
        initial_state.ndim != 4
        or initial_state.shape[1:] != (heads, dim, dim)
        or initial_state.size(0) < batch
        or initial_state.dtype != torch.float32
    ):
        raise ValueError("initial_state must be FP32 [slots, H, D, D] with slots >= B")
    for t, size in ((cu_seqlens, batch + 1), (ssm_state_indices, batch)):
        if t.shape != (size,) or t.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected integer cu_seqlens [B+1] and ssm_state_indices [B]")
    if use_gate_in_kernel:
        if A_log is None or A_log.shape != (heads,) or A_log.dtype != torch.float32:
            raise ValueError("raw gates require FP32 A_log [H]")
        if dt_bias is not None and (dt_bias.shape != (heads * dim,) or dt_bias.dtype != torch.float32):
            raise ValueError("dt_bias must be FP32 [H*D]")
    elif A_log is not None or dt_bias is not None or lower_bound is not None:
        raise ValueError("gate parameters require use_gate_in_kernel=True")
    _require_inference("fused_recurrent_kda_infer", q, k, v, g, beta, A_log, dt_bias, initial_state)
    for t in (q, k, v, g, beta, A_log, dt_bias, cu_seqlens, ssm_state_indices, initial_state):
        if t is None:
            continue
        if t.device != q.device or not t.is_contiguous():
            raise ValueError("all inputs must be contiguous and on the same device as q")
        if t is not initial_state and _tensors_overlap(t, initial_state):
            raise ValueError("input tensors must not overlap the mutable state pool")
    forward, _ = load_impl("fused_recurrent_kda_infer", implementation)
    return forward(
        q,
        k,
        v,
        g,
        beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        scale=scale,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        lower_bound=lower_bound,
    )
