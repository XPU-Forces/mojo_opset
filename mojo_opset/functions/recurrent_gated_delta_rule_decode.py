"""Single-token recurrent gated delta rule decode (Qwen3.5 MoE).

The operator covers the cached decode branch only: ``seq_len == 1`` with an
existing FP32 ``initial_state``. It updates the recurrent state once and returns
the token output together with the new state.
"""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_LOW_PRECISION_DTYPES = (torch.float16, torch.bfloat16)
# The CPU reference is also evaluated with the widened golden dtype, so the
# public contract has to accept FP32; accelerators reject it in their provider.
_ALLOWED_DTYPES = (*_LOW_PRECISION_DTYPES, torch.float32)


def _check_decode_inputs(query, key, value, b, a, A_log, dt_bias, initial_state):
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query/key/value must be 4D [batch, seq_len, heads, head_dim]")
    if query.shape[1] != 1 or key.shape[1] != 1 or value.shape[1] != 1:
        raise ValueError("recurrent_gated_delta_rule_decode covers cached decode only (seq_len == 1)")
    if query.dtype not in _ALLOWED_DTYPES:
        raise ValueError(f"query dtype must be float16, bfloat16 or float32, got {query.dtype}")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("query/key/value must share one dtype")
    batch, _, num_k_heads, head_k_dim = query.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    if min(num_k_heads, head_k_dim, num_v_heads, head_v_dim) < 1:
        raise ValueError("head counts and head dimensions must be positive")
    if num_v_heads < num_k_heads or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be a positive multiple of num_k_heads")
    # ``b`` is rounded to its own dtype before the FP32 recurrence, so it has to
    # be a float tensor even when it differs from the query dtype.
    if b.dtype not in _ALLOWED_DTYPES:
        raise ValueError(f"b dtype must be float16, bfloat16 or float32, got {b.dtype}")
    if b.shape != (batch, 1, num_v_heads) or a.shape != (batch, 1, num_v_heads):
        raise ValueError(f"b and a must have shape {(batch, 1, num_v_heads)}")
    if A_log.shape != (num_v_heads,) or dt_bias.shape != (num_v_heads,):
        raise ValueError(f"A_log and dt_bias must have shape {(num_v_heads,)}")
    if initial_state.shape != (batch, num_v_heads, head_k_dim, head_v_dim):
        raise ValueError(
            "initial_state must have shape "
            f"{(batch, num_v_heads, head_k_dim, head_v_dim)}, got {tuple(initial_state.shape)}"
        )
    if initial_state.dtype != torch.float32:
        raise ValueError(f"initial_state must be float32, got {initial_state.dtype}")
    for name, tensor in (
        ("query", query),
        ("key", key),
        ("value", value),
        ("b", b),
        ("a", a),
        ("A_log", A_log),
        ("dt_bias", dt_bias),
        ("initial_state", initial_state),
    ):
        if tensor.device != query.device:
            raise ValueError(f"{name} must live on the query device {query.device}")


def recurrent_gated_delta_rule_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    *,
    implementation: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One recurrent gated delta rule step for cached single-token decode.

    Each ``(batch, value head)`` pair normalizes its query/key slice with L2Norm,
    scales the query by ``sqrt(head_k_dim)``, evaluates ``beta = sigmoid(b)`` in
    the ``b`` dtype and ``g = -exp(A_log) * softplus(a + dt_bias)`` in FP32, then
    applies ``S' = exp(g) * S + k (x) ((v - S^T exp(g) k) * beta)`` and returns
    ``o = S'^T q``. Key heads are broadcast over ``num_v_heads // num_k_heads``
    value heads. ``initial_state`` is read only; the updated state is returned.

    Args:
        query: ``[batch, 1, num_k_heads, head_k_dim]`` float16 or bfloat16 on
            accelerators; the FP32 form is the widened CPU golden dtype.
        key: same shape and dtype as ``query``.
        value: ``[batch, 1, num_v_heads, head_v_dim]``, same dtype as ``query``.
        b: ``[batch, 1, num_v_heads]`` beta logits in a float dtype.
        a: ``[batch, 1, num_v_heads]`` gate logits.
        A_log: ``[num_v_heads]`` FP32 log decay scale.
        dt_bias: ``[num_v_heads]`` FP32 softplus bias.
        initial_state: ``[batch, num_v_heads, head_k_dim, head_v_dim]`` FP32.
        implementation: select a specific implementation instead of the
            configured one.

    Returns:
        ``(output, final_state)`` with the ``value`` dtype and FP32 state.
    """
    _check_decode_inputs(query, key, value, b, a, A_log, dt_bias, initial_state)
    _require_inference("recurrent_gated_delta_rule_decode", query, key, value, b, a, initial_state)
    forward, _ = load_impl("recurrent_gated_delta_rule_decode", implementation)
    return forward(query, key, value, b, a, A_log, dt_bias, initial_state)
