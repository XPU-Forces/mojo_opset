"""FlexAttention v2 interface and autograd state, including prepared dropout."""

from typing import NamedTuple

import torch

from torch.autograd.function import once_differentiable

from ._dispatch import load_impl
from ._flex_attention import _restore_block_mask
from ._flex_attention import _save_block_mask
from ._flex_attention import _validate


class _SavedDropoutLayout(NamedTuple):
    block_table: torch.Tensor
    q_len: int
    kv_len: int
    num_active: int
    dkv_schedule: torch.Tensor | None
    dkv_ranges: torch.Tensor | None
    dkv_num_tasks: int


class _SavedDropout(NamedTuple):
    dropout_p: float
    threshold: int
    scale: float
    bitpacked: bool
    batch: int
    heads: int
    tiles: torch.Tensor | None
    layout: _SavedDropoutLayout


class FlexAttentionV2Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        block_mask,
        scale,
        implementation,
        enable_gqa=False,
        score_mod=None,
        return_lse=False,
        dropout=None,
    ):
        if score_mod is not None or return_lse:
            raise NotImplementedError("FlexAttention v2 does not support score_mod or return_lse")
        _validate(q, k, v, block_mask)
        if not enable_gqa and q.shape[1] != k.shape[1]:
            raise ValueError("enable_gqa=False requires equal Q/K/V head counts")
        forward, backward = load_impl("flex_attention_v2", implementation, require_backward=True)
        ctx.has_dropout_state = dropout is not None
        dropout_tensors = ()
        if dropout is None:
            output, lse = forward(q, k, v, block_mask, scale)
            saved_output = output
        else:
            if not getattr(forward, "supports_dropout", False):
                raise NotImplementedError("Prepared dropout is supported by FlexAttention v2 A5 Triton and Torch")
            layout = dropout.layout
            if layout.block_mask is not block_mask:
                raise ValueError("Dropout state must be prepared for this BlockMask")
            if q.shape[:3] != (dropout.batch, dropout.heads, layout.q_len) or k.shape[2] != layout.kv_len:
                raise ValueError("Q/K shapes do not match the prepared dropout state")
            output, lse, saved_output = forward(q, k, v, block_mask, scale, dropout=dropout)
            dropout_tensors = (
                dropout.tiles,
                layout.block_table,
                layout.dkv_schedule,
                layout.dkv_ranges,
            )
            ctx.dropout_metadata = (
                dropout.dropout_p,
                dropout.threshold,
                dropout.scale,
                dropout.bitpacked,
                dropout.batch,
                dropout.heads,
                layout.q_len,
                layout.kv_len,
                layout.num_active,
                layout.dkv_num_tasks,
            )
        mask_tensors = _save_block_mask(ctx, block_mask)
        ctx.save_for_backward(q, k, v, saved_output, lse, *dropout_tensors, *mask_tensors)
        ctx.scale, ctx.backward_kernel = scale, backward
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        q, k, v, output, lse, *mask_tensors = ctx.saved_tensors
        dropout = None
        if ctx.has_dropout_state:
            random_values, block_table, schedule, ranges, *mask_tensors = mask_tensors
            p, threshold, drop_scale, packed, batch, heads, q_len, kv_len, active, tasks = ctx.dropout_metadata
            dropout = _SavedDropout(
                dropout_p=p,
                threshold=threshold,
                scale=drop_scale,
                bitpacked=packed,
                batch=batch,
                heads=heads,
                tiles=random_values,
                layout=_SavedDropoutLayout(
                    block_table=block_table,
                    q_len=q_len,
                    kv_len=kv_len,
                    num_active=active,
                    dkv_schedule=schedule,
                    dkv_ranges=ranges,
                    dkv_num_tasks=tasks,
                ),
            )
        block_mask = _restore_block_mask(ctx, mask_tensors)
        kwargs = {} if dropout is None else {"dropout": dropout}
        grad_out = grad_output if grad_output.stride(-1) == 1 else grad_output.contiguous()
        dq, dk, dv = ctx.backward_kernel(grad_out, q, k, v, output, lse, block_mask, ctx.scale, **kwargs)
        return dq, dk, dv, None, None, None, None, None, None, None


def flex_attention_v2_fwd(
    q,
    k,
    v,
    block_mask,
    scale=None,
    *,
    enable_gqa=False,
    implementation=None,
):
    """Run stateless raw FlexAttention v2 forward and return ``(output, lse)``.

    ``lse`` is an FP32 natural-log log-sum-exp tensor of shape ``[B, Hq, M]``
    with ``-inf`` on completely masked query rows. This raw interface does not
    register autograd (call inside ``torch.no_grad()`` or a custom
    ``autograd.Function``) and does not take a ``dropout`` state. ``head_dim > 128``
    and strided ``(B, T, H, D).transpose(1, 2)`` layout preservation are supported
    on Ascend A5 Triton (A2 Triton and Torch return contiguous outputs).
    """
    _validate(q, k, v, block_mask)
    if not enable_gqa and q.shape[1] != k.shape[1]:
        raise ValueError("enable_gqa=False requires equal Q/K/V head counts")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise NotImplementedError(
            "flex_attention_v2_fwd is stateless and does not support autograd; "
            "call inside torch.no_grad() or a custom autograd.Function"
        )
    forward, _ = load_impl("flex_attention_v2", implementation, require_backward=False)
    return forward(q, k, v, block_mask, scale)


def flex_attention_v2_bwd(
    grad_output,
    q,
    k,
    v,
    output,
    lse,
    block_mask,
    scale=None,
    *,
    enable_gqa=False,
    delta=None,
    implementation=None,
):
    """Run stateless raw FlexAttention v2 backward using caller-supplied statistics.

    Passing merged ``(output, lse)`` (or ``lse`` plus external FP32 ``delta``,
    in which case ``output`` may be ``None``) computes exact per-branch
    gradients ``(dq, dk, dv)`` without materializing a concatenated KV tensor.
    External ``delta``, ``head_dim > 128``, and strided BTHD layout preservation
    are supported on Ascend A5 Triton (and Torch for ``delta``/``head_dim > 128``).
    Does not support autograd or ``dropout``.
    """
    _validate(q, k, v, block_mask)
    if not enable_gqa and q.shape[1] != k.shape[1]:
        raise ValueError("enable_gqa=False requires equal Q/K/V head counts")
    expected_out_shape = (*q.shape[:3], v.shape[-1])
    if grad_output.shape != expected_out_shape:
        raise ValueError(f"grad_output shape {tuple(grad_output.shape)} does not match {expected_out_shape}")
    if grad_output.device != q.device or lse.device != q.device:
        raise ValueError("grad_output and lse must be on the same device as q")
    if grad_output.dtype != q.dtype:
        raise ValueError(f"grad_output dtype {grad_output.dtype} must match q dtype {q.dtype}")
    if lse.shape != q.shape[:3]:
        raise ValueError(f"lse shape {tuple(lse.shape)} does not match {tuple(q.shape[:3])}")
    if lse.dtype != torch.float32:
        raise ValueError(f"lse must be float32, got {lse.dtype}")
    if delta is None:
        if output is None:
            raise ValueError("flex_attention_v2_bwd requires output when delta is None")
        if output.shape != expected_out_shape:
            raise ValueError(f"output shape {tuple(output.shape)} does not match {expected_out_shape}")
        if output.device != q.device:
            raise ValueError("output must be on the same device as q")
        if output.dtype not in (q.dtype, torch.float32):
            raise ValueError(f"output dtype {output.dtype} must match q dtype {q.dtype} or float32")
    elif output is not None:
        if output.shape != expected_out_shape:
            raise ValueError(f"output shape {tuple(output.shape)} does not match {expected_out_shape}")
        if output.device != q.device:
            raise ValueError("output must be on the same device as q")
        if output.dtype not in (q.dtype, torch.float32):
            raise ValueError(f"output dtype {output.dtype} must match q dtype {q.dtype} or float32")

    grad_inputs = [grad_output, q, k, v, lse]
    if output is not None:
        grad_inputs.append(output)
    if delta is not None:
        grad_inputs.append(delta)
    if torch.is_grad_enabled() and any(t.requires_grad for t in grad_inputs):
        raise NotImplementedError(
            "flex_attention_v2_bwd is stateless and does not support autograd; "
            "call inside torch.no_grad() or a custom autograd.Function"
        )

    _, backward = load_impl("flex_attention_v2", implementation, require_backward=True)
    kwargs = {}
    if delta is not None:
        if not getattr(backward, "supports_delta", False):
            raise NotImplementedError("flex_attention_v2_bwd with external delta is not supported by this backend")
        if delta.shape != q.shape[:3] or delta.dtype != torch.float32 or delta.device != q.device:
            raise ValueError(
                f"delta must be FP32 {tuple(q.shape[:3])} on {q.device}, got {delta.dtype} {tuple(delta.shape)}"
            )
        kwargs["delta"] = delta
    grad_out = grad_output if grad_output.stride(-1) == 1 else grad_output.contiguous()
    lse_in = lse if lse.stride(-1) == 1 else lse.contiguous()
    return backward(
        grad_out,
        q,
        k,
        v,
        output,
        lse_in,
        block_mask,
        scale,
        **kwargs,
    )


def flex_attention_v2(
    q,
    k,
    v,
    score_mod=None,
    block_mask=None,
    scale=None,
    enable_gqa=False,
    return_lse=False,
    *,
    implementation=None,
    dropout=None,
    **kwargs,
):
    """Grouped attention with optional precomputed sparse dropout.

    Prepare ``dropout`` with ``utils.attention_dropout.create_flex_dropout_mask``
    outside capture, and keep it unchanged until backward completes. A5 Triton
    and Torch support dropout; score_mod and return_lse remain unsupported.
    """
    # Specialize p=0 exactly like the original no-dropout call.
    if dropout is not None and dropout.dropout_p == 0:
        dropout = None
    return FlexAttentionV2Function.apply(
        q, k, v, block_mask, scale, implementation, enable_gqa, score_mod, return_lse, dropout
    )
