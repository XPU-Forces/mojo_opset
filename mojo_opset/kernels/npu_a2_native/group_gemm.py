"""Standalone grouped GEMM with native forward, dgrad and wgrad."""

import torch

from ._extension import define
from ._extension import register_lazy

define("group_gemm(Tensor x, Tensor weight, Tensor counts, bool trans_weight) -> Tensor")
define("group_gemm_wgrad(Tensor dy, Tensor x, Tensor counts) -> Tensor")


@torch.library.register_fake("mojo_npu_native_a2::group_gemm")
def _fake_fwd(x, weight, counts, trans_weight):
    return x.new_empty((x.shape[0], weight.shape[1 if trans_weight else 2]))


@torch.library.register_fake("mojo_npu_native_a2::group_gemm_wgrad")
def _fake_wgrad(dy, x, counts):
    return x.new_empty((counts.numel(), dy.shape[1], x.shape[1]))


group_gemm_fwd = register_lazy("group_gemm")
_wgrad = register_lazy("group_gemm_wgrad")


def group_gemm_bwd(dy, x, weight, counts, trans_weight, need_input, need_weight):
    dy = dy.contiguous()
    dx = group_gemm_fwd(dy, weight, counts, not trans_weight) if need_input else None
    dw = _wgrad(dy, x, counts) if need_weight else None
    if dw is not None and not trans_weight:
        dw = dw.transpose(1, 2).contiguous()
    return dx, dw
