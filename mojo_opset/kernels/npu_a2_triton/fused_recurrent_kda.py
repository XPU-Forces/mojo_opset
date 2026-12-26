"""Ascend A2 paged single-token KDA."""

import torch


def fused_recurrent_kda_infer_fwd(q, k, v, g, beta, **kwargs):
    if q.device.type != "npu" or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Ascend KDA decode requires FP16 or BF16 NPU tensors")
    with torch.npu.device(q.device):
        from .._fused_recurrent_kda_impl import fused_recurrent_kda_fwd

        output, state = fused_recurrent_kda_fwd(q, k, v, g, beta, **kwargs)
        torch.autograd.graph.increment_version(state)
        return output, state
