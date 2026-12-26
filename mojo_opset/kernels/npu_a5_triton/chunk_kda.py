"""Ascend A5 binding for the upstream chunk_kda autograd graph."""

import torch


def chunk_kda_fwd(q, k, v, g, beta, **kwargs):
    if q.device.type != "npu":
        raise ValueError("chunk_kda requires an NPU tensor for the A5 Triton provider.")

    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Ascend chunk_kda supports fp16 or bf16 q, k and v.")

    with torch.npu.device(q.device):
        from .._chunk_kda_impl import chunk_kda
        from .._chunk_kda_impl import is_arch35

        if not is_arch35():
            raise RuntimeError("chunk_kda A5 provider does not match the active Ascend architecture.")
        return chunk_kda(q, k, v, g, beta, **kwargs)


@torch.no_grad()
def chunk_kda_infer_fwd(q, k, v, g, beta, **kwargs):
    return chunk_kda_fwd(q, k, v, g, beta, **kwargs)


def __getattr__(name):
    # Expose the exact backward callback used by the upstream .apply() without
    # initializing the Ascend driver when the provider module is imported.
    if name == "chunk_kda_bwd":
        from .._chunk_kda_impl import ChunkKDAFunctionA5

        return ChunkKDAFunctionA5.backward
    raise AttributeError(name)
