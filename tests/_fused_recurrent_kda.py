"""Original Q3TritonKernel 35e33ea6 test_fused_recurrent_vllm_decode inputs."""

from typing import NamedTuple

import torch
import torch.nn.functional as F


class DecodeCase(NamedTuple):
    batch: int
    heads: int
    dim: int
    scale: float
    normalizer: float
    normalize_qk: bool
    gate: bool
    safe_gate: bool
    dtype: torch.dtype


CASES = (
    DecodeCase(16, 16, 128, 0.1, 1.0, True, False, False, torch.bfloat16),
    DecodeCase(32, 8, 64, 1.0, 1.0, False, False, False, torch.float16),
    DecodeCase(7, 32, 128, 0.5, 0.5, True, False, False, torch.bfloat16),
    DecodeCase(16, 16, 128, 0.1, 1.0, True, True, False, torch.bfloat16),
    DecodeCase(32, 8, 64, 1.0, 1.0, False, True, False, torch.float16),
    DecodeCase(7, 32, 128, 0.5, 0.5, True, True, True, torch.bfloat16),
)


def make_inputs(case, device):
    # Preserve the seed, random draw order and the boundary between caller and kernel.
    torch.manual_seed(42)
    batch, heads, dim = case.batch, case.heads, case.dim
    pool = torch.randn(3 * batch, heads, dim, dim, dtype=torch.float32, device=device)
    slots = torch.randperm(3 * batch, device=device)[:batch].int()
    unused = torch.ones(3 * batch, dtype=torch.bool, device=device)
    unused[slots.long()] = False
    pool[unused] = 1e30

    shape = (1, batch, heads, dim)
    q, k, v = (torch.rand(shape, dtype=case.dtype, device=device) for _ in range(3))
    g = torch.randn(shape, dtype=case.dtype if case.gate else torch.float32, device=device)
    a_log = dt_bias = None
    if case.gate:
        a_log = torch.randn(1, 1, heads, 1, dtype=torch.float32, device=device).uniform_(1, 16).log().squeeze()
        dt_bias = torch.randn(heads * dim, dtype=torch.float32, device=device)
    else:
        g = F.logsigmoid(g) / case.normalizer
    beta = torch.randn(1, batch, heads, dtype=case.dtype, device=device).sigmoid()
    cu_seqlens = torch.arange(batch + 1, dtype=torch.int32, device=device)
    if not case.normalize_qk:
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)

    return dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=a_log,
        dt_bias=dt_bias,
        initial_state=pool,
        scale=case.scale,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=slots,
        use_qk_l2norm_in_kernel=case.normalize_qk,
        use_gate_in_kernel=case.gate,
        lower_bound=-5.0 if case.safe_gate else None,
    )
