"""Shared Layer-0 Philox-4x32 PRNG micro-kernels for PyTorch reference implementations."""

import torch

U32_MASK = 0xFFFFFFFF


def _mul32(x: torch.Tensor, mult: int) -> tuple[torch.Tensor, torch.Tensor]:
    if x.device.type == "cpu":
        p = mult * x
        return p & U32_MASK, (p >> 32) & U32_MASK
    lo, hi, m_lo, m_hi = x & 0xFFFF, (x >> 16) & 0xFFFF, mult & 0xFFFF, (mult >> 16) & 0xFFFF
    p = lo * m_lo
    t = (p >> 16) + hi * m_lo
    u = (t & 0xFFFF) + lo * m_hi
    return ((u << 16) | (p & 0xFFFF)) & U32_MASK, (hi * m_hi + (t >> 16) + (u >> 16)) & U32_MASK


def philox4x32_n(c0, c1, c2, c3, k0, k1, rounds: int = 10):
    """N-round Philox-4x32 bijection returning four unsigned 32-bit int64 tensors."""
    c0, c1 = c0.to(torch.int64) & U32_MASK, c1.to(torch.int64) & U32_MASK
    c2, c3 = c2.to(torch.int64) & U32_MASK, c3.to(torch.int64) & U32_MASK
    k0 = (k0.to(torch.int64) if isinstance(k0, torch.Tensor) else int(k0)) & U32_MASK
    k1 = (k1.to(torch.int64) if isinstance(k1, torch.Tensor) else int(k1)) & U32_MASK
    for r in range(rounds):
        if r > 0:
            k0, k1 = (k0 + 0x9E3779B9) & U32_MASK, (k1 + 0xBB67AE85) & U32_MASK
        al, ah = _mul32(c0, 0xD2511F53)
        bl, bh = _mul32(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = bh ^ c1 ^ k0, bl, ah ^ c3 ^ k1, al
    return c0, c1, c2, c3


def philox4x32_7(c0, c1, c2, c3, k0, k1):
    """Seven-round Philox-4x32 bijection (FA2 / BlackStone SM90 dropout) returning four int64 tensors."""
    return philox4x32_n(c0, c1, c2, c3, k0, k1, rounds=7)


def philox4x32_10(c0, c1, c2, c3, k0, k1):
    """Ten-round Philox-4x32 bijection returning four unsigned 32-bit int64 tensors."""
    return philox4x32_n(c0, c1, c2, c3, k0, k1, rounds=10)


def philox4x32_1d(counters: torch.Tensor, k0, k1=0):
    """Ten-round Philox-4x32 for linear 64-bit counters ``(lo, hi, 0, 0)``."""
    cnt = counters.to(torch.int64)
    c0, c1 = cnt & U32_MASK, (cnt >> 32) & U32_MASK
    zeros = torch.zeros_like(c0)
    return philox4x32_10(c0, c1, zeros, zeros, k0, k1)
