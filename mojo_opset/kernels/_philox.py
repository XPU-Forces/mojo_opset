"""Shared Layer-0 Triton Philox-4x32-10 PRNG and numerical transform micro-kernels."""

import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_ascend_compiler_version

try:
    from triton.language.extra.cann import libdevice as _cann_libdevice

    HAS_CANN_LIBDEVICE_TRIG = hasattr(_cann_libdevice, "sin") and hasattr(_cann_libdevice, "cos")
except ImportError:
    _cann_libdevice = None
    HAS_CANN_LIBDEVICE_TRIG = False


def _use_native_philox() -> bool:
    try:
        from packaging.version import Version
    except ImportError:
        return False
    kind, version = get_ascend_compiler_version()
    minimum = Version("3.6.0.post1" if kind == "internal" else "3.6.0")
    return version is not None and version >= minimum and hasattr(tl, "philox")


NATIVE_PHILOX = tl.constexpr(_use_native_philox())


@triton.jit
def _mul32_i32(val, mult_lo: tl.constexpr, mult_hi: tl.constexpr):
    lo, hi = val & 0xFFFF, (val >> 16) & 0xFFFF
    p = lo * mult_lo
    t = ((p >> 16) & 0xFFFF) + hi * mult_lo
    u = (t & 0xFFFF) + lo * mult_hi
    return (u << 16) | (p & 0xFFFF), hi * mult_hi + ((t >> 16) & 0xFFFF) + ((u >> 16) & 0xFFFF)


@triton.jit
def philox4x32_10(
    c0,
    c1,
    c2,
    c3,
    k0,
    k1,
    USE_NATIVE: tl.constexpr = NATIVE_PHILOX,
    UNROLL: tl.constexpr = True,
):
    """Ten-round Philox-4x32 micro-kernel returning ``(r0, r1, r2, r3)`` in ``c0.dtype``."""
    out_dtype: tl.constexpr = c0.dtype
    if USE_NATIVE:
        seed_i64 = (k1.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (
            k0.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        )
        seed64 = seed_i64.to(tl.uint64, bitcast=True)
        r0, r1, r2, r3 = tl.philox(
            seed64,
            c0.to(tl.uint32, bitcast=True),
            c1.to(tl.uint32, bitcast=True),
            c2.to(tl.uint32, bitcast=True),
            c3.to(tl.uint32, bitcast=True),
        )
        return (
            r0.to(out_dtype, bitcast=True),
            r1.to(out_dtype, bitcast=True),
            r2.to(out_dtype, bitcast=True),
            r3.to(out_dtype, bitcast=True),
        )
    s0, s1 = c0.to(tl.int32, bitcast=True), c1.to(tl.int32, bitcast=True)
    s2, s3 = c2.to(tl.int32, bitcast=True), c3.to(tl.int32, bitcast=True)
    rk0 = tl.full(c0.shape, 0, tl.int32) + k0.to(tl.int32, bitcast=True)
    rk1 = tl.full(c0.shape, 0, tl.int32) + k1.to(tl.int32, bitcast=True)
    if UNROLL:
        for r in tl.static_range(10):
            if r > 0:
                rk0 = rk0 + (-1640531527)  # 0x9E3779B9
                rk1 = rk1 + (-1150833019)  # 0xBB67AE85
            al, ah = _mul32_i32(s0, 0x1F53, 0xD251)
            bl, bh = _mul32_i32(s2, 0x8D57, 0xCD9E)
            s0, s1, s2, s3 = bh ^ s1 ^ rk0, bl, ah ^ s3 ^ rk1, al
    else:
        for _ in range(10):
            al, ah = _mul32_i32(s0, 0x1F53, 0xD251)
            bl, bh = _mul32_i32(s2, 0x8D57, 0xCD9E)
            s0, s1, s2, s3 = bh ^ s1 ^ rk0, bl, ah ^ s3 ^ rk1, al
            rk0 = rk0 + (-1640531527)  # 0x9E3779B9
            rk1 = rk1 + (-1150833019)  # 0xBB67AE85
    return (
        s0.to(out_dtype, bitcast=True),
        s1.to(out_dtype, bitcast=True),
        s2.to(out_dtype, bitcast=True),
        s3.to(out_dtype, bitcast=True),
    )


@triton.jit
def philox4x32_1d(counters, k0, k1):
    """Ten-round Philox-4x32 for linear 64-bit counters ``(lo, hi, 0, 0)`` -> ``tl.uint32``."""
    zero = tl.full(counters.shape, 0, tl.uint32)
    return philox4x32_10(counters.to(tl.uint32), (counters >> 32).to(tl.uint32), zero, zero, k0, k1)


@triton.jit
def uint32_bits_to_f32(val_b32):
    bits = val_b32.to(tl.int32, bitcast=True)
    return ((bits >> 16) & 0xFFFF).to(tl.float32) * 65536.0 + (bits & 0xFFFF).to(tl.float32)


@triton.jit
def uint32_to_uniform_f32(val_b32):
    return uint32_bits_to_f32(val_b32) * 2.3283064365386963e-10 + 1.1641532182693481e-10


@triton.jit
def uint32x2_to_normal2_f32(r0_b32, r1_b32, USE_CANN_LIBDEVICE_TRIG: tl.constexpr):
    rho = tl.sqrt(-2.0 * tl.log(uint32_to_uniform_f32(r0_b32)))
    v = uint32_bits_to_f32(r1_b32) * 1.4629180792671596e-09 + 7.314590396335798e-10
    sin_v = _cann_libdevice.sin(v) if USE_CANN_LIBDEVICE_TRIG else tl.sin(v)
    cos_v = _cann_libdevice.cos(v) if USE_CANN_LIBDEVICE_TRIG else tl.cos(v)
    return sin_v * rho, cos_v * rho


@triton.jit
def round_f32_to_bf16_rtne(val_f32):
    bits = val_f32.to(tl.int32, bitcast=True)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & -65536).to(tl.float32, bitcast=True)
