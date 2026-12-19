"""Host-side plumbing for the CATLASS Python ``flash_attention_score`` forward.

The CATLASS toolchain and the kernel module are imported lazily so importing
this module has no side effects beyond importing torch.
"""

from __future__ import annotations

import copy

import torch

from ._toolchain import npu_arch
from ._toolchain import toolchain

_FWD_LAYOUT_IDS = {"BNSD": 0, "BSND": 3}

_ARTIFACTS: dict = {}
_TEMPLATES: dict = {}
_BOUND: dict = {}
_TILING_CACHE: dict = {}
_TILE_CACHE: dict = {}
_BLOCK_NUM: dict = {}
_CACHE_LIMIT = 64


def fwd_layout_id(layout) -> int:
    """Map a layout string (or an already-normalized integer) to the fwd id."""

    if isinstance(layout, str):
        try:
            return _FWD_LAYOUT_IDS[layout]
        except KeyError:
            raise ValueError(f"input_layout must be BNSD or BSND, got {layout!r}") from None
    layout = int(layout)
    if layout not in _FWD_LAYOUT_IDS.values():
        raise ValueError(f"input_layout must be BNSD (0) or BSND (3), got {layout}")
    return layout


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _cache_put(cache: dict, key, value) -> None:
    if len(cache) >= _CACHE_LIMIT:
        cache.clear()
    cache[key] = value


def _tla_tensor(buf: torch.Tensor):
    api = toolchain()
    contiguous = buf.contiguous()
    tensor = api.from_dlpack(contiguous, layout_tag=api.tla.arch.RowMajor)
    tensor._torch_storage = contiguous
    return tensor


def _bind(buf: torch.Tensor):
    if not buf.is_contiguous():
        buf = buf.contiguous()
    key = (tuple(buf.shape), buf.dtype, str(buf.device))
    template = _TEMPLATES.get(key)
    if template is None:
        api = toolchain()
        host = torch.empty(1, buf.shape[-1], dtype=buf.dtype)
        template = api.from_dlpack(host, layout_tag=api.tla.arch.RowMajor, origin_shape=tuple(buf.shape))
        _cache_put(_TEMPLATES, key, template)
    tensor = copy.copy(template)
    tensor.data_ptr = int(buf.data_ptr())
    tensor._external_binding = True
    tensor._torch_storage = buf
    return tensor


def _block_num(device_index: int) -> int:
    cores = _BLOCK_NUM.get(int(device_index))
    if cores is None:
        try:
            cores = max(1, int(torch.npu.get_device_properties(int(device_index)).cube_core_num))
        except Exception:  # noqa: BLE001 -- property names differ across driver versions
            cores = 1
        _BLOCK_NUM[int(device_index)] = cores
    return cores


def _cached_tla(key, build):
    bound = _BOUND.get(key)
    if bound is None:
        bound = _tla_tensor(build())
        _cache_put(_BOUND, key, bound)
    return bound


def _tiling_words(b, nq, nkv, q_lens, kv_lens, d, q_format, kv_format, sn_off, ss_off, s_mode):
    from ._fa_fwd_kernels import compute_tiling
    from ._fa_fwd_kernels import pack_tiling_int

    key = (
        b,
        nq,
        nkv,
        tuple(q_lens),
        tuple(kv_lens),
        d,
        q_format,
        kv_format,
        sn_off,
        ss_off,
        s_mode,
    )
    words = _TILING_CACHE.get(key)
    if words is None:
        words = pack_tiling_int(
            compute_tiling(
                batch=b,
                num_heads=nq,
                kv_heads=nkv,
                q_seqlen_list=list(q_lens),
                kv_seqlen_list=list(kv_lens),
                head_dim=d,
            )
        ) + [q_format, kv_format, sn_off, ss_off, s_mode]
        _cache_put(_TILING_CACHE, key, words)
    return words


def _compile(
    targs,
    is_fp16,
    uniform_q,
    uniform_kv,
    tasks_per_batch,
    head_dim,
    dense_mask,
    mask_stride,
    sparse,
    head_major,
):
    key = (
        tuple(tuple(t.shape) for t in targs),
        is_fp16,
        uniform_q,
        uniform_kv,
        tasks_per_batch,
        head_dim,
        dense_mask,
        mask_stride,
        sparse,
        head_major,
    )
    artifact = _ARTIFACTS.get(key)
    if artifact is None:
        from ._fa_fwd_kernels import flash_attention_score_kernel

        api = toolchain()
        artifact = api.tla.compile(
            flash_attention_score_kernel,
            *targs,
            is_fp16,
            uniform_q,
            uniform_kv,
            tasks_per_batch,
            head_dim,
            dense_mask,
            mask_stride,
            sparse,
            head_major,
            options=f"--npu-arch {npu_arch()}",
        )
        _ARTIFACTS[key] = artifact
    return artifact


def _mask_arrays(b, q_lens, kv_lens, sparse, max_q, max_kv, device):
    """Build the causal TileMask arrays used by the kernel."""

    key = (b, tuple(q_lens), tuple(kv_lens), sparse, max_q, max_kv, str(device))
    cached = _TILE_CACHE.get(key)
    if cached is not None:
        return cached

    qb = 128
    max_qb = (max_q + qb - 1) // qb
    tk = (max_kv + qb - 1) // qb
    wk = (tk + 31) // 32
    tile_range = [0] * (b * max_qb)
    tile_compute = [0] * (b * max_qb * wk)
    fine_mask = [0] * (b * max_qb * wk)
    maskr = [0] * (b * max_q)
    for bi in range(b):
        s1 = int(q_lens[bi])
        s2 = int(kv_lens[bi])
        nq_t = (s1 + qb - 1) // qb
        for t in range(nq_t):
            imax = min(s1, (t + 1) * qb) - 1
            if sparse == 2:
                need = min(s2, imax + 1)
            elif sparse == 3:
                need = max(0, min(s2, imax + (s2 - s1) + 1))
            else:
                need = s2
            tr = (need + qb - 1) // qb
            tile_range[bi * max_qb + t] = tr
            for k in range(tr):
                w = (bi * max_qb + t) * wk + k // 32
                tile_compute[w] |= 1 << (k % 32)
                fine_mask[w] |= 1 << (k % 32)
        if sparse in (2, 3):
            for r in range(s1):
                if sparse == 2:
                    maskr[bi * max_q + r] = r + 1
                else:
                    maskr[bi * max_q + r] = r + (s2 - s1) + 1

    built = tuple(
        _tla_tensor(torch.tensor(values, dtype=torch.int32, device=device))
        for values in (tile_range, tile_compute, fine_mask, maskr)
    )
    _cache_put(_TILE_CACHE, key, built)
    return built


def _launch(
    q2d,
    k2d,
    v2d,
    b,
    nq,
    nkv,
    d,
    q_lens,
    kv_lens,
    cum_q,
    cum_kv,
    scale_value,
    uniform_q,
    uniform_kv,
    tasks_per_batch,
    q_format,
    kv_format,
    stats_shape,
    sn_off,
    ss_off,
    stats_bnsd=0,
    head_major=False,
    sparse=0,
    tile_arrays=None,
):
    """Launch the kernel on packed ``[rows, D]`` inputs."""

    device = q2d.device
    d_in = d
    if d > 128:
        raise NotImplementedError("head_dim > 128 is not supported by this kernel")
    pad_d = 128 if d < 128 else d
    if pad_d != d:
        q2d = torch.nn.functional.pad(q2d, (0, pad_d - d))
        k2d = torch.nn.functional.pad(k2d, (0, pad_d - d))
        v2d = torch.nn.functional.pad(v2d, (0, pad_d - d))
    d = pad_d

    out = torch.empty_like(q2d)
    smax = torch.empty(stats_shape, dtype=torch.float32, device=device)
    ssum = torch.empty(stats_shape, dtype=torch.float32, device=device)

    tiling_int = _tiling_words(b, nq, nkv, q_lens, kv_lens, d, q_format, kv_format, sn_off, ss_off, stats_bnsd)
    dev = str(device)

    common = (
        _bind(q2d),
        _bind(k2d),
        _bind(v2d),
        _bind(out),
        _bind(smax.reshape(-1, 8)),
        _bind(ssum.reshape(-1, 8)),
        _cached_tla(
            ("tiling", dev, tuple(tiling_int)),
            lambda: torch.tensor(tiling_int, dtype=torch.int32, device=device),
        ),
        _cached_tla(
            ("scale", dev, float(scale_value)),
            lambda: torch.tensor([float(scale_value)], dtype=torch.float32, device=device),
        ),
        _cached_tla(
            ("cumq", dev, tuple(cum_q)),
            lambda: torch.tensor(cum_q, dtype=torch.int32, device=device),
        ),
        _cached_tla(
            ("cumkv", dev, tuple(cum_kv)),
            lambda: torch.tensor(cum_kv, dtype=torch.int32, device=device),
        ),
    )
    placeholder = _cached_tla(
        ("tile-placeholder", dev),
        lambda: torch.zeros(1, dtype=torch.int32, device=device),
    )
    tile_range = tile_compute = fine_mask = maskr = placeholder
    if tile_arrays is not None:
        tile_range, tile_compute, fine_mask, maskr = tile_arrays
    mask_gm = _cached_tla(
        ("maskgm-empty", dev),
        lambda: torch.zeros(1, dtype=torch.float32, device=device),
    )
    args = common + (tile_range, tile_compute, fine_mask, maskr, mask_gm)
    artifact = _compile(
        args,
        q2d.dtype == torch.float16,
        uniform_q,
        uniform_kv,
        tasks_per_batch,
        d,
        False,
        0,
        sparse,
        head_major,
    )
    artifact(*args, block_num=_block_num(_device_index(device)))
    return out[:, :d_in], smax, ssum


def run_forward(query, key, value, scale_value, head_num, input_layout, sparse_mode):
    """Return ``(attention_out, softmax_max, softmax_sum)`` for BNSD/BSND."""

    layout = fwd_layout_id(input_layout)
    sparse = int(sparse_mode)
    if sparse not in (0, 3):
        raise ValueError(f"sparse_mode must be 0 or 3, got {sparse}")

    if layout == 0:
        b, nq, s1, d = query.shape
        nkv, s2 = key.shape[1], key.shape[2]
        head_major = True
    else:
        b, s1, nq, d = query.shape
        s2, nkv = key.shape[1], key.shape[2]
        head_major = False

    if int(head_num) != int(nq):
        raise ValueError(f"head_num must match the query head count, got {head_num} and {nq}")
    if key.shape[0] != b or value.shape != key.shape:
        raise ValueError("key/value shapes must match the batch and KV layout")
    if key.shape[-1] != d:
        raise ValueError("query and key must share head_dim")
    if nkv <= 0 or nq % nkv:
        raise ValueError("the number of query heads must be divisible by the number of KV heads")

    q4 = query.contiguous()
    k4 = key.contiguous()
    v4 = value.contiguous()

    q_lens = [int(s1)] * int(b)
    kv_lens = [int(s2)] * int(b)
    uniform_q = int(s1)
    uniform_kv = int(s2)
    tasks_per_batch = nq * ((uniform_q + 127) // 128)

    stats_shape = (b, nq, s1, 8)
    tile_arrays = None
    if sparse == 3:
        tile_arrays = _mask_arrays(b, q_lens, kv_lens, sparse, s1, s2, q4.device)

    out, smax, ssum = _launch(
        q4.reshape(-1, d),
        k4.reshape(-1, d),
        v4.reshape(-1, d),
        b,
        nq,
        nkv,
        d,
        q_lens,
        kv_lens,
        q_lens,
        kv_lens,
        scale_value,
        uniform_q,
        uniform_kv,
        tasks_per_batch,
        1,
        1,
        stats_shape,
        s1 * 8,
        8,
        stats_bnsd=1,
        head_major=head_major,
        sparse=sparse,
        tile_arrays=tile_arrays,
    )
    if layout == 0:
        return out.reshape(b, nq, s1, d), smax, ssum
    return out.reshape(b, s1, nq, d), smax, ssum
