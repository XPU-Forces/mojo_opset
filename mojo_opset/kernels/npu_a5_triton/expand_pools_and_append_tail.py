# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU A5 (950PR) Triton kernel for ``expand_pools_and_append_tail``.

Fuses ``expand_pools_to_tokens`` and ``append_tail_to_topk`` on the identity
path (no page_table / topk_offsets), which is the only path used by the
GLM-5.3-Flash indexer. Output is ``[rows, topk + pool_size - 1]`` int32:

  - columns ``[0, topk)``: pool ``g = col // pool_size`` expanded to
    ``pid * pool_size + col % pool_size``, ``-1`` when the selected id is
    negative;
  - columns ``[topk, topk + pool_size - 1)``: the request's trailing
    incomplete pool, i.e. ``pool_len * pool_size + offset`` while
    ``offset < seq_len - pool_len * pool_size``, else ``-1``.

``pool_len`` is derived inside the kernel as ``seq_len // pool_size``, so the
caller passes the token-granular ``seq_len`` (positions + 1).
"""

import torch
import triton
import triton.language as tl

# History-region tile width, largest first. Bigger tiles amortise the per-program
# prologue and give the backend a longer pipelined store loop; 2048 won on every
# GLM-5.3-Flash serving shape. The smaller entries only exist to keep a valid
# tile for shapes where 2048 does not divide topk.
_BLOCK_BANDS = (2048, 1024, 512, 256, 128)


def _fast_path_ok(block_cols, topk, pool_size):
    """The 2D kernel needs power-of-two POOL_SIZE, BLOCK % POOL_SIZE == 0 and
    topk % BLOCK == 0 (so the history region is exactly whole tiles)."""
    return (
        (pool_size & (pool_size - 1)) == 0
        and block_cols % pool_size == 0
        and topk % block_cols == 0
    )


def _pick_block_cols(topk, pool_size):
    for block_cols in _BLOCK_BANDS:
        if _fast_path_ok(block_cols, topk, pool_size):
            return block_cols
    return None


def _id_arg(pool_ids):
    """Kernel argument for the ids plus its row stride and the ID_PAIRS flag.

    int64 ids are handed over as a zero-copy int32 view: the kernel reads the
    low word of each little-endian pair (ids are indices < 2**31, -1 for
    invalid), which keeps the 4x expansion in int32. Expanding an int64 tensor
    costs ~4.6x more than int32 on Ascend 950PR (694 -> 149 us on
    prefill-8192of128K).
    """
    if pool_ids.dtype == torch.int64 and pool_ids.is_contiguous():
        return pool_ids.view(torch.int32), 2 * pool_ids.stride(0), True
    return pool_ids, pool_ids.stride(0), False


@triton.jit
def _expand_pools_and_append_tail_kernel_2d(
    pool_ids_ptr,  # [rows, n_groups], int32 or int32-viewed int64
    seq_lens_ptr,  # [rows], int32 (token-granular seq_len)
    out_ptr,  # [rows, out_cols], int32
    topk,  # n_groups * pool_size
    hist_tiles,  # topk // BLOCK_COLS, the tiles covering columns [0, topk)
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
    pid_s0,
    out_s0,
    ID_PAIRS: tl.constexpr,
):
    # Fast path: assumes topk % BLOCK_COLS == 0 and BLOCK_COLS % POOL_SIZE == 0
    # (guaranteed by the host dispatch), so the history region is written by
    # whole tiles with no mask and no per-lane region compare. One tile is a
    # (NPOOL, POOL_SIZE) block: NPOOL pool ids are read contiguously and
    # broadcast over the POOL_SIZE columns each of them expands to, replacing
    # the per-lane gather of the generic kernel. The last history tile of each
    # row also writes that row's trailing incomplete pool, so no dedicated
    # (pool_size - 1)-column tail tile is launched.
    row = tl.program_id(0)
    tile = tl.program_id(1)
    NPOOL: tl.constexpr = BLOCK_COLS // POOL_SIZE

    if ID_PAIRS:
        raw = tl.load(
            pool_ids_ptr + row * pid_s0 + 2 * tile * NPOOL + tl.arange(0, 2 * NPOOL)
        )
        pids, _hi = tl.split(tl.reshape(raw, (NPOOL, 2)))
    else:
        pids = tl.load(
            pool_ids_ptr + row * pid_s0 + tile * NPOOL + tl.arange(0, NPOOL)
        ).to(tl.int32)
    o = tl.arange(0, POOL_SIZE)
    # Expand each id to the POOL_SIZE consecutive columns it owns. `tl.join`
    # builds that expansion as a layout op on NPOOL lanes (join(a, b) appends a
    # last dim of 2), which is ~3.3x cheaper than broadcasting an explicit
    # (NPOOL, POOL_SIZE) 2D tile and storing it in 2D: 149 -> 45 us for
    # prefill-8192of128K, i.e. down to the load+store floor (48.6 us).
    # Join order for POOL_SIZE=4: [t0, t2] and [t1, t3] first, so the
    # (NPOOL, 2, 2) tensor flattens to [t0, t1, t2, t3] per group.
    base = pids * POOL_SIZE
    if POOL_SIZE == 4:
        hist = tl.reshape(
            tl.join(tl.join(base, base + 2), tl.join(base + 1, base + 3)),
            (BLOCK_COLS,),
        )
    elif POOL_SIZE == 2:
        hist = tl.reshape(tl.join(base, base + 1), (BLOCK_COLS,))
    else:
        hist = tl.reshape(base[:, None] + o[None, :], (BLOCK_COLS,))
    # Invalid ids (-1, the only sentinel in this operator's contract) map to
    # -POOL_SIZE + o in [-POOL_SIZE, -1], so clamping to -1 yields exactly -1.
    hist = tl.maximum(hist, -1)

    tl.store(
        out_ptr + row * out_s0 + tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS), hist
    )

    if tile == hist_tiles - 1:
        seq_len = tl.load(seq_lens_ptr + row)
        pool_len = seq_len // POOL_SIZE
        tail_start = pool_len * POOL_SIZE
        tail_count = seq_len - tail_start  # in [0, POOL_SIZE)
        t = tl.arange(0, BLOCK_TAIL)
        tail = tl.where(t < tail_count, tail_start + t, -1)
        tl.store(out_ptr + row * out_s0 + topk + t, tail, mask=t < POOL_SIZE - 1)


@triton.jit
def _expand_pools_and_append_tail_kernel(
    pool_ids_ptr,  # [rows, n_groups], int (any int dtype)
    seq_lens_ptr,  # [rows], int32 (token-granular seq_len)
    out_ptr,  # [rows, out_cols], int32
    topk,  # n_groups * pool_size
    out_cols,  # topk + pool_size - 1
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    pid_s0,
    out_s0,
):
    # Generic fallback: masked 1D tiles, one program per (row, column tile).
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = cols < out_cols

    seq_len = tl.load(seq_lens_ptr + row)
    pool_len = seq_len // POOL_SIZE
    tail_start = pool_len * POOL_SIZE
    tail_count = seq_len - tail_start  # in [0, POOL_SIZE)

    # History region [0, topk): expand selected pool g = cols // POOL_SIZE.
    is_history = cols < topk
    g = cols // POOL_SIZE
    o = cols % POOL_SIZE
    pid = tl.load(pool_ids_ptr + row * pid_s0 + g, mask=mask & is_history, other=-1)
    hist_val = (pid * POOL_SIZE + o).to(tl.int32)
    hist_out = tl.where(pid >= 0, hist_val, -1)

    # Tail region [topk, out_cols): the request's trailing incomplete pool.
    tail_off = cols - topk
    is_tail = (tail_off >= 0) & (tail_off < tail_count)
    tail_val = (tail_start + tail_off).to(tl.int32)
    tail_out = tl.where(is_tail, tail_val, -1)

    result = tl.where(is_history, hist_out, tail_out)
    tl.store(out_ptr + row * out_s0 + cols, result, mask=mask)


def _expand_pools_and_append_tail_impl(pool_ids, seq_lens, pool_size, out):
    rows, n_groups = pool_ids.shape
    if rows == 0 or n_groups == 0:
        return
    topk = n_groups * pool_size
    out_cols = topk + pool_size - 1
    block_cols = _pick_block_cols(topk, pool_size)

    if block_cols is not None:
        hist_tiles = topk // block_cols
        ids, pid_s0, id_pairs = _id_arg(pool_ids)
        _expand_pools_and_append_tail_kernel_2d[(rows, hist_tiles)](
            ids,
            seq_lens,
            out,
            topk,
            hist_tiles,
            POOL_SIZE=pool_size,
            BLOCK_COLS=block_cols,
            BLOCK_TAIL=max(1, triton.next_power_of_2(pool_size - 1)),
            pid_s0=pid_s0,
            out_s0=out.stride(0),
            ID_PAIRS=id_pairs,
        )
        return

    # Generic fallback: any pool_size / topk alignment, masked 1D tiles.
    BLOCK_COLS = 128
    n_tiles = triton.cdiv(out_cols, BLOCK_COLS)
    _expand_pools_and_append_tail_kernel[(rows, n_tiles)](
        pool_ids,
        seq_lens,
        out,
        topk,
        out_cols,
        POOL_SIZE=pool_size,
        BLOCK_COLS=BLOCK_COLS,
        pid_s0=pool_ids.stride(0),
        out_s0=out.stride(0),
    )


@torch.library.custom_op(
    "mojo_npu_triton_a5::expand_pools_and_append_tail_fwd",
    mutates_args=("out",),
)
def expand_pools_and_append_tail_fwd(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
    out: torch.Tensor,
) -> None:
    _expand_pools_and_append_tail_impl(pool_ids, seq_lens, pool_size, out)


@expand_pools_and_append_tail_fwd.register_fake
def _expand_pools_and_append_tail_fwd_fake(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
    out: torch.Tensor,
) -> None:
    return None
