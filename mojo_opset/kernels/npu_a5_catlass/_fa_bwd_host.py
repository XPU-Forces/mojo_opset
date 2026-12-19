"""Host-side plumbing for the CATLASS Python flash attention score backward."""

from __future__ import annotations

import os
import threading

import torch

from ._toolchain import npu_arch
from ._toolchain import toolchain

_BWD_LAYOUT_IDS = {"BNSD": 0, "BSND": 1}
_DEFAULT_WORKSPACE_LIMIT = 4 << 30
_COMPILE_LOCK = threading.Lock()
_ARTIFACTS: dict = {}
_BLOCK_NUM: dict = {}
_CANONICAL_MASKS: dict = {}
_CACHE_LIMIT = 32


def bwd_layout_id(layout) -> int:
    if isinstance(layout, str):
        try:
            return _BWD_LAYOUT_IDS[layout]
        except KeyError:
            raise ValueError(f"input_layout must be BNSD or BSND, got {layout!r}") from None
    layout = int(layout)
    if layout not in _BWD_LAYOUT_IDS.values():
        raise ValueError(f"input_layout must be BNSD (0) or BSND (1), got {layout}")
    return layout


def _workspace_limit() -> int:
    raw = os.environ.get("MOJO_CATLASS_FA_WORKSPACE_LIMIT")
    if not raw:
        return _DEFAULT_WORKSPACE_LIMIT
    text = raw.strip().upper()
    scale = 1
    for suffix, factor in (
        ("GB", 1 << 30),
        ("G", 1 << 30),
        ("MB", 1 << 20),
        ("M", 1 << 20),
        ("KB", 1 << 10),
        ("K", 1 << 10),
    ):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            scale = factor
            break
    try:
        return int(float(text) * scale)
    except ValueError:
        raise ValueError(f"invalid MOJO_CATLASS_FA_WORKSPACE_LIMIT={raw!r}") from None


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _block_num(device_index: int) -> int:
    cores = _BLOCK_NUM.get(int(device_index))
    if cores is None:
        try:
            cores = max(1, int(torch.npu.get_device_properties(int(device_index)).cube_core_num))
        except Exception:  # noqa: BLE001
            cores = 1
        _BLOCK_NUM[int(device_index)] = cores
    return cores


def _make_tla_tensor(buf: torch.Tensor):
    """Detach before DLPack export to avoid BufferError on autograd tensors."""

    if buf.dim() > 2:
        buf = buf.reshape(-1, buf.shape[-1])
    buf = buf.detach()
    api = toolchain()
    return api.from_dlpack(buf.contiguous(), layout_tag=api.tla.arch.RowMajor)


def _compiled_for(kernel, key, args):
    cache_key = (id(kernel), key)
    with _COMPILE_LOCK:
        artifact = _ARTIFACTS.get(cache_key)
        if artifact is None:
            api = toolchain()
            artifact = api.tla.compile(kernel, *args, options=f"--npu-arch {npu_arch()}")
            if len(_ARTIFACTS) >= _CACHE_LIMIT:
                _ARTIFACTS.clear()
            _ARTIFACTS[cache_key] = artifact
    return artifact


def _canonical_mask(device: torch.device) -> torch.Tensor:
    key = str(device)
    mask = _CANONICAL_MASKS.get(key)
    if mask is None:
        mask = torch.ones((2048, 2048), dtype=torch.uint8, device=device).triu_(1)
        _CANONICAL_MASKS[key] = mask
    return mask


def _strides_bnsd(shape):
    _, num_heads, seq_len, head_dim = shape
    return (num_heads * seq_len * head_dim, seq_len * head_dim, head_dim)


def _strides_bsnd(shape):
    _, seq_len, num_heads, head_dim = shape
    return (seq_len * num_heads * head_dim, head_dim, num_heads * head_dim)


def _select_logical_partitions(num_kv_heads, group, q_seq_len, kv_seq_len, sparse_mode):
    logical_parallelism = 32
    kv_blocks = (kv_seq_len + 127) // 128
    kv_partition = min(4, kv_blocks)
    q_blocks = (q_seq_len + 127) // 128
    q_task_total = group * q_blocks
    kv_owners_per_sample = max(1, num_kv_heads * kv_partition)
    max_q_shards = max(1, q_task_total // 2)
    target_q_shards = (logical_parallelism + kv_owners_per_sample - 1) // kv_owners_per_sample
    base_q_partition_count = max(1, min(target_q_shards, max_q_shards))
    q_partition = base_q_partition_count
    mirror_owners = False
    if sparse_mode == 3 and q_task_total > logical_parallelism and q_seq_len == kv_seq_len:
        candidate_q_partition = min(2 * base_q_partition_count, max_q_shards)
        if candidate_q_partition * kv_partition % 2 == 0:
            q_partition = candidate_q_partition
            mirror_owners = True
    return kv_partition, q_partition, mirror_owners


def _workspace_bytes(kv_partition, q_partition, batch, n_q, s_q, n_kv, s_kv):
    dq = kv_partition * batch * n_q * s_q * 128 * 4
    dk = (1 if q_partition == 1 else q_partition * batch * n_kv * s_kv) * 128 * 4
    dv = dk
    return dq, dk, dv


def run_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dy: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    attention_in: torch.Tensor,
    scale_value: float,
    keep_prob: float,
    input_layout,
    sparse_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(dq, dk, dv)`` for BNSD/BSND, sparse 0/3, fixed lengths."""

    layout = bwd_layout_id(input_layout)
    sparse = int(sparse_mode)
    if sparse not in (0, 3):
        raise ValueError(f"sparse_mode must be 0 or 3, got {sparse}")
    if float(keep_prob) != 1.0:
        raise ValueError("keep_prob must be 1.0")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("query dtype must be float16 or bfloat16")
    if key.dtype != query.dtype or value.dtype != query.dtype or dy.dtype != query.dtype:
        raise ValueError("query, key, value and dy must share dtype")
    if attention_in.dtype != query.dtype or attention_in.device != query.device:
        raise ValueError("attention_in must match query dtype and device")
    if query.ndim != 4 or any(t.ndim != 4 for t in (key, value, dy, attention_in)):
        raise ValueError("query, key, value, dy and attention_in must be rank-4 tensors")
    if dy.shape != query.shape or attention_in.shape != query.shape or key.shape != value.shape:
        raise ValueError("dy/attention_in must match query and value must match key")
    if any(size == 0 for size in (*query.shape, *key.shape)):
        raise ValueError("empty dimensions are unsupported")
    if key.shape[0] != query.shape[0] or key.shape[-1] != query.shape[-1]:
        raise ValueError("query and key must share batch size and head_dim")

    seq_axis = 2 if layout == 0 else 1
    actual_q = int(query.size(seq_axis))
    actual_k = int(key.size(seq_axis))
    original_head_dim = int(query.size(-1))
    if original_head_dim % 16:
        raise ValueError("head_dim must be a multiple of 16")
    if original_head_dim > 128:
        raise ValueError("head_dim must be at most 128")
    if (
        softmax_max.shape != softmax_sum.shape
        or softmax_max.dtype != torch.float32
        or softmax_sum.dtype != torch.float32
    ):
        raise ValueError("softmax_max and softmax_sum must be FP32 tensors with identical shapes")
    if softmax_max.device != query.device or softmax_sum.device != query.device:
        raise ValueError("softmax_max and softmax_sum must be on the query device")
    if sparse == 3:
        _canonical_mask(query.device)

    def pad_head(tensor):
        if original_head_dim == 128:
            return tensor
        return torch.nn.functional.pad(tensor, (0, 128 - original_head_dim))

    if original_head_dim < 128:
        query = pad_head(query)
        key = pad_head(key)
        value = pad_head(value)
        dy = pad_head(dy)
        attention_in = pad_head(attention_in)
        head_dim = 128
    else:
        head_dim = 128

    if layout == 0:
        batch, num_q_heads, q_seq_len, _ = query.shape
        _, num_kv_heads, kv_seq_len, _ = key.shape
        q_strides = _strides_bnsd(query.shape)
        k_strides = _strides_bnsd(key.shape)
        v_strides = _strides_bnsd(value.shape)
        dy_strides = _strides_bnsd(dy.shape)
    else:
        batch, q_seq_len, num_q_heads, _ = query.shape
        _, kv_seq_len, num_kv_heads, _ = key.shape
        q_strides = _strides_bsnd(query.shape)
        k_strides = _strides_bsnd(key.shape)
        v_strides = _strides_bsnd(value.shape)
        dy_strides = _strides_bsnd(dy.shape)

    if num_q_heads % num_kv_heads:
        raise ValueError("N1 must be divisible by N2")
    group = num_q_heads // num_kv_heads
    expected_stats_shape = (batch, num_q_heads, actual_q, 8)
    if tuple(softmax_max.shape) != expected_stats_shape:
        raise ValueError(f"softmax_max and softmax_sum must have shape {expected_stats_shape}")

    from ._fa_bwd_kernels import FlashAttentionGradTilingData

    device = query.device
    dtype = query.dtype
    device_index = _device_index(device)
    dq = torch.empty(query.shape, dtype=dtype, device=device)
    dk = torch.empty(key.shape, dtype=dtype, device=device)
    dv = torch.empty(value.shape, dtype=dtype, device=device)

    def row_stats(tensor):
        return tensor.reshape(batch * num_q_heads * actual_q, 8)

    kv_partition, q_partition, mirror_owners = _select_logical_partitions(
        int(num_kv_heads), int(group), int(actual_q), int(actual_k), int(sparse)
    )
    dq_bytes, dk_bytes, dv_bytes = _workspace_bytes(
        kv_partition, q_partition, int(batch), int(num_q_heads), int(actual_q), int(num_kv_heads), int(actual_k)
    )
    limit = _workspace_limit()
    total_bytes = dq_bytes + dk_bytes + dv_bytes
    if total_bytes > limit:
        raise ValueError(
            "flash_attention_score_grad workspace estimate "
            f"{total_bytes} bytes exceeds limit {limit} bytes "
            f"(dq_acc={dq_bytes}, dk_acc={dk_bytes}, dv_acc={dv_bytes}); "
            "set MOJO_CATLASS_FA_WORKSPACE_LIMIT to override"
        )

    dq_accumulator = torch.empty(
        (kv_partition * batch * num_q_heads * actual_q, 128), dtype=torch.float32, device=device
    )
    dk_accumulator = torch.empty(
        (1 if q_partition == 1 else q_partition * batch * num_kv_heads * actual_k, 128),
        dtype=torch.float32,
        device=device,
    )
    dv_accumulator = torch.empty_like(dk_accumulator)
    delta_workspace = torch.empty((batch * num_q_heads * actual_q, 8), dtype=torch.float32, device=device)

    tiling_data = FlashAttentionGradTilingData(
        batch=int(batch),
        num_q_heads=int(num_q_heads),
        num_kv_heads=int(num_kv_heads),
        actual_q=int(actual_q),
        actual_k=int(actual_k),
        kv_partition=int(kv_partition),
        q_partition=int(q_partition),
        group=int(group),
        scale=float(scale_value),
        sparse_mode=int(sparse),
        prune_causal=int(sparse) == 3,
        direct_kv=q_partition == 1,
        mirror_owners=mirror_owners,
        q_batch_stride=int(q_strides[0]),
        q_head_stride=int(q_strides[1]),
        q_tok_stride=int(q_strides[2]),
        k_batch_stride=int(k_strides[0]),
        k_head_stride=int(k_strides[1]),
        k_tok_stride=int(k_strides[2]),
        v_batch_stride=int(v_strides[0]),
        v_head_stride=int(v_strides[1]),
        v_tok_stride=int(v_strides[2]),
        dy_batch_stride=int(dy_strides[0]),
        dy_head_stride=int(dy_strides[1]),
        dy_tok_stride=int(dy_strides[2]),
        dq_batch_stride=int(q_strides[0]),
        dq_head_stride=int(q_strides[1]),
        dq_tok_stride=int(q_strides[2]),
        dk_batch_stride=int(k_strides[0]),
        dk_head_stride=int(k_strides[1]),
        dk_tok_stride=int(k_strides[2]),
        dv_batch_stride=int(v_strides[0]),
        dv_head_stride=int(v_strides[1]),
        dv_tok_stride=int(v_strides[2]),
    )
    launch_blocks = min(batch * num_kv_heads * kv_partition * q_partition, _block_num(device_index))
    main_args = (
        _make_tla_tensor(query),
        _make_tla_tensor(key),
        _make_tla_tensor(value),
        _make_tla_tensor(dy),
        _make_tla_tensor(attention_in),
        _make_tla_tensor(row_stats(softmax_max)),
        _make_tla_tensor(row_stats(softmax_sum)),
        _make_tla_tensor(delta_workspace),
        _make_tla_tensor(dq_accumulator),
        _make_tla_tensor(dk_accumulator),
        _make_tla_tensor(dv_accumulator),
        _make_tla_tensor(dq),
        _make_tla_tensor(dk),
        _make_tla_tensor(dv),
    ) + (tiling_data,)
    tiling_key = tuple(
        (name, getattr(tiling_data, name)) for name in tiling_data.__dataclass_fields__ if name != "scale"
    )
    shape_key = (
        tuple(int(v) for v in query.shape)
        + tuple(int(v) for v in key.shape)
        + (
            int(q_seq_len),
            int(kv_seq_len),
            int(batch),
            int(num_q_heads),
            int(num_kv_heads),
            int(head_dim),
            int(group),
            int(sparse),
        )
    )
    tensor_metadata = tuple(
        (tuple(t.shape), tuple(t.stride()), str(t.dtype))
        for t in (query, key, value, dy, attention_in, softmax_max, softmax_sum)
    )
    signature = (device_index, dtype, int(head_dim), shape_key, tiling_key, tensor_metadata)

    from ._fa_bwd_kernels import flash_attention_score_grad_batch_invariant_kernel

    with torch.npu.device(device_index):
        artifact = _compiled_for(flash_attention_score_grad_batch_invariant_kernel, signature, main_args)
        artifact(*main_args, block_num=launch_blocks)

    def restore(tensor):
        if original_head_dim != 128:
            return tensor.narrow(-1, 0, original_head_dim).contiguous()
        return tensor

    return restore(dq), restore(dk), restore(dv)
