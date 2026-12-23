# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# copied from https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/backends/_ascend/ub_manager.py

"""
Unified Buffer (UB) Manager for Ascend NPU.

Ported from flash-linear-attention `fla/utils/ascend_ub_manager.py`
(originally adapted from Liger-Kernel). Keep the UB calibration in sync
with the A5 rms_norm_gated kernels.


This module provides UB capacity detection and tiling strategy computation for running Triton kernels on Ascend NPU.
It automatically calculates optimal block sizes based on UB capacity constraints to prevent UB overflow.
"""

import os
import warnings

import torch
import triton

# Ascend Triton launch limits (see fla/modules/activations/triton_ascend.py).
ASCEND_MAX_GRID_DIM = 65535
# conservative UB fallback when runtime detection is unavailable (64 KiB).
_FALLBACK_UB_CAPACITY_BITS = 65536 * 8


def is_npu_available() -> bool:
    """Detect Ascend NPU availability."""
    if hasattr(torch, 'npu'):
        try:
            return torch.npu.is_available()
        except Exception:
            pass
    try:
        from transformers.utils import is_torch_npu_available

        return is_torch_npu_available()
    except ImportError:
        return False


def _fallback_ub_capacity(reason: str) -> int:
    warnings.warn(f"Using fallback UB capacity ({_FALLBACK_UB_CAPACITY_BITS // 8} bytes): {reason}", stacklevel=3)
    return _FALLBACK_UB_CAPACITY_BITS


def _normalize_tiling_dims(tiling_dim: int | tuple[int, ...]) -> set:
    """Normalize tiling dimensions to a set of indices.

    Args:
        tiling_dim (int | tuple[int, ...]):
            A single dimension index or a tuple of dimension indices.

    Returns:
        set:
            Dimension indices that can be tiled.
    """
    if isinstance(tiling_dim, int):
        return {tiling_dim}
    elif isinstance(tiling_dim, tuple):
        return set(tiling_dim)
    else:
        return set()


def _default_strategy(
    ub_capacity_bits: int,
    safety_margin: float,
    dtype_size: int,
    memory_multiplier: float,
    shapes: tuple[tuple[int, ...], ...],
    tiling_dims: tuple[int | tuple[int, ...], ...],
) -> tuple[int, ...]:
    """Calculate the maximum safe block size for each shape under the UB budget.

    Args:
        ub_capacity_bits (int):
            UB capacity in bits.
        safety_margin (float):
            Fraction of UB capacity available to the kernel, such as 0.80 for 80%.
        dtype_size (int):
            Element size in bytes, such as 2 for float16 or 4 for float32.
        memory_multiplier (float):
            Multiplier for estimating peak memory usage.
        shapes (tuple[tuple[int, ...], ...]):
            Full shapes, such as `((n_q_head, hd), (n_kv_head, hd))` for RoPE or `((n_cols,),)` for GEGLU.
        tiling_dims (tuple[int | tuple[int, ...], ...]):
            Tiling dimension indices for each shape. Length must match `shapes`.
            Each entry is an index or a tuple of indices that can be tiled together.
            For example, `(0, 0)` tiles the first dimension of each RoPE shape, and `(0,)` tiles the GEGLU shape.

    Returns:
        tuple[int, ...]:
            Maximum safe power-of-two block size for each shape.

    Note:
        Fixed dimensions are multiplied into `unit_param` to estimate memory usage:
        `memory_multiplier * BLOCK_SIZE * unit_param * dtype_size * 8` bits.
        `compute_default_tiling_strategy` caps each padded requested block size at this maximum.
    """
    if not shapes or not tiling_dims:
        return ()

    max_safe_sizes = []

    for shape, tiling_dim in zip(shapes, tiling_dims):
        tiling_dim_set = _normalize_tiling_dims(tiling_dim)

        if not tiling_dim_set:
            raise ValueError(f"Invalid tiling_dim: {tiling_dim}. tiling_dim must be an int or a non-empty tuple of ints.")
        if any(dim_idx < 0 or dim_idx >= len(shape) for dim_idx in tiling_dim_set):
            raise ValueError(
                f"Invalid tiling_dim: {tiling_dim} for shape {shape}. "
                f"All dimension indices must be in range [0, {len(shape)})."
            )

        unit_param = 1.0
        for dim_idx, dim_size in enumerate(shape):
            if dim_idx not in tiling_dim_set:
                if dim_size <= 0:
                    # invalid dimension size, use conservative default
                    unit_param = 1.0
                    break
                unit_param *= float(dim_size)

        if unit_param <= 0:
            unit_param = 1.0

        SAFE_UB_CAPACITY_BITS = int(ub_capacity_bits * safety_margin)

        max_block_size = int(SAFE_UB_CAPACITY_BITS // (memory_multiplier * unit_param * dtype_size * 8))
        max_block_size = max(1, max_block_size)

        safe_block_size = triton.next_power_of_2(max_block_size + 1) // 2
        max_safe_sizes.append(safe_block_size)

    return tuple(max_safe_sizes)


class UBManager:
    """
    Unified Buffer Manager for Ascend NPU.

    Provides UB capacity detection and management for Ascend NPU devices.
    The UB capacity is used by tiling strategy functions to calculate optimal block sizes.
    """

    def __init__(self, ub_capacity_bits: int | None = None):
        """Initialize the Ascend UB capacity.

        Args:
            ub_capacity_bits (int, Optional):
                UB capacity in bits. Detected automatically when omitted. Default: `None`.
        """
        self._npu_model = self._detect_npu_model()
        self._ub_capacity_bits = ub_capacity_bits or self._detect_ub_capacity()

    @property
    def ub_capacity_bits(self) -> int:
        """Get UB capacity in bits."""
        return self._ub_capacity_bits

    @property
    def ub_capacity_bytes(self) -> int:
        """Get UB capacity in bytes."""
        return self._ub_capacity_bits // 8

    @property
    def npu_model(self) -> str:
        """Get detected NPU model name."""
        return self._npu_model

    def _detect_npu_model(self) -> str:
        """Detect NPU model from device properties."""
        if not is_npu_available():
            return "unknown"

        try:
            dev_props = torch.npu.get_device_properties(0)
            return dev_props.name
        except Exception:
            pass

        return "default"

    def _detect_ub_capacity(self) -> int:
        """
        Detect UB capacity from environment variable or get_soc_spec.

        Returns:
            int:
                UB capacity in bits. Falls back to a conservative default with a warning when detection fails.
        """
        env_capacity = os.getenv("ASCEND_UB_CAPACITY_BITS")
        if env_capacity is not None:
            try:
                capacity_bits = int(env_capacity)
                if capacity_bits > 0:
                    return capacity_bits
            except ValueError:
                pass

        if is_npu_available():
            try:
                from tbe.common.platform import get_soc_spec, set_current_compile_soc_info

                # set current SOC info for get_soc_spec to work correctly
                device = torch.npu
                soc_info = device.get_device_name(device.current_device())
                set_current_compile_soc_info(soc_info)

                ub_size_bytes = get_soc_spec("UB_SIZE")

                if ub_size_bytes is None or ub_size_bytes <= 0:
                    raise ValueError(f"Invalid UB_SIZE from get_soc_spec: {ub_size_bytes}")

                ub_capacity_bits = ub_size_bytes * 8
                return ub_capacity_bits

            except ImportError:
                return _fallback_ub_capacity(
                    "Cannot import tbe.common.platform.get_soc_spec. "
                    "Source CANN set_env.sh or set ASCEND_UB_CAPACITY_BITS."
                )
            except Exception as e:
                return _fallback_ub_capacity(
                    f"Failed to detect UB capacity from get_soc_spec: {e}. "
                    "Set ASCEND_UB_CAPACITY_BITS to override."
                )

        return _fallback_ub_capacity("NPU is not available. Set ASCEND_UB_CAPACITY_BITS to override.")


_ub_manager: UBManager | None = None


def get_ub_manager() -> UBManager:
    """Get global UB manager instance."""
    global _ub_manager
    if _ub_manager is None:
        _ub_manager = UBManager()
    return _ub_manager


def compute_default_tiling_strategy(
    safety_margin: float = 0.80,
    dtype_size: int | None = None,
    memory_multiplier: float | None = None,
    shapes: tuple[tuple[int, ...], ...] | None = None,
    tiling_dims: tuple[int | tuple[int, ...], ...] | None = None,
) -> tuple[tuple[int, ...], ...] | None:
    """Compute UB-safe tiled shapes, padding non-tiling dimensions to powers of two.

    Args:
        safety_margin (float, Optional):
            Fraction of UB capacity available to the kernel. Default: 0.80.
        dtype_size (int, Optional):
            Element size in bytes. `None` or non-positive values use 4 bytes (float32). Default: `None`.
        memory_multiplier (float, Optional):
            Peak-memory multiplier. `None` uses the conservative value 10.0. Default: `None`.
            Typical values are 10.0 for GEGLU backward, 4.0 for GEGLU forward, and 3.0 for RoPE.
        shapes (tuple[tuple[int, ...], ...], Optional):
            Original or padded shapes. Default: `None`.
            Examples: `((n_q_head, hd), (n_kv_head, hd))` for RoPE and `((n_cols,),)` for GEGLU.
        tiling_dims (tuple[int | tuple[int, ...], ...], Optional):
            Tiling dimension indices for each shape. Default: `None`.
            Each entry is an index or a tuple of indices that can be tiled together.
            For example, `(0, 0)` tiles the first dimension of each RoPE shape, and `(0,)` tiles the GEGLU shape.
            A non-empty value must have the same length as `shapes`.

    Returns:
        tuple[tuple[int, ...], ...] | None:
            Shapes with UB-safe power-of-two tiles and padded non-tiling dimensions.
            Returns `None` when `shapes` or `tiling_dims` is `None` or empty.
            Examples: `((block_size_q, pad_hd), (block_size_kv, pad_hd))` for RoPE and `((block_size,),)` for GEGLU.

    Examples:
        >>> # ROPE forward
        >>> strategy = compute_default_tiling_strategy(
        ...     safety_margin=0.90,
        ...     dtype_size=4,
        ...     memory_multiplier=3.0,
        ...     shapes=((32, 128), (32, 128)),
        ...     tiling_dims=(0, 0)
        ... )
        >>> # Returns: ((block_size_q, 128), (block_size_kv, 128))
        >>> # GEGLU forward
        >>> strategy = compute_default_tiling_strategy(
        ...     safety_margin=0.80,
        ...     dtype_size=2,
        ...     memory_multiplier=7.0,
        ...     shapes=((4096,),),
        ...     tiling_dims=(0,)
        ... )
        >>> # Returns: ((block_size,),)
    """
    ub_manager = get_ub_manager()

    if shapes is None or not shapes or tiling_dims is None or not tiling_dims:
        return None

    if len(shapes) != len(tiling_dims):
        return None

    if dtype_size is None or dtype_size <= 0:
        # default to float32
        dtype_size = 4

    if memory_multiplier is None or memory_multiplier <= 0:
        # use a conservative estimate
        memory_multiplier = 10.0

    max_supported = _default_strategy(
        ub_capacity_bits=ub_manager.ub_capacity_bits,
        safety_margin=safety_margin,
        dtype_size=dtype_size,
        memory_multiplier=memory_multiplier,
        shapes=shapes,
        tiling_dims=tiling_dims,
    )

    if not max_supported or len(max_supported) != len(shapes):
        return None

    result = []
    for shape, tiling_dim, max_safe in zip(shapes, tiling_dims, max_supported):
        result_shape = list(shape)

        tiling_dim_set = _normalize_tiling_dims(tiling_dim)

        if not tiling_dim_set:
            raise ValueError(f"Invalid tiling_dim: {tiling_dim}. tiling_dim must be an int or a non-empty tuple of ints.")
        if any(dim_idx < 0 or dim_idx >= len(result_shape) for dim_idx in tiling_dim_set):
            raise ValueError(
                f"Invalid tiling_dim: {tiling_dim} for shape {shape}. "
                f"All dimension indices must be in range [0, {len(result_shape)})."
            )

        for dim_idx in tiling_dim_set:
            original_dim = result_shape[dim_idx]
            desired = triton.next_power_of_2(original_dim)
            final_val = min(desired, max_safe)
            final_val = max(1, final_val)
            result_shape[dim_idx] = final_val

        for dim_idx, dim_size in enumerate(result_shape):
            if dim_idx not in tiling_dim_set:
                result_shape[dim_idx] = triton.next_power_of_2(dim_size)

        result.append(tuple(result_shape))

    return tuple(result)


def compute_ub_block_size(
    dim_size: int,
    memory_multiplier: float,
    *,
    safety_margin: float = 0.9,
    dtype_size: int = 4,
    fallback: int = 2048,
    min_block: int = 1,
    max_block: int | None = None,
    desired: int | None = None,
) -> int:
    """Compute UB-safe block size for a single tilable dimension."""
    if desired is None:
        desired = triton.next_power_of_2(dim_size)

    tile_shapes = compute_default_tiling_strategy(
        safety_margin=safety_margin,
        dtype_size=dtype_size,
        memory_multiplier=memory_multiplier,
        shapes=((dim_size,),),
        tiling_dims=(0,),
    )
    block = min(desired, tile_shapes[0][0]) if tile_shapes else min(desired, fallback)
    block = max(min_block, block)
    if max_block is not None:
        block = min(block, max_block)
    return block


def compute_row_tile_block_size(
    row_dim: int,
    fixed_dim: int,
    memory_multiplier: float,
    *,
    tiling_row: bool = True,
    safety_margin: float = 0.85,
    dtype_size: int = 4,
    fallback: int = 16,
    min_block: int = 1,
    max_block: int | None = None,
) -> int:
    """UB-safe tile along one axis of a 2D [row, col] kernel tile."""
    if tiling_row:
        shapes = ((row_dim, fixed_dim),)
        tiling_dims = (0,)
        desired = triton.next_power_of_2(row_dim)
    else:
        shapes = ((row_dim, fixed_dim),)
        tiling_dims = (1,)
        desired = triton.next_power_of_2(fixed_dim)

    tile_shapes = compute_default_tiling_strategy(
        safety_margin=safety_margin,
        dtype_size=dtype_size,
        memory_multiplier=memory_multiplier,
        shapes=shapes,
        tiling_dims=tiling_dims,
    )
    if tile_shapes:
        block = tile_shapes[0][0] if tiling_row else tile_shapes[0][1]
        block = min(desired, block)
    else:
        block = min(desired, fallback)
    block = max(min_block, block)
    if max_block is not None:
        block = min(block, max_block)
    return block
