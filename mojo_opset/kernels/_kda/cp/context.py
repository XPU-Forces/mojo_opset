# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/MIT
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Based on flash-linear-attention: https://github.com/fla-org/flash-linear-attention
#
# This file contains code copied and/or modified from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li


from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from ..fla_utils import tensor_cache

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


@dataclass
class FLACPContext:
    """FLA Context Parallel Context - Operator-level context management."""

    group: ProcessGroup | None = None
    cu_seqlens: torch.Tensor | None = None
    cu_seqlens_cpu: torch.Tensor | None = None
    is_last_rank: bool | None = None
    pre_num_ranks: int | None = None
    is_first_rank: bool | None = None
    post_num_ranks: int | None = None
    conv1d_kernel_size: int | None = None
    pre_num_conv_tokens: int | None = None
    # zigzag rank r holds chain slots r and 2 * world_size - 1 - r
    layout: str = "contiguous"
    part_len: int | None = None
    front_num_seqs: int | None = None
    pre_num_ranks_by_part: tuple[int, int] | None = None
    post_num_ranks_by_part: tuple[int, int] | None = None
    is_first_by_part: tuple[bool, bool] | None = None
    is_last_by_part: tuple[bool, bool] | None = None
    pre_num_conv_tokens_by_part: tuple[int, int] | None = None

    def copy_for_backward(self) -> FLACPContext:
        """Create a copy for backward pass (useful when PP_SIZE > 1)."""
        return FLACPContext(
            group=self.group,
            cu_seqlens=self.cu_seqlens.clone() if self.cu_seqlens is not None else None,
            cu_seqlens_cpu=self.cu_seqlens_cpu.clone()
            if self.cu_seqlens_cpu is not None
            else None,
            is_last_rank=self.is_last_rank,
            pre_num_ranks=self.pre_num_ranks,
            is_first_rank=self.is_first_rank,
            post_num_ranks=self.post_num_ranks,
            conv1d_kernel_size=self.conv1d_kernel_size,
            pre_num_conv_tokens=self.pre_num_conv_tokens,
            layout=self.layout,
            part_len=self.part_len,
            front_num_seqs=self.front_num_seqs,
            pre_num_ranks_by_part=self.pre_num_ranks_by_part,
            post_num_ranks_by_part=self.post_num_ranks_by_part,
            is_first_by_part=self.is_first_by_part,
            is_last_by_part=self.is_last_by_part,
            pre_num_conv_tokens_by_part=self.pre_num_conv_tokens_by_part,
        )

    @property
    def num_seqs(self) -> int:
        """Number of sequences in this rank."""
        return 0 if self.cu_seqlens is None else len(self.cu_seqlens) - 1

    @property
    def is_cp_enabled(self) -> bool:
        """Whether context parallel is enabled."""
        return self.group is not None


def _interval_cp_meta(
    cu_seqlens_cpu: torch.LongTensor,
    start: int,
    end: int,
    chain_pos: int,
    part_len: int,
) -> tuple[torch.Tensor, int, int, bool, int, bool]:
    """Local sequence boundaries and chain metadata for the token interval [start, end).

    `chain_pos` is the rank in a contiguous split, or the slot in a zigzag split.
    The first and last overlapping sequences decide how many neighboring slots share state.
    """
    start_seq_idx = torch.searchsorted(cu_seqlens_cpu[1:], start, side="right")
    end_seq_idx = torch.searchsorted(cu_seqlens_cpu[:-1], end, side="left")

    # Clamping can collapse several sequence boundaries onto the same local offset.
    cu_seqlens_slice = cu_seqlens_cpu[start_seq_idx : end_seq_idx + 1]
    cu_seqlens_local = (
        (cu_seqlens_slice.clamp(min=start, max=end) - start)
        .unique_consecutive()
        .to(torch.int32)
    )

    first_seq_global_start = cu_seqlens_cpu[start_seq_idx].item()
    last_seq_global_end = cu_seqlens_cpu[end_seq_idx].item()
    pre_num_conv_tokens = max(0, start - first_seq_global_start)
    first_pos = first_seq_global_start // part_len
    # (last_seq_global_end - 1) is the index of the last token.
    last_pos = (last_seq_global_end - 1) // part_len
    return (
        cu_seqlens_local,
        pre_num_conv_tokens,
        chain_pos - first_pos,
        chain_pos == first_pos,
        last_pos - chain_pos,
        last_pos == chain_pos,
    )


@tensor_cache
def get_cp_cu_seqlens(
    cu_seqlens: torch.LongTensor,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    world_size: int | None = None,
    rank: int | None = None,
    group: dist.ProcessGroup | None = None,
    conv1d_kernel_size: int | None = None,
    layout: str = "contiguous",
) -> FLACPContext:
    if world_size is None:
        assert group is not None
        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
    if layout not in ("contiguous", "zigzag"):
        raise ValueError(f"`layout` must be 'contiguous' or 'zigzag', got {layout!r}.")

    if cu_seqlens_cpu is None:
        cu_seqlens_cpu = cu_seqlens.cpu()
    cu_seqlens_cpu = cu_seqlens_cpu.to(dtype=torch.long)

    # Zigzag doubles the chain: rank r holds slots r and 2 * world_size - 1 - r.
    total_tokens = cu_seqlens_cpu[-1].item()
    num_parts = world_size if layout == "contiguous" else 2 * world_size
    if layout == "zigzag" and (
        total_tokens < num_parts or total_tokens % num_parts != 0
    ):
        raise ValueError(
            f"`total_tokens` ({total_tokens}) must be divisible by "
            f"`2 * world_size` ({num_parts}) for zigzag context parallelism."
        )
    part_len = total_tokens // num_parts

    if layout == "contiguous":
        (
            cu_seqlens_local,
            pre_num_conv_tokens,
            pre_num_ranks,
            is_first_rank,
            post_num_ranks,
            is_last_rank,
        ) = _interval_cp_meta(
            cu_seqlens_cpu=cu_seqlens_cpu,
            start=part_len * rank,
            end=part_len * (rank + 1),
            chain_pos=rank,
            part_len=part_len,
        )
        return FLACPContext(
            group=group,
            cu_seqlens=cu_seqlens_local.to(device=cu_seqlens.device, non_blocking=True),
            cu_seqlens_cpu=cu_seqlens_local,
            is_last_rank=is_last_rank,
            pre_num_ranks=pre_num_ranks,
            is_first_rank=is_first_rank,
            post_num_ranks=post_num_ranks,
            conv1d_kernel_size=conv1d_kernel_size,
            pre_num_conv_tokens=pre_num_conv_tokens,
        )

    # Local buffer is [front part; back part], each part_len tokens.
    (
        cu_seqlens_front,
        front_num_conv_tokens,
        front_pre_num_ranks,
        is_front_first,
        front_post_num_ranks,
        is_front_last,
    ) = _interval_cp_meta(
        cu_seqlens_cpu=cu_seqlens_cpu,
        start=part_len * rank,
        end=part_len * (rank + 1),
        chain_pos=rank,
        part_len=part_len,
    )
    back_chain_pos = 2 * world_size - 1 - rank
    (
        cu_seqlens_back,
        back_num_conv_tokens,
        back_pre_num_ranks,
        is_back_first,
        back_post_num_ranks,
        is_back_last,
    ) = _interval_cp_meta(
        cu_seqlens_cpu=cu_seqlens_cpu,
        start=part_len * back_chain_pos,
        end=part_len * (back_chain_pos + 1),
        chain_pos=back_chain_pos,
        part_len=part_len,
    )
    cu_seqlens_local = torch.cat([cu_seqlens_front, cu_seqlens_back[1:] + part_len])
    return FLACPContext(
        group=group,
        cu_seqlens=cu_seqlens_local.to(device=cu_seqlens.device, non_blocking=True),
        cu_seqlens_cpu=cu_seqlens_local,
        conv1d_kernel_size=conv1d_kernel_size,
        layout="zigzag",
        part_len=part_len,
        front_num_seqs=len(cu_seqlens_front) - 1,
        pre_num_ranks_by_part=(front_pre_num_ranks, back_pre_num_ranks),
        post_num_ranks_by_part=(front_post_num_ranks, back_post_num_ranks),
        is_first_by_part=(is_front_first, is_back_first),
        is_last_by_part=(is_front_last, is_back_last),
        pre_num_conv_tokens_by_part=(front_num_conv_tokens, back_num_conv_tokens),
    )


def build_cp_context(
    cu_seqlens: torch.Tensor,
    group: ProcessGroup,
    conv1d_kernel_size: int | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    layout: str = "contiguous",
) -> FLACPContext:
    """Build a CP context for the given cu_seqlens and process group.

    Args:
        cu_seqlens: Cumulative sequence lengths tensor (before partition).
        group: Process group for CP communication.
        conv1d_kernel_size: Kernel size for convolution (optional).
        cu_seqlens_cpu: CPU version of cu_seqlens to avoid d2h transfer (optional).
        layout: ``contiguous`` gives rank r the interval ``[r * T / W, (r + 1) * T / W)``.
            ``zigzag`` gives rank r the intervals r and ``2 * W - 1 - r``, concatenated
            as ``[front; back]``. Each zigzag interval has ``T / (2 * W)`` tokens.

    Returns:
        FLACPContext with computed cu_seqlens and rank information.
    """
    return get_cp_cu_seqlens(
        cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        group=group,
        conv1d_kernel_size=conv1d_kernel_size,
        layout=layout,
    )
