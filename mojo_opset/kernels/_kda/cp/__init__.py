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


# Context Parallel operators and utilities

from .comm import all_gather_into_tensor
from .comm import all_reduce_sum
from .comm import conv_cp_send_recv_bwd
from .comm import conv_cp_send_recv_fwd
from .comm import send_recv_bwd
from .comm import send_recv_fwd
from .context import FLACPContext
from .context import build_cp_context

__all__ = [
    "FLACPContext",
    "all_gather_into_tensor",
    "all_reduce_sum",
    "build_cp_context",
    "conv_cp_send_recv_bwd",
    "conv_cp_send_recv_fwd",
    "send_recv_bwd",
    "send_recv_fwd",
]
