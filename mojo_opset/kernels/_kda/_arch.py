# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

from functools import lru_cache

import torch_npu

RCP_LN2 = 1.4426950216


@lru_cache
def is_arch35():
    return (
        "Ascend910_95" in torch_npu.npu.get_device_name()
        or "Ascend950" in torch_npu.npu.get_device_name()
    )
