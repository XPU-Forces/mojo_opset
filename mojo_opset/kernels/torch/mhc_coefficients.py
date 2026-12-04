# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference for GLM mHC coefficients."""

import torch


def mhc_coefficients_fwd(x, phi, alpha, bias, rms_norm_eps):
    # Keep FP64 when this reference is used with widened CPU golden inputs.
    flattened = x.flatten(-2).to(phi.dtype)
    normalized = flattened * torch.rsqrt(flattened.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
    pre, post, comb = (torch.nn.functional.linear(normalized, phi)).split((4, 4, 16), dim=-1)
    pre_bias, post_bias, comb_bias = bias.split((4, 4, 16))
    pre = torch.sigmoid(pre * alpha[0] + pre_bias)
    post = 2 * torch.sigmoid(post * alpha[1] + post_bias)
    comb = (comb * alpha[2] + comb_bias).unflatten(-1, (4, 4))

    eps = 1e-6
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(19):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre + eps, post, comb
