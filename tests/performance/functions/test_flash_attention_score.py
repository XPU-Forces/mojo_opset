import pytest
import torch

from mojo_opset import functions as F
from tests.performance._workload import training

CASES = [
    (24, 4, 512, 128),
    (48, 8, 1024, 128),
    (32, 4, 1024, 128),
    (8, 1, 1024, 128),
]


@pytest.mark.api("functions.flash_attention_score", "functions.flash_attention_score_grad")
@pytest.mark.parametrize("n_q,n_kv,seq_len,head_dim", CASES)
@pytest.mark.parametrize("sparse", [0, 3])
@pytest.mark.parametrize("phase", ["forward", "backward", "forward_backward"])
def test_flash_attention_score(benchmark, perf_environment, n_q, n_kv, seq_len, head_dim, sparse, phase):
    _, device, _, implementation = perf_environment

    def factory():
        q = torch.randn(1, n_q, seq_len, head_dim, device=device, dtype=torch.bfloat16).requires_grad_()
        k = torch.randn(1, n_kv, seq_len, head_dim, device=device, dtype=torch.bfloat16).requires_grad_()
        v = torch.randn_like(k).requires_grad_()

        def call():
            return F.flash_attention_score(
                q,
                k,
                v,
                head_num=n_q,
                input_layout="BNSD",
                sparse_mode=sparse,
                implementation=implementation,
            )

        return training(call, (q, k, v), phase)

    benchmark(
        factory=factory,
        op="flash_attention_score",
        ops=("flash_attention_score", "flash_attention_score_grad"),
        n_q=n_q,
        n_kv=n_kv,
        seq_len=seq_len,
        head_dim=head_dim,
        sparse=sparse,
        dtype="bfloat16",
        phase=phase,
    )
