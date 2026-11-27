import gc
import weakref

import pytest
import torch

from tests._checks import assert_close
from tests._compile import compile_fullgraph

from mojo_opset.kernels import _weight_cache
from mojo_opset.kernels._weight_cache import PreparedWeightCache
from mojo_opset.modules import QuantGemm


def _counted_cache():
    calls = []

    def prepare(weight, transposed=False):
        calls.append(transposed)
        return (weight if transposed else weight.T).clone(memory_format=torch.contiguous_format)

    return PreparedWeightCache(prepare), calls


def test_cache_reuses_preparation_until_weight_is_updated():
    cache, calls = _counted_cache()
    weight = torch.arange(6, dtype=torch.int8).reshape(2, 3)
    original = cache(weight)
    assert cache(weight) is original
    assert len(calls) == 1

    weight.copy_(torch.full_like(weight, 7))
    updated = cache(weight)
    assert_close(updated, weight.T)
    assert updated is not original
    assert cache(weight) is updated
    assert len(calls) == 2

    # Writes through ordinary tensor aliases share the source version counter.
    weight.detach().add_(1)
    assert_close(cache(weight), weight.T)
    assert len(calls) == 3


def test_replaced_weight_and_transpose_selection_do_not_reuse_old_preparation():
    cache, calls = _counted_cache()
    weight = torch.arange(6, dtype=torch.int8).reshape(2, 3)
    original = cache(weight)
    weight = weight.clone()
    replacement = cache(weight)
    assert replacement is not original
    assert_close(replacement, weight.T)

    transposed = cache(weight, transposed=True)
    assert_close(transposed, weight)
    assert cache(weight, transposed=True) is transposed
    assert len(calls) == 3


def test_storage_replacement_invalidates_without_a_version_increment():
    cache, calls = _counted_cache()
    weight = torch.zeros(2, 3, dtype=torch.int8)
    original = cache(weight)
    version = weight._version
    weight.data = torch.full_like(weight, 9)
    assert weight._version == version
    replacement = cache(weight)
    assert replacement is not original
    assert_close(replacement, weight.T)
    assert len(calls) == 2


def test_quant_gemm_load_state_dict_refreshes_cache_without_serializing_packed_weight():
    cache, calls = _counted_cache()
    module = QuantGemm(3, 2, device="cpu")
    module.weight.copy_(torch.arange(6, dtype=torch.int8).reshape(3, 2))
    module.weight_scale.fill_(1)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    packed = cache(module.weight)
    assert set(module.state_dict()) == {"weight", "weight_scale"}
    for name, tensor in module.state_dict().items():
        assert_close(tensor, before[name])

    replacement = {"weight": torch.full_like(module.weight, 5), "weight_scale": module.weight_scale.clone()}
    module.load_state_dict(replacement)
    refreshed = cache(module.weight)
    assert refreshed is not packed
    assert_close(refreshed, replacement["weight"].T)
    assert cache(module.weight) is refreshed
    assert len(calls) == 2
    assert set(module.state_dict()) == {"weight", "weight_scale"}


def test_cached_preparation_is_released_when_its_source_dies():
    cache, _ = _counted_cache()
    weight = torch.ones(2, 3, dtype=torch.int8)
    packed = cache(weight)
    source_ref, packed_ref = weakref.ref(weight), weakref.ref(packed)
    del packed
    assert packed_ref() is not None
    del weight
    gc.collect()
    assert source_ref() is None
    assert packed_ref() is None


@pytest.mark.parametrize("return_view", [False, True])
def test_alias_preparation_does_not_keep_source_alive(return_view):
    def prepare(weight, transposed=False):
        return weight.T if return_view else weight

    cache = PreparedWeightCache(prepare)
    weight = torch.ones(2, 3, dtype=torch.int8)
    packed = cache(weight)
    source_ref, packed_ref = weakref.ref(weight), weakref.ref(packed)
    del packed, weight
    gc.collect()
    assert source_ref() is None
    assert packed_ref() is None


def test_inference_tensors_are_reprepared_after_untracked_writes():
    cache, calls = _counted_cache()
    with torch.inference_mode():
        weight = torch.ones(2, 3, dtype=torch.int8)
        cache(weight)
        weight.fill_(7)
        updated = cache(weight)
        assert_close(updated, weight.T)
        assert cache(weight) is not updated
    assert len(calls) == 3


def test_stream_changes_and_capture_do_not_reuse_unsafe_preparations(monkeypatch):
    context = [True, "stream-a"]
    monkeypatch.setattr(_weight_cache, "_cache_context", lambda weight: tuple(context))
    cache, calls = _counted_cache()
    weight = torch.ones(2, 3, dtype=torch.int8)
    stream_a = cache(weight)
    assert cache(weight) is stream_a

    context[1] = "stream-b"
    stream_b = cache(weight)
    assert stream_b is not stream_a
    assert cache(weight) is stream_b
    assert len(calls) == 2

    context[0] = False
    captured = cache(weight)
    assert captured is not stream_b
    assert cache(weight) is not captured
    assert len(calls) == 4

    # Capturing must not replace the normal-stream entry with graph-owned data.
    context[0] = True
    assert cache(weight) is stream_b
    assert len(calls) == 4


def test_custom_op_cache_reuses_weights_and_observes_updates_in_fullgraph():
    cache, calls = _counted_cache()

    @torch.library.custom_op("mojo_test_weight_cache::linear", mutates_args=())
    def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x @ cache(weight).T.float()

    @linear.register_fake
    def fake_linear(x, weight):
        return x.new_empty((x.shape[0], weight.shape[1]))

    class CachedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.arange(6, dtype=torch.int8).reshape(3, 2))

        def forward(self, x):
            return linear(x, self.weight)

    module = CachedLinear()
    x = torch.randn(4, 3)
    module(x)  # Prepare eagerly, then reuse the same cached weight after capture.
    compiled = compile_fullgraph(module)
    try:
        for _ in range(3):
            assert_close(compiled(x), x @ module.weight.float())
        assert len(calls) == 1

        module.weight.add_(1)
        assert_close(compiled(x), x @ module.weight.float())
        assert_close(compiled(x), x @ module.weight.float())
        assert len(calls) == 2
        assert set(module.state_dict()) == {"weight"}
    finally:
        torch._dynamo.reset()
