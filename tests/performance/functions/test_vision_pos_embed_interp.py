import pytest
import torch

from mojo_opset import functions

GRID_SIDE = 48
MERGE_SIZE = 2
MULTI_IMAGE_GRIDS = ((1, 8, 16), (1, 32, 48), (3, 16, 16))


@pytest.mark.api("functions.vision_pos_embed_interp")
@pytest.mark.parametrize(
    "grid,hidden_size",
    [
        pytest.param((1, 8, 16), 1152, id="small"),
        pytest.param((1, 32, 48), 1152, id="medium"),
        pytest.param((1, 60, 80), 1152, id="large"),
        pytest.param((3, 16, 16), 1152, id="short-video"),
        pytest.param((16, 100, 168), 1152, id="large-video"),
        pytest.param((3, 60, 80), 1000, id="tail"),
    ],
)
def test_vision_pos_embed_interp(benchmark, perf_environment, grid, hidden_size):
    _, device, _, implementation = perf_environment

    def factory():
        weight = torch.randn(GRID_SIDE * GRID_SIDE, hidden_size, device=device, dtype=torch.bfloat16)
        return lambda: functions.vision_pos_embed_interp(
            weight, *grid, GRID_SIDE, MERGE_SIZE, weight.dtype, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="vision_pos_embed_interp",
        grid=grid,
        grid_side=GRID_SIDE,
        merge_size=MERGE_SIZE,
        hidden_size=hidden_size,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.vision_pos_embed_interp_batch")
def test_vision_pos_embed_interp_batch(benchmark, perf_environment):
    _, device, _, implementation = perf_environment
    hidden_size = 1152

    def factory():
        weight = torch.randn(GRID_SIDE * GRID_SIDE, hidden_size, device=device, dtype=torch.bfloat16)
        return lambda: functions.vision_pos_embed_interp_batch(
            weight, MULTI_IMAGE_GRIDS, GRID_SIDE, MERGE_SIZE, weight.dtype, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="vision_pos_embed_interp_batch",
        grids=MULTI_IMAGE_GRIDS,
        grid_side=GRID_SIDE,
        merge_size=MERGE_SIZE,
        hidden_size=hidden_size,
        dtype="bfloat16",
        phase="forward",
    )
