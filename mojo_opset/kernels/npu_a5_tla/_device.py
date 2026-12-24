"""Check the A5 inference schedules once per device, without importing Triton on preload."""

from functools import lru_cache


@lru_cache(maxsize=16)
def check_schedule(device, operator):
    import triton.language.extra.tla as tla

    from triton.runtime import driver

    props = driver.active.utils.get_device_properties(device)
    if props["num_aicore"] != 28 or props["num_vectorcore"] != 56:
        raise NotImplementedError("These A5 inference schedules require 28 Cube cores and 56 Vector cores")
    if operator == "topk" and not (
        hasattr(tla.simd, "chistv2") and all(hasattr(tla, op) for op in ("vbs32", "sort_pairs", "LoadL2CachePolicy"))
    ):
        raise RuntimeError("TopK requires TLA chistv2, vbs32, sort_pairs and load cache control")
    if operator == "mx" and not (hasattr(tla.cube, "mmad_mx") and hasattr(tla, "load_gm_to_l1_mx_scale")):
        raise RuntimeError("MX GEMM requires TLA Cube microscaling and scale DMA support")
