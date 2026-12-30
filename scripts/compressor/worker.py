"""One process per shape. Invoked by collect.py, under msprof only for device tasks."""

import argparse
import hashlib
import inspect
import json
import socket
import time

from pathlib import Path

import torch
import triton
import triton.language as tl

from mojo_opset import functions as F
from mojo_opset.utils.target import detect_target

from . import SHAPES
from . import check_counts


@triton.jit
def _torch_boundary(scratch):
    # Delimit one reference operation without relying on torch's kernel names.
    offsets = tl.arange(0, 32)
    tl.store(scratch + offsets, offsets)


class Workload:
    def __init__(self, shape, cores, provider, device="npu"):
        self.shape = shape
        self.cores = cores
        r, u, d = shape.requests, shape.used, shape.dim
        generator = torch.Generator().manual_seed(7)
        self.k = torch.randn(r * u, d, generator=generator).to(device)
        self.s = (torch.randn(r * u, d, generator=generator) * 3).to(device)
        self.state = torch.randn(r + 2, 32, 2 * d, generator=generator).to(device)
        self.out = torch.empty_like(self.k, dtype=torch.bfloat16)
        meta = torch.zeros(5, r, dtype=torch.int32)
        meta[1] = u
        meta[3] = torch.arange(r, dtype=torch.int32) * u
        meta[4] = torch.arange(1, r + 1, dtype=torch.int32)
        self.meta = meta.to(device)
        offsets = torch.arange(max(0, u - 32), u)
        self.slots = (torch.arange(1, r + 1)[:, None] * 32 + offsets % 32).flatten().to(device)
        self.flat = self.state.view(-1, 2 * d)
        self.packed = self.pack()

        if provider == "upstream":
            # Optional external control only. Never imported by the operator.
            from vllm_ascend.ops.triton.compressor import compressor_triton as source
        else:
            from mojo_opset.kernels.npu_a5_triton import compressor as source

        self.digest = hashlib.sha256(Path(inspect.getfile(source)).read_bytes()).hexdigest()
        self.impl = source.compressor_from_projected if provider == "upstream" else F.compressor_from_projected

    def candidate(self):
        return self.impl(
            self.k,
            self.s,
            self.state,
            self.meta,
            self.out,
            max_query_len=self.shape.used,
            num_cores=self.cores,
            prev_rows=None,
            prev_row_indices=None,
        )

    def pool(self):
        if self.shape.used % 2:
            raise ValueError("Eager pooling control requires even lengths")
        sizes = (-1, 2, self.shape.dim)
        weighted = self.s.view(sizes).softmax(dim=1) * self.k.view(sizes)
        self.out[1::2].copy_(weighted.sum(dim=1).bfloat16())

    def pack(self):
        sizes = (self.shape.requests, self.shape.used, self.shape.dim)
        tail = torch.cat((self.k.view(sizes)[:, -32:], self.s.view(sizes)[:, -32:]), dim=-1)
        return tail.reshape(-1, 2 * self.shape.dim)

    def index_copy(self):
        self.flat.index_copy_(0, self.slots, self.packed)

    def eager(self):
        self.out.zero_()
        self.pool()
        self.flat.index_copy_(0, self.slots, self.pack())
        return self.out


def profile(work, warmup, repeats, flush_bytes):
    flush = torch.empty(flush_bytes // 4, dtype=torch.float32, device="npu") if flush_bytes else None
    scratch = torch.empty(32, dtype=torch.int32, device="npu")
    events = []

    def listener(*, src, cache_hit, metadata, **kwargs):
        events.append(
            dict(
                kernel=src.name,
                cache_hit=cache_hit,
                iteration=i,
                phase=phase,
                constants=str(src.constants),
                key=metadata.get("hash"),
            )
        )

    if triton.knobs.compilation.listener is not None:
        raise RuntimeError("Run the collector without other Triton compilation listeners")
    triton.knobs.compilation.listener = listener
    try:
        for phase, fn in [("candidate", work.candidate)] + [(n, getattr(work, n)) for n in work.shape.references]:
            for i in range(warmup + repeats):
                # Like the suite, flush outside the measured kernels, never between K2 and K3.
                if flush is not None:
                    flush.fill_(i + 1)
                torch.npu.synchronize()
                if phase != "candidate":
                    _torch_boundary[(1,)](scratch)
                fn()
                if phase != "candidate":
                    _torch_boundary[(1,)](scratch)
                torch.npu.synchronize()
    finally:
        triton.knobs.compilation.listener = None
    return dict(flush_bytes=flush_bytes, jit=events)


def wall(work, warmup, repeats):
    # Separate unprofiled process. Alternate the order of synchronized single calls.
    times = {"candidate": [], "eager": []}
    for i in range(warmup + repeats):
        for name in reversed(times) if i % 2 else times:
            fn = getattr(work, name)
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            fn()
            torch.npu.synchronize()
            times[name].append((time.perf_counter_ns() - start) / 1000)
    return dict(wall_us=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("profile", "wall"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("label", choices=SHAPES)
    parser.add_argument("device", type=int)
    parser.add_argument("warmup", type=int)
    parser.add_argument("repeats", type=int)
    parser.add_argument("provider", choices=("mojo", "upstream"))
    parser.add_argument("--flush-bytes", type=int, help="profiler policy from the suite JSON")
    args = parser.parse_args()
    check_counts(args.warmup, args.repeats)

    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    props = torch.npu.get_device_properties(args.device)
    if detect_target().arch_key != "npu.a5" or not str(props.name).replace(" ", "").startswith("Ascend950"):
        raise RuntimeError(f"Expected Ascend 950, found {props.name}")
    cores = getattr(props, "vector_core_num", None) or props.multi_processor_count
    work = Workload(SHAPES[args.label], cores, args.provider)
    if args.phase == "profile":
        l2 = getattr(props, "L2_cache_size", None)
        default = 4 * int(l2) if l2 and l2 > 0 else 768 * 1024**2
        if args.flush_bytes not in (None, 0, default):
            raise ValueError("Suite flush size differs from the local device policy")
        data = profile(work, args.warmup, args.repeats, default if args.flush_bytes is None else args.flush_bytes)
    else:
        data = wall(work, args.warmup, args.repeats)
    data.update(
        label=args.label,
        provider=args.provider,
        device_index=args.device,
        device_name=str(props.name),
        cores=cores,
        warmup=args.warmup,
        repeats=args.repeats,
        host=socket.gethostname(),
        kernel_sha256=work.digest,
        torch=torch.__version__,
        triton=triton.__version__,
    )
    (args.directory / f"{args.phase}.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
