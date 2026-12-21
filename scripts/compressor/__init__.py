"""A5 profiling tools for compressor_from_projected, independent of runtime dispatch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    requests: int
    used: int
    dim: int

    @property
    def tokens(self):
        return self.requests * self.used

    def io_bytes(self, residual=0):
        if residual not in (0, 1):
            raise ValueError("residual must be 0 or 1")
        k2 = 10 * self.tokens * self.dim + 8 * self.dim * self.requests * residual
        k3 = 8 * self.dim * self.requests * min(self.used, 32)
        return k2, k3

    @property
    def limits(self):
        k2, k3 = self.io_bytes()
        pool_mbu = 0.50 if self.used % 2 else 0.60
        return pool_mbu if k2 >= 16_000_000 else None, 0.60 if k3 >= 16_000_000 else None

    @property
    def references(self):
        return [name for name, line in zip(("pool", "index_copy"), self.limits) if line is None]


# Kept importable without pytest, torch or an accelerator on the analysis host.
SHAPES = {
    "8x8-decode": Shape(8, 8, 128),
    "32x16-decode": Shape(32, 16, 128),
    "8x1024-prefill": Shape(8, 1024, 512),
    "32x512-prefill": Shape(32, 512, 512),
    "8x8192-prefill": Shape(8, 8192, 512),
    "256x128-requests": Shape(256, 128, 512),
    "512x128-narrow": Shape(512, 128, 128),
    "64x63-tail": Shape(64, 63, 512),
}


def check_counts(warmup, repeats):
    if type(warmup) is not int or type(repeats) is not int or warmup < 2 or repeats < 5:
        raise ValueError("Need >= 2 warmup and >= 5 measured calls")
