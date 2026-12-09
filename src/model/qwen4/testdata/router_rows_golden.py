"""Prints the mlx-lm reference digests for moe.zig's multi-row router test.

Run with mlx 0.32.5 on the GPU whose routes the test checks:
    python -I router_rows_golden.py

Draws from the splitmix64 stream that the test also draws: the BF16 router
weight [256, 2048], then x [max rows, 2048]. For each row count m, prints the
sha256 of SparseMoeBlock's `gate(x[:m].astype(float32))` as f32 bytes.
"""

import hashlib

import mlx.core as mx
import mlx.nn as nn
import numpy as np

M64 = (1 << 64) - 1
EXPERTS, HIDDEN = 256, 2048
# 16-row tiles up to 39 rows (aligned at 16 and 32), 32-row tiles from 40,
# the split count halving past 32, 96 and 160 rows (8, 4, 2 parts), and the
# regular GEMM past 1024 rows, its 64-row tiles aligned or not.
COUNTS = [2, 16, 17, 32, 33, 40, 64, 97, 161, 1024, 1025, 1088, 2048]


class Stream:
    def __init__(self, seed):
        self.s = seed

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def bf16(self, n, *, exp_base, exp_span, negative=None):
        out = np.empty(n, np.uint16)
        for i in range(n):
            r = self.next()
            sign = (r >> 63) if negative is None else int(negative)
            exp = exp_base + ((r >> 32) % exp_span)
            out[i] = (sign << 15) | (exp << 7) | (r & 0x7F)
        return mx.array(out).view(mx.bfloat16)


def main():
    assert mx.__version__ == "0.32.5", mx.__version__
    print(f"// mlx {mx.__version__}, {mx.device_info().get('architecture')}")
    rng = Stream(0x524F5554)
    gate = nn.Linear(HIDDEN, EXPERTS, bias=False)
    gate.weight = rng.bf16(EXPERTS * HIDDEN, exp_base=118, exp_span=4).reshape(EXPERTS, HIDDEN)
    x = rng.bf16(max(COUNTS) * HIDDEN, exp_base=125, exp_span=4).reshape(-1, HIDDEN)
    for m in COUNTS:
        y = gate(x[:m].astype(mx.float32))
        mx.eval(y)
        print(f".{{ {m}, \"{hashlib.sha256(np.array(y.view(mx.uint32)).tobytes()).hexdigest()}\" }},")


if __name__ == "__main__":
    main()
