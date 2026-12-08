"""Prints the mlx-lm reference digests for linear.zig's multi-row test.

Run with mlx 0.32.5 on the GPU whose routes the test checks:
    python -I linear_rows_golden.py

Draws from the splitmix64 stream that the test also draws: per shape, a q4
weight [n, k] (words, scales, biases), then x [max rows, k]. For each row
count m, prints the sha256 of mx.quantized_matmul(x[:m], ...) as BF16 bytes.
Then one shape from its own stream under each FAMILIES name, set as
MLX_METAL_GPU_ARCH in a child process: the families route it differently.
"""

import hashlib
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np

M64 = (1 << 64) - 1
# (n, k, row counts): each count sits on one side of a route boundary.
SHAPES = [
    (8192, 2048, [2, 3, 8, 9, 16, 17, 40]),
    (32, 2048, [17, 18]),
    # 33 rows: split-K with a second 32-row tile.
    (260, 8192, [9, 10, 33]),
    (8192, 256, [9, 10]),
]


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

    def words(self, n):
        return mx.array(np.array([self.next() & 0xFFFFFFFF for _ in range(n)], np.uint32))


# g13s takes qmv for 6 rows of this shape, g14g split-K qmm.
FAMILIES = ["applegpu_g13s", "applegpu_g14g"]
FAMILY_SHAPE = (260, 8192, 6)


def digest(y):
    mx.eval(y)
    return hashlib.sha256(np.array(y.view(mx.uint16)).tobytes()).hexdigest()


def q4(rng, n, k):
    w = rng.words(n * k // 8).reshape(n, k // 8)
    s = rng.bf16(n * k // 64, exp_base=120, exp_span=1, negative=False).reshape(n, -1)
    b = rng.bf16(n * k // 64, exp_base=123, exp_span=1, negative=True).reshape(n, -1)
    return w, s, b


def family_case():
    n, k, m = FAMILY_SHAPE
    rng = Stream(0x46414D)
    w, s, b = q4(rng, n, k)
    x = rng.bf16(m * k, exp_base=125, exp_span=4).reshape(m, k)
    print(digest(mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4)))


def main():
    assert mx.__version__ == "0.32.5", mx.__version__
    print(f"// mlx {mx.__version__}, {mx.device_info().get('architecture')}")
    rng = Stream(0x524F5753)
    for n, k, counts in SHAPES:
        w, s, b = q4(rng, n, k)
        x = rng.bf16(max(counts) * k, exp_base=125, exp_span=4).reshape(-1, k)
        for m in counts:
            y = mx.quantized_matmul(x[:m], w, s, b, transpose=True, group_size=64, bits=4)
            print(f".{{ {n}, {k}, {m}, \"{digest(y)}\" }},")
    for family in FAMILIES:
        env = {**os.environ, "MLX_METAL_GPU_ARCH": family}
        out = subprocess.run([sys.executable, "-I", __file__, "--family"], env=env, check=True,
                             capture_output=True, text=True).stdout.strip()
        print(f".{{ \"{family}\", \"{out}\" }},")


if __name__ == "__main__":
    family_case() if "--family" in sys.argv else main()
