"""Writes ple-gate-mlx.bin, the mlx-lm reference for ple.zig's gate test.

Run with mlx 0.32.5 and mlx-lm 9e1accb:
    python -I ple_gate_golden.py ple-gate-mlx.bin

PLELayer's gate (mlx_lm/models/qwen4_exp/layers.py, PLELayer.__call__) on
key and query [4 streams, 2048] whose mirrored halves cancel, so the dot
product is set by MLX's BF16 summation order. The lines below are the
layer's own, with value 1. Stored: sigmoid(gate) per trial and stream
(bfloat16 [64, 4]).
"""

import math
import sys

import mlx.core as mx
import numpy as np

D, TRIALS = 2048, 64


def stream_bf16(state, n):
    i = np.arange(1, n + 1, dtype=np.uint64)
    z = np.uint64(state[0]) + i * np.uint64(0x9E3779B97F4A7C15)
    state[0] = (state[0] + n * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    r = z ^ (z >> np.uint64(31))
    exp = np.uint64(125) + (r >> np.uint64(32)) % np.uint64(4)
    bits = ((r >> np.uint64(63)) << np.uint64(15)) | (exp << np.uint64(7)) | (r & np.uint64(0x7F))
    return bits.astype(np.uint16)


def main(path):
    state = [0x47415445]
    value = mx.ones((1, 1, D), dtype=mx.bfloat16)
    with open(path, "wb") as f:
        for t in range(TRIALS):
            k = stream_bf16(state, 4 * D).reshape(4, D)
            q = stream_bf16(state, 4 * D).reshape(4, D)
            m = 1024 if t % 2 == 0 else 896
            k[:, D - m :] = (k[:, :m] ^ 0x8000)[:, ::-1]
            q[:, D - m :] = q[:, :m][:, ::-1]
            key = mx.array(k).view(mx.bfloat16).reshape(1, 1, 4, D)
            query = mx.array(q).view(mx.bfloat16).reshape(1, 1, 4, D)
            gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(D)
            gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
            gated = mx.sigmoid(gate) * value[..., None, :]
            f.write(np.array(gated[0, 0, :, 0].view(mx.uint16)).tobytes())


if __name__ == "__main__":
    main(sys.argv[1])
