"""Writes hyper-mlx.bin, the mlx-lm reference for src/model/qwen4/hyper.zig.

Run with mlx 0.32.5 and mlx-lm 9e1accb:
    python -I hyper_golden.py hyper-mlx.bin

The inputs come from the splitmix64 stream that hyper.zig's test also draws,
so only the outputs are stored: mixed [2048], inject [4], and the hyper
state after the inject write-back [8192], all BF16.
"""

import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen4_exp.layers import GatedResidual, _inject

M64 = (1 << 64) - 1
HC, D, RANK = 4, 2048, 256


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


def q4(rng, out_dim, in_dim):
    w = rng.words(out_dim * in_dim // 8).reshape(out_dim, in_dim // 8)
    s = rng.bf16(out_dim * in_dim // 64, exp_base=120, exp_span=1, negative=False)
    b = rng.bf16(out_dim * in_dim // 64, exp_base=123, exp_span=1, negative=True)
    return w, s.reshape(out_dim, -1), b.reshape(out_dim, -1)


def main(path):
    rng = Stream(0x5157454E34)
    hyper = rng.bf16(HC * D, exp_base=125, exp_span=4)
    # Stream 1 scaled by 2^-10: its mean square is near eps, so eps counts.
    bits = np.array(hyper.view(mx.uint16))
    bits[D : 2 * D] -= 10 << 7
    hyper = mx.array(bits).view(mx.bfloat16)
    norm = rng.bf16(HC * D, exp_base=126, exp_span=2, negative=False)
    down = q4(rng, RANK + HC, HC * D)
    up = q4(rng, HC * D, RANK)
    y = rng.bf16(D, exp_base=125, exp_span=4)

    args = SimpleNamespace(hc_count=HC, hidden_size=D, hc_lowrank=RANK, rms_norm_eps=1e-6)
    gr = GatedResidual(args)
    nn.quantize(gr, group_size=64, bits=4)
    gr.hc_norm.weight = norm
    for layer, (w, s, b) in ((gr.input_mix_weight_down, down), (gr.input_mix_weight_up, up)):
        layer.weight, layer.scales, layer.biases = w, s, b

    h = hyper.reshape(1, 1, -1)
    mixed, inject = gr(h)
    after = _inject(h, y.reshape(1, 1, -1), inject)
    outs = [mixed, inject, after]
    mx.eval(outs)
    with open(path, "wb") as f:
        for a in outs:
            f.write(np.array(a.reshape(-1).view(mx.uint16)).tobytes())


if __name__ == "__main__":
    main(sys.argv[1])
