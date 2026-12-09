"""Prints the mlx-lm reference digests for hyper.zig's multi-row test.

Run with mlx 0.32.5 and mlx-lm 9e1accb on the GPU whose routes the test
checks:
    python -I hyper_rows_golden.py

Draws from the splitmix64 stream that test_inputs.zig also draws: the norm
weight [8192], the down [260, 8192] and up [8192, 256] q4 projections, then
per row count the hyper states [rows, 8192] and block outputs [rows, 2048].
One GatedResidual call and one _inject over the rows, as mlx-lm's prefill
makes them. Prints the sha256 of mixed (bf16 [rows, 2048]), inject (bf16
[rows, 4]) and the hyper states after the inject (bf16 [rows, 8192]).
"""

import hashlib
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen4_exp.layers import GatedResidual, _inject

HC, D, RANK = 4, 2048, 256
# Both projections take qmv up to 9 rows and split-K from 10; 13 and 19 sit
# inside routes (the release prompts prefill 4, 14 and 20 rows, which the
# end-to-end gate covers).
COUNTS = [2, 9, 10, 13, 19, 64, 128]


class Stream:
    """test_inputs.zig's Stream: the n-th draw mixes seed + n * gamma."""

    def __init__(self, seed):
        self.s = seed

    def raw(self, n):
        i = np.arange(1, n + 1, dtype=np.uint64)
        z = np.uint64(self.s) + i * np.uint64(0x9E3779B97F4A7C15)
        self.s = (self.s + n * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

    def bf16(self, n, exp_base, exp_span, negative=None):
        r = self.raw(n)
        sign = r >> np.uint64(63) if negative is None else np.uint64(int(negative))
        exp = np.uint64(exp_base) + (r >> np.uint64(32)) % np.uint64(exp_span)
        bits = (sign << np.uint64(15)) | (exp << np.uint64(7)) | (r & np.uint64(0x7F))
        return mx.array(bits.astype(np.uint16)).view(mx.bfloat16)

    def words(self, n):
        return mx.array((self.raw(n) & np.uint64(0xFFFFFFFF)).astype(np.uint32))


def main():
    assert mx.__version__ == "0.32.5", mx.__version__
    print(f"// mlx {mx.__version__}, {mx.device_info().get('architecture')}")
    rng = Stream(0x48595045)
    args = SimpleNamespace(hc_count=HC, hidden_size=D, hc_lowrank=RANK, rms_norm_eps=1e-6)
    gr = GatedResidual(args)
    nn.quantize(gr, group_size=64, bits=4)
    gr.hc_norm.weight = rng.bf16(HC * D, 126, 2, False)
    for layer in (gr.input_mix_weight_down, gr.input_mix_weight_up):
        w = rng.words(layer.weight.size).reshape(layer.weight.shape)
        s = rng.bf16(layer.scales.size, 120, 1, False).reshape(layer.scales.shape)
        b = rng.bf16(layer.biases.size, 123, 1, True).reshape(layer.biases.shape)
        layer.weight, layer.scales, layer.biases = w, s, b
    for rows in COUNTS:
        h = rng.bf16(rows * HC * D, 125, 4).reshape(1, rows, HC * D)
        y = rng.bf16(rows * D, 125, 4).reshape(1, rows, D)
        mixed, inject = gr(h)
        after = _inject(h, y, inject)
        mx.eval(mixed, inject, after)
        digest = hashlib.sha256()
        for a in (mixed, inject, after):
            digest.update(np.array(a.reshape(-1).view(mx.uint16)).tobytes())
        print(f'.{{ {rows}, "{digest.hexdigest()}" }},')


if __name__ == "__main__":
    main()
