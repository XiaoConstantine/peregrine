"""Writes gdn-mlx.bin, the mlx-lm reference for src/model/qwen4/gdn.zig.

Run with mlx 0.32.5 and mlx-lm 9e1accb:
    python -I gdn_golden.py gdn-mlx.bin

Inputs come from the splitmix64 stream that gdn.zig's test also draws (see
test_inputs.zig). The layer starts from random conv and recurrent states and
decodes three tokens, as mlx-lm's generate does after model.eval(). Stored:
each token's output (bfloat16 [3, 2048]), then value rows 0-7 of head 0 and
120-127 of head 31 of the final recurrent state (float32 [2, 8, 128]).
"""

import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen4_exp.layers import GatedDeltaNet

D, HEAD, KH, VH, STEPS = 2048, 128, 16, 32, 3
CONV = 2 * KH * HEAD + VH * HEAD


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


def main(path):
    rng = Stream(0x47444E)
    xs = rng.bf16(STEPS * D, 125, 4).reshape(STEPS, 1, 1, D)

    args = SimpleNamespace(
        linear_num_value_heads=VH,
        linear_num_key_heads=KH,
        linear_key_head_dim=HEAD,
        linear_value_head_dim=HEAD,
        linear_conv_kernel_dim=4,
        hidden_size=D,
        output_gate_type="sigmoid",
        rms_norm_eps=1e-6,
    )
    gdn = GatedDeltaNet(args)
    nn.quantize(gdn, group_size=64, bits=4)
    for layer in (gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a, gdn.out_proj):
        w = rng.words(layer.weight.size).reshape(layer.weight.shape)
        s = rng.bf16(layer.scales.size, 120, 1, False).reshape(layer.scales.shape)
        b = rng.bf16(layer.biases.size, 123, 1, True).reshape(layer.biases.shape)
        layer.weight, layer.scales, layer.biases = w, s, b
    # q, k and v head 0 take conv weights scaled by 2^-12: their mean squares
    # come near the norms' eps, so eps counts.
    w = np.array(rng.bf16(CONV * 4, 123, 4).view(mx.uint16)).reshape(CONV, 4)
    for c in (0, KH * HEAD, 2 * KH * HEAD):
        w[c : c + HEAD] -= 12 << 7
    gdn.conv1d.weight = mx.array(w).view(mx.bfloat16).reshape(CONV, 4, 1)
    gdn.A_log = rng.bf16(VH, 123, 3, True)
    gdn.dt_bias = rng.bf16(VH, 125, 3)
    gdn.norm.weight = rng.bf16(HEAD, 126, 2, False)
    gdn.eval()

    cache = ArraysCache(2)
    cache[0] = rng.bf16(3 * CONV, 125, 4).reshape(1, 3, CONV)
    cache[1] = rng.bf16(VH * HEAD * HEAD, 120, 4).astype(mx.float32).reshape(1, VH, HEAD, HEAD)
    with open(path, "wb") as f:
        for t in range(STEPS):
            y = gdn(xs[t], None, cache)
            mx.eval(y, cache.cache)
            f.write(np.array(y.reshape(-1).view(mx.uint16)).tobytes())
        state = cache[1][0]
        for rows in (state[0, :8], state[VH - 1, HEAD - 8 :]):
            f.write(np.array(rows.astype(mx.float32)).tobytes())
    print("qk eps", np.float32(1e-6 * (128**-0.5) ** 2).view(np.uint32),
          "k scale", np.array(mx.array(128**-0.5, mx.bfloat16).view(mx.uint16)))


if __name__ == "__main__":
    main(sys.argv[1])
