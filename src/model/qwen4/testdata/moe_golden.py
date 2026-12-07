"""Writes moe-mlx.bin, the mlx-lm reference for src/model/qwen4/moe.zig.

Run with mlx 0.32.5 and mlx-lm 9e1accb:
    python -I moe_golden.py moe-mlx.bin

Inputs come from the splitmix64 stream that moe.zig's test also draws (see
test_inputs.zig), at the real shapes. Stored: the top-8
expert ids (uint32, MLX's order), their softmax weights (float32) and the
block output (bfloat16 [2048]).
"""

import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen4_exp.layers import SparseMoeBlock

D, INTER, EXPERTS, TOP_K = 2048, 512, 256, 8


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
    rng = Stream(0x4D6F45)
    x = rng.bf16(D, 125, 4)
    router = rng.bf16(EXPERTS * D, 118, 4).reshape(EXPERTS, D)
    # Row 3 copies row 239, this seed's top expert: an exact tie, which MLX's
    # stable sort breaks toward the smaller id.
    bits = np.array(router.view(mx.uint16))
    bits[3] = bits[239]
    router = mx.array(bits).view(mx.bfloat16)

    args = SimpleNamespace(
        num_experts_per_tok=TOP_K,
        hidden_size=D,
        num_experts=EXPERTS,
        moe_intermediate_size=INTER,
        shared_expert_intermediate_size=INTER,
    )
    block = SparseMoeBlock(args)
    # As the 4bit-text checkpoint: everything q4 except the router.
    nn.quantize(
        block,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: p != "gate" and hasattr(m, "to_quantized"),
    )
    block.gate.weight = router
    for layer in (
        block.shared_expert.gate_proj,
        block.shared_expert.up_proj,
        block.shared_expert.down_proj,
        block.shared_expert_gate,
        block.switch_mlp.gate_proj,
        block.switch_mlp.up_proj,
        block.switch_mlp.down_proj,
    ):
        w = rng.words(layer.weight.size).reshape(layer.weight.shape)
        s = rng.bf16(layer.scales.size, 120, 1, False).reshape(layer.scales.shape)
        b = rng.bf16(layer.biases.size, 123, 1, True).reshape(layer.biases.shape)
        layer.weight, layer.scales, layer.biases = w, s, b

    h = x.reshape(1, 1, D)
    logits = block.gate(h.astype(mx.float32))
    idx = mx.argpartition(-logits, TOP_K - 1, axis=-1)[..., :TOP_K]
    weights = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    y = block(h)
    mx.eval(idx, weights, y)
    with open(path, "wb") as f:
        f.write(np.array(idx.astype(mx.uint32)).tobytes())
        f.write(np.array(weights.astype(mx.float32)).tobytes())
        f.write(np.array(y.reshape(-1).view(mx.uint16)).tobytes())
    print("experts", np.array(idx).reshape(-1), "weights", np.array(weights).reshape(-1))


if __name__ == "__main__":
    main(sys.argv[1])
