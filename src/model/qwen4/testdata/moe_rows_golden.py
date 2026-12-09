"""Prints the mlx-lm reference digests for moe.zig's multi-row test.

Run with mlx 0.32.5 and mlx-lm 9e1accb on the GPU whose routes the test
checks:
    python -I moe_rows_golden.py

Draws the router (bf16 [256, 2048]) and the q4 block as moe_golden.py does,
from the splitmix64 stream that test_inputs.zig also draws, then per row
count x [rows, 2048], and runs one SparseMoeBlock call over the rows, as
mlx-lm's prefill makes it. Prints the sha256 of y (bf16 [rows, 2048]).
"""

import hashlib
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen4_exp.layers import SparseMoeBlock

D, INTER, EXPERTS, TOP_K = 2048, 512, 256, 8
# The router GEMM's tiles and splits change at 16, 17, 33 and 40 rows; the
# shared expert's projections at 3, 9, 17 and 18; mlx-lm sorts the slots by
# expert from 8 rows; 127 is the last count before gather_qmm_rhs, which
# 128, 129 and 520 take.
COUNTS = [2, 3, 8, 13, 19, 40, 127, 128, 129, 520]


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
    rng = Stream(0x4D4F4552)
    router = rng.bf16(EXPERTS * D, 118, 4).reshape(EXPERTS, D)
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

    mx.eval(block.parameters())
    for rows in COUNTS:
        x = rng.bf16(rows * D, 125, 4).reshape(1, rows, D)
        y = block(x)
        mx.eval(y)
        digest = hashlib.sha256(np.array(y.reshape(-1).view(mx.uint16)).tobytes()).hexdigest()
        print(f'.{{ {rows}, "{digest}" }},')


if __name__ == "__main__":
    main()
