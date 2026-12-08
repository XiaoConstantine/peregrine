"""Writes ple-mlx.bin, the mlx-lm reference for src/model/qwen4/ple.zig.

Run with mlx 0.32.5 and mlx-lm 9e1accb:
    python -I ple_golden.py ple-mlx.bin

Inputs come from the splitmix64 stream that ple.zig's test also draws (see
test_inputs.zig). The PLE layer keeps the real n-gram hash and table sizes,
but each of its 16 tables is a q4 table of 64 random rows that row r reads as
r % 64, so the 11.5 GB of real tables are not needed. From a random conv
state and the history (1000, 248043) it decodes the largest token, EOS, then
5, and adds each output to a random hyper state, as DecoderLayer does.
Stored: per token, the 16 rows the hash picks (uint32) and the hyper state
after the PLE (bfloat16 [8192]); then the conv state (bfloat16 [9, 8192]). Two channels' conv taps hold planted
cancellations (see ple.zig's test).
"""

import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen4_exp.layers import PLELayer

D, WIDTH, HEADS, R, EOS, VOCAB = 2048, 8192, 16, 64, 248044, 248320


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


class Table:
    """A q4 embedding of R rows that row r reads as r % R; records the rows."""

    def __init__(self, rng):
        self.w = rng.words(R * 16).reshape(R, 16)
        self.s = rng.bf16(R * 2, 120, 1, False).reshape(R, 2)
        self.b = rng.bf16(R * 2, 123, 1, True).reshape(R, 2)
        self.rows = []

    def __call__(self, rows):
        self.rows.append(rows)
        i = rows % R
        # QuantizedEmbedding.__call__ on the remapped rows.
        return mx.dequantize(self.w[i], scales=self.s[i], biases=self.b[i], group_size=64, bits=4)


def main(path):
    rng = Stream(0x504C45)
    xs = rng.bf16(3 * WIDTH, 125, 4).reshape(3, 1, 1, WIDTH)

    args = SimpleNamespace(
        hidden_size=D,
        hc_count=4,
        ple_embed_dim=D,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=10_000_000,
        ple_conv_kernel_size=4,
        rms_norm_eps=1e-6,
        eos_token_id=[EOS],
        vocab_size=VOCAB,
        seed=1234,
    )
    ple = PLELayer(args, ple_layer_index=0)
    nn.quantize(ple, group_size=64, bits=4, class_predicate=lambda _, m: isinstance(m, nn.Linear))
    for layer in (ple.key_proj, ple.value_proj):
        w = rng.words(layer.weight.size).reshape(layer.weight.shape)
        s = rng.bf16(layer.scales.size, 120, 1, False).reshape(layer.scales.shape)
        b = rng.bf16(layer.biases.size, 123, 1, True).reshape(layer.biases.shape)
        layer.weight, layer.scales, layer.biases = w, s, b
    ple.norm_key.weight = rng.bf16(WIDTH, 126, 2, False)
    ple.norm_query.weight = rng.bf16(WIDTH, 126, 2, False)
    ple.norm_conv.weight = rng.bf16(WIDTH, 126, 2, False)
    ple.conv1d.weight = rng.bf16(WIDTH * 4, 123, 4).reshape(WIDTH, 4, 1)
    tables = [Table(rng) for _ in range(HEADS)]
    ple.ple_embedding.ngram_embedding = tables
    ple.eval()

    cache = ArraysCache(4)
    state = np.array(rng.bf16(9 * WIDTH, 125, 4).view(mx.uint16)).reshape(9, WIDTH)
    # The first token's conv taps 0-2 in channels 0 and 1 read 2^30, -2^30
    # and 1 in two orders, with weights 1: only some f32 summation orders
    # keep the 1.
    conv_w = np.array(ple.conv1d.weight.view(mx.uint16))
    for c, taps in enumerate([[0x4E80, 0xCE80, 0x3F80], [0x4E80, 0x3F80, 0xCE80]]):
        state[[0, 3, 6], c] = taps
        conv_w[c, :3, 0] = 0x3F80
    ple.conv1d.weight = mx.array(conv_w).view(mx.bfloat16)
    cache[2] = mx.array(state).view(mx.bfloat16).reshape(1, 9, WIDTH)
    cache[3] = mx.array([[1000, EOS - 1]], dtype=mx.int32) ^ EOS
    with open(path, "wb") as f:
        for t, token in enumerate([VOCAB - 1, EOS, 5]):
            h = xs[t]
            h = h + ple(h, mx.array([[token]], dtype=mx.int32), cache)
            mx.eval(h, cache[2], cache[3])
            rows = np.array([int(np.array(tb.rows[t]).reshape(-1)[0]) for tb in tables], dtype=np.uint32)
            f.write(rows.tobytes())
            f.write(np.array(h.reshape(-1).view(mx.uint16)).tobytes())
        f.write(np.array(cache[2].reshape(-1).view(mx.uint16)).tobytes())


if __name__ == "__main__":
    main(sys.argv[1])
