"""Prints the mlx-lm reference digests for ple.zig's multi-row test.

Run with mlx 0.32.5 and mlx-lm 9e1accb on the GPU whose routes the test
checks:
    python -I ple_rows_golden.py

Draws the layer as ple_golden.py does (without its decode inputs; its tables
are 64 random q4 rows that row r reads as r % 64), from the splitmix64
stream that test_inputs.zig also draws. Then, per case, the hyper states
[rows, 8192] and, for a case with a prefix, a conv state; the tokens are
fixed. One PLE call over the tokens, added to the hyper states as
DecoderLayer does. Prints the sha256 of the rows the hash picks (uint32
[16, rows]), the hyper states after the PLE (bf16 [rows, 8192]) and the conv
state (bf16 [9, 8192]).
"""

import hashlib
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


# (rows, prefix): MLX sums the gate's dot products with row_reduce_looped
# below 8 tokens and row_reduce_simple from 8; 13 and 19 sit inside routes
# (the release prompts prefill 4, 14 and 20 rows). Without a prefix the layer starts as a prompt does: zero conv
# state and EOS history. With one: a random conv state and history
# (1000, EOS - 1).
CASES = [(2, False), (7, False), (8, False), (13, False), (19, True), (64, True)]


def tokens(rows):
    """Fixed ids; token 3 is EOS, so later trigrams read past it."""
    ids = [(i * 7919 + 13) % VOCAB for i in range(rows)]
    if rows > 3:
        ids[3] = EOS
    return ids


def main():
    assert mx.__version__ == "0.32.5", mx.__version__
    print(f"// mlx {mx.__version__}, {mx.device_info().get('architecture')}")
    rng = Stream(0x504C4552)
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

    for rows, prefix in CASES:
        h = rng.bf16(rows * WIDTH, 125, 4).reshape(1, rows, WIDTH)
        cache = ArraysCache(4)
        if prefix:
            cache[2] = rng.bf16(9 * WIDTH, 125, 4).reshape(1, 9, WIDTH)
            cache[3] = mx.array([[1000, EOS - 1]], dtype=mx.int32) ^ EOS
        for tb in tables:
            tb.rows.clear()
        h = h + ple(h, mx.array([tokens(rows)], dtype=mx.int32), cache)
        mx.eval(h, cache[2], cache[3])
        digest = hashlib.sha256()
        for tb in tables:
            digest.update(np.array(tb.rows[0]).reshape(-1).astype(np.uint32).tobytes())
        digest.update(np.array(h.reshape(-1).view(mx.uint16)).tobytes())
        digest.update(np.array(cache[2].reshape(-1).view(mx.uint16)).tobytes())
        print(f'.{{ {rows}, {str(prefix).lower()}, "{digest.hexdigest()}" }},')


if __name__ == "__main__":
    main()
