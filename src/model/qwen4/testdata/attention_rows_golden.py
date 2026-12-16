"""Prints the mlx-lm reference digests for attention.zig's multi-row test.

Run with mlx 0.32.5 and mlx-lm 9e1accb on the GPU whose routes the test
checks:
    python -I attention_rows_golden.py

Draws the layer as attention_golden.py does, from the splitmix64 stream that
test_inputs.zig also draws. Then, per case, x [rows, 2048] and, when the case
has a prefix, random caches of `cap` rows holding `prefix` tokens. One
Attention call over the rows with mask "causal", as mlx-lm's prefill makes
it. Prints the sha256 of y (bf16 [rows, 2048]), then the cache rows the call
wrote: keys and values [2, rows, 256], indexer raw keys and block keys
[rows, 128].
"""

import hashlib
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import KVCache
from mlx_lm.kernels import sparse_attention
from mlx_lm.models.qwen4_exp import layers
from mlx_lm.models.qwen4_exp.layers import Attention

D, H, KVH, HD, IH, ID, CAP = 2048, 16, 2, 256, 4, 128, 256
# (prefix, rows): sdpa_vector with do_causal up to 4 rows, the unfused path
# from 5; 4, 14 and 20 are the golden prompts' prefills; 64 and 128 align the
# GEMM tiles; prefixes move the causal diagonal; 120 + 9 is 129 keys, past
# one softmax SIMD group; 2047 is the last unfused count at position 0, and
# 2048 takes the fused full kernel. Past 2048 keys the indexer selects and
# the fused sparse kernel attends: 2049 keys; 2060, whose first rows see 510
# complete blocks of the 512 picked and whose zero scores tie at the cutoff;
# 3064 keys over 64 rows; a 2048-row chunk after a full one.
CASES = [(0, 2), (0, 4), (0, 5), (0, 14), (0, 20), (0, 64), (0, 65), (0, 128), (50, 3), (100, 20), (120, 9), (0, 2047), (0, 2048)]
CASES = [(p, r, CAP) for p, r in CASES] + [(2047, 2, 2304), (2040, 20, 2304), (3000, 64, 3328), (2048, 2048, 4096)]
# Split the raw key writes at 4096 with a partial block on either side.
CASES += [(4093, 16, 4352), (4095, 2048, 6144)]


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


def scale_rows(layer, first, rows):
    """Scales and biases of rows [first, first + rows) times 2^-12."""
    for name in ("scales", "biases"):
        bits = np.array(getattr(layer, name).view(mx.uint16))
        bits[first : first + rows] -= 12 << 7
        setattr(layer, name, mx.array(bits).view(mx.bfloat16))


def main():
    assert mx.__version__ == "0.32.5", mx.__version__
    print(f"// mlx {mx.__version__}, {mx.device_info().get('architecture')}")
    rng = Stream(0x515341)
    args = SimpleNamespace(
        num_attention_heads=H,
        num_key_value_heads=KVH,
        head_dim=HD,
        hidden_size=D,
        rms_norm_eps=1e-6,
        partial_rotary_factor=0.25,
        rope_theta=1e7,
        mrope_section=[11, 11, 10],
        indexer_n_heads=IH,
        indexer_head_dim=ID,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        indexer_kv_heads=1,
        sparse_attention=True,
        sparse_prefill_min_context=32768,
        sparse_prefill_fused=True,
    )
    attn = Attention(args)
    nn.quantize(attn, group_size=64, bits=4)
    for layer in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, attn.indexer.index_qk_proj):
        w = rng.words(layer.weight.size).reshape(layer.weight.shape)
        s = rng.bf16(layer.scales.size, 120, 1, False).reshape(layer.scales.shape)
        b = rng.bf16(layer.biases.size, 123, 1, True).reshape(layer.biases.shape)
        layer.weight, layer.scales, layer.biases = w, s, b
    attn.q_norm.weight = rng.bf16(HD, 126, 2, False)
    attn.k_norm.weight = rng.bf16(HD, 126, 2, False)
    attn.indexer.q_layernorm.weight = rng.bf16(ID, 126, 2, False)
    attn.indexer.k_layernorm.weight = rng.bf16(ID, 126, 2, False)
    scale_rows(attn.q_proj, 0, HD)
    scale_rows(attn.k_proj, 0, HD)
    scale_rows(attn.indexer.index_qk_proj, IH * ID, ID)
    attn.eval()

    # Past the budget the fused sparse kernel must run, not the masked path.
    fused = []
    indexed = sparse_attention.indexed_attention
    layers.sparse_attention.indexed_attention = lambda *a, **k: fused.append(indexed(*a, **k)) or fused[-1]
    for prefix, rows, cap in CASES:
        x = rng.bf16(rows * D, 125, 4).reshape(1, rows, D)
        kv, idx = KVCache(), KVCache()
        if prefix:
            kv.keys = rng.bf16(KVH * cap * HD, 125, 4).reshape(1, KVH, cap, HD)
            kv.values = rng.bf16(KVH * cap * HD, 125, 4).reshape(1, KVH, cap, HD)
            idx.keys = rng.bf16(cap * ID, 105, 40).reshape(1, 1, cap, ID)
            idx.values = rng.bf16(cap * ID, 125, 4).reshape(1, 1, cap, ID)
            kv.offset = idx.offset = prefix
        fused.clear()
        y = attn(x, "causal", [kv, idx])  # create_attention_mask for rows > 1
        assert (len(fused) == 1 and fused[0] is not None) == (prefix + rows > 2048)
        mx.eval(y, kv.keys, kv.values, idx.keys, idx.values)
        new = slice(prefix, prefix + rows)
        h = hashlib.sha256(np.array(y.reshape(-1).view(mx.uint16)).tobytes())
        for a in (kv.keys[0, :, new], kv.values[0, :, new], idx.keys[0, 0, new], idx.values[0, 0, new]):
            h.update(np.array(a.view(mx.uint16)).tobytes())
        print(f'.{{ {prefix}, {rows}, {cap}, "{h.hexdigest()}" }},')


if __name__ == "__main__":
    main()
