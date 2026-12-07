"""Writes attention-mlx.bin, the mlx-lm reference for src/model/qwen4/attention.zig.

Run with mlx 0.32.5 and mlx-lm 9e1accb:
    python -I attention_golden.py attention-mlx.bin
    python -I attention_golden.py attention-mlx-s.bin applegpu_g15s
    python -I attention_golden.py attention-mlx-d.bin applegpu_g15d
    python -I attention_golden.py attention-mlx-sparse.bin sparse
    python -I attention_golden.py attention-mlx-sparse-s.bin applegpu_g15s sparse

MLX's decode attention kernel depends on the GPU architecture. Without an
architecture argument the golden must come from the single-pass sdpa_vector
route at up to 2048 keys, which was checked against MLX's route on
"air64_v27" only, so the script refuses other devices. With one, MLX takes
that architecture's route (via MLX_METAL_GPU_ARCH) at 1023-1025 keys: on 's'
(Max) and 'd' (Ultra) GPUs, sdpa_vector, then sdpa_vector_2pass. With
"sparse", the caches hold 2079 tokens of 2084 and the three tokens take the
indexer's sparse path: 520 complete blocks, 512 of them read.

Inputs come from the splitmix64 stream that attention.zig's test also draws
(see test_inputs.zig). The layer starts from random caches holding 2045
tokens (1022 with an architecture argument, 2079 with "sparse") and decodes three, as mlx-lm's generate does after model.eval(). Stored: each
token's output (bfloat16 [3, 2048]), then the cache rows the three tokens
wrote: keys and values [2, 3, 256], indexer raw keys and block keys [3, 128].
"""

import os
import sys
from types import SimpleNamespace

# MLX reads its architecture override once, when it opens the device.
SPARSE = "sparse" in sys.argv[2:]
ARCH = next((a for a in sys.argv[2:] if a != "sparse"), None)
if ARCH not in (None, "applegpu_g15s", "applegpu_g15d"):
    sys.exit(f"architecture {ARCH!r}: only applegpu_g15s and applegpu_g15d have two-pass goldens")
if os.environ.get("MLX_SDPA_BLOCKS"):
    sys.exit("MLX_SDPA_BLOCKS overrides MLX's block policy; unset it")
if ARCH:
    os.environ["MLX_METAL_GPU_ARCH"] = ARCH

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen4_exp.layers import Attention

# Devices where MLX was seen to run sdpa_vector up to 2048 keys.
VERIFIED_ARCHS = ("air64_v27",)
D, H, KVH, HD, IH, ID, STEPS = 2048, 16, 2, 256, 4, 128, 3
PREFIX, CAP = (2079, 2084) if SPARSE else (1022 if ARCH else 2045, 2048)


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


def main(path):
    arch = mx.device_info()["architecture"]
    if ARCH and arch != ARCH:
        sys.exit(f"architecture {arch!r}: MLX did not take the override {ARCH!r}")
    if not ARCH and (os.environ.get("MLX_METAL_GPU_ARCH") or arch not in VERIFIED_ARCHS):
        sys.exit(f"architecture {arch!r}: the golden needs a verified sdpa_vector device {VERIFIED_ARCHS} and no MLX_METAL_GPU_ARCH")
    print("architecture", arch)
    rng = Stream(0x515341)
    xs = rng.bf16(STEPS * D, 125, 4).reshape(STEPS, 1, 1, D)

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
    # Query head 0, KV head 0 and the indexer key: mean squares near eps.
    scale_rows(attn.q_proj, 0, HD)
    scale_rows(attn.k_proj, 0, HD)
    scale_rows(attn.indexer.index_qk_proj, IH * ID, ID)
    attn.eval()

    kv, idx = KVCache(), KVCache()
    kv.keys = rng.bf16(KVH * CAP * HD, 125, 4).reshape(1, KVH, CAP, HD)
    kv.values = rng.bf16(KVH * CAP * HD, 125, 4).reshape(1, KVH, CAP, HD)
    # Raw keys over 40 binades: the f32 sum of a block's 4 rounds, so its
    # order counts.
    idx.keys = rng.bf16(CAP * ID, 105, 40).reshape(1, 1, CAP, ID)
    idx.values = rng.bf16(CAP * ID, 125, 4).reshape(1, 1, CAP, ID)
    # Column 100 of the three raw keys before the prefix cancels in f32:
    # only MLX's summation order keeps the 1 in the first pooled block.
    bits = np.array(idx.keys.view(mx.uint16))
    bits[0, 0, PREFIX - 3 : PREFIX, 100] = [0x5380, 0xD380, 0x3F80]  # 2^40, -2^40, 1
    idx.keys = mx.array(bits).view(mx.bfloat16)
    kv.offset = idx.offset = PREFIX
    with open(path, "wb") as f:
        for t in range(STEPS):
            y = attn(xs[t], None, [kv, idx])
            mx.eval(y, kv.keys, kv.values, idx.keys, idx.values)
            f.write(np.array(y.reshape(-1).view(mx.uint16)).tobytes())
        rows = slice(PREFIX, PREFIX + STEPS)
        for a in (kv.keys[0, :, rows], kv.values[0, :, rows], idx.keys[0, 0, rows], idx.values[0, 0, rows]):
            f.write(np.array(a.view(mx.uint16)).tobytes())


if __name__ == "__main__":
    main(sys.argv[1])
