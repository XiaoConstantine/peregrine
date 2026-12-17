"""Build a 4-bit yev3-35b-a3b checkpoint in the mlx-community Qwen4-35B-A3B-4bit-text layout.

    python -I yev3_to_mlx4.py <stock mlx 4bit-text dir> <yev3 dir (non-expert shards)> <out dir>
    python -I yev3_to_mlx4.py --shards <yev3 model.safetensors.index.json>

The second form prints the yev3 shards the first reads, one per line. scripts/run-yev3 runs both.

yev3's LoRA touched only bf16 layers (attention, linear attention, shared expert, hyper-connections, PLE
projections); its routed experts are Qwen's FP8, byte for byte. So every tensor is copied from the stock 4-bit
checkpoint except the LoRA targets, which are re-quantized from yev3's merged bf16 weights with the same affine
4-bit, group-64 scheme. Each replaced tensor is checked against the stock one it replaces: a wrong name, layout or
transform shows up as a large difference, while LoRA deltas and quantization noise stay small.
"""

import json
import re
import shutil
import sys
from pathlib import Path

TARGET = re.compile(
    r"\.(q_proj|k_proj|v_proj|o_proj|index_qk_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|"
    r"shared_expert\.(gate_proj|up_proj|down_proj)|shared_expert_gate|key_proj|value_proj|"
    r"input_mix_weight_down|input_mix_weight_up)$"
)


def wanted(index: Path) -> dict[str, str]:
    """The yev3 bf16 tensors the conversion reads, each with its shard."""
    yidx = json.loads(index.read_text())["weight_map"]
    return {k: v for k, v in yidx.items()
            if k.startswith("model.language_model.") and "experts." not in k and "ngram_embedding" not in k
            and (TARGET.search(k[: -len(".weight")]) or "block_inject_weight" in k
                 or k.endswith((".mlp.gate.weight", "A_log")))}


if sys.argv[1] == "--shards":
    print("\n".join(sorted(set(wanted(Path(sys.argv[2])).values()))))
    sys.exit()

import mlx.core as mx  # noqa: E402

stock, yev, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)

# yev3 bf16 tensors we need, read shard by shard.
want = wanted(yev / "model.safetensors.index.json")
ytensors = {}
for shard in sorted(set(want.values())):
    loaded = mx.load(str(yev / shard))
    for k in [k for k, s in want.items() if s == shard]:
        ytensors[k] = loaded[k]
    del loaded
print(f"read {len(ytensors)} yev3 tensors")


def yev_weight(base):
    """yev3's bf16 weight for an mlx tensor base name, with block_inject appended to input_mix_weight_down."""
    name = "model.language_model." + base[len("model."):]
    w = ytensors[name + ".weight"]
    if base.endswith("_hyper_connection.input_mix_weight_down"):
        inject = ytensors[name.replace("input_mix_weight_down", "block_inject_weight") + ".weight"]
        w = mx.concatenate([w, inject], axis=0)
    return w


# Exact-copy check on dense tensors the LoRA did not touch: proves names and storage match.
sidx = json.loads((stock / "model.safetensors.index.json").read_text())["weight_map"]
worst = []
replaced = 0
for shard in sorted(set(sidx.values())):
    tensors = mx.load(str(stock / shard))
    for k in list(tensors):
        if k.endswith(".mlp.gate.weight") or k.endswith("linear_attn.A_log"):
            y = ytensors["model.language_model." + k[len("model."):]]
            assert y.shape == tensors[k].shape and mx.array_equal(y, tensors[k]).item(), f"{k} differs from yev3"
        if not k.endswith(".weight") or k.startswith("lm_head") or "embed_tokens" in k:
            continue
        base = k[: -len(".weight")]
        if not TARGET.search(base) or base + ".scales" not in tensors:
            continue
        old = mx.dequantize(tensors[k], tensors[base + ".scales"], tensors[base + ".biases"], group_size=64, bits=4)
        w = yev_weight(base)
        assert w.shape == old.shape, f"{base}: yev3 {w.shape} stock {old.shape}"
        q, s, b = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=4)
        rel = (mx.linalg.norm((w.astype(mx.float32) - old.astype(mx.float32)).flatten())
               / mx.linalg.norm(w.astype(mx.float32).flatten())).item()
        worst.append((rel, base))
        tensors[k], tensors[base + ".scales"], tensors[base + ".biases"] = q, s.astype(mx.bfloat16), b.astype(mx.bfloat16)
        replaced += 1
    mx.save_safetensors(str(out / shard), tensors, metadata={"format": "mlx"})
    del tensors
    print("wrote", shard, flush=True)

for f in stock.iterdir():
    if f.is_file() and not f.name.endswith(".safetensors"):
        shutil.copy2(f, out / f.name)
shutil.copy2(yev / "calibration.json", out / "calibration.json")

worst.sort(reverse=True)
print(f"replaced {replaced} quantized tensors")
print("largest relative differences, yev3 bf16 vs stock 4-bit:")
for rel, base in worst[:8]:
    print(f"  {rel:.4f}  {base}")
print("median", worst[len(worst) // 2][0])
assert worst[0][0] < 0.5, "a replaced tensor differs too much from stock: wrong mapping"
