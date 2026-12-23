"""Generate 8-bit first-block DFlash2 proposals with MLX-VLM 0.8.6.

Use the same MLX and MLX-LM revisions as golden.py, plus mlx-vlm.
Both arguments must be local snapshot directories. No network is used.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2Config, DFlash2DraftModel

from golden import matrix_logits, synthetic


def assistant(path, target):
    cfg = DFlash2Config.from_dict(json.loads((path / "config.json").read_text()))
    draft = DFlash2DraftModel(cfg)
    weights = draft.sanitize(mx.load(str(path / "model.safetensors")))
    nn.quantize(draft, group_size=64, bits=8,
                class_predicate=lambda name, _: name + ".scales" in weights)
    draft.load_weights(list(weights.items()), strict=True)
    draft.embed_tokens = target.model.language_model.embed_tokens
    draft.lm_head = target.lm_head
    mx.eval(draft.parameters())
    return draft, cfg.target_layer_ids


def proposals(model, draft, layers, n, widths):
    ids = synthetic(n)
    cache = make_prompt_cache(model)
    # Capture the accepted hidden states from the real target forward,
    # including the one-token NAX step at the end of the prompt.
    layer_type = type(model.layers[0])
    wanted = {id(model.layers[i]) for i in layers}
    original = layer_type.__call__
    taps = []

    def record(layer, *args, **kwargs):
        out = original(layer, *args, **kwargs)
        if id(layer) in wanted:
            taps.append(out)
        return out

    chunks = []
    layer_type.__call__ = record
    try:
        for j in range(0, n, 2048):
            taps.clear()
            model(mx.array([ids[j:min(n, j + 2048)]]), cache=cache)
            assert len(taps) == len(layers)
            chunks.append(mx.concatenate(taps, -1))
            mx.eval(chunks[-1], [layer.state for layer in cache])
        taps.clear()
        logits = matrix_logits(model, mx.array([[ids[-1]]]), cache)[:, -1]
        assert len(taps) == len(layers)
        chunks.append(mx.concatenate(taps, -1))
    finally:
        layer_type.__call__ = original

    anchor = mx.argmax(logits - mx.logsumexp(logits, axis=-1, keepdims=True), -1).item()
    hidden = mx.concatenate(chunks, axis=1)
    blocks = []
    for width in widths:
        tokens = draft.draft_block(anchor, hidden, draft.make_cache(), width,
                                   lambda row: mx.argmax(row, -1))
        blocks.append([anchor] + tokens.tolist()[0])
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("assistant", type=Path)
    args = parser.parse_args()
    model, _ = load_model(args.target.resolve())
    mx.eval(model.parameters())
    draft, layers = assistant(args.assistant, model)
    cases = {}
    for n in (0, 1, 8, 17, 119, 223, 634, 1275, 2048, 2051, 4096, 8192):
        widths = {119: (7, 8, 16), 634: (5, 8, 16)}.get(n, (8, 16))
        if n in (223, 1275):
            widths = range(2, 17)
        cases[n] = proposals(model, draft, layers, n, widths)
        mx.clear_cache()
    digest = hashlib.sha256((args.assistant / "config.json").read_bytes()).hexdigest()
    print(json.dumps(dict(config_sha256=digest, blocks=cases), separators=(",", ":")))


if __name__ == "__main__":
    main()
