"""Generate native MLX Glimmer logits and greedy IDs for glimmer-bench.

Run on the target Mac with mlx 0.32.5 and mlx-lm 9e1accb. Uses an
already-downloaded MLX affine snapshot. No weights are transferred.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys


def synthetic(rows):
    rng = random.Random(282)
    return [200000] + [rng.randrange(1, 199999) for _ in range(rows)]


def matrix_logits(model, x, cache):
    """Force MLX 0.32.5's M5 NAX tile on one row without changing attention.

    Repeat a single input row for MLX's dispatch threshold. The narrow K
    and V projections need at least 512 outputs (Peregrine stacks both).
    Each column has an independent dot product. Throw away extra columns
    and rows so that the KV cache only ever sees the real input row.
    """
    import mlx.core as mx
    import mlx.nn as nn

    scalar = nn.QuantizedLinear.__call__

    def project(layer, h):
        assert layer.bits == 8 and h.shape[:2] == (1, 1) and "bias" not in layer
        repeat = 2 if layer.weight.shape[0] == 256 else 1

        def stack(w):
            return mx.concatenate([w, w]) if repeat == 2 else w

        result = mx.quantized_matmul(
            mx.repeat(h, 8, axis=1), stack(layer.weight),
            scales=stack(layer.scales), biases=stack(layer.biases),
            transpose=True, group_size=layer.group_size,
            bits=layer.bits, mode=layer.mode)
        return mx.contiguous(result[:, :1, :layer.weight.shape[0]])

    from mlx_lm.models.muse_glimmer import layers
    from mlx_lm.models.cache import RotatingKVCache
    original = layers.scaled_dot_product_attention

    def attention(q, k, v, *, cache, scale, mask):
        if k.shape[2] < 128:
            return original(q, k, v, cache=cache, scale=scale, mask=mask)
        local = isinstance(cache, RotatingKVCache)
        if local and cache.offset > 2048:
            k, v = cache._temporal_order(k), cache._temporal_order(v)
        # Select the native MLX split-K reduction. Only the last query is
        # visible to the model, with the very same causal set of keys.
        h = mx.repeat(q, 8 if local else 4, axis=2)
        y = mx.fast.scaled_dot_product_attention(h, k, v, scale=scale, mask="causal")
        return y[:, :, -1:, :]

    layers.scaled_dot_product_attention = attention
    nn.QuantizedLinear.__call__ = project
    try:
        return model(x, cache=cache)
    finally:
        nn.QuantizedLinear.__call__ = scalar
        layers.scaled_dot_product_attention = original


def configure_memory():
    """Bound the idle allocation pool before loading a reference model."""
    import mlx.core as mx

    mx.set_cache_limit(2_000_000_000)
    mx.clear_cache()


def reference(model, ids, steps, decode, *, teacher=None, progress=None, first_row=None):
    """Return greedy IDs, the next choice and the full BF16 row digest.

    A recorded continuation holds the prefix fixed for every comparison.
    In particular a sampled run does not require an MLX copy of our RNG.
    """
    if teacher is not None and len(teacher) != steps:
        raise ValueError("one teacher token is required per step")
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    cache = make_prompt_cache(model)
    # MLX-LM expands each global cache by concatenating another 256
    # positions. Released, progressively larger buffers can accumulate
    # in MLX's pool. Reserve once, preserving the visible prefix and the
    # native 256-token alignment. Sliding caches keep their own geometry.
    for layer in cache:
        if type(layer) is KVCache:
            quantum = layer.step
            layer.step = ((len(ids) + steps + quantum - 1) // quantum) * quantum
    # Match the final-token schedule of mlx_lm.generate_step, including
    # the cache transition from prompt concatenation to circular append.
    for start in range(0, len(ids) - 1, 2048):
        chunk = ids[start:min(start + 2048, len(ids) - 1)]
        model(mx.array([chunk]), cache=cache)
        mx.eval([layer.state for layer in cache])
        mx.clear_cache()
    token = mx.array([ids[-1]])
    sha = hashlib.sha256()
    greedy = []
    for i in range(steps + 1):
        if decode == "nax":
            logits = matrix_logits(model, token[None], cache)[:, -1]
        else:
            logits = model(token[None], cache=cache)[:, -1]
        assert logits.shape == (1, 202048) and logits.dtype == mx.bfloat16
        token = mx.argmax(logits - mx.logsumexp(logits, axis=-1, keepdims=True), axis=-1)
        mx.eval(token, logits)
        if i == 0 and first_row is not None:
            # System One compares selected logits from this exact cold pass.
            first_row(np.asarray(logits.view(mx.uint16), dtype="<u2").reshape(-1))
        sha.update(np.asarray(logits.view(mx.uint16), dtype="<u2").tobytes())
        del logits
        if (i + 1) % 128 == 0:
            mx.clear_cache()
        if progress is not None and (i % 100 == 0 or i == steps):
            progress(i, sha.hexdigest())
        if i < steps:
            greedy.append(token.item())
            if teacher is not None:
                token = mx.array([teacher[i]])
    return greedy, token.item(), sha.hexdigest()


def generate(model, ids, steps, decode):
    greedy, _, digest = reference(model, ids, steps, decode)
    return dict(greedy=greedy, logits_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 1, 2, 3, 5, 8, 9, 17, 223, 2048, 2049, 2050, 2051, 2053, 2056, 2115, 4096, 8192])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--decode", choices=("mlx", "nax"), default="mlx",
                        help="Unmodified single-step MLX or native M5 fixed matrix and SDPA shapes")
    parser.add_argument("--verify", type=int, action="append", default=[])
    parser.add_argument("--compact", action="store_true",
                        help="store row lengths and expected results only for scripts/check-glimmer")
    parser.add_argument("--no-reference", action="store_true", help="write benchmark inputs on CPU")
    args = parser.parse_args()
    if not args.rows or min(args.rows) < 0 or args.steps < 0 or max(args.rows) + args.steps + 1 > 1048576:
        parser.error("invalid dimensions")
    if args.compact and (args.no_reference or args.verify):
        parser.error("compact results require native MLX. Set verification widths in scripts/check-glimmer")
    if args.verify and args.no_reference:
        parser.error("verification needs the MLX IDs")
    if any(w < 2 or w > 16 for w in args.verify):
        parser.error("verification widths must be in 2..16")

    source = (args.model / "config.json").read_bytes()
    settings = json.loads(source)
    assert settings["text_config"]["model_type"] == "muse_glimmer_text"
    capacity = max(args.rows) + args.steps + 1
    suite = dict(capacity=capacity, cache_tokens=capacity,
                 bits=settings["quantization"]["bits"],
                 config_sha256=hashlib.sha256(source).hexdigest(), cases=[])
    if args.decode == "nax":
        if suite["bits"] != 8:
            parser.error("The NAX decode reference requires an 8-bit model.")
        suite["decode"] = args.decode
    if not args.no_reference:
        from mlx_lm.utils import load_model
        configure_memory()
        suite["mlx_version"] = importlib.metadata.version("mlx")
        model, _ = load_model(args.model.resolve())
    for rows in args.rows:
        ids = synthetic(rows)
        fields = {} if args.no_reference else generate(model, ids, args.steps, args.decode)
        shape = dict(rows=rows) if args.compact else dict(prompt_ids=ids)
        base = dict(**shape, steps=args.steps, **fields)
        suite["cases"].append(dict(name=f"cold-{rows}", **base))
        if rows >= 2048 and not args.compact:
            suite["cases"].append(dict(name=f"cached-{rows}", reset=False, **base))
        for width in args.verify:
            for reject in (False, True):
                name = "rollback" if reject else "verify"
                suite["cases"].append(dict(name=f"{name}-{width}-{rows}", verify=width, reset=False,
                                           reject=reject, **base))
        print(f"{rows} prefill rows, {args.steps} steps, {fields.get('logits_sha256', 'inputs only')}",
              file=sys.stderr, flush=True)
        # Keep completed cases if interrupted during a later long-context run.
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(suite, separators=(",", ":")) + "\n")
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
