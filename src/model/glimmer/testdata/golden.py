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


def generate(model, ids, steps):
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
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
        logits = model(token[None], cache=cache)[:, -1]
        assert logits.shape == (1, 202048) and logits.dtype == mx.bfloat16
        token = mx.argmax(logits - mx.logsumexp(logits, axis=-1, keepdims=True), axis=-1)
        mx.eval(token, logits)
        sha.update(np.asarray(logits.view(mx.uint16), dtype="<u2").tobytes())
        if i < steps:
            greedy.append(token.item())
    return dict(greedy=greedy, logits_sha256=sha.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 1, 2, 3, 5, 8, 9, 17, 223, 2048, 2049, 2050, 2051, 2053, 2056, 2115, 4096, 8192])
    parser.add_argument("--steps", type=int, default=8)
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
    if not args.no_reference:
        from mlx_lm.utils import load_model
        suite["mlx_version"] = importlib.metadata.version("mlx")
        model, _ = load_model(args.model.resolve())
    for rows in args.rows:
        ids = synthetic(rows)
        fields = {} if args.no_reference else generate(model, ids, args.steps)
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
