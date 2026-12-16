"""Generate local real-checkpoint cases for the Qwen4 model parity test.

Use mlx 0.32.5 and mlx-lm 9e1accb on the target GPU. Each row count matches
bench-qwen4, with one extra prompt token to produce the first logits. See
docs/qwen4-m5-ultra.md for the matching Zig test command.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model


def prompt(rows):
    # test_inputs.zig's SplitMix64, seed 42, restricted to ordinary tokens.
    i = np.arange(1, rows + 2, dtype=np.uint64)
    z = np.uint64(42) + i * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> np.uint64(31))) % np.uint64(32000)).tolist()


def case(model, ids, steps):
    rows = len(ids) - 1
    x = mx.array(ids)
    cache = make_prompt_cache(model)
    for start in range(0, rows, 2048):
        model(x[None, start : min(rows, start + 2048)], cache=cache)
        mx.eval([c.state for c in cache])
        mx.clear_cache()

    token = x[-1:]
    sha = hashlib.sha256()
    greedy = []
    for i in range(steps + 1):
        logits = model(token[None], cache=cache)[:, -1]
        assert logits.dtype == mx.bfloat16
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        token = mx.argmax(logprobs, axis=-1)
        mx.eval(token, logits)
        sha.update(np.array(logits.view(mx.uint16)).tobytes())
        if i == 0:
            print(f"{rows} rows: next={token.item()} logits={sha.hexdigest()}", file=sys.stderr)
        if i < steps:
            greedy.append(token.item())
    return {"prompt_ids": ids, "greedy": greedy, "logits_sha256": sha.hexdigest()}


def expand_long(model_dir, total):
    """Recreate only the deterministic input of an existing native reference."""
    path = Path(__file__).with_name("long-context-m5u.json")
    reference = json.loads(path.read_bytes())
    pins = reference["_pins"]
    arch = os.getenv("MLX_METAL_GPU_ARCH") or mx.device_info()["architecture"]
    if arch != pins["architecture"]:
        raise ValueError(f"reference requires {pins['architecture']}, found {arch}")
    config = (model_dir / "config.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != pins["config_sha256"]:
        raise ValueError("checkpoint config differs from the M5 Ultra reference")
    saved = reference[str(total)]
    rows = total - len(saved["greedy"]) - 1
    ids = prompt(rows)
    digest = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()
    if digest != saved["prompt_sha256"]:
        raise ValueError("synthetic prompt differs from the native input")
    return {
        "_pins": pins,
        f"prefill-{rows}": {
            "prompt_ids": ids,
            "greedy": saved["greedy"],
            "logits_sha256": saved["logits_sha256"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("rows", nargs="*", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument(
        "--expand-long",
        type=int,
        choices=[1 << n for n in range(17, 21)],
        help="expand a checked-in M5 Ultra golden by total context size without running inference",
    )
    args = parser.parse_args()
    if args.expand_long is not None:
        if args.rows or args.prompt_file or args.steps is not None:
            parser.error("--expand-long selects its own prompt and output length")
        print(json.dumps(expand_long(args.model_dir, args.expand_long), separators=(",", ":")))
        return
    if args.steps is None:
        args.steps = 3
    if not args.rows and not args.prompt_file:
        parser.error("supply at least one row count or --prompt-file")
    if any(n < 0 for n in args.rows) or args.steps < 1:
        parser.error("row counts must be nonnegative and steps positive")
    assert mx.__version__ == "0.32.5", mx.__version__
    if any(n >= 524288 for n in args.rows):
        # Bound reusable allocations while the live 1M KV grows.
        mx.set_cache_limit(1 << 30)
    model, _ = load_model(args.model_dir)
    cases = {
        "_pins": {
            "schedule": "generate_step(prefill_step_size=2048, greedy)",
            "architecture": os.getenv("MLX_METAL_GPU_ARCH") or mx.device_info()["architecture"],
            "mlx": mx.__version__,
        }
    }
    for rows in args.rows:
        cases[f"prefill-{rows}"] = case(model, prompt(rows), args.steps)
        mx.clear_cache()
    if args.prompt_file:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
        text = args.prompt_file.read_bytes().decode("utf-8")
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) < 2:
            parser.error("the prompt file needs at least two tokens")
        cases["prompt-file"] = case(model, ids, args.steps)
    json.dump(cases, sys.stdout, separators=(",", ":"))
    print()


if __name__ == "__main__":
    main()
