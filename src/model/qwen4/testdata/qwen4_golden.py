"""Generate local real-checkpoint cases for the Qwen4 model parity test.

Use mlx 0.32.5 and mlx-lm 9e1accb on the target GPU. Each row count matches
bench-qwen4, with one extra prompt token to produce the first logits. See
README.md for the matching Zig test command.
"""

import argparse
import hashlib
import json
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


def case(model, rows, steps):
    ids = prompt(rows)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("rows", nargs="+", type=int)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    if min(args.rows) < 0 or args.steps < 1:
        parser.error("row counts must be nonnegative and steps positive")
    assert mx.__version__ == "0.32.5", mx.__version__
    model, _ = load_model(args.model_dir)
    cases = {
        "_pins": {
            "schedule": "generate_step(prefill_step_size=2048, greedy)",
            "architecture": mx.device_info()["architecture"],
            "mlx": mx.__version__,
        }
    }
    for rows in args.rows:
        cases[f"prefill-{rows}"] = case(model, rows, args.steps)
        mx.clear_cache()
    json.dump(cases, sys.stdout)
    print()


if __name__ == "__main__":
    main()
