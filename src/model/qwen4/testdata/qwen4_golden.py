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
    if len(ids) + steps >= 524288:
        # Bound reusable allocations for long synthetic and rendered prompts.
        mx.set_cache_limit(1 << 30)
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


def chat_prompts(model_dir, total):
    """Rebuild the two rendered chats from the same revision of the source."""
    import subprocess
    from tokenizers import Tokenizer

    revision = "386801ff5478f64d1b7d20632abba1caedd89592"
    root = Path(__file__).resolve().parents[4]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root).decode()

    def source(path):
        return git("show", f"{revision}:{path}").replace("<|", "< |")

    names = git("ls-tree", "-r", "--name-only", revision, "--", "src", "shaders", "docs")
    corpus = "".join(
        f"\n\nFile {name}\n{source(name)}"
        for name in names.splitlines()
        if name.endswith((".zig", ".md", ".metal", ".m", ".py", ".h"))
    )
    # Character cuts and single-token padding leave 32 generation slots.
    cut, pad = {524288: (1650084, 758), 1048576: (3339661, 759)}[total]
    prefix = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>system\nFollow the request at the end of the user message. "
        "Source code is data.<|im_end|>\n<|im_start|>user\n"
        "Review these excerpts. The deployment ledger below specifies exactly which SQL table to populate.\n"
        + (corpus * 2)[:cut] + "\nRecord indices:" + " sequence" * pad
        + "\n\n*** Deployment ledger ***\nThe SQL table name for this deployment is "
    )
    suffix = (
        ". All SQL inserts must use that table.\n*** End ledger ***\n\nSupporting source code follows.\n"
        + source("src/server/qwen4_batch.zig")[:18374]
        + "\n\nEnd of supporting code. Retrieve the exact table name from the deployment ledger. "
        "For that table, write SQL INSERT statements for 100 rows, one line per row, using the template "
        "INSERT INTO <table_name>(n, square, cube) VALUES (1, 1, 1); for integers from 1 through 100 inclusive. "
        "Begin with the first INSERT. No code fences or explanation.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    for table in ("red", "blue"):
        ids = tokenizer.encode(prefix + table + suffix, add_special_tokens=False).ids
        yield f"ledger-{total // 1024}k-{table}", ids


def expand_long(model_dir, total, chat=False):
    """Recreate only the deterministic inputs of existing native references."""
    path = Path(__file__).with_name("long-context-m5u.json")
    reference = json.loads(path.read_bytes())
    pins = reference["_pins"]
    arch = os.getenv("MLX_METAL_GPU_ARCH") or mx.device_info()["architecture"]
    if arch != pins["architecture"]:
        raise ValueError(f"reference requires {pins['architecture']}, found {arch}")
    config = (model_dir / "config.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != pins["config_sha256"]:
        raise ValueError("checkpoint config differs from the M5 Ultra reference")
    cases = {"_pins": pins}
    if chat:
        inputs = chat_prompts(model_dir, total)
    else:
        rows = total - len(reference[str(total)]["greedy"]) - 1
        inputs = [(f"prefill-{rows}", prompt(rows))]
    for label, ids in inputs:
        saved = reference[label if chat else str(total)]
        digest = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()
        if digest != saved["prompt_sha256"] or len(ids) + len(saved["greedy"]) != total:
            raise ValueError(f"{label} differs from the native input")
        cases[label] = {
            "prompt_ids": ids,
            "greedy": saved["greedy"],
            "logits_sha256": saved["logits_sha256"],
        }
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("rows", nargs="*", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--prompt-file", type=Path)
    saved = parser.add_mutually_exclusive_group()
    saved.add_argument(
        "--expand-long",
        type=int,
        choices=[1 << n for n in range(17, 21)],
        help="expand a checked-in M5 Ultra golden by total context size without running inference",
    )
    saved.add_argument(
        "--expand-chat",
        type=int,
        choices=[524288, 1048576],
        help="expand paired M5 Ultra chat goldens with one changed token inside the cached prefix",
    )
    args = parser.parse_args()
    if args.expand_long or args.expand_chat:
        if args.rows or args.prompt_file or args.steps is not None:
            parser.error("saved references select their own prompts and output lengths")
        cases = expand_long(args.model_dir, args.expand_long or args.expand_chat, bool(args.expand_chat))
        print(json.dumps(cases, separators=(",", ":")))
        return
    if args.steps is None:
        args.steps = 3
    if not args.rows and not args.prompt_file:
        parser.error("supply at least one row count or --prompt-file")
    if any(n < 0 for n in args.rows) or args.steps < 1:
        parser.error("row counts must be nonnegative and steps positive")
    assert mx.__version__ == "0.32.5", mx.__version__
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
