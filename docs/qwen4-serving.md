# Serving Qwen4-35B-A3B

## Setup

```sh
./scripts/run-qwen4
```

Install full Xcode first. If `xcode-select` points to the Command Line Tools,
the script and `zig build` use `/Applications/Xcode.app`. For a custom Xcode
installation, set `DEVELOPER_DIR` to its `Contents/Developer` directory.

The script installs Zig 0.16.0 and the Metal toolchain if needed. It downloads
the [pinned revision](../scripts/run-qwen4) of `mlx-community/Qwen4-35B-A3B-4bit-text`
(about 31 GB), builds `ReleaseFast` and serves `qwen4-35b-a3b-4bit` at
`http://127.0.0.1:8080/v1`. The default context is
131,072 tokens including output. Set `--max-total-tokens 1048576` for the
full context on a machine with enough memory. `--setup-only` stops after
building, `--repo DIR` uses a local checkpoint, and other serve flags go to
`peregrine serve`.

Chat requests can omit `model`. Thinking defaults to `off`. Set
`reasoning_effort` to `low`, `high` or `xhigh`, or use `"enable_thinking": true`
for `high`. Pass functions in the OpenAI `tools` field.

If the script installed Zig, run
`export PATH="$HOME/.cache/peregrine/zig-aarch64-macos-0.16.0:$PATH"`
to use `zig build` directly in the same terminal.

## M5 Ultra kernels

On M5 Ultra (`applegpu_g17d`), Qwen4 uses native Metal Neural Accelerator
(NAX) kernels for prefill by default. Other NAX GPUs currently return
HTTP 501 for prompts that need more than one row of prefill. GPUs without
NAX use the older Metal kernels and CPU lookup.

The startup log confirms the selected path.
If you previously set `MLX_METAL_GPU_ARCH=air64_v27`, run
`unset MLX_METAL_GPU_ARCH` before starting the server. The override remains
available for comparison. Its floating-point reductions can differ from
native MLX.

## Concurrent requests

When the GPU working set has room for the input embedding and PLE tables,
the M5 Ultra server keeps 29.11 GiB of weights on the GPU and decodes up
to eight requests together by default. Longer contexts automatically
reduce this limit so every stream can use the full context. For a busy
server, `./scripts/run-qwen4 --max-total-tokens 65536 --qwen4-max-batch 16`
trades context for more streams. A fixed limit from 1 through 128 must
fit at startup. To exceed 32 streams, also raise
`--max-active-connections`. Each request keeps its own state and can enter
or leave on any decode round. See [Qwen4 long context](qwen4-long-context.md)
for batch limits, timings and native parity checks.

Without native M5 Ultra kernels or enough room for the tables, the server
keeps 18.12 GiB of weights on the GPU and looks up rows on the CPU,
serving one generation at a time.
Set `PEREGRINE_QWEN4_CPU_LOOKUP=1` to force that path. The startup log
reports the lookup mode and batch limit.

## Prefix cache

Qwen4 sizes its in-memory prefix cache at startup after reserving space
for the weights, the full decode batch at the configured context length,
and scratch buffers. The log shows the chosen budget. Set
`--prefix-cache-tokens N` to override it (`1` disables caching). If the
requested configuration exceeds the Metal working set, reduce the cache,
`--qwen4-max-batch`, or `--max-total-tokens` as indicated in the startup error.
The cache reuses exact prompt prefixes in 2,048-token steps. Check
`usage.prompt_tokens_details.cached_tokens` on each response.
To spill evicted snapshots to SSD, pass `--prefix-cache-dir DIR` with
an existing writable directory. Set `--prefix-cache-disk-gib N` to
change the 32 GiB quota. Files are private to the running server and
are removed when it exits. See [Qwen4 prefix caching](qwen4-prefix-cache.md)
for sizing, eviction and long-session measurements.

## Speculative decoding

For faster single-stream greedy decode, the native M5 Ultra GPU path
can verify proposals from a local Inco DFlash2 checkpoint. Enable it with
`./scripts/run-qwen4 --dflash-dir "$DRAFT"`, using the absolute snapshot
directory. The normal batching path takes over when another stream joins.
See [Qwen4 speculative decoding](qwen4-speculation.md) for the
pinned draft, validation commands and limits.

## Checks

Run `./scripts/check-qwen4-batching` against a local server with the
default settings to compare simultaneous JSON and streaming responses with
isolated runs. Use `--serial` for the CPU lookup path. On a wide server
use `--wide` for disconnects during a burst or `--burst "$MODEL"` to time
128 simultaneous streaming requests against native M5 Ultra references.
See [the replay and memory checks](qwen4-m5-ultra.md) before raising
concurrency on long prompts.

To check Qwen4 against mlx-lm on your GPU, generate cases there with mlx
0.32.5 and mlx-lm 9e1accb, then run the parity test. Native kernels round
differently on each GPU, so cases made on another Mac do not apply.

```sh
python src/model/qwen4/testdata/qwen4_golden.py "$CKPT" 20 2048 4097 > cases.json
PEREGRINE_QWEN4_DIR="$CKPT" PEREGRINE_QWEN4_PARITY=$PWD/cases.json zig build test --summary line
```

## Benchmarks

Measure uncached prefill and greedy decode with the model resident in
memory. Use `--batch N` to time N simultaneous GPU decode streams and
compare their tokens and final logits with isolated runs.

```sh
./scripts/run-qwen4 bench
./scripts/run-qwen4 bench 5 128 512 2048 8192
./scripts/run-qwen4 bench --batch 4 5 128 2048
./scripts/run-qwen4 bench --prompt-file src/model/qwen4/inventory.zig
```

See [Qwen4 on M5 Ultra](qwen4-m5-ultra.md) for measured speedups,
benchmark methodology, and instructions for checking the logits against MLX.

## M5 Ultra measurements

These checks used Peregrine `46e3530` and the pinned 4-bit checkpoint on a
96 GiB M5 Ultra with a 64-core GPU, Zig 0.16.0 and Xcode 27.2.

- **Prompt preparation.** The [SSD test](../src/server/qwen4_batch.zig)
  times `Sequence.start` with the model loaded, including state setup and
  prefill through the penultimate prompt token. An uncached 8,160-token
  synthetic prompt took 802 ms. At 1,048,576 tokens of context (1,048,544
  input and 32 output), the cold run took 155.536 s. Restoring 1,046,528
  tokens from SSD and processing the remaining prefix took 3.634 s.
  These are individual timings before decode. Both 1M runs matched native
  MLX on all 32 generated IDs and 33 full logit rows.
- **Batched decode.** In one [benchmark](../src/qwen4_bench.zig) run,
  128 prompts of 2,050–2,060 tokens each generated four tokens in parallel.
  The 512 tokens took 472 ms in total, excluding setup and prefill.
  An untimed pass checked all 512 IDs and 640 full logit rows against
  native MLX. The timed pass checked the IDs. For longer generations, see
  [the 128-token benchmark](qwen4-m5-ultra.md#independent-streams-on-the-m5-ultra).
