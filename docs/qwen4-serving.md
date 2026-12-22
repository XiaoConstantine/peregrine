# Serving Qwen4-35B-A3B

## Setup

```sh
./peregrine serve --model qwen4
```

Install full Xcode first. If `xcode-select` points to the Command Line Tools,
the script and `zig build` use `/Applications/Xcode.app`. For a custom Xcode
installation, set `DEVELOPER_DIR` to its `Contents/Developer` directory.

The [launcher](cli.md) sets up Zig 0.16.0 and the Metal toolchain, builds
`ReleaseFast` and downloads the [pinned revision](../scripts/peregrine_setup.py)
of `mlx-community/Qwen4-35B-A3B-4bit-text` (about 31 GB). At **Ready**, open
`http://127.0.0.1:8080/chat` or use `http://127.0.0.1:8080/v1` with model
`qwen4-35b-a3b-4bit`. The default context is 131,072 tokens including output.
For mu with continuity, use [Responses or Messages](agent-apis.md#connect-mu).
Use `--max-context 1M` for the full context if memory allows.

To prepare without serving, run `./peregrine setup --model qwen4`.
Use `./peregrine serve --model-dir DIR` for a local checkpoint.
The `./scripts/run-qwen4` shortcut still accepts `--repo DIR` and `--setup-only`.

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

On the native M5 Ultra path, Qwen4 and yev3 run a short prefill and one
decode step before **Ready**. The server discards this state. The first
user request starts with empty caches, counters and dashboard history.
Use `--verbose` to see the warm-up time. With GPU lookup the server also
keeps the model warm between nearby turns. See [pauses between turns](cli.md#pauses-between-turns)
to adjust the timer and chat typing hints. Once the window expires, Metal
may have to bring the weights back into its working set.

If prefill is unavailable or the Metal working set cannot hold the 18.12 GiB
of required weights, `serve` skips the automatic Qwen4 or yev3 download and
suggests Qwen3.5. An explicit `setup` can still download the files.

Add `--verbose` to see the selected Metal kernels.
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
and scratch buffers. It can extend the automatic budget after accounting
for DFlash2 and System One. Check `settings.prefix_cache_tokens` in
`/status`. Set `--prefix-cache-tokens N` to override the budget (`1`
disables caching). If startup reports insufficient memory, reduce the cache,
`--qwen4-max-batch`, or `--max-total-tokens` as indicated in the startup error.
The shared cache reuses exact prompt prefixes in 2,048-token steps.
An idle DFlash2 slot can also reuse part of the final chunk. Check
`usage.prompt_tokens_details.cached_tokens` on each response.
To spill evicted snapshots to SSD, pass `--prefix-cache-dir DIR` with
an existing writable directory. Set `--prefix-cache-disk-gib N` to
change the 32 GiB quota. Files are private to the running server and
are removed when it exits. See [Qwen4 prefix caching](qwen4-prefix-cache.md)
for sizing, eviction and long-session measurements.

## Speculative decoding

On M5 Ultra with GPU lookup, the Qwen4 launcher fetches the 790 MB Inco
DFlash2 draft by default. The target verifies proposals for up to eight
concurrent requests, including a mix of greedy and
[sampled](agent-apis.md#sampling) outputs. Use `--no-dflash` to skip the draft or
`--dflash-dir DIR` for an existing snapshot.
At batch limits above eight, concurrent requests use ordinary batching.
See [Qwen4 speculative decoding](qwen4-speculation.md) for the
pinned draft, validation commands and limits.

## Repeated output

If Qwen4 repeats a thought or approaches the end of a long output budget,
the server closes the thought once and gives the model the remaining
tokens to answer. See [repeated output](agent-apis.md#repeated-output)
for detection limits, response fields and the per-request opt-out.

## Checks

From another terminal, run `./scripts/check-server` to check the chat page,
API, [dashboard](cli.md#dashboard) metrics and status. Run
`./scripts/check-qwen4-batching` with the server's
default settings to compare simultaneous JSON and streaming responses with
isolated runs. Use `--serial` for the CPU lookup path. On a wide server
use `--wide` for disconnects during a burst or `--burst "$MODEL"` to time
128 simultaneous streaming requests against native M5 Ultra references.
See [the replay and memory checks](qwen4-m5-ultra.md) before raising
concurrency on long prompts.

On an idle test server with at least 512 output tokens, run
`./scripts/check-qwen4-generation --port PORT` to check all three APIs,
seeded sampling, mixed batches and the [repetition guard](agent-apis.md#repeated-output).
Use `./scripts/check-mu --port PORT --api openai-responses --thinking xhigh`
for a three-turn mu session with two verified file reads in a temporary home.

To check Qwen4 against mlx-lm on your GPU, generate cases there with mlx
0.32.5 and mlx-lm 9e1accb, then run the parity test. Native kernels round
differently on each GPU, so cases made on another Mac do not apply.

```sh
python src/model/qwen4/testdata/qwen4_golden.py "$CKPT" 20 2048 4097 > cases.json
PEREGRINE_QWEN4_DIR="$CKPT" PEREGRINE_QWEN4_PARITY=$PWD/cases.json zig build test --summary line
```

For the optional 65,536-token runaway regression, also set
`PEREGRINE_QWEN4_LOOP_SSE` to the local path of the original gzipped
`022-runaway.sse.gz` recording. The test checks every reasoning delta and
the first intervention. For the 13,603-token unclosed-thought case, set
`PEREGRINE_QWEN4_UNCLOSED_SSE` to the uncompressed `258.sse` file. This
replays the recorded text through the reader with a simulated second EOS.
For the 1,351-token case, also set `PEREGRINE_QWEN4_ORPHAN_SSE` and
`PEREGRINE_QWEN4_ORPHAN_REQUEST` to `029.sse` and `029.req.json`.
Only the latter case has the original input. Both reconstruct output IDs
from the individual stream deltas. A separate model test checks that a
forced close can lead to a real answer. All recordings stay outside the
repository.

## Benchmarks

Measure uncached prefill and greedy decode with the model resident in
memory. Use `--batch N` to time N simultaneous GPU decode streams and
compare their tokens and final logits with isolated runs.

```sh
./peregrine bench
./peregrine bench 5 128 512 2048 8192
./peregrine bench --batch 4 5 128 2048
./peregrine bench --prompt-file src/model/qwen4/inventory.zig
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
