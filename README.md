# Peregrine

Minimal Zig + Metal inference server for `mlx-community/Qwen3.5-9B-4bit` on
Apple Silicon.

## Quick Start

```sh
./scripts/run-qwen35
```

The wrapper builds `ReleaseFast`, finds the checkpoint from
`$PEREGRINE_QWEN35_REPO`, the Hugging Face cache, or `/tmp/qwen3.5-9b-q4`, then
starts the local OpenAI-compatible server.

## Qwen4-35B-A3B

```sh
./scripts/run-qwen4
```

Install full Xcode first. If `xcode-select` points to the Command Line Tools,
the script and `zig build` use `/Applications/Xcode.app`. For a custom Xcode
installation, set `DEVELOPER_DIR` to its `Contents/Developer` directory.

On first run this installs what is missing (Zig 0.16, the Metal toolchain,
and `mlx-community/Qwen4-35B-A3B-4bit-text` at the revision Peregrine is
tested against, about 31 GB), builds `ReleaseFast`, and serves the model on
`http://127.0.0.1:8080/v1` as `qwen4-35b-a3b-4bit`. The default context is
131,072 tokens including output. Set `--max-total-tokens 1048576` for the
full context on a machine with enough memory. Thinking is off unless a
request sets `enable_thinking` or `reasoning_effort`. Tools work through
the OpenAI `tools` field. `--setup-only` stops after building, `--repo DIR`
uses a checkpoint you already have, and other flags go to `peregrine serve`.

On M5 Ultra (`applegpu_g17d`), Qwen4 uses native Metal Neural Accelerator
kernels for prefill by default. The startup log confirms the selected path.
If you previously set `MLX_METAL_GPU_ARCH=air64_v27`, run
`unset MLX_METAL_GPU_ARCH` before starting the server. The override remains
available for comparison. Its floating-point reductions can differ from
native MLX.

When the GPU working set has room for the input embedding and PLE tables,
the M5 Ultra server keeps 29.11 GiB of weights on the GPU and decodes up
to eight requests together by default. Longer contexts automatically
reduce this limit so every stream can use the full context. For a busy
server, `./scripts/run-qwen4 --max-total-tokens 65536 --qwen4-max-batch 16`
trades context for more streams. A fixed limit from 1 through 128 must
fit at startup. To exceed 32 streams, also raise
`--max-active-connections`. Each request keeps its own state and can enter
or leave on any decode round. See [Qwen4 long context](docs/qwen4-long-context.md)
for batch limits, timings and native parity checks.

With less room, the server uses 18.12 GiB of GPU weights and looks up
rows on the CPU, serving one generation at a time.
Set `PEREGRINE_QWEN4_CPU_LOOKUP=1` to force that path. The startup log
reports the lookup mode and batch limit.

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
are removed when it exits. See [Qwen4 prefix caching](docs/qwen4-prefix-cache.md)
for sizing, eviction and long-session measurements.

For faster single-stream greedy decode, the native M5 Ultra GPU path
can verify proposals from a local Inco DFlash2 checkpoint. Enable it with
`./scripts/run-qwen4 --dflash-dir "$DRAFT"`, using the absolute snapshot
directory. The normal batching path takes over when another stream joins.
See [Qwen4 speculative decoding](docs/qwen4-speculation.md) for the
pinned draft, validation commands and limits.

Run `./scripts/check-qwen4-batching` against a local server with the
default settings to compare simultaneous JSON and streaming responses with
isolated runs. Use `--serial` for the CPU lookup path. On a wide server
use `--wide` for disconnects during a burst or `--burst "$MODEL"` to time
128 simultaneous streaming requests against native M5 Ultra references.
See [the replay and memory checks](docs/qwen4-m5-ultra.md) before raising
concurrency on long prompts.

To check Qwen4 against mlx-lm on your GPU, generate cases there with mlx
0.32.5 and mlx-lm 9e1accb, then run the parity test. Native kernels round
differently on each GPU, so cases made on another Mac do not apply.

```sh
python src/model/qwen4/testdata/qwen4_golden.py "$CKPT" 20 2048 4097 > cases.json
PEREGRINE_QWEN4_DIR="$CKPT" PEREGRINE_QWEN4_PARITY=$PWD/cases.json zig build test --summary line
```

Measure uncached prefill and greedy decode with the model resident in
memory. Use `--batch N` to time N simultaneous GPU decode streams and
compare their tokens and final logits with isolated runs.

```sh
./scripts/run-qwen4 bench
./scripts/run-qwen4 bench 5 128 512 2048 8192
./scripts/run-qwen4 bench --batch 4 5 128 2048
./scripts/run-qwen4 bench --prompt-file src/model/qwen4/inventory.zig
```

See [Qwen4 on M5 Ultra](docs/qwen4-m5-ultra.md) for measured speedups,
benchmark methodology, and instructions for checking the logits against MLX.

## yev3 decision model

```sh
./scripts/run-yev3
```

[yev3-35b-a3b](https://huggingface.co/choyiny/yev3-35b-a3b) is Qwen4-35B-A3B
fine-tuned for decisions. `POST /v1/systemone` takes a `state` and named
`noul`, `choice` or `score` questions and returns a probability for every
option without generating text, using yev's prompt and the temperatures in its
`calibration.json`. On DecideBench v2 it answers 87.8% of items, against
79.8% for stock Qwen4 on the same endpoint.

```sh
curl -s localhost:8080/v1/systemone -d '{"state": {"ticket": "Charged twice for one order"},
  "questions": {"team": {"type": "choice", "criteria": {"billing": null, "shipping": null}},
                "urgent": {"type": "noul", "instructions": "Did the customer lose money?"}}}'
```

yev3 ships bf16 weights only. On first run the script sets up Qwen4 with
`scripts/run-qwen4 --setup-only`, downloads the yev3 layers the fine-tune
changed (about 21 GB), and swaps them, re-quantized to 4-bit, into a copy of
the stock checkpoint at `~/.cache/peregrine/yev3-35b-a3b-4bit-aed2538`
(about 31 GB). The conversion needs about 85 GB of free disk and installs
`mlx` into `~/.cache/peregrine/venv`. Later runs serve that checkpoint
directly, without the stock one, which you can delete from the Hugging Face
cache to free 31 GB if you only serve yev3. Other flags go to
`scripts/run-qwen4`.

The server groups compatible questions and queued requests into idle GPU
slots on M5 Ultra. Each keeps its own attention history, projection
reductions, option order and calibration. The input token count always
charges the state once and every question, including repeats.

With spare memory, the server keeps up to 128 answers in RAM (up to 256 KiB
of rendered text per answer). A hit requires the same rendered state,
question, label IDs and temperature. Renaming a question can reuse its
answer. Changing one question recomputes just that question. On M5 Ultra,
the worker can also keep four short prefix states and one document state up
to 24,576 tokens, including room for the question. It skips the document
state when the SSD tier is active. These decision states stay separate from
chat checkpoints. Use `--prefix-cache-tokens 1` to disable cross-request
reuse. The server sizes these caches from memory left after reserving room
for inference and chat snapshots.

To check the endpoint, start a separate reference server with
`PEREGRINE_QWEN4_CPU_LOOKUP=1`, `--qwen4-max-batch 1` and
`--prefix-cache-tokens 1`. Run `scripts/check-systemone --record /tmp/answers.json`.
Restart with the same model and normal options and run
`scripts/check-systemone --reference /tmp/answers.json`. Add `--plain`
to both checks for the stock model. Use `--port` to select a local port.

For throughput, record a separate reference on the serial server with
`scripts/check-systemone --throughput fresh --record /tmp/tickets.json`.
On a fresh server for **each** measurement, run one of the commands below.
The test warms 16 tickets and times three rounds of 128 HTTP requests per
mix, with 16 clients. It counts only byte-identical responses and fails on
any error. `fresh` sends new tickets throughout. `reuse` varies the number
drawn from the warm set.

```sh
scripts/check-systemone --throughput fresh --reference /tmp/tickets.json
scripts/check-systemone --throughput reuse --reference /tmp/tickets.json
```

## Model Download

Peregrine does not download model files itself. Use the Hugging Face CLI once,
then let `scripts/run-qwen35` find the local directory:

```sh
hf download mlx-community/Qwen3.5-9B-4bit --local-dir /tmp/qwen3.5-9b-q4
```

If you store the checkpoint somewhere else, pass it explicitly:

```sh
./scripts/run-qwen35 serve --repo /path/to/Qwen3.5-9B-4bit
```

Or export it for repeated runs:

```sh
export PEREGRINE_QWEN35_REPO=/path/to/Qwen3.5-9B-4bit
./scripts/run-qwen35
```

Equivalent explicit form:

```sh
./scripts/run-qwen35 serve --host 127.0.0.1 --port 8080
```

Default serving profile:

```text
mode:                 serve
profile:              agent-optimized
max total tokens:     65536
default output:       512 tokens
max output:           4096 tokens
prefix cache:         24576 prompt tokens
prefill chunk:        1600 prompt tokens
prefill group:        10 chunks
socket timeout:       30 seconds
```

Override limits when needed:

```sh
./scripts/run-qwen35 serve \
  --max-total-tokens 16384 \
  --default-new-tokens 512 \
  --max-new-tokens 1024 \
  --prefix-cache-tokens 4096
```

Use `--dry-run` to print the exact `zig-out/bin/peregrine` command without
starting the server.

## MTP Speculative Decode

Peregrine runs a Qwen3.5 MTP sidecar for speculative decode: the sidecar
drafts one token and the verifier accepts it plus a bonus token, yielding up
to 2 tokens per verifier pass (1.5–1.9x decode throughput on warm agent
prompts).

MTP is **auto-enabled** when the sidecar is present — `scripts/run-qwen35`
detects it from `$PEREGRINE_QWEN35_MTP_REPO`, the Hugging Face cache, or
`/tmp/qwen3.5-9b-mtp-q4`. Download it once:

```sh
hf download mlx-community/Qwen3.5-9B-MTP-4bit --local-dir /tmp/qwen3.5-9b-mtp-q4
./scripts/run-qwen35 serve
```

To force it on with an explicit path, or off when present:

```sh
./scripts/run-qwen35 serve --mtp-dir /path/to/compatible-qwen3.5-9b-mtp-q4
./scripts/run-qwen35 serve --no-mtp
```

The sidecar must match the target model fingerprint. When MTP is disabled
(or a cached prefix lacks real hidden states), serving falls back to normal
greedy decode.

With MTP, the prefix cache also stores the target's normalized prompt
hidden states alongside the KV cache, and the persisted prefix-state file
includes them (format version 4; older files are rebuilt on first start).
The drafter is seeded from the cached prefix hiddens, so a warm prefix avoids
replaying the prompt through the target and drafter on every request. A
cached prefix without real hidden states (e.g. a file written by a non-MTP
run, or a prefix cached before MTP captured rows) disables MTP for that
request and falls back to normal decode until the prefix is re-prewarmed
under MTP. The hidden buffer adds a bounded ~192 MiB
(`prefix-cache-tokens × 4096 × 2 bytes`) to the prefix cache; the existing
`agent-optimized` defaults are already MTP-optimal.

## API Surface

Metadata:

```text
GET  /health
GET  /v1/me
GET  /v1/models
GET  /v1/models/{id}
GET  /v1/prefix/status
```

Serving:

```text
POST /v1/chat/completions
POST /v1/prefix/warmup
```

Metrics and dashboard:

```text
GET  /dashboard
GET  /v1/metrics
GET  /v1/metrics/history
```

`/v1/chat/completions` accepts omitted `model`, `qwen3.5-9b-4bit`,
`qwen3.5-9b-q4`, and `mlx-community/Qwen3.5-9B-4bit`. Other model ids are
rejected. It supports streaming SSE, non-streaming JSON, OpenAI text content
parts, function tools as Qwen prompt context, stop sequences, usage chunks when
`stream_options.include_usage` is true, and greedy generation controls.
Peregrine also always treats Qwen's `<|im_end|>` marker as an internal stop so
clients do not need to send it.

Supported output-token aliases are `max_new_tokens`, `max_tokens`,
`max_completion_tokens`, and `max_output_tokens`.

`response_format` is still accepted for text-only compatibility:
`json_object` and `json_schema` add a Qwen system instruction, and non-streaming
responses are post-validated after generation.

## Metrics Dashboard

Peregrine ships an embedded, dependency-free metrics dashboard at
`GET /dashboard`. Open `http://127.0.0.1:8080/dashboard` in a browser while the
server is running. The page polls two JSON endpoints every second and renders
summary cards, sparkline charts, and a recent-request table — no external
assets, no npm build, no CDN.

`GET /v1/metrics` returns a cumulative snapshot: request totals, token totals
(prompt/generated/reuse/computed), recent averages (TTFT, decode tok/s, prefix
hit ratio, MTP acceptance, tokens/step), and a live prefix-cache occupancy
snapshot. When the decode lock is busy, live cache fields are `null` and
`busy: true`.

`GET /v1/metrics/history` returns the last 256 completed request records
(oldest-first) with per-request timings, throughput, MTP acceptance, and a
cache-occupancy snapshot. Records store only numeric counts and timings —
never prompts, completions, or decoded text.

Structured metrics are always collected (independent of
`PEREGRINE_TRACE_PREFILL`), so the dashboard has data even when the trace env
var is not set. The trace logs remain a separate profiling surface.

## Pi Client Configuration

Pi reads local providers from `~/.pi/agent/models.json`. Add a `peregrine`
provider like this:

```json
{
  "providers": {
    "peregrine": {
      "name": "Peregrine",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "authHeader": false,
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false,
        "supportsUsageInStreaming": true,
        "thinkingFormat": "qwen",
        "maxTokensField": "max_tokens"
      },
      "models": [
        {
          "id": "qwen3.5-9b-q4",
          "name": "Qwen3.5 9B Q4 (Peregrine)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 64000,
          "maxTokens": 512,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          }
        }
      ]
    }
  }
}
```

Then select it in `~/.pi/agent/settings.json`:

```json
{
  "defaultProvider": "peregrine",
  "defaultModel": "qwen3.5-9b-q4",
  "defaultThinkingLevel": "off"
}
```

Merge those settings into the existing file instead of deleting unrelated Pi
fields such as packages, extensions, theme, or changelog state.

The Pi status line should then show:

```text
(peregrine) qwen3.5-9b-q4
```

If Pi runs outside the same host, start Peregrine on an externally reachable
interface:

```sh
./scripts/run-qwen35 serve --host 0.0.0.0 --port 8080
```

Then configure Pi with:

```text
baseUrl: http://<mac-lan-ip>:8080/v1
```

For the fastest first real Pi turn, save one captured Pi chat payload to
`/tmp/pi-peregrine-request.json` before starting Peregrine. The wrapper will
auto-prewarm that static prefix.

## Pi Prefix Warmup

If `/tmp/pi-peregrine-request.json` exists, `./scripts/run-qwen35 serve` uses it
automatically as a startup warmup request. Set
`PEREGRINE_PI_PREWARM_REQUEST=/path/to/request.json` to choose another captured
Pi/OpenAI payload, or pass `--no-auto-prewarm` to start cold.

Explicit captured-request warmup:

```sh
./scripts/run-qwen35 serve --prewarm-request-file /tmp/pi-peregrine-request.json
```

Peregrine renders and caches the stable prefix before the latest user content.
The first real request then computes only the short user suffix plus decode.

After startup prewarm completes, the warmed prefix state is persisted to
`~/.cache/peregrine/qwen35-9b-q4-prefix-state.bin` (atomic write, one bounded
file). The next server start reloads it in seconds instead of recomputing the
~minute-long raw cold prefill of the 16k Pi prefix. Override the location with
`--prefix-state-file FILE` or disable persistence with `--no-prefix-state`;
files that fail validation (format version, model fingerprint, exact size) are
ignored and the server falls back to a normal cold prefill.

Raw prompt warmup:

```sh
curl -sS http://127.0.0.1:8080/v1/prefix/warmup \
  -H 'content-type: application/json' \
  --data '{"prompt":"<exact rendered Qwen/Pi prefix>"}'
```

Raw prefix warmups also accept an `input` alias, including a string or singleton
string array. Chat-style warmups use `messages`.

Warm a captured Pi request after startup:

```sh
jq '. + {"warmup_mode":"before_last_user_content"}' /tmp/pi-peregrine-request.json \
  | curl -sS http://127.0.0.1:8080/v1/prefix/warmup \
      -H 'content-type: application/json' \
      --data-binary @-
```

Inspect cache state:

```sh
curl -sS http://127.0.0.1:8080/v1/prefix/status
```

The status response reports `cached_tokens`, `cached_logits`, hit/miss counts,
prefill chunk settings, full-cache dtype, prepared-RHS status, and whether the
raw cold first-content route is ready.

## Validation

Fast local validation:

```sh
zig build test
zig build ci
zig build -Doptimize=ReleaseFast
```
