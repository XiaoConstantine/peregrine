# <img src="src/server/chat/falcon.svg" alt="" width="48" height="48" align="absmiddle"> Peregrine

Run Muse Glimmer and Qwen locally on Apple Silicon with Zig and Metal.
Chat in your browser, connect [mu](docs/agent-apis.md#connect-mu) or
[Pi](docs/cli.md#connect-pi), or use the [OpenAI and Anthropic endpoints](#api).
Glimmer also supports screenshots and on-device speech transcription.

## Quick start

You need an Apple Silicon Mac, full Xcode and Python 3.9 or later.
Check [Qwen4 GPU support](docs/qwen4-serving.md#m5-ultra-kernels) before
downloading. For the smallest model, replace `qwen4` with `qwen35`.

```sh
git clone https://github.com/XiaoConstantine/peregrine.git
cd peregrine
./peregrine serve --model qwen4
```

The launcher installs Zig 0.16.0 and the Metal compiler if needed, builds
Peregrine and downloads the weights. Wait for **Ready**, then open
[Chat](http://127.0.0.1:8080/chat) or the [Dashboard](http://127.0.0.1:8080/dashboard).
Press **Ctrl+C** in the server terminal to stop.

In another terminal, run `./peregrine status`, start an installed Pi client
with `./peregrine pi`, or send a request directly.

```sh
curl -sS http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"input":"Write a Go function that reverses a string."}'
```

For OpenAI clients, use `http://127.0.0.1:8080/v1` and the model ID from
`./peregrine status`. Keep the default loopback address for local use.
The server has no authentication.

## Choose a model

Run `./peregrine serve --model NAME`. Add `--dry-run` to preview the launch
or `--offline` to use local files only. See the [CLI guide](docs/cli.md).

| Preset | Model | Default context | First run |
| --- | --- | ---: | --- |
| `qwen4` | [Qwen4-35B-A3B, 4-bit](docs/qwen4-serving.md) | 128K | 31 GB + 790 MB for DFlash2 on M5 Ultra |
| `glimmer` | [Muse Glimmer 1.5 30B, 8-bit](docs/glimmer.md) | 272K | 33.5 GB + 3 GB for DFlash2 |
| `glimmer-4bit` | [Muse Glimmer 1.5 30B, 4-bit](docs/glimmer.md) | 272K | 19.5 GB + the same 3 GB assistant |
| `qwen35` | [Qwen3.5-9B, 4-bit](docs/qwen35.md) | 64K | 6 GB, optional [MTP](docs/qwen35.md#mtp-speculative-decode) |
| `yev3` | [Qwen4 fine-tuned for decisions](docs/systemone.md#setup) | 128K | Allow 85 GB free for conversion |

Context includes the prompt and reply. Glimmer and [Qwen4](docs/qwen4-long-context.md)
support `--max-context 1M` when memory allows. `--max-total-tokens` is an alias.

- `--max-new-tokens` limits replies to 4,096 tokens by default, capped by remaining context. Set `--default-new-tokens` for a lower limit when the client omits one.
- `--max-thinking-tokens` [leaves room for answers and tools](docs/agent-apis.md#thinking-limit) on Glimmer, Qwen4 and yev3.
- Glimmer and supported Qwen4 setups use DFlash2 by default. Skip it with `--no-dflash`. On yev3, opt in with `--dflash`.

## Glimmer

[8-bit Glimmer](docs/glimmer.md#context-and-memory) starts with one 272K
stream and budgets about 36.1 GiB with DFlash2. Try `--max-context 128K`
to reduce memory use. Glimmer samples and reasons by default. For a direct
Responses reply, send `"reasoning":{"effort":"none"}`. Leave thinking on for tools.

For two agents, use two slots to keep both prompts in memory. This example
also enables [experimental tiled decoding](docs/glimmer.md#experimental-8-bit-layout)
and shared drafting on M5.

```sh
./peregrine serve --model glimmer --glimmer-max-batch 2 \
  --glimmer-tiled --glimmer-combined-draft --glimmer-cache-retries \
  --max-new-tokens 16K --max-thinking-tokens 2K
```

- **[Retry caching](docs/glimmer.md#retrying-the-same-input)** can skip prefill
  on identical inputs and still generate a fresh reply. Up to eight slots can
  [share a memory budget](docs/glimmer.md#sharing-the-global-kv-budget) with `--glimmer-kv-pool-tokens`.
- **[Screenshots](docs/glimmer.md#image-input)** require `--glimmer-vision` on
  8-bit Glimmer with Python 3.11+, MLX, NumPy and Pillow. Send inline PNG or
  JPEG on any generation API. A spare slot can [prepare a frame](docs/glimmer.md#prepare-a-frame-before-the-question)
  while other chats decode. Use `"max_image_tokens":512` for an overview
  or omit it to preserve small text.
- **[Dictation](docs/glimmer.md#speech-input)** runs locally. Run
  `./peregrine setup --tinyasr` once and add `--glimmer-speech` to serve
  English and Chinese. Transcribe WAV or MP3, send audio in Chat, or stream
  live audio. Apple SpeechAnalyzer is also available.

## Qwen4

Qwen4 starts in greedy mode with thinking off. Send `"enable_thinking":true`
in Chat Completions to enable reasoning. Use `--sample-thinking` to apply
the [sampling preset](docs/agent-apis.md#sampling) to thinking requests.

On a 96 GiB M5 Ultra, Qwen4 starts at about 30.4 GiB with [DFlash2](docs/qwen4-speculation.md),
29.1 GiB without it or 18.1 GiB with CPU lookup. Batching and DFlash2 require
native M5 Ultra kernels and GPU lookup. CPU lookup serves one generation at a time.

| Option | Default | Purpose |
| --- | --- | --- |
| `--qwen4-max-batch N` | Up to 8 | Set 1–128 decode streams. DFlash2 supports up to 8. |
| `--max-active-connections N` | 32 | Limit connections and batch size. Raise it for larger batches. |
| `--prefix-cache-tokens N` | Sized at startup | Set the [RAM cache](docs/qwen4-prefix-cache.md). Use `1` to disable reuse. |

## Saving prompts on SSD

SSD caching is **off by default**. Point `--prefix-cache-dir DIR` at an
existing private directory on a local SSD. The default quota is 32 GiB.

- [Glimmer](docs/glimmer.md#keeping-checkpoints-on-ssd) can restore text prompts
  across restarts. Checkpoints contain private data and can include transcripts.
  Images and System One bypass this cache.
- [Qwen4 and yev3](docs/qwen4-prefix-cache.md#optional-ssd-tier) release disk checkpoints when the server exits.

## Performance on M5 Ultra

Measured on a 64-core GPU with 96 GiB of memory. Decode rates exclude prefill
and sum output across streams. The models used different workloads.

| Decode, tokens/s | 1 stream | 8 streams | 128 streams |
| --- | ---: | ---: | ---: |
| [Glimmer 8-bit](docs/glimmer.md#tiled-decoding-and-prompt-reuse), tiled DFlash2, greedy code | 157.5 | 596 | — |
| [Qwen4](docs/qwen4-m5-ultra.md#measurements), no DFlash2 | 268 | 748 | [1,622](docs/qwen4-m5-ultra.md#short-prompt-groups-and-recurrent-memory) |

| Prompt work with the model loaded | Cold | With reuse |
| --- | ---: | ---: |
| Glimmer, 61,440-token review, prefill | 35.74 s | 2.44 s after a one-token edit |
| Glimmer, 110,592 tokens, time to first token | 69.95 s | 0.23 s from SSD after restart |
| [Qwen4](docs/qwen4-serving.md#m5-ultra-measurements), 8,160 tokens, prompt preparation | 0.80 s | — |
| Qwen4, 1M context, prompt preparation | 155.5 s | 3.6 s from SSD |

Glimmer generated 512 tokens per code exercise. Retry caching reused 57,760
tokens from RAM after the edit. Both SSD hits required a saved checkpoint.
Qwen4 decode used earlier builds with 128 output tokens per stream.
Qwen4 prompt timings come from `46e3530`.

## System One decisions

Glimmer, Qwen4 and [yev3](docs/systemone.md) score `noul` (probability of yes),
`choice` and `score` questions about shared state without generating text.

```sh
curl -sS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":{"ticket":"Charged twice for one order"},
       "questions":{"team":{"type":"choice","criteria":{"billing":null,"shipping":null}}}}'
```

On DecideBench v2, yev3 scored 87.8% with worked examples and stock Qwen4
scored 79.8%. On the M5 Ultra at `46e3530`, [16 clients sending fresh tickets](docs/systemone.md#measuring-throughput)
reached 25 requests/s with yev3 and 23 with Qwen4.
[Glimmer](docs/systemone.md#glimmer) returns uncalibrated probabilities.
On M5, 8-bit Glimmer can pack up to 16 compatible questions with `--glimmer-pack-decisions`.

## API

All models support JSON and streaming SSE for [generation](docs/agent-apis.md).
Clients run tools and send the results back.

| Feature | Method | Paths |
| --- | --- | --- |
| Generation | POST | `/v1/chat/completions`, `/v1/responses`, `/v1/messages` |
| Count input tokens | POST | `/v1/responses/input_tokens`, `/v1/messages/count_tokens` |
| Browser | GET | `/chat`, `/dashboard` |
| Server and models | GET | `/health`, `/ready`, `/status`, `/v1/models`, `/v1/models/{id}` |
| [Metrics](docs/cli.md#dashboard) | GET | `/metrics` (Prometheus), `/v1/metrics` and `/v1/metrics/history` (JSON) |
| Decisions on Glimmer, Qwen4 and yev3 | POST | `/v1/systemone` |
| Glimmer with speech | POST | `/v1/audio/transcriptions` |
| [TinyASR live dictation](docs/glimmer.md#live-dictation) | WebSocket | `/v1/audio/transcriptions/stream` |
| 8-bit Glimmer images or Qwen3.5 text | POST | `/v1/prefix/warmup` |
| Qwen3.5 only | GET | `/v1/me`, `/v1/prefix/status` |

## Development

Run `./peregrine doctor` to check your setup and `./peregrine serve --help` for
all options. Direct builds need Zig 0.16.0 on `PATH`.

```sh
zig build test
zig build ci
zig build -Doptimize=ReleaseFast
```

Use `zig build ci -Dmetal-tests=false` while the GPU is reserved. It still
compiles shaders and reports tests that need Metal as skipped.
