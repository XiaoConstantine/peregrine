# <img src="src/server/chat/falcon.svg" alt="" width="48" height="48" align="absmiddle"> Peregrine

Run Qwen or [Muse Glimmer](docs/glimmer.md) locally on Apple Silicon with Zig and Metal. Chat in your browser,
connect [mu](docs/agent-apis.md#connect-mu) or [Pi](docs/cli.md#connect-pi),
or use [OpenAI Responses or Anthropic Messages](docs/agent-apis.md).

## Quick start

You need an Apple Silicon Mac with full Xcode and Python 3.9 or later.
Check [Qwen4 GPU support](docs/qwen4-serving.md#m5-ultra-kernels) or
[Glimmer memory requirements](docs/glimmer.md#context-and-memory) before downloading.

```sh
git clone https://github.com/XiaoConstantine/peregrine.git
cd peregrine
./peregrine serve --model qwen4
```

The first run installs Zig 0.16.0 and the Metal compiler if needed, builds
Peregrine and downloads the model. Wait for **Ready**, then open
[Chat](http://127.0.0.1:8080/chat) or the [Dashboard](http://127.0.0.1:8080/dashboard).
Chat allows up to 4,096 tokens per reply by default. Press **Ctrl+C** in the
terminal to stop.

| Model | Launch command | First run |
| --- | --- | --- |
| [Qwen4-35B-A3B](docs/qwen4-serving.md) | `./peregrine serve --model qwen4` | 31 GB + 790 MB for DFlash2 on M5 Ultra |
| [Muse Glimmer 1.5 30B](docs/glimmer.md) | `./peregrine serve --model glimmer` | 33.5 GB for 8-bit weights + 3 GB for DFlash2 |
| [Qwen3.5-9B](docs/qwen35.md) | `./peregrine serve --model qwen35` | 6 GB download |
| [yev3-35b-a3b](docs/systemone.md) | `./peregrine serve --model yev3` | 85 GB free for conversion |

Qwen4 starts at about 30.4 GiB with DFlash2 on a 96 GiB M5 Ultra,
29.1 GiB without it, or 18.1 GiB with CPU lookup.
[8-bit Glimmer](docs/glimmer.md#context-and-memory) defaults to one 272K
stream. With DFlash2, allow about 36.1 GiB including scratch space. Use
`--max-context 128K` to reduce memory use.

In another terminal, run `./peregrine status`, connect an installed Pi client
with `./peregrine pi`, or send a request directly.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

The `model` field is optional. Qwen4 starts with thinking off. Set
`"enable_thinking": true` for reasoning. [Glimmer](docs/glimmer.md) samples and
reasons by default. Pass functions in `tools`.

## Qwen4 options

Use `./peregrine serve --help` for all options. See the [CLI guide](docs/cli.md)
for installation, local checkpoints, offline use and troubleshooting.

| Flag | What it controls | Default |
| --- | --- | --- |
| `--max-total-tokens N` | [Context](docs/qwen4-long-context.md) including output | 131,072 |
| `--max-new-tokens N` | Maximum output per request, limited by remaining context | 4,096 |
| `--default-new-tokens N` | Output limit when an API client omits it | `--max-new-tokens` |
| `--max-thinking-tokens N` | [Reasoning budget](docs/agent-apis.md#thinking-limit) within the output limit | Automatic |
| `--qwen4-max-batch N` | Simultaneous decode streams (1–128) | Up to 8 |
| `--max-active-connections N` | Connection limit, also caps batch size | 32 |
| `--prefix-cache-tokens N` | [RAM cache](docs/qwen4-prefix-cache.md) (`1` disables reuse) | Sized at startup |
| `--prefix-cache-dir DIR` | Spill evicted prefixes to an existing writable directory | Off |
| `--no-dflash` | [DFlash2](docs/qwen4-speculation.md) for up to 8 streams | On when supported |
| `--sample-thinking` | [Qwen4 sampling preset](docs/agent-apis.md#sampling) for thinking requests | Off |

Batching and DFlash2 require native M5 Ultra kernels and GPU lookup.
CPU lookup serves one generation at a time.

## Qwen4 speed on M5 Ultra

Measured on an M5 Ultra with a 64-core GPU and 96 GiB of memory.

| Workload | Result |
| --- | ---: |
| Decode, 1 stream | 268 tokens/s |
| Decode, 8 streams | 748 tokens/s total |
| Decode, 128 streams | 1,622 tokens/s total |
| Uncached 8,160-token prompt | 0.80 s |
| 1M-token context, cold / restored from SSD | 155.5 s / 3.6 s |
| System One, fresh requests from 16 clients | Qwen4 23 req/s, yev3 25 req/s |

The decode benchmarks timed 128 output tokens per stream without DFlash2
on earlier Qwen4 builds. The [1- and 8-stream tests](docs/qwen4-m5-ultra.md#measurements)
used 128 synthetic prefill rows. The [128-stream test](docs/qwen4-m5-ultra.md#short-prompt-groups-and-recurrent-memory)
used prompts of 60–525 tokens. [Prompt timings](docs/qwen4-serving.md#m5-ultra-measurements)
and [System One rates](docs/systemone.md#measuring-throughput) come from `46e3530`.

## Decisions with yev3

`POST /v1/systemone` scores named `noul`, `choice` and `score` questions about a
shared `state` without generating text. On DecideBench v2, [yev3](docs/systemone.md)
scored 87.8% with worked examples in the instructions. Stock Qwen4 scored 79.8%.

Try this ticket with yev3 or stock Qwen4.

```sh
curl -sS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":{"ticket":"Charged twice for one order"},
       "questions":{"team":{"type":"choice","criteria":{"billing":null,"shipping":null}}}}'
```

## API

| Available on | GET | POST |
| --- | --- | --- |
| All models | `/chat`, `/health`, `/ready`, `/status`, `/v1/models`, `/v1/models/{id}` | `/v1/chat/completions` (JSON or SSE) |
| [All models · agents](docs/agent-apis.md) | — | `/v1/responses`, `/v1/messages` (JSON or SSE), `/v1/responses/input_tokens`, `/v1/messages/count_tokens` |
| [All models · metrics](docs/cli.md#dashboard) | `/dashboard`, `/metrics` (Prometheus), `/v1/metrics` and `/v1/metrics/history` (JSON) | — |
| [Glimmer, Qwen4 and yev3](docs/systemone.md) | — | `/v1/systemone` |
| Qwen3.5 | `/v1/me`, `/v1/prefix/status` | `/v1/prefix/warmup` |

## Development

Run `./peregrine doctor` to check your setup. Direct builds need Zig 0.16.0 on `PATH`.

```sh
zig build test
zig build ci
zig build -Doptimize=ReleaseFast
```

Use `zig build ci -Dmetal-tests=false` while the GPU is reserved. This
still compiles the shaders and reports tests that need Metal as skipped.
