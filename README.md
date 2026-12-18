# Peregrine

Peregrine is a local inference server for Apple Silicon, written in Zig and
Metal. It serves MLX checkpoints through an OpenAI-compatible chat API.

| Model | Start the server | Features |
| --- | --- | --- |
| [Qwen4-35B-A3B](docs/qwen4-serving.md) | `./scripts/run-qwen4` | Chat, tools, batched decoding and up to 1,048,576 tokens of context |
| [yev3-35b-a3b](docs/systemone.md) | `./scripts/run-yev3` | Qwen4 fine-tuned for classification and scoring |
| [Qwen3.5-9B](docs/qwen35.md) | `./scripts/run-qwen35` | Chat, optional MTP speculative decoding and a metrics dashboard |

## Requirements

- An Apple Silicon Mac with full Xcode. Check
  [GPU compatibility](docs/qwen4-serving.md#m5-ultra-kernels) before downloading Qwen4.
- Zig 0.16.0 and the Metal toolchain. The Qwen4 and yev3 scripts install
  both if needed. Automatic setup uses Python 3.
- Qwen4 keeps about 29 GiB of weights on the GPU, or 18 GiB with CPU
  lookup. Context and scratch buffers need additional memory.

## Qwen4-35B-A3B

```sh
./scripts/run-qwen4
```

On first run, the script downloads `mlx-community/Qwen4-35B-A3B-4bit-text`
(about 31 GB), builds `ReleaseFast` and serves `qwen4-35b-a3b-4bit` at
`http://127.0.0.1:8080/v1`. All three launchers use port 8080 by default.
In another terminal, try a chat request.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

The `model` field is optional. Thinking is off by default. Set
`"enable_thinking": true` for reasoning. Pass functions in `tools`.

### Server options

Pass these flags to `./scripts/run-qwen4`. Use `--repo DIR` for a local
checkpoint or `--setup-only` to stop after the build.

| Flag | What it controls | Default |
| --- | --- | --- |
| `--max-total-tokens N` | [Context](docs/qwen4-long-context.md) including output | 131,072 |
| `--default-new-tokens N` | Output limit when a request omits it | 512 |
| `--max-new-tokens N` | Maximum output per request | 4,096 |
| `--qwen4-max-batch N` | Simultaneous decode streams (1–128) | Up to 8 |
| `--max-active-connections N` | Connection limit, also caps batch size | 32 |
| `--prefix-cache-tokens N` | [RAM cache](docs/qwen4-prefix-cache.md) (`1` disables reuse) | Sized at startup |
| `--prefix-cache-dir DIR` | Spill evicted prefixes to an existing writable directory | Off |
| `--dflash-dir DIR` | [DFlash2](docs/qwen4-speculation.md) for single-stream greedy decoding | Off |

Batching and DFlash2 require native M5 Ultra kernels and GPU lookup.
CPU lookup serves one generation at a time.

## Speed on M5 Ultra

Measured on an M5 Ultra with a 64-core GPU and 96 GiB of memory.

| Workload | Result |
| --- | ---: |
| Decode, 1 stream | 268 tokens/s |
| Decode, 8 streams | 748 tokens/s total |
| Decode, 128 streams | 1,622 tokens/s total |
| Uncached 8,160-token prompt | 0.80 s |
| 1M-token context, cold / restored from SSD | 155.5 s / 3.6 s |
| System One, fresh requests from 16 clients | Qwen4 23 req/s, yev3 25 req/s |

The decode benchmarks timed 128 output tokens per stream on earlier Qwen4
builds. The [1- and 8-stream tests](docs/qwen4-m5-ultra.md#measurements)
used 128 synthetic prefill rows. The [128-stream test](docs/qwen4-m5-ultra.md#short-prompt-groups-and-recurrent-memory)
used prompts of 60–525 tokens. [Prompt timings](docs/qwen4-serving.md#m5-ultra-measurements)
and [System One rates](docs/systemone.md#measuring-throughput) come from `46e3530`.

## Decisions with yev3

`POST /v1/systemone` scores named `noul`, `choice` and `score` questions about a
shared `state` without generating text. On DecideBench v2, [yev3](docs/systemone.md)
scored 87.8% with worked examples in the instructions. Stock Qwen4 scored 79.8%.

The first run [converts yev3 to 4-bit](docs/systemone.md#setup) and needs
about 85 GB of free disk.

```sh
./scripts/run-yev3
```

Try this ticket with yev3 or stock Qwen4.

```sh
curl -sS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":{"ticket":"Charged twice for one order"},
       "questions":{"team":{"type":"choice","criteria":{"billing":null,"shipping":null}}}}'
```

## Qwen3.5-9B

Download the checkpoint with the Hugging Face CLI. The server automatically
enables [MTP speculative decoding](docs/qwen35.md#mtp-speculative-decode)
when it finds a compatible sidecar.

```sh
hf download mlx-community/Qwen3.5-9B-4bit --local-dir /tmp/qwen3.5-9b-q4
./scripts/run-qwen35
```

## API

| Available on | GET | POST |
| --- | --- | --- |
| All models | `/`, `/health`, `/v1/models`, `/v1/models/{id}` | `/v1/chat/completions` (JSON or SSE) |
| Qwen4 and yev3 | — | `/v1/systemone` |
| Qwen3.5 | `/v1/me`, `/v1/prefix/status`, `/dashboard`, `/v1/metrics`, `/v1/metrics/history` | `/v1/prefix/warmup` |

## Development

These commands need Zig 0.16.0 on `PATH`.

```sh
zig build test
zig build ci
zig build -Doptimize=ReleaseFast
```
