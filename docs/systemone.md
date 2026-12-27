# System One decisions and yev3

```sh
./peregrine serve --model yev3
```

[yev3-35b-a3b](https://huggingface.co/choyiny/yev3-35b-a3b) is Qwen4-35B-A3B
fine-tuned for decisions. Glimmer, Qwen4 and yev3 accept `POST /v1/systemone` with a
shared `state` and named `questions`. The server scores the possible answers
without generating text.

In the [dashboard](cli.md#dashboard), select **System One** under **Recent
requests** to inspect decision latency, question counts and answer-cache hits.

| Question type | Answer |
| --- | --- |
| `noul` | Probability of yes |
| `choice` | Most likely option, confidence and per-option probabilities |
| `score` | Expected level and per-level probabilities |

With yev3 the server uses yev's prompt and the temperatures in
`calibration.json`. On DecideBench v2, yev3 scored 87.8% and stock Qwen4
scored 79.8% on the same endpoint.

```sh
curl -sS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state": {"ticket": "Charged twice for one order"},
  "questions": {"team": {"type": "choice", "criteria": {"billing": null, "shipping": null}},
                "urgent": {"type": "noul", "instructions": "Did the customer lose money?"}}}'
```

## Glimmer

Start `./peregrine serve --model glimmer` and use the same request above.
Glimmer scores the first direct answer after its low-effort chat header.
It uses the loaded target and skips the assistant. Probabilities are
uncalibrated, with temperature 1 for each type. Ask up to 16 questions.
Labels are `Yes` and `No`, `A`–`Z` then `a`–`z` for 2–52 choices, and
`0`–`9` for 2–10 ordered levels. Scores are zero-based expectations.

One decision request at a time owns the scoring workspace. With native
8-bit M5 prefill and at least 2,048 prefix tokens enabled, Glimmer can
reuse one short prompt and up to two recent documents across requests.
For example, send the same `state` with a new question to skip rereading
the matching text. Reuse requires identical rendered tokens, including
the date, and compatible 32-token tiles within each 2,048-token chunk.
An edit near a chunk or matrix boundary can cause a longer reread.

The server allocates these checkpoints on demand within its existing
decision memory allowance, up to 1,280 MiB combined. To grow a slot it
can copy a prefix if both allocations fit alongside the other documents.
Otherwise it splits the group or rereads the document. The short slot
uses under 85 MiB without packing. Each document is limited to the
smallest of 65,536 tokens, the prefix setting and the admitted context.
Longer inputs can still be scored up to the advertised limit. They
release the checkpoints first.
Chat slots and their KV pool are separate. Decisions yield to active
decoders between groups of layers on long forwards.

Usage counts the shared state once and each question once.
In `/v1/metrics/history`,
`decision_prefill_tokens` counts actual work, including any partial tile
recomputed. `cached_questions` counts exact answer hits. A full hit skips
the GPU and reports zero score time and zero forwarded tokens.

When at least 2,048 prefix tokens are enabled and spare memory permits,
Glimmer keeps up to 16 recent answers in RAM (about 4 MiB). A hit needs
the same model, complete rendered token IDs including the date, ordered
answer labels and temperature. Prompts over 65,536 tokens bypass this cache.
A renamed question can reuse its probabilities. The response always uses
the current request’s names and logical usage. For no cross-request
decision reuse, set `--prefix-cache-tokens 1` and omit
`--glimmer-cache-retries`, `--glimmer-share-prefix` and `--glimmer-pack-decisions`.

`--glimmer-pack-decisions` is experimental and off by default. On native
8-bit M5 it can evaluate up to 16 compatible questions together, even
on the first request. The first question computes a cold common prefix
once. Each question keeps an independent attention range. The server can grow a
private slot to 8,192 positions within the same memory allowance. When
the group is too large or would change a reduction, it splits the group
or scores individual questions. Check `batch_size` in the history for the
widest group that ran. A complete answer hit has width zero.

`--glimmer-fuse-decisions` is a separate experiment, off by default.
It requires `--glimmer-tiled` and `--glimmer-pack-decisions`. For one
to four questions with at most 256 physical rows, it can reuse the
prompt's weight loads for the final answer markers when they fit the
same tiles. Larger or incompatible groups keep separate passes. History
includes `decision_fused_questions` only when the server used this path.
Check score parity on your device before relying on the trial.

`/status` reports `settings.systemone_max_tokens` after reserving chat
memory. The limit includes the state, template and longest question.
Exceeding the context returns HTTP 400. Insufficient spare memory returns
HTTP 503 (`decision_capacity`). Shorten the input or reserve less chat memory.

[The Glimmer check](../scripts/check-glimmer-systemone) separates a CPU
template check (`prepare`), a cold MLX run (`reference`), and the dedicated
test server (`live`). Use the [memory guard](glimmer.md#reproduce-on-m5-ultra) for each model
process and finish the reference before starting the server.

## Setup

yev3 ships bf16 weights only. On first run [Peregrine](cli.md) prepares stock
Qwen4 and downloads the changed yev3 layers (about 21 GB). It quantizes the
layers to 4-bit and swaps them into a copy of Qwen4 at
`~/.cache/peregrine/yev3-35b-a3b-4bit-aed2538` (about 31 GB). Allow about
85 GB of free disk for a fresh installation. The conversion installs `mlx`
in `~/.cache/peregrine/venv`.

Later runs use the converted checkpoint directly. Use `--offline` to require
local files. The `./scripts/run-yev3` shortcut accepts the same serve flags.

## Batching and reuse

Qwen4 and yev3 group compatible questions and queued requests into idle GPU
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

## Checking answers

For Qwen4 or yev3, start a separate reference server with
`PEREGRINE_QWEN4_CPU_LOOKUP=1`, `--qwen4-max-batch 1` and
`--prefix-cache-tokens 1`. Run `scripts/check-systemone --record /tmp/answers.json`.
Restart with the same model and normal options and run
`scripts/check-systemone --reference /tmp/answers.json`. Add `--plain`
to both checks for the stock model. Use `--port` to select a local port.

## Measuring throughput

For Qwen4 and yev3 throughput, omit `--plain`. Record a separate reference
for each checkpoint on the serial server with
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

At `46e3530`, the [fresh ticket test](../scripts/check-systemone) used one
three-way `choice` question per ticket on a 96 GiB M5 Ultra with a 64-core GPU.
Both servers ran on localhost with `--max-total-tokens 32768` and a batch
limit of eight. All 400 replies per model matched the serial reference.

| Model | Fresh requests/s by round | Median requests/s |
| --- | ---: | ---: |
| Qwen4 | 21.83, 23.18, 23.28 | 23.18 |
| yev3 | 25.21, 25.21, 25.45 | 25.21 |
