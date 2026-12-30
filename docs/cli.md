# Peregrine CLI

Run these commands from the checkout. For a command you can use anywhere,
run `./peregrine install`. It links `~/.local/bin/peregrine` to this checkout
and prints a `PATH` command if needed. Keep the checkout in place. It leaves
existing commands and shell startup files alone. Use `--prefix DIR` to
install under `DIR/bin`.

For tab completion, run `eval "$(peregrine completion zsh)"` in a Zsh shell
with completion enabled. For Bash, run `eval "$(peregrine completion bash)"`.
The script completes commands, flags and model names without querying a server.

## First launch

```sh
./peregrine doctor
./peregrine models
./peregrine serve --model qwen4
```

`doctor` checks Apple Silicon, Xcode, Metal, Zig, disk space and the port
without installing anything. After a build it also shows the GPU, Metal
working set and Qwen4 prefill support. `models --paths` checks the local
checkpoint files and shows their directories. Use `serve --dry-run` with a
model to preview a launch.

| Preset | Checkpoint | Speculative decoding |
| --- | --- | --- |
| `qwen4` | [Qwen4-35B-A3B](qwen4-serving.md) | [DFlash2](qwen4-speculation.md) by default on M5 Ultra with GPU lookup. Use `--no-dflash` to skip it. |
| `glimmer` | [Muse Glimmer 1.5 30B, 8-bit](glimmer.md) | 8-bit DFlash2 by default. `--glimmer-decode mlx` selects stock MLX-LM arithmetic. |
| `glimmer-4bit` | [Muse Glimmer 1.5 30B, 4-bit](glimmer.md) | Same 8-bit DFlash2 assistant. |
| `yev3` | [yev3](systemone.md#setup) converted to 4-bit | Opt in with `--dflash` for generation. System One does not use the draft. |
| `qwen35` | [Qwen3.5-9B](qwen35.md) | `--mtp` downloads [MTP](qwen35.md#mtp-speculative-decode). A local sidecar is used automatically unless you pass `--no-mtp` |

`--model` also accepts the corresponding Hub ID from `models`. The engines
support specific model shapes and quantizations. For a local MLX checkpoint,
pass `--model-dir DIR`. Both relative and absolute directories work.

At **Ready**, follow the chat link or give your OpenAI-compatible client
the API base URL and model ID. Use any placeholder key if a local client
requires one. The server has no authentication. Keep the default
`127.0.0.1` binding for local use.

- Chat supports streaming, Stop, Retry, thinking and a custom system prompt.
  Chat requests the server's maximum output (normally 4,096 tokens, including
  thinking). Use the sliders next to **Thinking** for a shorter limit.
  If a reply stops at the limit, **Continue** sends a follow-up with the
  partial reply in context. A longer retry applies to that reply only.
  Click a reply’s token count to see input and cached tokens, time to first
  text and output tokens per second including prompt time.
  The page keeps the conversation in the tab until New chat or reload.
  Clearing the page leaves server-side prefix caches intact.
- Both [Glimmer models](glimmer.md#context-and-memory) default to a 272K
  context including output. Set `--max-context 128K` for a smaller memory footprint.
- `--prefix-cache-dir DIR` enables the optional SSD cache. [Glimmer](glimmer.md#keeping-checkpoints-on-ssd)
  saves private text prompt data across restarts. [Qwen4 and yev3](qwen4-prefix-cache.md#optional-ssd-tier)
  release their SSD files when the server exits. Use `--prefix-cache-disk-gib N`
  to change the default 32 GiB quota.
- Chat Completions, Responses and Messages use `--max-new-tokens` (4,096)
  when a request omits its output limit. Set `--default-new-tokens` to give
  those requests a lower limit. Explicit limits can go up to the server cap.
  Output always fits the space left after the rendered prompt.
- On Glimmer, Qwen4 and yev3, `--max-thinking-tokens 12K` [limits reasoning](agent-apis.md#thinking-limit)
  independently of total output. With tools and a 16K output limit, the
  automatic setting already leaves 4K for the closing marker and the reply.
  The flag keeps the 12K thinking limit even if you increase total output.
- On Qwen4 and yev3, `--thinking-transition "I will act now."` adds an optional
  [closing paragraph](agent-apis.md#optional-thinking-transition) inside
  the thinking budget on a forced close for repetition or budget. It is
  off by default. Override it per request with `thinking_transition`.
- For [local dictation and audio in Chat](glimmer.md#speech-input), run
  `./peregrine setup --tinyasr` once, then serve either Glimmer model with
  `--glimmer-speech`. TinyASR detects English or Chinese, including when
  launched with the older `--glimmer-speech en-US` syntax. For an installed
  Apple locale on macOS 26+, use `--glimmer-speech en-US --glimmer-speech-engine apple`.
- For [PNG and JPEG input](glimmer.md#image-input), start 8-bit Glimmer with
  `--glimmer-vision`. This needs a local Python with MLX, NumPy and Pillow.
- Glimmer samples by default, including direct answers. See [Glimmer](glimmer.md)
  for the 8-bit defaults, memory requirements and decoding modes.
- Qwen4 and yev3 use greedy decoding by default. Add `--sample-thinking` to
  apply the [model sampling preset](agent-apis.md#sampling) to requests with
  thinking enabled. Use `--base-seed N` to [repeat samples](agent-apis.md#reproduce-a-sample)
  for each prompt. This option alone leaves greedy decoding enabled. The
  Ready summary and `./peregrine status` show both settings.
- On Glimmer, Qwen4 and yev3, `--drop-reasoning-history` omits
  [prior thoughts](agent-apis.md#prior-reasoning) from prompts while keeping
  visible messages, calls and results. This is off by default.
- On Qwen4 and yev3, `--tool-loop-threshold 2` [samples the next reply](agent-apis.md#repeated-tool-turns)
  after two identical tool turns with unchanged results. The model sees
  only two copies of repeated turns. Usage counts the full input. Use 0
  to disable it (the default). Choose a higher threshold for polling.
- On Glimmer, `--glimmer-reject-dir DIR` saves [rejected replies](glimmer.md#rejected-replies)
  from all clients, including reasoning. It is off by default and limited to
  64 files and 64 MiB in a private directory.
- For a private Qwen4 or yev3 diagnostic session, `--loop-log FILE` saves
  [sensitive replies after guard interventions](agent-apis.md#local-loop-evidence)
  from all Qwen4 or yev3 clients. This is off by default.
- `./peregrine status` prints live limits, memory at startup and request
  and token counts. Use `--json` for scripts. Pass the same `--port` as the server.
- Open the [dashboard](#dashboard) from the **Ready** summary, `./peregrine status`
  or the Chat header. The header link opens a new tab so your conversation stays open.
- **Ctrl+C** in the server terminal stops the process. Restart it to change
  the model or pick up a new build.

## Pauses between turns

With GPU lookup on M5 Ultra, Qwen4 and yev3 keep the target weights and
lookup tables warm for 15 seconds after **Ready** and after the last
active request. This shortens
the wait for the next reply, but keeps about 29 GiB of existing model
memory wired for longer. The refresh skips the draft. For a minute
between API calls, run

```sh
./peregrine serve --model qwen4 --keep-warm 1m
```

Chat can also start warming the model while you write. It sends an empty
hint on the first edit and at most once every three seconds as you keep
typing. The server can see when you start typing. Unsent text stays in the
tab until you send it. Hints expire after six seconds and never generate
tokens, add requests to the dashboard or populate the prefix cache. After a
long pause, pasting and sending immediately can still mean a cold start.

Use `--keep-warm 0` for typing hints alone or `--no-warm-on-type` for the
timer alone. Set both to turn off idle refresh entirely. The timer accepts
seconds or minutes up to `60m`. Check the settings with `./peregrine status`.

## Connect mu

Use [Responses or Messages](agent-apis.md#connect-mu) for multi-turn
sessions with continuity and tool calls. Both use the model and context
shown by `./peregrine status`.

## Connect Pi

In a second terminal, with Pi already on your `PATH`, run

```sh
./peregrine pi
```

Peregrine checks the local server and loads a [Pi extension](../scripts/peregrine_pi.mjs)
for this process. The `peregrine-local` provider uses the reported model,
context and maximum output. Pi starts Glimmer at low reasoning effort for
tool calls. Other models start with thinking off. Pi retains its usual
session behavior. The launcher does not edit Pi's configuration.

Use `./peregrine pi --port 8081 --dry-run` to check the connection on a
different port. Pass Pi flags after `--`, for example
`./peregrine pi --port 8081 -- --no-session`.

## Offline and custom setups

```sh
./peregrine setup --model qwen4
./peregrine serve --model qwen4 --offline --max-context 128K
```

`setup` builds the server and prepares the weights without opening a port.
`--offline` requires local tools and complete target weights. It also applies when
`HF_HUB_OFFLINE=1`. The [setup code](../scripts/peregrine_setup.py) pins new
downloads. For Hub files it checks `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`,
`HF_HOME` and `XDG_CACHE_HOME` in that order. Zig, the optional Python
environment and converted yev3 weights live under `~/.cache/peregrine`.

Glimmer fetches its pinned 3 GB assistant. On a compatible Mac Qwen4
fetches a 790 MB DFlash2 draft. Use `--no-dflash` with `setup` and `serve` to skip it.
If a download fails, the draft is missing offline or memory is tight,
the server explains why and continues with ordinary decoding.
**Ready** and `./peregrine status` show the active draft and its stream limit.
Use `--dflash` to require the files or `--dflash-dir DIR` to supply your own copy.

The original `scripts/run-qwen4`, `scripts/run-yev3` and `scripts/run-qwen35`
commands remain available. The Qwen3.5 shortcut is local-only.
For direct builds, `zig-out/bin/peregrine serve DIR` skips setup and uses
the native defaults shown by `zig-out/bin/peregrine serve --help`. Use
`zig-out/bin/peregrine device` for the Metal report in JSON.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Xcode or Metal is missing | Install full Xcode. For a custom location set `DEVELOPER_DIR` to its `Contents/Developer`. Run `setup` online for the Metal compiler. |
| Download interrupted | Retry the same command to resume. Check `models --paths` for missing shards and environment overrides. |
| Qwen4 prefill unavailable | Check [GPU support](qwen4-serving.md#m5-ultra-kernels) and `MLX_METAL_GPU_ARCH`. Use `serve --model qwen35` for chat. |
| Port in use | Run `./peregrine status` to check the running model. Choose `--port 8081`, or `--port 0` for an available port. |
| Insufficient GPU memory | Lower `--max-context` or `--qwen4-max-batch`. Check [GPU requirements](qwen4-serving.md#m5-ultra-kernels). |
| Need launch details | Add `--verbose` to `serve`. Include `./peregrine --version` and `./peregrine doctor` when reporting an issue. |

## Dashboard

Open [Dashboard](http://127.0.0.1:8080/dashboard) on the server's port.
Both pages follow your system's light or dark setting. Select the model
in either header to see the server limits or copy the API base URL.
Select a request to see its response format, timings, token counts and cache
occupancy. Filter by Chat Completions, Responses, Messages, System One or
failures. **All chat** combines the three generation APIs.

| GET | Returns |
| --- | --- |
| `/dashboard` | Live charts and recent requests |
| `/metrics` | Plain-text Prometheus counters and gauges |
| `/v1/metrics` | JSON totals since startup, recent averages and prefix cache usage |
| `/v1/metrics/history` | The last 256 completed requests as JSON, oldest completion first |

The history lives in memory and resets on restart. It stores counts, timings
and fixed categories. It never stores prompts, replies, questions or answers.
The charts and averages exclude failed requests. Concurrent requests can
finish in a different order from their IDs.

Open a request to see how much output went to reasoning and why generation
ended. Each generated reply in `/v1/metrics/history` has `reasoning_tokens`,
`closed_thinking_reason` (null unless the server closed the thought) and
`stop_reason`. A reply can have both `reasoning_budget` and `length` if it
runs out of space after the forced close. `generated_tokens` minus
`reasoning_tokens` includes markers and tool arguments as well as visible text.
For requests with a thinking transition enabled, `thinking_transition_tokens`
counts inserted tokens, including the paragraph break. Zero means unused.
The `ok` flag tracks request handling, so check `stop_reason` for truncation.
System One scores options without generating a reply and omits these fields.

A one-token answer has a first-token time but no decode rate. A prefix
computed during a request counts as new input. It can count as reused on
a later request.

On Qwen4 and yev3, time to first token includes queueing and prefill. Decode
speed measures one stream during decode. `batch.active_streams` is live and
`batch_size` is the peak number of overlapping decode streams for a request.
The chat prefix counters include restores from RAM and SSD. DFlash2 acceptance
counts retained neural proposals divided by proposed draft tokens, excluding
the guaranteed target token and local prompt or repetition proposals.

System One records latency, questions and cached answers. Its input count
includes the shared state once. A full answer-cache hit has zero computed tokens.
Decisions generate no tokens, so their first-token and decode rates are `null`
and they do not affect chat averages or chat cache hit rates.

## HTTP checks

The chat counters include Chat Completions, Responses and Messages.
Token counting requests do not affect them.

`GET /ready` returns `{"ready":true}` after startup. `/status` returns JSON
settings and request counters. Token totals include completed generations and count cached input
tokens. `/health` remains a plain-text probe. Browsers requesting HTML at
`/` get `/chat`. Other root requests still return health text.
`--no-webui` turns off chat pages and the dashboard. The JSON and Prometheus
endpoints remain available.

To test a running local build, run `./scripts/check-server --port 8080`
from its checkout. It compares JSON with streaming output, checks the
metrics history and sends two decisions on Qwen4 and yev3. Add `--no-webui`
when testing an API-only launch. Use `--expect-default-new-tokens 4096` to
check the default output limit and `--expect-dflash-streams 8` to check
an eight-stream DFlash2 server, or `0` to check ordinary decoding.
On a newly started test server, add `--fresh` to verify the initial counters
and compare prefill and first-token times for the first request and its repeat.
For a browser check on macOS, add `--browser`. This uses Swift and WebKit
to test chat, dashboard charts, filters and request details in a private view.
