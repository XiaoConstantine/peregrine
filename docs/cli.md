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

| Preset | Checkpoint | Optional draft |
| --- | --- | --- |
| `qwen4` | [Qwen4-35B-A3B](qwen4-serving.md) | `--dflash` downloads [DFlash2](qwen4-speculation.md) for the M5 Ultra GPU path |
| `yev3` | [yev3](systemone.md#setup) converted to 4-bit | Uses Qwen4 serving options |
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
  API clients that omit a limit still get `--default-new-tokens` (512).
  Click a reply’s token count to see input and cached tokens, time to first
  text and output tokens per second including prompt time.
  The page keeps the conversation in the tab until New chat or reload.
  Clearing the page leaves server-side prefix caches intact.
- `./peregrine status` prints live limits, memory at startup and request
  and token counts. Use `--json` for scripts. Pass the same `--port` as the server.
- **Ctrl+C** in the server terminal stops the process. Restart it to change
  the model or pick up a new build.

## Connect Pi

In a second terminal, with Pi already on your `PATH`, run

```sh
./peregrine pi
```

Peregrine checks the local server and loads a [Pi extension](../scripts/peregrine_pi.mjs)
for this process. The `peregrine-local` provider uses the reported model,
context and maximum output. Thinking starts off. Pi retains its usual
session behavior. The launcher does not edit Pi's configuration.

Use `./peregrine pi --port 8081 --dry-run` to check the connection on a
different port. Pass Pi flags after `--`, for example
`./peregrine pi --port 8081 -- --no-session`.

## Offline and custom setups

```sh
./peregrine setup --model qwen4 --dflash
./peregrine serve --model qwen4 --dflash --offline --max-context 128K
```

`setup` builds the server and prepares the weights without opening a port.
`--offline` requires local tools and complete weights. It also applies when
`HF_HUB_OFFLINE=1`. The [setup code](../scripts/peregrine_setup.py) pins new
downloads. For Hub files it checks `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`,
`HF_HOME` and `XDG_CACHE_HOME` in that order. Zig, the optional Python
environment and converted yev3 weights live under `~/.cache/peregrine`.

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

## HTTP checks

`GET /ready` returns `{"ready":true}` after startup. `/status` returns JSON
settings and request counters. `/metrics` exposes Prometheus counters and
gauges. Token totals include completed generations and count cached input
tokens. `/health` remains a plain-text probe. Browsers requesting HTML at
`/` get `/chat`. Other root requests still return health text.
`--no-webui` turns off chat pages and the Qwen3.5 dashboard.

To test a running local build, run `./scripts/check-server --port 8080`
from its checkout. It sends two short prompts and compares JSON with
streaming output. Add `--no-webui` when testing an API-only launch.
For a browser check on macOS, add `--browser`. This uses Swift and WebKit
to test streaming, Stop, New chat, Send and Retry in a private view.
