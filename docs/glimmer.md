# Muse Glimmer 1.5 30B

Peregrine serves Glimmer locally on Apple Silicon. Start with the 8-bit model on an M5 Ultra. [Image input](#image-input) and [local speech transcription](#speech-input) are optional.

```sh
./peregrine serve --model glimmer
```

Wait for **Ready**, then open [Chat](http://127.0.0.1:8080/chat) or [Dashboard](http://127.0.0.1:8080/dashboard).
Run `./peregrine status` to see the actual checkpoint, decoder, draft and startup memory. Stop the server with Ctrl-C.

| Model | Target download | Optional assistant |
|---|---:|---:|
| `glimmer` or `glimmer-8bit` | [MLX 8-bit](https://huggingface.co/netprojects/Muse-Glimmer-1.5-30B-MLX-8bit), 33.5 GB | [DFlash2 8-bit](https://huggingface.co/exa-quants/Muse-Glimmer-1.5-30B-assistant-MLX-8bit), 3 GB |
| `glimmer-4bit` | [MLX 4-bit](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit), 19.5 GB | Same assistant |

The launcher fetches the assistant by default. Use `--no-dflash` to skip it, `--dflash` to require it, or `--offline` to use only local files. If the automatic assistant is unavailable, check the **Draft** line for the fallback. Download sizes are decimal. If the text weights alone exceed Metal’s recommended memory budget, `serve` skips the automatic model download. Use `./peregrine setup --model glimmer` to prepare the files anyway.

## Requests

[System One](systemone.md#glimmer) uses the loaded Glimmer target to score
questions at `POST /v1/systemone`. Chat and decisions can run together.
See `settings.systemone_max_tokens` in `/status` for the per-question limit,
including the shared state.

Chat Completions, Responses and Messages use the same engine. This example streams a direct, greedy code reply.

```sh
curl -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b-8bit","input":"Write a Go LRU cache with tests.","reasoning":{"effort":"none"},"temperature":0,"stream":true}'
```

- Glimmer samples at temperature 1, top-k 64 and top-p 0.95 by default. Supply `seed` for repeatable draws or `temperature: 0` for greedy decoding.
- Omitted effort selects `xhigh`. Use `low`, `medium` or `high` to reduce thinking. For Chat Completions use `reasoning_effort`. For a direct reply use `"enable_thinking": false` on Chat Completions or `"thinking":{"type":"disabled"}` on Messages. Leave thinking enabled for tools.
- For [Mu](agent-apis.md), use the Responses endpoint and the model ID above. The 4-bit ID is `muse-glimmer-1.5-30b-4bit`. `./peregrine pi` starts Pi with low effort unless you specify another level.
- Use `--max-thinking-tokens` or the request field `max_thinking_tokens` to leave room for an answer or tool call. For long code reviews, start with `./peregrine serve --model glimmer --glimmer-max-batch 2 --max-thinking-tokens 2K --max-new-tokens 16K` and set the client’s output cap to 16,384 too. Qwen4’s thinking transition and tool-loop controls are unavailable on Glimmer.
- Function calls use Glimmer's native ATEM format internally and normal API tool events on the wire. Peregrine exposes a flat list of functions, so the two worked examples in the prompt use unqualified names in both the recipient and `<atem:invoke>` fields. Names supplied by clients, including names containing dots, are unchanged.
- With tools enabled, Peregrine returns calls even if the tool is unknown or arguments are extra or missing. Values that fail type conversion stay as raw strings. Validate calls before execution and send errors back as tool results so the model can retry. Peregrine rejects malformed ATEM and conflicting recipient and function names.

## Image input

Start the 8-bit server with `--glimmer-vision`. The ordinary text build needs no
Python runtime. The vision build embeds a local Python 3.11+ with development
headers, MLX, NumPy and Pillow. It uses the same checkpoint's BF16 vision
weights and `processor_config.json`. No separate vision model is needed.

```sh
export PEREGRINE_VISION_PYTHON=/absolute/path/to/venv/bin/python
./peregrine serve --model glimmer --offline --glimmer-vision
```

The launcher uses its own Python if the variable is unset. For a manual build
add `-Dvision-python="$PEREGRINE_VISION_PYTHON"` to `zig build`, then pass
`--glimmer-vision` to the binary. Keep this environment in place while using
the build. The encoder runs inside the server. `/status` reports
`settings.glimmer_vision`.

Supply a user message with ordered content parts. For example, to send a PNG
through Chat Completions from Python, with a local file you choose, use

```python
import base64, json, urllib.request
from pathlib import Path

data = base64.b64encode(Path("example.png").read_bytes()).decode()
parts = [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
    {"type": "text", "text": "What is the release number in the highlighted row?"},
]
body = {"model": "muse-glimmer-1.5-30b-8bit", "enable_thinking": False,
        "messages": [{"role": "user", "content": parts}]}
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as reply:
    print(json.load(reply)["choices"][0]["message"]["content"])
```

| API | Inline image part |
|---|---|
| Chat Completions | `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` |
| Responses | `{"type":"input_image","image_url":"data:image/jpeg;base64,..."}` |
| Messages | `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}` |

All three accept still PNG and JPEG. Remote URLs, paths, video and animations
are rejected. Limits per request are four images, 8 MiB of decoded file bytes,
16,777,216 pixels and 8,192 image tokens, with an 8,192-pixel maximum side and
4,096 image tokens per picture. The image grid and its two delimiters count
towards context and input usage, including on both token-count routes.
System One continues to score text.

For a quicker overview, set the top-level `max_image_tokens` to an integer
from 1 to 4,096 on any of the three APIs, token counts or image warmups.
The limit applies separately to each image and does not relax the byte or
pixel limits. On a 1920 × 1080 screenshot, a limit of 512 selects a 30 × 17
grid instead of the default 69 × 39. The 512-token setting passed only a
ten-screen check on synthetic screenshots. Small text and controls can
disappear at lower resolutions. Omit the field for full detail. A different grid
cannot reuse the old image's features or its prompt rows.

Startup budgets 3,843,691,520 bytes for vision weights, 3 GiB of encoder
scratch, one 2,048-row staging buffer and up to 13,312 bytes per projected
token for four cached images plus each stream's active input. It preserves
20 GiB of physical memory outside the plan. For preemptible preparation,
slots that do not already yield between layers add up to 52 MiB each.
The encoder reuses temporary buffers within its existing scratch budget
and clears that pool when the image finishes or any unclaimed work expires. Reduce
context or concurrency if the startup check refuses a configuration.

A content digest and image dimensions distinguish screenshots with the same
token layout. The server keeps up to four projected images in memory across
requests. Send the same file bytes to reuse an image. For images up to 512
tokens, the encoder groups up to 16 stages per foreground GPU turn (64 ms
target) or four during preparation (17 ms target). Larger images keep the
28 ms foreground target and yield after every preparation stage. These
targets use the previous stage’s cost, so a slow stage can exceed them.
`/v1/metrics/history` reports `images`, `image_tokens`,
`image_cache_hits`, `image_encode_ms` (included in prefill) and
`image_max_stage_ms` (longest uninterrupted encoder step). Of the hits,
`image_prefix_hits` counts images fully covered by an exact checkpoint.
These need no projection even after their individual cache entries expire.
No image bytes or hashes are written to metrics.

Run `scripts/check-glimmer-vision selftest` with the vision Python to test
generated screenshots without weights. `scripts/check-glimmer-inputs MODEL --tokenizer-only` compares text and image token IDs with the checkpoint's
Jinja template and tokenizer. To check a fresh, isolated vision server with
`--glimmer-cache-retries`, use `scripts/check-glimmer-vision api --port PORT`.
It tests two equal-size screenshots, a repeated request, token counts,
cache reuse and OCR through all three APIs.

### Prepare a frame before the question

If the screenshot arrives first, send the image without the question to
`/v1/prefix/warmup`. Preparation can run while other chats are
decoding if there is a spare batch slot and the server has enough KV space.
It checks for cancellation after each encoder stage and yields between
short groups of language model layers. For requests with up to 512 image
tokens in total, the decoder can wait up to 300 µs for a scheduled preview
to claim an empty queue. Queued foreground work goes first. A new chat or
decision interrupts preparation. Send the full request when the question
arrives, even if the preview is still running. Its status can be `busy`
even when the question reused part of the work.

For a single image of up to 512 tokens, a question can take over after
any completed encoder stage, including the final projection. The server
releases the GPU and slot first and allows up to 80 ms for the incoming
request to claim the work. The file bytes and grid must match. A different
image starts fresh. The question's `image_resumed_stages` and
`image_resumed_ms` report the work done ahead of time when this happens.
`image_encode_ms` includes only the question's own work. A completed
prompt checkpoint that covers the image tag can also survive the interruption.
Incomplete layers never count as cached tokens.

On the native 8-bit path with `--glimmer-cache-retries`, a single waiting
question can also ask the server to finish the current first chunk. Its
image and prefix must match, and completing the chunk must cost less
than starting over from the best available checkpoint. Only the original
request runs those remaining layers. The server allows up to 2 ms for a
question still being parsed to register its prefix, without holding the GPU.
A second arrival interrupts the remaining work.
Measure time from sending the question, including queue time, because
some of this work can finish while the question waits.

On an idle M5 Ultra, preparing a 1080p screenshot took about **2.5 seconds**.
Once the server returned `ready`, the median wait from asking the question
to first visible content was 79 ms. Preparation moves work earlier. If you
already have the question, send it with the image in one request. For a
sequence of screenshots, skip preparation when the image and instructions
haven't changed. The previous question may have cached more of the frame.

To prepare a compact frame while someone types, use the imports, `parts`
and `body` above and replace the request code with this example.

```python
from concurrent.futures import ThreadPoolExecutor

def post(path, payload):
    req = urllib.request.Request("http://127.0.0.1:8080/v1/" + path,
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as reply:
        return json.load(reply)

def screen(content):
    return dict(body, max_image_tokens=512,
                messages=[{"role": "user", "content": content}])

with ThreadPoolExecutor(max_workers=1) as worker:
    preview = worker.submit(post, "prefix/warmup", screen(parts[:1]))
    question = input("Question about the screenshot? ")
    payload = screen([parts[0], {"type": "text", "text": question}])
    answer = post("chat/completions", payload)
    print(answer["choices"][0]["message"]["content"])
```

Send the same image bytes again with the question **after** the image.
Keep the prefix, tools, reasoning settings and image detail identical.
Use `--glimmer-cache-retries` for the finest exact reuse. A new question
only reuses matching aligned rows. It cannot use the earlier prompt's
final logits. Check `reuse_tokens` in the question's metrics record.

If your clients trust one another, `--glimmer-share-prefix` also lets a
single compact preview of up to 4,096 input tokens import a compatible
checkpoint from another slot on its first turn. For example, different
screenshots after the same long instructions can reuse the instructions.
The preview never waits for a peer to finish. Look at `reused_tokens` in
the warmup reply. Sharing is off by default.

Preparation requires `--glimmer-vision`, at least one inline image and a
non-streaming request. It uses one empty or replaceable slot and reserves
room for the full output budgets of running chats. It never evicts a
worker checkpoint to make space. A newer preparation
supersedes the earlier one, including across clients. A disconnect stops
work at the next encoder layer or prefill yield. The endpoint returns
`no_space` if no slot fits, or `superseded` if a newer frame takes priority.
A ready prefix can still be reclaimed. Preparation returns its own timings
and token counts and adds no generation to request history.

### Benchmark screen input

Run `scripts/bench-glimmer-screen fixtures` with the vision Python to
check ten synthetic screenshots locally. To measure first visible content,
run `scripts/bench-glimmer-screen full --port PORT` against a fresh isolated
server with `--glimmer-vision --glimmer-cache-retries`. Repeat on a fresh
server for each of `prepared`, `64`, `256`, `512` and `prepared-512` in place of `full`.

The benchmark records every answer, exact-match result, client time and
server counters. Compare `prepared` with `full` and `prepared-512` with `512`
byte for byte. Both requests in `prepared-512` set `max_image_tokens` to 512.
Use `ask_ms` for the wait after asking and `total_ms` to include preparation.
For a question that arrives before preparation finishes, run
`scripts/bench-glimmer-screen prepared-512 --lead-ms 200 --port PORT`.
This starts a second connection without waiting for `ready`. A `busy`
preview remains in the results. Total time uses the actual lead plus
the question wait so overlapping work counts once.

## Speech input

Speech is off by default. On either Glimmer model, enable local dictation with
`--glimmer-speech`. [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
is the default recognizer. It runs on the CPU and chooses **one language per clip**
from English and Chinese. Glimmer receives the transcript, so it cannot infer
speaker identity, sounds or tone of voice from the waveform.

```sh
./peregrine setup --tinyasr
./peregrine serve --model glimmer --glimmer-speech
```

Setup downloads about 152 MiB once on Apple Silicon. It checks the
[pinned source and models](../src/server/tinyasr/lock.json), builds the
worker with a private Rust compiler and uses about 490 MiB under
`~/.cache/peregrine/tinyasr`. It leaves your shell and system toolchain alone.
Run setup again when the speech worker changes. With the pinned models,
source and compiler already cached, use `./peregrine setup --tinyasr --offline`.
The launcher adds `-Dspeech=true` to the Zig build. Other builds need no Rust.
You can combine speech with `--glimmer-vision` on 8-bit Glimmer. For offline
serving, prepare Glimmer separately and add `--offline`.

**Existing launches** with `--glimmer-speech en-US` now enable TinyASR with
automatic detection. The legacy locale argument does not force a language.
Set `language` on the request to do that. If setup is missing or verification
fails, startup stops with instructions. Neither recognizer falls back to the other.

To keep [Apple SpeechAnalyzer](https://developer.apple.com/videos/play/wwdc2025/277/)
for files and Chat, specify an **already installed** locale on macOS 26 or later.

```sh
./peregrine serve --model glimmer --glimmer-speech en-US --glimmer-speech-engine apple
```

Check the Ready message, `./peregrine status` or `GET /status`. In `settings`,
`glimmer_speech_engine` names the recognizer, `glimmer_speech_languages` lists
the languages and `glimmer_speech` is `auto` or the Apple locale.

### Transcribe a file or ask a question

```sh
curl -i http://127.0.0.1:8080/v1/audio/transcriptions -F 'file=@question.wav'
```

The body is `{"text":"…"}`. Add `-F response_format=text` for plain text or
`-F language=en` to skip language detection. TinyASR accepts `en` and `zh`,
including regional tags. Automatic Chinese and bare `zh` use Simplified Chinese.
Use `zh-Hant` or `zh-TW` for Traditional. For Apple, omit the language or match
its configured locale or primary language. Omit `model`, name the configured
engine (`tinyasr` or `apple-speech`), or use the compatibility alias `whisper-1`.
A model name never triggers a download or changes the engine.

For an answer, send a Chat Completions user message. Replace `...` with
raw base64. Each part can override the request's optional `language`.

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "Answer this question. "},
      {"type": "input_audio", "input_audio": {"format": "wav", "data": "...", "language": "en"}}
    ]
  }]
}
```

Both APIs return `X-Peregrine-Speech` and `X-Peregrine-Language` for
transcribed audio. Multiple clips list the selected languages in order, separated
by commas. Each transcript replaces its audio part with the same escaping and
token accounting as typed user text. For Responses and Messages, send the final
transcript as text. Reuse it on later turns to avoid transcribing the clip again.

Send PCM WAV or MP3, mono or stereo, 8–96 kHz. Each clip can last up to
60 seconds. The limit is 8 MiB of file data per request, one file for
transcription or up to four clips in Chat. For the lowest file latency, send
a standard 44-byte WAV header followed by mono 16 kHz signed PCM16LE.
Other supported formats go through the system audio converter.

### Live dictation

Open a local WebSocket to `ws://127.0.0.1:8080/v1/audio/transcriptions/stream`.
This TinyASR endpoint accepts loopback clients and requires a same-origin
browser. For faster first words, append `?language=en` or `?language=zh`.
Automatic selection can start after 640 ms of audio. Ambiguous speech may
need two seconds or the end marker. Leading silence can delay selection.
The language stays fixed for the utterance. A short onset or a language
switch can give a different result from automatic detection on a whole file.
Pass the same language on both requests if you need to compare them.

1. Wait for a JSON `ready` event. Send **binary** messages of raw signed
   16-bit little-endian PCM, 16 kHz mono. For example, 3,200 bytes is 100 ms.
   Send each message as a single frame of at most 16,000 bytes. Read events
   as you send. No WAV header, base64 or microphone access by Peregrine.
2. Read `language` for the selected language. For `partial`, `commit` and
   `replace`, set the displayed transcript to the event's entire `text` value.
   A partial can change, including its first word. A commit shows the prefix
   so far. A replacement can correct earlier words or punctuation. Wait
   for `done` before acting on any command.
   An optional `end_of_turn` reports `at` in seconds and `probability` at a
   pause. It does not finish the stream.
3. Send an **empty binary message** to finish. Use the `text` from `done`
   for the final transcript. For an `error` event, inspect `code` instead.
   The server closes the socket. Open a new one for the next utterance.

The limits are 60 seconds of audio, 4,096 messages and 90 seconds of wall
time. The normal server socket timeout also applies. A streaming decoder
supplies previews. The file decoder handles confirmed segments as you
dictate. It can finish some work during a pause. Send the end marker as
soon as you finish speaking. Adding silence delays the result.

### Privacy and troubleshooting

The server handles one speech job at a time outside the GPU queue.
A competing request can return HTTP 429 with `speech_busy`. Retry after the
active clip finishes. Silence can return 422 `no_speech`. A failed helper
returns 503 `speech_unavailable` for file and Chat requests. A helper has
a 90-second timeout and the parent checks its physical footprint against
512 MiB. TinyASR normally runs on one CPU thread. For a short English ending
it can use a second thread to score the end of the sentence while recognizing
words. Text requests can continue.

TinyASR keeps verified weights in a separate worker for up to a minute
between requests. Each utterance starts with fresh language, audio and
decoder state. After a minute idle the server reaps the worker. The next
request loads and verifies the required models again. A failed recognition
discards the worker before releasing the speech slot.

Peregrine opens no microphone, requests no speech assets at runtime and
does not save uploaded audio. Chat transcripts are prompt text and can
appear in replies or [optional SSD checkpoints](#keeping-checkpoints-on-ssd).

With TinyASR prepared and the local Samantha and Tingting voices available,
run the [synthetic checks](tinyasr/PERFORMANCE.md) without loading Glimmer.
The optional `--tiles` check compares matrix products, encoder outputs and
voice detection scores bit for bit. Add `--timings` for real-time latency.

```sh
zig build check-dictation -Dspeech=true -Dmetal-tests=false -- --long --tiles
```

To check an installed Apple locale using a purpose-made clip, run

```sh
scripts/check-glimmer-speech recognize zig-out/bin/peregrine-speech \
  --locale en-US --test-clip sample.wav --expected "blue square"
```

## Rejected replies

Capture is off by default. For a private debugging session, run

```sh
./peregrine serve --model glimmer --glimmer-reject-dir "$HOME/.local/share/peregrine/glimmer-rejects"
```

Both Glimmer variants save one JSON file only when a streaming or non-streaming reply fails with `invalid_model_output`. A complete call that violates a tool schema still goes to the client and creates no file. Capture applies to **every client** of this server. Files exclude the input prompt, prompt IDs and tool definitions. **Generated reasoning, tool arguments and echoed private data can appear in the reply.** Keep the directory private and delete the files when you finish debugging. No reply text goes to the server log.

- `request_id` matches the dashboard history. Timestamps are Unix milliseconds. The file includes the decoder, model revision when known, sampling options and actual `sampling.seed` (null for greedy, a decimal string for integers outside the JSON safe range). `batch_size` and `verify_rows` describe the step that produced the final token. `peak_batch_size` covers the whole request.
- `token_ids` and `output_base64` contain committed output through the failing token, including control markers. Decode with `base64.b64decode(record["output_base64"])` in Python. `parser_state` and `parser_state_after` bracket the failure. `rejected_token_index` is zero-based or null for final validation. `forced` identifies a server-inserted final token.
- Use a dedicated local directory. Peregrine creates it with mode `0700` or requires that you own it with that mode. Use a path without symlinks, including parent directories. Files use `0600`. The server never replaces or rotates files. Existing entries count toward the limits of 64 files and 64 MiB across restarts.
- Startup reports the capture path or warns if capture is unavailable. A full directory or failed write skips the capture and leaves the client error unchanged. File I/O runs after the request releases its batch slot.

## Context and memory

Both Glimmer checkpoints default to **272K (278,528 tokens)** per stream, including up to 4,096 output tokens. For longer tool calls or code, try `--max-new-tokens 16K` and match the client limit. The checkpoint supports up to 1,048,576 tokens. On the M5 Ultra, the 8-bit NAX decoder matches the MLX reference at 278,511 input tokens plus 17 decode steps.

At `--max-context 1M`, a full stream needs 13 GiB for global KV alone. To limit GPU command duration, Glimmer splits long prefills every four layers once the attention work reaches that of 2,048 rows over 272K earlier tokens. The split preserves projection shapes, scratch space and existing scheduler yields.

At 272K, the 8-bit server budgets about 36.07 GiB for one stream with DFlash2 or 32.11 GiB with `--no-dflash`, including scratch space. Before uploading weights, Peregrine compares the total for all streams with Metal’s recommended working set. If the automatic assistant won’t fit, Peregrine retries without it. If the target still won’t fit, reduce `--max-context` (try `128K`), lower `--glimmer-max-batch` or choose `glimmer-4bit`.

- **For agents, start with `--glimmer-max-batch 2`.** The default of 1 keeps a single prompt checkpoint. Switching conversations can evict it and cost about 36 seconds to reread 60K tokens on the 96 GiB M5 Ultra. Use up to 8 slots as memory allows. Each slot owns its KV state, sampler, draft history and checkpoint. Concurrent requests share target verification.
- `--glimmer-combined-draft` also shares the 8-bit assistant's matrix projections across active requests on `nax`. It defaults to off. Use `./peregrine serve --model glimmer --glimmer-max-batch 4 --glimmer-combined-draft`. The flag requires at least two slots and is incompatible with `--no-dflash` or `--glimmer-decode mlx`. If automatic DFlash2 or native decode is unavailable, the server continues with independent streams.
- Check `settings.glimmer_combined_draft` in `/status`. In `/v1/metrics/history`, `combined_draft_rounds` counts rounds where this request shared assistant projections with another stream. It is absent at zero. Short committed context updates share the feature projection and five assistant K/V projections. Long catch-ups, window compaction, attention, convolutions and candidate selection stay per stream. An isolated request follows the existing path.
- The 13 global layers use 13 KiB of KV per context token per stream. The other 39 layers keep a 2,048-token sliding window. One 272K stream uses 3.45 GiB of global KV, up from 1.625 GiB at 128K.
- Each slot keeps one prompt checkpoint, limited by `--prefix-cache-tokens`. It can always reuse a matching 2,048-token chunk boundary. On M5 with 8-bit weights it can also reuse matching 64-token tiles of the last partial chunk if the original matrix reductions stay identical. By default, Glimmer leaves at least 129 rows of that chunk for prefill and recomputes the final prompt token and previous replies. Reusing decode state there can change logits.

### Retrying the same input

On an 8-bit M5 server, `--glimmer-cache-retries` optionally keeps the prompt’s final unsampled logits and private KV state. The input must match every token and fit the slot’s cache limit. A retry can change the seed or sampling settings. It generates a fresh reply and reports zero computed prompt tokens on a full hit. An edited prompt always computes a new final row. In retry mode, compatible partial chunks can resume every 32 rows with at least nine left for prefill. Peregrine keeps the original projection widths for kernel selection, including the feed-forward layers. In RAM, slots keep this row private unless you also enable `--glimmer-share-prefix`.

With retry caching, Peregrine can store the preceding sliding window alongside the current tail and in unused global KV. For example, changing token 57,791 (zero-based) in a 61,440-token prompt can reuse 57,760 tokens and recompute 3,680. Generation or pool trimming can reclaim that space. If an edit needs missing rows, Peregrine falls back to cold prefill.

With pooled KV and DFlash2, saving the preceding window can map up to nine extra 2,048-token stripes (234 MiB) **within the request’s existing reservation**. In the 61,440-token example, eight stripes hold the missing window and a ninth allows up to 2,048 decode rows before they overwrite it. A shorter tail needs fewer stripes. The pool size and admission limits do not change.

The pool reserves the requested output limit, even when the reply ends early. For this example, a 4,096-token limit cannot fit the window. A 16,384-token limit fits it exactly, so the first decode write evicts it. With a 32,768-token limit on both requests, a short reply can leave the window intact. Larger limits also reduce how many requests the pool can admit at once.

The option defaults off and adds about 2.1 MiB of fixed storage per slot with DFlash2. Check `settings.glimmer_cache_retries` in `/status` and `computed_tokens` in `/v1/metrics/history`. It requires at least 2,048 prefix-cache tokens and a longer context.

### Keeping checkpoints on SSD

Use `--prefix-cache-dir DIR` to reuse text prompts after a restart, a slot eviction or a KV pool trim. This is off by default. Choose an existing writable directory on a local SSD with no symlinks in its path.

```sh
cache="$HOME/Library/Caches/peregrine/glimmer"
mkdir -p -m 700 "$cache"
./peregrine serve --model glimmer --offline --dflash --glimmer-cache-retries \
  --prefix-cache-dir "$cache" --prefix-cache-disk-gib 32
```

**The cache stores private data.** Glimmer saves prompt token IDs, attention state, assistant features and, with retries, the final unsampled logits. Text can include audio transcripts. Requests containing images, background image previews and System One decisions bypass both SSD reads and writes. Disk checkpoints are shared across slots even when `--glimmer-share-prefix` is off. Enable this only for trusted clients.

- Glimmer prefers RAM on a tie. It needs at least one complete 2,048-token prefill chunk within the slot's cache limit. Only `--glimmer-cache-retries` can restore the final row of an identical prompt. Edits reuse compatible tiles in the current window and, when available, the preceding one.
- Saves finish before the first token. A client disconnect stops the transfer after the current group of blocks. Four shared transfer buffers cost **104 MiB** across all slots. Each new complete chunk costs 26 MiB on disk. Related prompts share those chunks. Each checkpoint also needs a sliding window (78 MiB), DFlash2 features (130 MiB with a draft) and any partial tail and preceding window.
- The default limit is **32 GiB and 64 checkpoints**. Missing or corrupt entries are discarded. A failed cleanup pauses new writes until restart. The server rechecks model weights and arithmetic settings at startup and discards incompatible entries.
- One server at a time can use the private `glimmer-v1` subdirectory (mode `0700`, files `0600`). If directory permissions change, reads and writes pause until restored. Stop the server before removing this subdirectory to clear the cache.

Check `settings.prefix_cache_disk_bytes` in `/status` and SSD usage on the dashboard. For requests with disk traffic, `/v1/metrics/history` includes `disk_prefix_tokens` (part of `reuse_tokens`), `disk_read_bytes`, `disk_write_bytes`, `disk_restore_ms` and `disk_write_ms`. Prefill time includes transfers and time waiting for the SSD.

### Experimental 8-bit layout

Use `--glimmer-tiled` to try a different in-memory arrangement of the 8-bit target, shared vocabulary head and large DFlash2 output and feed-forward matrices on M5. Peregrine repacks the existing integers, scales and biases during upload. Up to eight reads share a staging buffer of at most 512 rows (10.36 MiB). The checkpoint on disk stays untouched. This requires native NAX decode. With DFlash2 it also pairs queries on long global attention layers. The default layout is unchanged.

On M5 Ultra, the tiled path splits the 128 value columns across two groups for short prompt extensions of 9–160 rows after at least 512 tokens. DFlash2 uses four groups for 9–16 draft queries. A single stream also splits value columns for individual target tokens and sliding-window trees. Each group repeats the same attention scores and writes separate columns. Short DFlash2 queries over a long window can share a key load across four heads. These changes use no extra KV or score buffers.

With DFlash2, the tiled server also uses narrower output tiles for selected 8-bit projections. During single-stream tree verification it applies the attention gate while merging partial results. The intermediate BF16 rounding and 16-row draft horizon stay the same. Run `scripts/check-glimmer` with `--tile-q8 --global-tree` and the assistant to check this configuration.

With two or more slots, the tiled server gives a waiting decoder a turn between groups of complete prompt layers. A 2,048-token chunk can yield after every four layers. Shorter chunks yield less often. With no decoder active the prompt runs uninterrupted. This costs up to 52 MiB per slot for private activations. A new prompt may wait longer for its first token while another client is generating. `prefill_yields` in `/v1/metrics/history` counts the extra scheduling points and is omitted at zero.

When the last 16 output tokens match a span of the input, a tiled server with DFlash2 can check up to 32 rows of the prompt continuation at once. Each accepted token still comes from the target, with the same sequence of sampler draws. This costs another 6.17 MiB per slot for logits and IDs. `long_copy_rounds` in `/v1/metrics/history` counts passes wider than 16 rows for a single copy and is omitted at zero.

```sh
./peregrine serve --model glimmer --glimmer-max-batch 4 \
  --glimmer-tiled --glimmer-combined-draft
```

This combination raises the verification budget from 16 to 32 rows across all active streams. Each stream still has its own seed and target verification. An individual assistant tree stays within 16 rows. Grouping can change the assistant’s proposals. The target still verifies each choice with the request’s own sampler. Check `settings.glimmer_tiled` and `settings.glimmer_batch_rows` in `/status`. The latter is present only with combined drafting. If the automatic assistant is unavailable, the server keeps the tiled target and disables combined drafting.

### Concurrent requests with the same prefix

For trusted clients that often submit the same document or code together, try `--glimmer-share-prefix` on M5 with the 8-bit model and two or more slots. It is off by default. It works with or without DFlash2. `/status` reports `settings.glimmer_share_prefix`.

Each slot can copy a matching completed prefill chunk from a busy peer between GPU turns. The copy includes the sliding window and assistant features. Compatible tiles at a fork can also transfer. The receiving request keeps its own KV storage, sampler, generated tokens and output budget. This saves computation at the cost of extra checkpoint writes during prefill. Each stream still needs enough room for its entire context.

When a prefill pauses between layers for an active decoder, another slot that needs the same chunk can wait for it without holding the GPU. If the first client disconnects, the waiting slot checks for a completed checkpoint and computes whatever it still needs.

With `--glimmer-cache-retries` also enabled, a second slot can reuse the full prompt including the last unsampled row when every token matches. Once copied, both slots can sample independently and either checkpoint can be evicted. A shared partial hit still computes fresh logits.

In `/v1/metrics/history`, `shared_prefix_tokens` is the part of `reuse_tokens` copied from other slots. The field is absent at zero. Timing and cache hits can reveal common input to other clients on the same server.

### Sharing the global KV budget

For many short 8-bit sessions on hardware with placement-sparse Metal buffers (macOS 26.4 or later), try this opt-in configuration.

```sh
./peregrine serve --model glimmer --max-context 272K --glimmer-max-batch 8 \
  --glimmer-kv-pool-tokens 272K --glimmer-combined-draft
```

Each stream can reach 272K tokens when it has the pool to itself. The eight slots together reserve about 42.62 GiB with DFlash2, compared with 66.79 GiB with dedicated global KV. With `--glimmer-tiled` and `--glimmer-cache-retries` as well, the budgets are 43.09 GiB pooled or 67.26 GiB dedicated. Leave additional space for Metal, the host and other apps. Without `--glimmer-kv-pool-tokens`, each slot still has dedicated memory.

Set the pool in multiples of 2,048 tokens from one full context (rounded up) to the sum of the slot capacities. A request reserves its prompt plus its context-clamped output limit, rounded up to 2,048. Excess requests wait. Set realistic output limits to allow more concurrent requests. Each slot maps its own BF16 keys and values as needed, in 26 MiB increments. Unused output room can hold another conversation’s checkpoint until a decoder needs the space. Under pressure the server drops spare edit history first, then whole idle checkpoints in least-recently-used order. Every admitted request retains its full output grant. A short match confined to the system header or its last 32-token tile uses an empty slot when possible, preserving the other conversation. Pooling alone never transfers tokens between slots. The local windows and assistant state still have a fixed cost per slot.

With four slots, a 320K pool can retain four 81,840-token prompts while the agents take turns and each reply, including speculative lookahead, fits in the last 80 rows of its final stripe. To admit four 80K prompts at once with 32K output caps and at least 112K of context per stream, use `--glimmer-max-batch 4 --glimmer-kv-pool-tokens 448K`. Each request reserves 112K, so 320K admits only two at a time. The extra 128K of global KV costs at most 1.625 GiB (64 stripes at 26 MiB each). Growing the pool leaves the per-stream context limit unchanged.

Check `settings.glimmer_kv_pool_tokens` in `/status`. In `/v1/metrics`, `kv_pool.reserved_tokens` tracks active commitments and `kv_pool.mapped_tokens` includes idle backing until reclaimed. Both draw from `capacity_tokens` and can overlap.

### Verify four rotating conversations

On a fresh, dedicated server, the following check fills four slots and returns to each one twice. Each request asks for a six-digit code. The point is to check whether reserving a large output cap discards another session's prompt. The script checks all four distinct answers, requires eight complete RAM hits and checks that all reservations are released.

```sh
./peregrine serve --model glimmer --offline --dflash --port 18976 --max-context 16K \
  --max-new-tokens 8192 --glimmer-max-batch 4 --glimmer-kv-pool-tokens 16K \
  --glimmer-tiled --glimmer-combined-draft --glimmer-cache-retries
```

In a second terminal, run `scripts/check-glimmer-pool --port 18976`. The short case checks that a common system header does not displace another chat. For four 81,840-token prompts, start a fresh 8-bit server with `--max-context 128K --max-new-tokens 32768 --glimmer-kv-pool-tokens 320K` in place of the three corresponding limits and add `--long` to the check. Leave the SSD cache off for both runs.

## Exactness

`--glimmer-decode auto` uses `nax` on the 8-bit checkpoint when M5 matrix kernels are available. Otherwise it uses `mlx`. For seed replay, keep the target checkpoint, decoder, rendered input and sampling settings fixed. Glimmer's system prefix includes the current date, so the same request sent on another day can produce a different answer.

- `mlx` follows the one-token MLX-LM reductions. Choose it when matching stock native logits matters.
- `nax` uses matrix reductions even for a single row. The MLX reference repeats a row to select the same matrix kernels and keeps only the real row in the KV cache. Different rounding can change the selected token and the rest of the answer.
- In both modes the target selects every token. DFlash2 proposes candidates. Verification commits the matching prefix, and a rejected row consumes no extra random draws. Prefix reuse and batching keep the same arithmetic as an isolated request in that mode.

On the same input and generated history, the two modes chose the same
greedy token at 6,740 of 6,772 positions (99.53%). A single difference can
change the rest of a reply. This comparison measures rounding sensitivity.
It does not measure code quality.

In automatic NAX mode the 8-bit verifier starts with 16 rows, or 10 once the prompt
reaches 80K. It adjusts to how many tokens the target accepts. After a
low-acceptance stretch it can pause drafting for 16 tokens and try again.
When the last 16 output tokens match text in the prompt, the verifier can
check the continuation directly from that prompt. In `mlx` mode the 8-bit
verifier uses at most six rows per stream, sharing each weight conversion
across the rows while keeping the one-token accumulation order.

## Performance on M5 Ultra

These results use a 96 GiB M5 Ultra with a 64-core GPU, the 8-bit target
and assistant listed above, and automatic NAX verification. Unless stated
otherwise, each test uses one stream.
The first table uses `7226ee5`. Cold prefill starts with the weights
loaded and zero prompt tokens reused.
It includes the last input token and computation of the first output logits.
Decode timing starts after the first prediction. It excludes prefill and time
spent hashing logits.

| Workload | Input tokens | Cold prefill | Decode, tokens/s |
| --- | ---: | ---: | ---: |
| Five short code prompts, greedy | 169–179 | 0.15 s | 160.1 median, 140.0–188.3 range |
| Code review, temperature 1 | 8,192 | 4.37 s | 140.8 / 133.6 |
| Read code only | 32,768 | 18.31 s | — |
| Code review, temperature 1 | 61,440 | 35.72 s | 108.3 / 102.6 |
| Code review, temperature 1 | 110,592 | 70.12 s | 85.9 / 90.5 |

The short prompts request Go, Python, TypeScript, SQLite migrations and
JavaScript with reasoning off. Each short run measures 512 decode steps.
The reviews use high effort, top-k 64, top-p 0.95 and seeds 7 and 42, in that
order. All six 700-step samples were still reasoning at the cutoff.
At seed 7, a longer run went through 20,480 steps at all three lengths
without reaching a visible answer. Decode speed alone cannot predict how
soon you will see text. The [live API tests](#live-responses-api) use a
thinking limit to leave room for the answer.
The benchmark fixes the prompt date at 2026-12-22.

A separate check used 12 more short code prompts and three more review
prompts, fixed after tuning. Across three fresh processes, short code ran at
a median of 142.95 tokens/s. The 8K, 60K and 108K reviews ran at medians of
121.4, 78.2 and 74.6 tokens/s. Cold 32K took 18.28–18.37 s. These are
fixed-length tests. They include reasoning before any visible answer.

With `--glimmer-decode mlx` at `2e3c779`, the same fixed-length workload yielded
106.8 tokens/s for short code and medians of 89.7, 61.2 and 51.6 tokens/s
for 8K, 60K and 108K. Both modes use the same 8-bit weights. The generated
text can differ because of the [reduction order](#exactness).

For complete answers to those five greedy prompts in the default mode, the median rose to
**223.0 tokens/s** (194.1–236.8). Answers took 2,048 to 5,614 predictions
including the end token. Two exceeded the server's default 4,096-token cap.
The checks verify the model's predictions. They do not run the generated code.

The following reviews ran to completion at the same three input lengths
with reasoning off, temperature 1 and seed 7. The scalar column uses the same target
and NAX arithmetic, one row at a time. All IDs and BF16 logits matched.

| Input | Generated, including end | Scalar tokens/s | DFlash2 tokens/s |
| ---: | ---: | ---: | ---: |
| 8,192 | 1,373 | 32.6 | 121.0 |
| 61,440 | 774 | 31.2 | 87.8 |
| 110,592 | 1,413 | 30.0 | 88.6 |

### Live Responses API

Three cold 32K prompts took 18.09–18.16 s to prefill. The first streamed
delta reached the client in 18.19 s at the median. Immediate repeats reused
30,720 tokens, giving a median of 1.33 s to the first delta. The timer starts
before sending the HTTP request. The first delta can be reasoning.

For long reviews, try `"max_thinking_tokens": 2048` in a Responses request
with `"max_output_tokens": 4096`. This gave the model room to finish all
three reviews at high effort. Tool calls or long patches can require a larger
output cap. The live prompts used the server date of 2026-12-23, temperature 1
and seed 7. The target-only JSON replies and streamed DFlash2 replies matched
on the reasoning and visible text, generated token count and stop reason.

| Input | Output tokens | Target only, tokens/s | DFlash2, tokens/s |
| ---: | ---: | ---: | ---: |
| 8,192 | 3,609 | 32.7 | 137.9 |
| 61,440 | 3,459 | 31.2 | 86.9 |
| 110,592 | 3,905 | 30.0 | 97.9 |

### Tiled decoding and prompt reuse

These model benchmarks used the tiled kernels introduced in `33562d1`
and included in `b57ee92`. Timing starts with the model loaded and token IDs
ready, excluding HTTP, tokenization and startup.

| Workload | Result |
| --- | ---: |
| [12 code exercises](#one-agent-fresh-code-comparison), one at a time | 157.5 tokens/s |
| First eight exercises together with combined drafting | 596 tokens/s total |
| 61,440-token review, first prefill | 35.74 s |
| Same review after a one-token edit, prefill with RAM reuse | 2.44 s |
| 110,592-token review, first token without a checkpoint | 69.95 s |
| Identical prompt after restart, first token with an SSD checkpoint | 0.23 s |

**Decode.** The code runs used greedy selection and 512 output tokens per
exercise. Rates divide total output tokens by total decode time, excluding
prefill and logit hashing. The single-stream run used the `trim` profile.
The eight-stream run shared 32 verification rows across the group. All eight
outputs matched their isolated runs.

**Edit.** With [retry caching](#retrying-the-same-input), changing token
57,791 (zero-based) reused 57,760 tokens and recomputed 3,680. Including
773 generated tokens, the edited request took 10.50 s. The same edit on
`fc910e9` took 43.77 s. Both runs matched on output IDs and logit hashes.

**Restart.** [The SSD check](../scripts/check-glimmer-ssd) used one slot,
seed 7 and an existing checkpoint with retry caching enabled. The new process
reused all 110,592 tokens. Including 32 generated tokens, the uncached run
took 70.52 s and the restored run took 0.98 s. Output IDs, next prediction
and BF16 logit hashes matched. The OS may still have cached the files.

**Switching conversations.** A separate [four-slot HTTP test](#verify-four-rotating-conversations)
used a 320K pool and four 81,840-token prompts. The first four requests
took 196.85 s in total. All eight exact retries hit RAM and took 0.45 s
combined. The agents took turns and generated just three tokens each.

## Reproduce on M5 Ultra

Stop any other model process before timing. The quick benchmark uses a generated code prompt.
The first argument is the repeat count, followed by prompt lengths.

```sh
./peregrine bench --model glimmer --offline --dflash --steps 128 --seed 7 3 8192 61440
```

The quick benchmark decodes a fixed number of steps. It defaults to greedy
decoding and no assistant. `--seed 7` enables Glimmer sampling. Use
`--prompt-file FILE` instead of the token counts to measure a plain UTF-8
prompt. Use the script below for chat formatting and natural stopping.

For the code workloads and exactness checks, use the local target and assistant
snapshot directories. These commands assume the default Hugging Face cache.
Run them from the checkout with Zig 0.16.0 on `PATH`. If the launcher installed
Zig, use `export PATH="$HOME/.cache/peregrine/zig-aarch64-macos-0.16.0:$PATH"`.
Each check prints a summary on stderr. Run one at a time. The examples
use an external macOS memory guard and a fresh directory for the logs.
The guard samples the command and its workers every 200 ms. It stops
that command and exits with status 125 if its physical footprint exceeds
48 GB or estimated system memory available falls below 20 GB. Estimates
add the smaller of inactive and file-backed pages to free pages, excluding
double-counted speculative pages. The CSV also records raw free memory and
RSS. Use a new CSV name each time. The guard never changes system limits.
To check it without loading weights, run `scripts/check-guard-memory`
after installing the benchmark.

```sh
results="$(mktemp -d)"
echo "$results"
hub="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
target="$hub/models--netprojects--Muse-Glimmer-1.5-30B-MLX-8bit/snapshots/2c96156d3f82580d20215edfe95f17806a34d151"
draft="$hub/models--exa-quants--Muse-Glimmer-1.5-30B-assistant-MLX-8bit/snapshots/$(cat src/model/glimmer/dflash-revision.txt)"
ref=src/model/glimmer/testdata
guard=zig-out/bin/guard-memory
(
set -e
zig build install-bench-glimmer -Doptimize=ReleaseFast
"$guard" "$results/fixed.csv" -- scripts/bench-glimmer-code "$target" "$draft" --seeds 7 42 --check > "$results/fixed.jsonl"
"$guard" "$results/short.csv" -- scripts/bench-glimmer-code "$target" "$draft" --only go python ts sql js \
  --code-tokens 8192 --until-end --check > "$results/short.jsonl"
"$guard" "$results/review.csv" -- scripts/bench-glimmer-code "$target" "$draft" --only 8k 60k 108k \
  --review-effort none --review-tokens 4096 --seeds 7 --until-end --check > "$results/review.jsonl"
"$guard" "$results/native.csv" -- scripts/check-glimmer "$target" "$ref/m5u-8bit-nax.json" "$draft" --batch 8 \
  --assistant-reference "$ref/m5u-8bit-assistant.json" > "$results/native.jsonl"
"$guard" "$results/packed.csv" -- scripts/check-glimmer "$target" "$ref/m5u-8bit-nax.json" "$draft" \
  --batch 8 --compare-batches 64 > "$results/packed.jsonl"
"$guard" "$results/pooled.csv" -- scripts/check-glimmer "$target" "$ref/m5u-8bit-nax.json" "$draft" \
  --sparse-kv --batch 8 --compare-batches 64 > "$results/pooled.jsonl"
"$guard" "$results/long-forks.csv" -- scripts/check-glimmer "$target" "$ref/m5u-8bit-nax.json" "$draft" \
  --long-forks --tile-q8 --global-tree --cache-retries > "$results/long-forks.jsonl"
"$guard" "$results/long.csv" -- scripts/check-glimmer "$target" "$ref/m5u-8bit-nax-long.json" "$draft" > "$results/long.jsonl"
"$guard" "$results/retry.csv" -- scripts/check-glimmer "$target" "$ref/m5u-8bit-nax-long.json" "$draft" \
  --cache-retries > "$results/retry.jsonl"
"$guard" "$results/272k.csv" -- scripts/check-glimmer "$target" "$ref/m5u-8bit-nax-272k.json" "$draft" > "$results/272k.jsonl"
)
```

In `retry.jsonl`, compare `prefill_ms` for `retry-fine-61439-edit` and
`retry-fine-61439-cold`. Both runs receive the same 61,440 tokens and seed.
The first follows a one-token edit. The check requires 57,760 reused rows
and identical output IDs, next prediction and BF16 logits. The timing
excludes the original request that populated the cache. To check the
pooled layout, add `--sparse-kv --tile-q8 --global-tree` to that command
and use fresh log paths.

To validate SSD reuse, stop other model servers and use a local SSD for temporary files. The script measures cold prompts, alternates two reviews through one slot, then starts a fresh process on the same cache. All three phases require the tiled server’s compact projections and fused attention gate. Use `--bench PATH` to check a separate build. It checks 32 output IDs, the next ID and the complete BF16 logit hash at 61,440 and 110,592 tokens, after a 2,048-token append and after editing token 57,791. The temporary cache is removed on exit.

```sh
set -e
export PATH="$HOME/.cache/peregrine/zig-aarch64-macos-0.16.0:$PATH"
results="$(mktemp -d)"
echo "$results"
hub="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
target="$hub/models--netprojects--Muse-Glimmer-1.5-30B-MLX-8bit/snapshots/2c96156d3f82580d20215edfe95f17806a34d151"
draft="$hub/models--exa-quants--Muse-Glimmer-1.5-30B-assistant-MLX-8bit/snapshots/$(cat src/model/glimmer/dflash-revision.txt)"
zig build install-bench-glimmer -Doptimize=ReleaseFast
zig-out/bin/guard-memory "$results/ssd.csv" -- scripts/check-glimmer-ssd "$target" "$draft" \
  > "$results/ssd.jsonl" 2> "$results/ssd.log"
cat "$results/ssd.log"
```

`ttft_ms` runs from prompt IDs ready to the first sampled ID, excluding startup, HTTP, rendering and tokenization. `disk_restore_ms` covers the transfer and checksums. `prefill_ms` also includes applying the checkpoint, remaining compute and the save. In a single-stream `glimmer-bench` suite, set `prefix_cache_dir`, `prefix_cache_disk_gib`, `cache_tokens` and optionally `cache_retries`. Per case, `reset` clears RAM only and `disk_lookup: false` skips reads while keeping writes enabled.

With `--until-end` the first prediction belongs to prefill and the last
prediction can be an end token. `steps` counts the predictions after prefill.
A step-limit result means the model did not finish in the requested budget.
The completed-code median excludes these runs. To measure longer high-effort
reviews, use `--review-effort high --review-tokens 20480` with a fresh
CSV and JSONL per length, running `--only 8k`, `--only 60k` and
`--only 108k` in separate processes.
This benchmark stops only at the model’s end token or the step limit. It
does not apply the server’s separate thinking limit.

For each decode workload, `--check` compares the generated IDs, next ID
and digest of every BF16 logit row to one-row decoding. The native fixtures cover
cold and restored prefill, accepted and rejected blocks, seeded sampling and mixed batches. For stock
MLX-LM use `m5u-8bit.json` and `m5u-8bit-long.json` without the assistant
reference. [golden.py](../src/model/glimmer/testdata/golden.py) generates
the target fixtures. The 272K fixture uses `--rows 278510 --steps 17 --decode nax --compact`.
It compares all 18 BF16 logit vectors through the last position after cold
prefill, restore, DFlash2, and forced acceptance and rollback at widths 4, 8 and 16.
[assistant.py](../src/model/glimmer/testdata/assistant.py)
generates first-block proposals with MLX-VLM independently of target acceptance.
The references use MLX 0.32.5, MLX-LM `9e1accb` and MLX-VLM 0.8.6 on M5 Ultra.

With MLX and MLX-LM installed, add `--check-native` to verify the code
prompts. It loads the reference only after Peregrine releases the weights.
The native replay reserves global KV for the requested length, caps the
idle MLX buffer pool at 2 GB and clears it every 128 steps. The external
guard stays active across both phases. MLX reads the generated tokens and checks every BF16 logit and each greedy
choice. For sampled replies, `--check` verifies the random draws against
one-row decoding. To use stock single-row arithmetic in both Peregrine and
the reference, run

```sh
"$guard" "$results/stock.csv" -- scripts/bench-glimmer-code "$target" "$draft" --glimmer-decode mlx \
  --seeds 7 42 --check --check-native > "$results/stock.jsonl"
```

To compare rendered input with the checkpoint’s own chat template and tokenizer,
run `scripts/check-glimmer-inputs "$target" "$draft"` with Jinja2 and Hugging Face `tokenizers` installed.
For tool prompts the check adjusts only the two worked calls described above
before comparing prompt text and token IDs.

### One-agent fresh-code comparison

`scripts/check-glimmer-single` uses [twelve fixed exercises](../src/model/glimmer/testdata/m5u-8bit-code12.json)
in twelve languages. Each greedy run starts with an empty prefix cache and
generates exactly 512 tokens per exercise. The input file contains no answers.
The separate scorer checks the rendered prompt, every output ID, the next
prediction and a digest of all 513 BF16 logit vectors per exercise. The
reference comes from three matching M5 Ultra runs with the 8-bit models
above. This measures decode throughput on a fixed workload. It does not
measure time to finish a task or aggregate concurrent streams.

Use the build and paths above, a free GPU and a fresh log directory. Run the
control on either side of the candidate and stop on the first failed check.

```sh
(
set -e
results="$(mktemp -d)"
echo "$results"
for run in before trim after; do
  profile=control
  if [ "$run" = trim ]; then profile=trim; fi
  scripts/check-glimmer-single emit "$profile" > "$results/$run.json"
  "$guard" "$results/$run.csv" -- zig-out/bin/glimmer-bench \
    "$target" "$results/$run.json" "$draft" > "$results/$run.jsonl"
  scripts/check-glimmer-single check "$profile" "$results/$run.jsonl"
done
scripts/check-glimmer-single compare trim "$results/before.jsonl" \
  "$results/trim.jsonl" "$results/after.jsonl"
)
```

`control` uses the standard 16-row verifier and 16-position forecast.
`tiles` and `gate` isolate compact tiles and the fused gate. `trim` enables
both, and `packed16` adds packed selection. `wide16` raises verification
to 32 rows. `wide32` also raises the shortlist to 32 candidates. Only
`deep32` increases the forecast itself to 32 positions.

The `trim` profile uses the tiled server’s two verification optimizations.
The individual profile switches apply only to the benchmark.
The scorer pools tokens over elapsed decode time, excludes prefill and
logit hashing, and reports control drift.
Run `scripts/check-glimmer-single selftest` to check the scorer without weights.

### Check a cache or kernel change without a checkpoint

`glimmer-bench synthetic:1 suite.json synthetic` runs the regular 8-bit code path with deterministic, generated weights. The number after `synthetic:` is the number of distinct target layers, from 1 to 52. The remaining layers reuse those buffers. Omit the last argument to leave out the assistant. The normal memory checks still apply. Use token IDs in the JSON suite. This mode cannot open a real assistant, an SSD cache or a tokenizer.

For a small local smoke test after `zig build install-bench-glimmer -Doptimize=ReleaseFast`, run

```sh
work=$(mktemp -d)
cat > "$work/suite.json" <<'JSON'
{"capacity":2048,"bits":8,"decode":"nax","tile_q8":true,
 "cases":[{"name":"normal","prompt_ids":[200000,42,17],"steps":4},
          {"name":"split","prompt_ids":[200000,42,17],"steps":4,"profile_decode":true}]}
JSON
zig-out/bin/guard-memory "$work/guard.csv" -- \
  zig-out/bin/glimmer-bench synthetic:1 "$work/suite.json" synthetic > "$work/rows.jsonl"
python3 - "$work/rows.jsonl" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    normal, split = map(json.loads, stream)
assert normal["synthetic_layers"] == split["synthetic_layers"] == 1
assert all(normal[k] == split[k] for k in ("ids", "next", "logits_sha256"))
print(split["decode_phases_ns"])
PY
```

`profile_decode` also works on isolated cases with a real model. It measures GPU time by ending and waiting for a command buffer at each boundary, so the costs include extra synchronization. Fused gates are included in attention. The values are totals over decode only. Set `steps` and omit `until_end` on batch rows. For throughput measurements always use ordinary runs on a real checkpoint. Synthetic rows and split runs are excluded by `scripts/check-glimmer-single`.
