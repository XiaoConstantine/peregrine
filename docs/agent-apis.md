# Agent APIs

[Muse Glimmer](glimmer.md), Qwen4, yev3 and Qwen3.5 serve Chat Completions, OpenAI Responses and
Anthropic Messages. On a given server the three APIs share a tokenizer,
generation queue, prefix cache and [dashboard](cli.md#dashboard). Peregrine runs the model. The client
runs any tools and keeps the conversation history.

## Connect mu

Start Peregrine and wait for **Ready**.

```sh
./peregrine serve --model qwen4
```

For [8-bit Glimmer](glimmer.md), use
`./peregrine serve --model glimmer --glimmer-max-batch 2 --max-thinking-tokens 2K`.
With the default 4,096-token output cap, this leaves about half the turn
for [an answer or tool call](glimmer.md#live-responses-api).
Set the model `id` below to `muse-glimmer-1.5-30b-8bit` and `name` to `Glimmer`.
Add `"reasoning": true` to the model entry, then start mu with
`mu -provider peregrine -model muse-glimmer-1.5-30b-8bit -continuity=true -thinking high`.
Keep thinking enabled for tools. Glimmer samples by default.

When mu omits the output limit, Peregrine allows up to `--max-new-tokens`
(4,096 by default) or the remaining context, whichever is smaller.

On M5 Ultra with GPU lookup, Qwen4 uses [DFlash2](qwen4-speculation.md)
by default when it fits. To skip the 790 MB draft, add `--no-dflash` to
the Peregrine command. The mu configuration stays the same.

Add the `peregrine` entry under `providers` in `~/.mu/models.json`. Keep
any other providers. For a new file, use the following contents and set
its permissions to `0600`.

```json
{
  "providers": {
    "peregrine": {
      "name": "Peregrine",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-responses",
      "apiKey": "local",
      "models": [{
        "id": "qwen4-35b-a3b-4bit",
        "name": "Qwen4",
        "contextWindow": 131072,
        "maxTokens": 4096
      }]
    }
  }
}
```

In the project you want to work on, start mu with continuity enabled.

```sh
mu -provider peregrine -model qwen4-35b-a3b-4bit -continuity=true
```

- If you already added Peregrine through mu's `/login custom`, change
  `api` from `openai-completions` to `openai-responses` for continuity.
- To use Messages, set `api` to `anthropic-messages`. Keep the same mu
  base URL, including `/v1`. The Anthropic Python SDK takes the server
  root instead, such as `http://127.0.0.1:8080`.
- With llm-go v0.7.2, mu sends `"max_tokens": 4096` on Messages even
  when its `maxTokens` setting is lower. Use Responses if you set
  `--max-new-tokens` below 4,096 or want mu to follow `--default-new-tokens`.
- Match the model ID, port, context and output limits to `./peregrine status`.
  For Qwen3.5 the launcher defaults to `qwen3.5-9b-4bit` and 65,536 tokens.
  The bare binary's 8K context can be too small for mu's tools and history.
- For Qwen4 reasoning over Responses, add `"reasoning": true` to the model
  entry and pass `-thinking xhigh` to mu. To enable the model preset for
  those requests, pass `--sample-thinking` to Peregrine. This keeps mu's
  continuity mode enabled without sending sampling parameters from mu.
  Add `--base-seed 101` for a reproducible run. Use a different base for
  each independent trial, for example 101, 102 and 103.
- `local` is a placeholder. The server has no authentication. Keep it on
  loopback and use tools only in trusted workspaces.

## Send a request

```sh
curl -sS http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-4bit","input":"Explain git status in one sentence.","store":false}'

curl -sS http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-4bit","max_tokens":64,"messages":[{"role":"user","content":"Hello"}]}'
```

Set `"stream":true` for server-sent events. All three APIs use the same
[decoding defaults](#sampling) for a given model. Glimmer samples by default.
Qwen4, yev3 and Qwen3.5 start in greedy mode.

| POST | Request and result |
| --- | --- |
| `/v1/responses` | Send `instructions` and a string or item array in `input`. Use `max_output_tokens` to cap generation. Streams end with `response.completed` or `response.incomplete`. |
| `/v1/responses/input_tokens` | Count the full rendered input, including tools. Returns `object` and `input_tokens`. |
| `/v1/messages` | Send `messages` with optional `system` text or text blocks. Use `max_tokens` to cap generation. Streams use `message_start`, content block events, `message_delta` and `message_stop`. |
| `/v1/messages/count_tokens` | Count the rendered messages and tools without `max_tokens`. Returns `input_tokens`. |

With [Glimmer vision](glimmer.md#image-input) enabled, user messages can
include inline PNG or JPEG images on all three APIs. With
[local speech](glimmer.md#speech-input) enabled, Chat accepts `input_audio`.
For the other APIs, use the text from `POST /v1/audio/transcriptions` or
the final `done` event from [live TinyASR dictation](glimmer.md#live-dictation).
Use the final text for follow-up turns so the client can skip resending audio.

All three generation APIs accept requests without an output limit.
Use `--default-new-tokens` to set a lower limit for those requests only.

Both counters use the generation template. They never start a generation
or populate the prefix cache. The dashboard and `/status` include all three
generation protocols in the chat totals.

## Live reasoning in Responses

When the model thinks, read `response.reasoning_summary_text.delta` for
live progress. Each thought opens with `response.reasoning_summary_part.added`
and ends with `response.reasoning_summary_text.done` and
`response.reasoning_summary_part.done`. Clients that listened for
`response.reasoning_text.delta` should switch to the summary event.
Peregrine streams each chunk once, even when `reasoning.summary` is omitted.

In JSON and completed stream items, `summary[0].text` mirrors the full local
reasoning in `content[0].text`. There is no extra summarization pass. Treat
both fields as sensitive. Send the item back unchanged. Peregrine reads
`content` once, falling back to `summary` when `content` is absent.

## Prior reasoning

In a tool loop, Qwen4 normally sees earlier reasoning since the latest user
message. Glimmer includes all the prior thoughts you send. To omit them
on Glimmer, Qwen4 or yev3, use `--drop-reasoning-history` on the server or send
`"drop_reasoning_history": true` on one request. This keeps current thinking,
visible answers, tool calls and tool results. Any plans recorded only in
earlier thoughts will be missing. Keep important state in messages or tools.

With this option, Responses omits prior reasoning items from the rendered prompt. Chat
Completions omits the assistant's `reasoning_content` and `reasoning` fields
even with `preserve_thinking` enabled. Literal text is unchanged. Messages
already accepts only text and tool blocks. Counts use the same rendering
as generation. Set `"drop_reasoning_history": false` to use the usual template
for a request even when the server flag is on. The default is off.

## Repeated tool turns

For Qwen4 or yev3, use `--tool-loop-threshold 2` to sample the next reply
when the last two or more tool turns made the same calls and returned the
same results. The default is 0 (off). Set `tool_loop_threshold` on Chat
Completions, Responses or Messages to override it for one request. Use 0
for intentional polling or an integer of at least 2 to enable it.

For example, to skip earlier thoughts and intervene on a repeated
tool turn while keeping normal replies greedy, run

```sh
./peregrine serve --model qwen4 --drop-reasoning-history --tool-loop-threshold 2
```

Peregrine examines only the supplied history. It compares the consecutive
completed turns at the end, stopping at a new user message, a changed call
or result, or a turn without tools. Calls must match in order, name and
JSON arguments. Object key order and call IDs can change. IDs associate
each result with its call. Assistant commentary and earlier reasoning
do not affect the sampling decision.

When the threshold is met, the model sees the first two copies of the
repeated sequence. Peregrine omits only whole trailing turns with the
same visible commentary. It keeps distinct text and every call with its
result. Keeping the earliest copies lets the prefix cache reuse the
unchanged input. Token counts, context limits and usage still include all
the turns supplied by the client, subject to `drop_reasoning_history`.
The client history stays intact. A different last call or result ends
the match, so the next request uses its full history again.

On a match, the entire reply uses the model preset below, even if the
request specified greedy decoding or penalties. Each attempt gets a fresh
seed independent of `--base-seed`. To reproduce one attempt, pass the
returned `peregrine_seed` as `seed`. This guard is independent of
`repetition_guard`, which watches for cycles within one reply.

The final response or stream event carries a field such as
`"peregrine_tool_loop":{"identical_turns":5,"action":"sample","collapsed_turns":3}`
alongside `peregrine_seed`. The dashboard shows both counts in request
details. `/v1/metrics/history` includes `tool_loop_turns`,
`tool_loop_collapsed_turns`, `tool_loop_collapsed_tokens` and `sampled`
without recording call arguments, results or seeds. On a completed
request, reused, computed and omitted tokens add up to `prompt_tokens`.
Sampling can still repeat a call or reorder the same actions. Agents
should limit retries and check side effects before executing any action again.

## Sampling

Glimmer samples at temperature 1, top-k 64 and top-p 0.95 unless you override
the request settings. Use `"temperature": 0` for greedy decoding or specify
`seed` to replay a sample. See [Glimmer decoding modes](glimmer.md#exactness).

On Qwen4 and yev3, add `"do_sample": true` to any generation request to use
the checkpoint preset. It sets temperature to 1, top-k to 20 and top-p to
0.95. The server option `--sample-thinking` selects this preset only when
thinking is enabled. It applies to the entire reply, including the answer.
System One is unaffected. Qwen3.5 supports greedy decoding only.

```sh
curl -sS http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"input":"Suggest three names for a bookshop.","do_sample":true,"seed":219}'
```

| Field | Effect |
| --- | --- |
| `temperature` | 0 to 2. Use 0, `"do_sample": false` or `"top_k": 1` for deterministic selection. |
| `top_k` | Keep the highest-scoring k tokens. 0 removes this limit. |
| `top_p` | Keep the smallest prefix reaching this probability after top-k. Must be greater than 0 and at most 1. |
| `seed` | Unsigned 64-bit integer or decimal string. Overrides `--base-seed` for one request. |
| `repetition_penalty` | Positive multiplier for tokens in the prompt or output. Values above 1 discourage repeats. Default 1. |
| `presence_penalty`, `frequency_penalty` | From −2 to 2. Subtract the first once per distinct generated token and the second per occurrence. Both default to 0. |

Explicit values override the preset. Without it, top-k is unlimited and
top-p is 1. Specifying top-k above 1 or top-p below 1 implies temperature 1
if omitted. Penalties apply even at temperature 0. A seed alone leaves the
decoding mode unchanged. Some fields are Peregrine extensions and may need
to be sent as extra JSON through an SDK.

### Reproduce a sample

Sampled replies return `peregrine_seed` as a decimal string so clients can
preserve all 64 bits. Copy it directly into the next request's `seed` field
and resend the same input, tools, sampling controls and output cap on the
same build, model and GPU. In JSON, read it at the top level. In a stream,
read the Chat finish chunk, the last Responses event's `response`, or the
Messages `message_delta`. Greedy replies omit the field.

Except during [tool-loop recovery](#repeated-tool-turns), if no request
seed is present, `--base-seed N` computes XXH64 over the exact UTF-8
bytes of the rendered prompt, using N as the hash seed. The same prompt gets
the same draws regardless of other traffic, batching, or prefix cache hits.
Changing a tool description or conversation history can change the seed.
With neither option, the server draws a fresh random seed per sampled
request. A thought recovery keeps the original seed and draw position.

The dashboard's request details show **Sampled** for random draws.
`/v1/metrics/history` records `"sampled": true` even when the mode is
`dflash`. The history omits random seeds, token IDs and message text.

## Thinking limit

For Glimmer, Qwen4 and yev3, `--max-thinking-tokens 12K` caps reasoning at 12,288
tokens even if the output cap is higher. Override it for a single request
with `"max_thinking_tokens": 8192`. Use an integer from 1 to 1,048,576.
Omitting it or sending `null` inherits the server setting. This option
does not turn thinking on or change the total output limit. It affects
thinking-enabled Chat Completions and Responses. On Glimmer, it also
applies to Messages. Use `"thinking":{"type":"disabled"}` for a direct
Glimmer Messages reply without tools. Qwen4 and yev3 run Messages with
thinking disabled.

Peregrine first clamps output to the remaining context. At 1,024 tokens or
more, it reserves one eighth of that space, up to 2,048 tokens, for the
closing marker and the reply. The lower of the remaining budget and an
explicit thinking limit wins. Without an explicit limit, requests offering
tools grow the reserve to 4,096 before allowing more than 12,288 thinking
tokens. A higher explicit limit replaces this extra tool reserve while
keeping the standard one.

| Effective output limit | Automatic, no tools | Automatic, tools offered | Explicit `12K` |
| ---: | ---: | ---: | ---: |
| 4,096 | 3,584 | 3,584 | 3,584 |
| 16,384 | 14,336 | 12,288 | 12,288 |
| 32,768 | 30,720 | 28,672 | 12,288 |

The last three columns show when Peregrine closes a thought. Glimmer
starts a new assistant block at that point. With tools enabled it can still
choose a tool. Without tools it goes straight to the user. The block markers
count against the output limit. The `peregrine_loop.closed_thinking` field
records the intervention.

On Qwen4 and yev3, with tools and a 16,384-token output limit, the automatic
setting leaves 4,095 tokens for a reply after the one-token `</think>` marker.
Closing waits for a complete character and any pending client stop sequence.
It can interrupt legitimate long reasoning. It never splits a tool call.

### Optional thinking transition

Set `thinking_transition` to append a short paragraph before `</think>`
when the server closes reasoning for `reasoning_budget` or `repetition`.
For example, add these fields to a Qwen4 or yev3 Responses request.

```json
{
  "reasoning": {"effort": "xhigh"},
  "max_thinking_tokens": 4096,
  "thinking_transition": "I will now take the next concrete action or name the blocker."
}
```

The default is off. `--thinking-transition "TEXT"` sets a server default.
Omit the field or send `null` to inherit it. Send `""` to disable it for
one request. Use at most 512 UTF-8 bytes. The server trims surrounding
whitespace and rejects whitespace-only strings, `<` and NUL. It supplies
the paragraph break and closing marker. A natural close, disabled thinking
or an `unclosed_thought` retry leaves the text out.

The paragraph, including its two leading newlines, counts **inside** the
thinking and output limits. With a 4,096-token limit and a 16-token
paragraph, the model gets up to 4,080 thinking tokens. The answer keeps
its reserve. A phrase that cannot fit alongside model reasoning, would
trigger a client stop or would exceed context on replay is omitted in full.
`closed_thinking.at_token` is the position before the insertion.

Responses streams the paragraph in the reasoning summary and returns it in
both `summary` and `content`. Replaying that item renders the thought once.
`drop_reasoning_history` removes it with the rest of the thought. For a
seeded replay, keep the same transition setting. In `/v1/metrics/history`,
`thinking_transition_tokens` is positive when applied, zero when enabled but
unused, and absent when disabled. History stores no transition text.

## Repeated output

Qwen4 and yev3 watch for exact cycles within one reasoning, text or tool
block. If reasoning loops or the model ends a thought without an answer,
Peregrine can insert `</think>` and give the model one chance to answer.
This requires room for the marker and at least one more token. It never
overrides a client stop sequence or retries after a complete tool call.
The [thinking limit](#thinking-limit) uses the same recovery path even if
the thought never repeats.

After Peregrine inserts `</think>`, it excludes both end-of-turn tokens
from the first prediction. A client stop still takes effect immediately.
The model can stop on the next token, even if it emitted only whitespace.
A `</think>` generated by the model leaves token selection unchanged.

The server resumes from the original prompt and accepted thought, which adds
prefill time. The marker and continuation count toward the same output limit.
With tools enabled, an unmatched `</tool_call>` inside a thought stays text.
If the model stops there, Peregrine omits the orphaned tool suffix from the
retry context when it can do so on token boundaries. The original reasoning
and token counts stay intact. No tool call is inferred from a fragment.
A visible loop, a looping tool call or a loop with no room to recover ends
generation. The server discards an unfinished call. It cannot retract text
already streamed.

Only affected replies include `peregrine_loop`. Its `closed_thinking` and
`stopped` fields are each null or an object with `at_token` (output token
count), `reason` and `period` (tokens per repeat, otherwise null). Look at
the top level in JSON. For streams, look in the Chat finish chunk, the final
Responses event's `response`, or the Messages `message_delta`.

On Responses a recovered answer or tool call can finish with status
`completed` and `closed_thinking.reason` set to `repetition`,
`reasoning_budget` or `unclosed_thought` (the model stopped inside reasoning).
If a complete tool call is followed by a loop in reasoning, Responses
keeps the call and returns `completed` with `stopped.reason` set to `repetition`.
There is no retry. A loop in visible text or a subsequent unfinished call
still leaves the response incomplete.

An interrupted answer, an empty result or an exhausted output limit returns
`incomplete` with reason `repetition`, `no_answer` or `max_output_tokens`,
respectively. An empty result means no non-whitespace text and no complete
tool call. Chat and Messages use the Peregrine extension `no_answer` as
`finish_reason` and `stop_reason` respectively. All three include
`peregrine_loop.stopped.reason` for that case, even without a retry.

The guard looks for periods up to 1,024 tokens over at least 256 reasoning
tokens or 384 visible tokens. It allows verbatim copies and protects common
structured formats such as fenced code, tables and lists in visible output.
These formats can still loop. Reasoning has no formatting exemption.
Set `"repetition_guard": false` to disable cycle detection, the automatic
reserve and retries on an unclosed thought. An explicit thinking limit
still applies. An empty model turn still reports `no_answer`.
If a requested stop string cuts off all text, Chat returns `stop` and
Messages returns `stop_sequence` with the matching string.

### Local loop evidence

With Qwen4 or yev3, start a private diagnostic session with
`--loop-log FILE` to record replies that include `peregrine_loop`.
Logging is off by default. Only the server operator can enable it.
**The file can contain sensitive reasoning, copied data and tool arguments
from every client.** Use a new file in a private directory and remove it
when the investigation is done.

Peregrine creates the file with mode 0600 and refuses an existing path.
Each JSON line includes the metrics request ID, start time, API, output
token count, guard report and final channel (`reasoning`, `content` or
`call`). The `reply` field holds generated text before tool parsing, including
unfinished markup and any forced thinking closer. Invalid UTF-8 is stored
as an array of bytes. The last 1 MiB is retained per reply, with
`omitted_bytes` for a skipped prefix. Capture stops at 64 MiB or on a write
error. Serving continues. Request bodies and headers are excluded, and
the log is never served over HTTP.

## Replay tool calls

**Responses** accepts flat function definitions in `tools`. Append all
items from the prior `output` to `input`, then add one `function_call_output`
per call using its `call_id` and the tool's `output`. Resend instructions
and tools. The server supports plain reasoning items. It does not store
responses or support `store:true`, `previous_response_id`, background jobs
or encrypted reasoning. Set `"parallel_tool_calls": false` to request at
most one call per turn.

**Messages** accepts custom tools with `input_schema`. Append the assistant
`content`, then a user message with one `tool_result` per `tool_use` block.
Set `tool_use_id` to the corresponding block's `id`. Omit `thinking` or set
its type to `disabled`. Signed thinking is unavailable. To allow at most
one call, set `"tool_choice":{"type":"auto","disable_parallel_tool_use":true}`.

Both APIs support text and client-run functions. Use automatic tool selection
or disable tools. Function schemas guide the model. Validate the arguments
before execution, even when the client sends `strict`. Media, hosted tools,
forced calls and schema-constrained generation are unsupported.

## Verify locally

On a fresh, idle test server, run `./scripts/check-apis --port 8080 --engine`
for JSON, streaming, tool replay, counts, caching, batching and disconnects.
Run `./scripts/check-mu --mu ../mu/mu --port 8080` for a three-turn session
through each API. It uses a temporary home and workspace, disables the shell
tool, and checks that mu remembers two file contents after the files are gone.
