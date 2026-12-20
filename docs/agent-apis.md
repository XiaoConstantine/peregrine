# Agent APIs

Qwen4, yev3 and Qwen3.5 serve Chat Completions, OpenAI Responses and
Anthropic Messages. They share a tokenizer, generation queue, prefix cache
and [dashboard](cli.md#dashboard). Peregrine runs the model. The client
runs any tools and keeps the conversation history.

## Connect mu

Start Peregrine and wait for **Ready**.

```sh
./peregrine serve --model qwen4
```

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

Set `"stream":true` for server-sent events. All three APIs use greedy
decoding. Omit sampling options or use `temperature: 0` and `top_p: 1`.

| POST | Request and result |
| --- | --- |
| `/v1/responses` | Send `instructions` and a string or item array in `input`. Use `max_output_tokens` to cap generation. Streams end with `response.completed` or `response.incomplete`. |
| `/v1/responses/input_tokens` | Count the full rendered input, including tools. Returns `object` and `input_tokens`. |
| `/v1/messages` | Send `messages` with optional `system` text or text blocks. Use `max_tokens` to cap generation. Streams use `message_start`, content block events, `message_delta` and `message_stop`. |
| `/v1/messages/count_tokens` | Count the rendered messages and tools without `max_tokens`. Returns `input_tokens`. |

All three generation APIs accept requests without an output limit.
Use `--default-new-tokens` to set a lower limit for those requests only.

Both counters use the generation template. They never start a generation
or populate the prefix cache. The dashboard and `/status` include all three
generation protocols in the chat totals.

## Repeated output

Qwen4 and yev3 watch for exact cycles within one reasoning, text or tool
block. If reasoning loops, Peregrine closes the thought once and lets the
model answer. For output limits of at least 1,024 tokens, it also reserves
one eighth of the effective limit, up to 2,048 tokens, for the closing marker
and answer. At a 16,384-token limit a thought can use 14,336 tokens. This
handles paraphrased loops too, but can interrupt legitimate long reasoning.

The server resumes from the original prompt and accepted thought, which adds
prefill time. The marker and continuation count toward the same output limit.
A visible loop, a looping tool call or a loop with no room to recover ends
generation. The server discards an unfinished call. It cannot retract text
already streamed.

Only affected replies include `peregrine_loop`. Its `closed_thinking` and
`stopped` fields are each null or an object with `at_token` (output token
count), `reason` and `period` (tokens per repeat, otherwise null). Look at
the top level in JSON. For streams, look in the Chat finish chunk, the final
Responses event's `response`, or the Messages `message_delta`.

On Responses a recovered answer or tool call can finish with status
`completed` and `closed_thinking.reason` set to `repetition` or
`reasoning_budget`. Check the output before treating a turn as successful.
An unrecovered loop, an empty recovery or an exhausted output limit returns
`incomplete` with reason `repetition`, `no_answer` or `max_output_tokens`,
respectively.

The guard looks for periods up to 1,024 tokens over at least 256 reasoning
tokens or 384 visible tokens. It allows verbatim copies and protects common
structured formats such as fenced code, tables and lists in visible output.
These formats can still loop. Reasoning has no formatting exemption.
Set `"repetition_guard": false` to disable both cycle detection and the
answer reserve.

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
