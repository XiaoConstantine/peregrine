# Qwen4 speculative decoding on M5 Ultra

Qwen4 serving uses DFlash2 by default on M5 Ultra with GPU lookup and
enough spare memory. It supports up to eight concurrent requests.
Peregrine checks each proposed token against the full target model
before it can reach a client. The API and target checkpoint stay the same.

With [sampling](agent-apis.md#sampling), each request draws from the
target logits in order. The first mismatch supplies the next token and
ends that draft round. Unused rows never consume random draws or change
penalties. A fixed seed gives the same result with and without the draft.
Sampling can accept fewer proposals. For a single sampled request the CPU
prepares the next draft while the GPU verifies the current one. It submits
that draft only after the target draw determines the next token and position.

## Run it

Use full Xcode 27 with its Metal toolchain, Zig 0.16.0 and the native
M5 Ultra path (`applegpu_g17d`). The supported target is
`mlx-community/Qwen4-35B-A3B-4bit-text` at
`a273992c21ffb7ce7fdfd67c360a6497d5bb364f`. The launcher also fetches the
790 MB `incoai/Qwen4-35B-A3B-DFlash2` draft at
`c5a9152602aa9af9165e518f1df3aa09688217fe`.

```sh
unset MLX_METAL_GPU_ARCH PEREGRINE_QWEN4_CPU_LOOKUP
./peregrine serve --model qwen4
```

Look for **Draft** under **Ready**, or check `./peregrine status`.
Use `--no-dflash` to skip the draft download and run ordinary decoding.
The yev3 preset and checkpoints with yev calibration use ordinary decoding
by default. They accept `--dflash` for generation. System One never drafts.

Both `setup` and `serve` reuse a cached draft. With `--offline` they skip
a missing draft. If an automatic download fails or the cached draft
cannot load, serving continues with ordinary decoding. The native
`zig-out/bin/peregrine serve "$MODEL"` command only checks the local
[Hub cache](cli.md#offline-and-custom-setups).

Use `./peregrine models --paths` to find the directories for `MODEL` and
`DRAFT` below. Use `--dflash` on the launcher to require the pinned files,
or `--dflash-dir "$DRAFT"` on either command to supply a local copy.
The loader checks the single file `model.safetensors`, including its
SHA-256 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`.
An explicitly requested, incompatible checkpoint fails validation.

## Memory and stream limits

The server reserves the target weights, context, batch and initial prefix
cache before the draft, verifier and 512 MiB of speculative scratch.
After reserving System One, it can use leftover memory to
[extend the automatic cache](qwen4-prefix-cache.md#memory-budget).
If the draft cannot fit, the server warns and uses ordinary decoding. CPU
lookup and GPUs without native M5 Ultra kernels use ordinary decoding.

On a 96 GiB M5 Ultra, **Ready** reported 30.41 GiB of Metal buffers
with DFlash2 and 29.11 GiB with `--no-dflash`. Both launches allowed
131,072 tokens per request and eight streams, with 532,480 tokens of
prefix cache across the server. The cache grows as requests arrive.

With an effective batch limit of two to eight, each additional draft
context needs about 50 MiB (351 MiB extra at eight). If the extra
contexts do not fit, or the batch limit exceeds eight, DFlash2
can still run on a single request. Concurrent clients then use ordinary
batching.

With another 512 MiB free, the server increases the shared verifier from
64 to 128 rows. This includes 256 MiB for additional scratch. A smaller
memory budget keeps the 64-row verifier. The verbose startup log shows
the row limit and the number of concurrent streams.
`/status` reports the number of streams eligible for DFlash2 in
`settings.dflash_streams`. Zero means the draft is off.

## What the server does

A lone request capped at 32 output tokens or fewer uses ordinary
decoding to avoid draft setup for short replies. For longer limits
the server follows these steps.

1. Prefill the prompt and compute the first token with the normal target.
   For an isolated request the target can produce two more tokens directly,
   so a one- or two-token answer can finish without draft setup.
   Save five layer inputs from up to 2,048 recent tokens. When a prefix
   snapshot is restored, only freshly computed features are available.
2. Predict seven continuations in parallel with Inco DFlash2. The draft
   uses packed 4-bit feed-forward and 8-bit attention and selector
   projections for small batches. The draft initially scores 98,304
   vocabulary entries. Three high token IDs among 32 ordinary tokens
   enable its full head for the rest of the request.
3. Choose between two and eight input rows using draft confidence and
   measured verifier costs. During close copying, a request-local
   eight-token match in the prompt can suggest up to 63 subsequent
   tokens. A single stream starts with at most seven guesses and doubles
   the verifier width on complete matches, up to 64 rows. A mismatch or
   a switch to another source resets that width.
   Short replacements, insertions and deletions are learned only
   after realignment with verified output. The lookup can distinguish
   names that share a suffix by checking the preceding token.
   Separately, four or more repeated records in verified output can
   predict fixed fields and decimal counters. This predictor starts
   with at most seven tokens and can widen to 63 after a successful
   probe. Both histories are private to the request. The target verifies
   every proposed token, including literal copies.
4. Compute full-vocabulary target logits in causal order. Keep the target
   outputs up to and including the first correction, or the extra target
   token after a fully accepted block. Retain only the state for consumed
   rows. Speculative writes beyond that prefix are invalid. The next
   proposal runs on the same Metal queue while the CPU emits verified
   tokens. The GPU can also start the first target layer before the CPU
   selects the final width.
5. A lone request checks verified progress over 32 rounds. Greedy
   decoding checks the full draft head every four rounds and can switch
   to ordinary decode for the rest of the request. Sampling has a lower
   break-even point because ordinary sampled steps wait for each draw.
   A weak window can pause drafting for 64 to 512 ordinary tokens and
   try again if there is room. Sixteen straight corrections trigger
   an early pause. Only committed tokens update the sampler and draft
   context. A queued client can join at a verified boundary.

In `/v1/metrics/history`, `verify_rounds` counts verifier passes and
`draft_probes` counts returns to drafting after a pause.
`draft_paused_tokens` counts ordinary steps in those pauses, and
`draft_retired_tokens` counts output after the draft retired for weak
progress. `decode_ms`
includes the time to prefill a forced continuation. Use
`continuation_prefill_ms` and `continuation_computed_tokens` to separate
that work from generation. These counters contain no prompt or reply text.

## Concurrent requests

Clients that share a short prefill can also get their first tokens in
one target pass. The server runs that pass before taking another prompt.

Each client has private draft features, attention caches and proposal
history. Clients with the same projection format can share the draft
input and key/value projections. Clients with the same vocabulary can
also share the draft output projection.

The target checks up to 64 rows per client per round, subject to the
shared row limit. It gives each client room to advance before allocating
spare rows to longer proposals.
Each sequence attends only to its own history and keeps its own accepted
prefix. A stream may leave the group without waiting for the others.

When a group accepts too few tokens per round, all its members resume
ordinary batched decoding from their last verified tokens. The server
checks after 16 rounds, or after four if at least half the clients use
the full draft vocabulary. A change in group membership resets the count.

The log for a lone speculative request includes rounds, target input rows,
tokens emitted after the first token, prompt and repetition counts,
and whether ordinary decoding took over. A source's emission count
includes the correction or bonus token at the end of each round.
Grouped requests log their own rounds and emissions, peak group size and
shared scratch bytes. An HTTP stop can trim visible text. Count the
actual streamed output when measuring user-facing throughput.

## Wide verification

At 16 to 128 rows the verifier can use the M5 matrix unit for the
16-element integer-weight dot inside a Q4 lane. Each input block
is checked against a bound on the largest possible partial sum.
When FP32 could round a partial sum, the kernel repeats that dot
in the original vector order. The bias sum, affine terms, accumulation
across K blocks, SIMD reduction and BF16 output keep their original
precision and order. The verifier also shares router weights between
rows, groups repeated expert projections and reuses key and value
reads between consecutive queries on the dense two-pass route.

At startup the server tests the dot products, repair masks and the
production projection against scalar and vector references. Use `--verbose` and look for
`Qwen4 wide verifier passed startup checks`. A failed check logs a
warning and leaves the vector path available for every width.

## Check exactness

Generate MLX reference cases on the same GPU using the environment in
[Qwen4 on M5 Ultra](qwen4-m5-ultra.md). Set `MODEL` to the absolute
target snapshot. The example tests the prompt and 256 greedy tokens.

```sh
zig build test-spec
zig build bench-chain bench-draft bench-spec -Doptimize=ReleaseFast
./zig-out/bin/qwen4-chain "$MODEL" adaptive 1 stress 1 .
python src/model/qwen4/testdata/qwen4_golden.py "$MODEL" --steps 256 \
  --prompt-file src/model/qwen4/lookup.zig > reference.json
./scripts/check-qwen4-spec "$MODEL" "$DRAFT" reference.json
./scripts/check-qwen4-spec "$MODEL" "$DRAFT" reference.json --handoff 2
```

The stress test requires a successful wide-kernel startup check.
It injects incorrect candidates at every possible rejection
point for widths 2 through 64. It also crosses attention boundaries at
longer contexts. It compares per-row BF16 logits, saved state and a
subsequent ordinary step with serial decoding. The golden check supplies
the verifier only the prompt and output limit. It compares SHA-256
digests of the generated IDs and all BF16 logits including the extra row
after the final token. This exercises the production speculation policy.
The HTTP server additionally handles EOS and text stops.

For concurrent verification, pass several goldens to the same checker.
It rotates the order of active streams and also tests packed short
prompts. The interleave test forces divergent rejections, exits and
changes of width, then compares the entire state to serial decoding.

```sh
./scripts/check-qwen4-spec --batch 8 "$MODEL" "$DRAFT" \
  src/model/qwen4/testdata/throughput-m5u.json
./zig-out/bin/qwen4-chain "$MODEL" adaptive 1 interleave 1 .
```

Against a running server with DFlash2 and eight slots, run
`./scripts/check-qwen4-spec-batch "$MODEL" --port 8080 --isolated`
with the Python `tokenizers` package installed. It checks the streamed
text and usage against native MLX, compares the chat deltas to isolated
runs, and reports wall-clock throughput including prompt processing.

## Benchmark and diagnose

`bench-qwen4` continues to measure ordinary prefill and decode. For the
speculative engine, create `inputs.json` with an array of independent
pretokenized prompts. Each case needs at least one input and a limit of
at least two. Each input plus its output limit must fit in
[1,048,576 tokens](qwen4-long-context.md) and the GPU working set.
The benchmark accepts up to 32 MiB of JSON.

```json
{"cases":[{"label":"example","ids":[151,775,1432,52],"limit":256}]}
```

```sh
./zig-out/bin/qwen4-spec "$MODEL" "$DRAFT" inputs.json time
./zig-out/bin/qwen4-spec "$MODEL" "$DRAFT" inputs.json neural
./zig-out/bin/qwen4-spec "$MODEL" "$DRAFT" inputs.json audit
DF_TRACE=1 ./zig-out/bin/qwen4-spec "$MODEL" "$DRAFT" inputs.json handoff 2
./zig-out/bin/qwen4-spec "$MODEL" "$DRAFT" inputs.json tight
```

Output goes to stderr. `time` measures the cold prompt and then decode
after the first token. It runs a fixed count even across EOS. `audit`
hashes every target row. `handoff N` requests ordinary decode after N
rounds. `tight` removes the spare context slot and omits the extra
post-output row. `neural` measures the same engine with prompt copying
and repetition disabled. Both timing modes omit logit hashing.
`DF_TRACE` adds each round's source, width and accepted count.
`LOOKUP` and `REPEAT` give rounds and token counts per source. The `SPEC` fields give the
label, output limit, time to first token, remaining time, rounds, rows,
emissions during speculation, remaining ordinary tokens, draft wall and
GPU times, verifier wall and GPU times, tokens per second and ID hash.
Times are in nanoseconds. Queued work can overlap host-side processing.

For a 64-token audit, the benchmark saves the rolling state after
prefill. After normal generation it rewinds and feeds back the verified
IDs at each width from 2 through 64. Each round must accept every row.
The benchmark checks all logits through one further ordinary step so a
bad state update also fails the audit. `WIDE` reports the largest width
and scratch bytes retained across that sweep. `SCRATCH` reports total
retained bytes for the three speculative pools and the startup reserve.
The sweep runs outside the timing interval. For an older 32-token golden,
the checker still compares all original IDs and logits. It also runs a
64-token sweep, shortening only the sweep's prompt if needed to fit
the 1M context. Supply a 64-token golden to check the longer output
against MLX as well.

To check a stop inside an accepted block, use the `interrupt` action
with a `stop_after` token count on each case. Choose a count strictly
inside a verified span using `DF_TRACE`. The test checks the retained
prefix, finishes the remaining tokens with ordinary single-token steps
and reports the same ID and full-logit hashes as `audit`.

For a separate drafter replay, use
`./zig-out/bin/qwen4-draft "$MODEL" "$DRAFT" "$TARGETS" "$TAPS" LABEL ...`.
For each label supply `$TARGETS/LABEL.json` with `first_output_context`
and at least 775 greedy IDs, plus `$TAPS/LABEL.bf16` with 10,240 BF16
features per position for the prompt and continuation. This measures
fixed seven-token proposals on a recorded trajectory. It does not
measure generation throughput.
