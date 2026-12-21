# Qwen4 through 1,048,576 tokens

The context includes the prompt and the output. Both regular and
`--agent-optimized` servers default to 131,072 tokens. Set a larger
context at launch. The server advertises it as `max_model_len` on
`/v1/models` and on each model's detail endpoint.

```sh
./scripts/run-qwen4 --max-total-tokens 1048576
```

For a smaller RAM cache and a local SSD, supply a directory. The SSD
tier is opt-in. The [cache guide](qwen4-prefix-cache.md#optional-ssd-tier)
describes what gets written and when the server releases the files.

```sh
mkdir -p "$HOME/.cache/peregrine/prefixes"
./scripts/run-qwen4 --max-total-tokens 262144 \
    --prefix-cache-tokens 24576 \
    --prefix-cache-dir "$HOME/.cache/peregrine/prefixes"
```

## Choosing a context

The Studio has a 96 GiB M5 Ultra. Metal reports a recommended working
set of 77.76 GiB. The native GPU lookup path uses 29.11 GiB for weights.
The planner gives these limits for ordinary GPU decode with automatic RAM
caching, no draft model, no SSD and the default connection cap.

| Total tokens | Auto streams | Inference at auto width | Auto RAM cache | Largest verified batch | Peak at largest batch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 8 | 52,854 MiB | 532,480 tokens | 17 | 76.02 GiB |
| 262,144 | 8 | 73,974 MiB | 229,376 tokens | 9 | 77.41 GiB |
| 524,288 | 4 | 73,398 MiB | 258,048 tokens | 4 | 71.57 GiB |
| 1,048,576 | 2 | 73,110 MiB | 272,384 tokens | 2 | 71.29 GiB |

The **128k default** fits eight streams and leaves enough space to
cache four independent near-full prompts and a typical shared tools
header. At 256k with eight streams, the planner projects 151,552 cache
tokens with DFlash2 and the 128-row verifier. Check `/status` for the
actual ceiling. For longer sessions, reduce `--qwen4-max-batch` to
leave more RAM for the cache or opt in to SSD spill.

The automatic GPU batch limit is the largest width up to eight that
fits with the chosen context and cache. A fixed GPU limit can go up to
128 for short contexts. The active connection limit defaults to 32 and
also caps the batch. Startup rejected 18, 10, 5 and 3
streams respectively at the four lengths above. CPU lookup always
runs one stream. The memory check uses Metal's recommended working set.
Other workloads on the same Mac can still cause paging.

The last two columns measure capacity. At each size we prefilled the
native test prefix once, copied every persistent row into independent
Metal buffers for each stream and ran 33 batched steps through the final
position. All 1,056 output rows across the four batches matched native
mlx-lm byte for byte. A VM was active on the Studio. macOS reported
critical memory pressure briefly at the two widest settings and paging
delayed the first submission. Leave headroom for other processes when
choosing a batch for interactive use.

## What changes at long positions

* The model limit comes from the pinned checkpoint's
  `text_config.max_position_embeddings`. Positions use the original RoPE
  frequencies with theta 10,000,000. Qwen3.5 keeps its own limits.
* The old 1 MiB HTTP body limit cut off valid long prompts. The server
  allows 16 bytes per configured token with a minimum of 1 MiB and a
  maximum of 16 MiB. The token limit is checked after chat rendering.
* The speculative audit previously capped each case at 32,768 tokens
  and its JSON input at 8 MiB. It now accepts cases through 1M tokens
  and 32 MiB of input. Both benchmarks size GPU lookup for the longest
  job in the run. Parity tests can resume a long checkpoint without
  allocating a second full copy of KV.
* One attention key or value buffer reaches 1 GiB at the limit. Every
  shader offset into one such buffer fits in 32 bits. Aggregate
  allocation sizes, snapshot byte counts and file offsets are 64-bit.
* At a capacity of 524,288 tokens or more, a prefill spanning multiple
  chunks asks Metal to keep the existing KV and search key buffers
  resident together. A single chunk visits each layer just once and
  skips the request. Residency ends when prefill returns, including
  on cancellation. Idle cache entries hold no residency requests.
* An untiled score matrix of 2,048 queries by 262,144 blocks would
  occupy 2 GiB. The indexer keeps its existing 64 MiB limit and
  calculates the allocation in 64 bits before tiling by query.
  At the maximum length each tile can score 64 queries against all
  blocks. The top-512 selection uses the same scores and block-number
  tie break. For long rows it first finds a lower bound on the cutoff
  from 1,024 disjoint subsets. If more than 1,024 candidates pass that
  bound, the original radix search runs over the whole row.
* The scorer reads only the rotated key ending at token `4*b + 3` of
  each four-token block. These keys are packed in block order. Two bounded
  4,096-row windows hold the raw projections and intermediate pooled
  keys during prefill. Decode saves each raw projection and pools only
  the last row of a block, writing it directly to the search table.
  An unfinished block can carry up to three raw rows into the next step.
  Every 2,048-token cache boundary ends on a complete block.
  The persistent data falls from 25 to 20.625 KiB per token. This saves
  4.375 GiB at 1M, less 20 MiB of working windows for a live stream.

## Single-stream speed at the 1M rollout

The measurements below are from `386801f` on the 96 GiB Studio with
native M5 Ultra kernels and GPU lookup. Each process warms up on a
separate short sequence. A new, empty state then prefills **L − 33**
rows and runs ordinary greedy decode
through the last position of the requested context **L**. Model loading,
state allocation, prompt tokenization and cache admission are outside
the timer. The inputs use the same seed and lengths as the native goldens.

| Total tokens | Cold prefill | Cold range | Prefill tok/s | First decode ms/token | Steady ms/token | Process peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 13.523 s | 13.441–13.662 s | 9,690 | 7.514 | 4.425 | 32.36 GiB |
| 262,144 | 28.664 s | 28.657–29.179 s | 9,144 | 5.241 | 4.643 | 34.94 GiB |
| 524,288 | 65.261 s | 64.957–65.637 s | 8,033 | 7.835 | 5.081 | 40.11 GiB |
| 1,048,576 | 166.251 s | 160.525–166.296 s | 6,307 | 18.291 | 5.988 | 50.42 GiB |

Cold prefill and the first 33-step decode use medians of three fresh
processes, with lengths run in a different order on each pass. The first
decode column averages wall time over the first 33 steps after prefill.
It includes preparing and submitting the first decode command. Steady
decode uses the median of 27 more 33-step continuations per size, nine
per process. Each starts from the same rolling state restored outside the
timer. All continuations include the host copy of every logit row. IDs
and logit bytes are checked after timing.

The peak is the largest lifetime physical footprint macOS reported for
one process across the three runs. It includes the weights, the state
and the output buffers. The prefill scratch pool retained about
200.4 MiB at all four sizes. The Studio was also running a VM.
During the first 1M run, macOS briefly reported critical memory pressure
about 13 seconds after process launch. These are elapsed times on a
shared machine and include delays within the timed part of each run.

For a separate check with the [standard 128-token benchmark](qwen4-m5-ultra.md),
leave room for the last prompt token and 128 output tokens. The command
below does six full prefills per length, including warmups and both decode
modes. The 33-step results above use the shorter native parity schedule.

```sh
./scripts/run-qwen4 bench 1 130943 262015 524159 1048447
```

## Prefill under memory pressure

At exactly 524,288 tokens the original cutoff skipped the Metal
residency request. A synthetic checkpoint took 177.6 seconds to admit
in a run that matched every logit. To isolate the cutoff, we changed
only that comparison and sent the same 524,256-token chat to four
fresh one-slot servers. Each reply used 32 tokens and matched mlx-lm.

| Run order | Request residency | Cold HTTP response | Pages decompressed on the Mac |
| ---: | :--- | ---: | ---: |
| 1 | No | 1,332.44 s | 356,388,587 |
| 2 | Yes | 74.32 s | 2,192,345 |
| 3 | Yes | 65.74 s | 457,195 |
| 4 | No | 238.96 s | 53,536,744 |

The next run with residency took 68.27 seconds and recorded 802,840
decompressions. Process peaks were 40.81–40.82 GiB across the five
runs. The `vm_stat` counts are system-wide. The VM's workload varied
and a lightly loaded run at the original cutoff could also finish in
about 65 seconds. The final build admitted the original synthetic
checkpoint in 64.4 seconds. The comparison shows the risk of a long
delay under memory pressure. It cannot predict a fixed speedup.

For the final 2,015 prefill rows of an idle hit, a separate test
alternated the request on and off in the same process. After two warm
hits, each size used eight pairs in alternating order. Skipping the
request was faster in all 16 pairs. Median time for the complete HTTP
reply went from 749 to 607 ms at 512k and from 1,228 to 934 ms at 1M.
Every hit reused the exact prefix and returned the same 32 tokens.

Metal can still page buffers. We stopped two 1M tests after 14 minutes
and 4½ minutes while each was still in its first prefill. During the
second attempt the Mac decompressed about 300 GiB per minute. An
instrumented run tried attaching the KV buffers to the command queue,
then adding the expert weights too. Neither change saved even 0.1% in
the median of matched 48-chunk groups. The stalls did not recur during
that comparison, so it cannot tell us how those changes would fare
during a stall. The branch keeps the simpler prefill-only request.

We saw another stall during the six-chat DFlash2 audit. It took
85 min 34 s, including a long period in prefill when the Mac
decompressed 283 GiB per minute. All ID and logit checks passed.
Repeating the full audit on the same binary took 8 min 29 s with
3.4 GiB decompressed per minute. A separate build attaching the KV
set to the queue took 8 min 25 s. Its two 1M prompts reached the
first token in 159.20 and 158.35 s, versus 159.23 and 158.70 s on
the repeat. Neither repeat reproduced the stall. These figures
include the verifier's checkpoint copy before the first token.

The completed native tests on the branch used a single 2,048-token
host entry and one inference slot. These are individual admission times
through prefill. The idle and SSD paths both resumed one block before
the end of the context and matched the full native reference.

| Total tokens | Cold | Idle hit | Ready after SSD hit |
| ---: | ---: | ---: | ---: |
| 131,072 | 13.921 s | 0.234 s | 0.878 s |
| 262,144 | 29.366 s | 0.266 s | 1.520 s |
| 524,288 | 64.404 s | 0.296 s | 2.620 s |
| 1,048,576 | 160.302 s | 0.438 s | 3.757 s |

## Short prompts

The original comparison of `386801f` with `06b1f1d` found a small
decode regression. Pipelined decode took longer in 15 of 16 pairs,
with a median increase of 0.835%. The two shortest prompts took 0.81%
and 1.02% longer by the medians of four runs at each length.

Decode now pools and rotates a search key once per completed block.
For one dense decode row, the native Q4 projection skips the four
index queries and computes just the key. Both changes preserve the
summation order and BF16 rounding of every value used by attention.

To isolate those changes, a test driver restored the same state and
rotated the order of eight kernel variants, reversing it on alternate
runs. After warmup the selected variant used less GPU time in 39 of 40
pairs against the reviewed kernel. The median reductions were 0.92%,
0.75%, 0.52% and 0.71% at 1, 128, 2,048 and 8,000 rows respectively.
Every run checked all 128 generated IDs and the final logit digest.

We also ran the stock `bench-qwen4` in all six orders of three
versions, for 18 fresh processes. Each process measured seven
prefills per length after warmup and one 128-token pipelined decode.
All eight prefill and decode logit hashes matched on every run.
The times below are medians across six processes. The last column
uses the median of the six percentage changes within matched runs.

| Rows | Prefill ms on `386801f` | Prefill ms fixed | Decode ms/token on `06b1f1d` | On `386801f` | Fixed | Paired decode change from `386801f` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.3075 | 4.3100 | 3.7165 | 3.7325 | 3.6850 | −1.31% |
| 128 | 30.5950 | 30.2640 | 3.7375 | 3.7620 | 3.7130 | −1.30% |
| 2,048 | 183.8445 | 183.6595 | 3.9365 | 3.9580 | 3.9375 | −0.53% |
| 8,000 | 757.8555 | 758.3395 | 3.9805 | 4.0005 | 3.9780 | −0.68% |

Compared with `386801f`, pipelined decode was faster in 22 of 24
pairs with a median time reduction of 1.07%. GPU time fell in all
24 pairs by a median 1.02%. Compared with the pre-1M build `06b1f1d`,
the fix was faster in 18 of 24 pairs by a median 0.44%. The two
longer lengths were close to their pre-1M times. Prefill improved
in 14 of 24 pairs against `386801f`, with a median change of −0.23%.

## SSD measurements at the 1M rollout

Each run at `386801f` used a 24,576-token host cache and a 32 GiB SSD
quota. The server saved the clipped RAM prefix and kept the deeper checkpoint in
the idle inference slot. An unrelated one-token prompt displaced that
slot. Repeating the original prompt and displacing it again forced three
reads of the same file. macOS counted one payload's worth of writes
across each run, with zero writes on creation or direct reuse.

| Context | Restored tokens | Payload | Cold | Idle hit | Eviction write | SSD read | Ready after SSD hit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 262,144 | 260,096 | 5.176 GiB | 30.66 s | 0.25 s | 0.77 s | 0.73 s | 1.11 s |
| 1,048,576 | 1,046,528 | 20.645 GiB | 155.88 s | 0.49 s | 3.15 s | 3.08 s | 4.04 s |

Cold, idle and ready times cover sequence admission through the end
of prefill, before decode. These separate runs include snapshot work.
The SSD read includes state allocation, direct reads into the final
buffers and checksum verification. Ready time also includes the 2,015
remaining prefill rows and preparing the next checkpoint. SSD columns
show medians of three reads. Read times were 733, 796 and 728 ms at
256k and 3,094, 3,077 and 3,082 ms at 1M. The request displacing a
dirty slot pays the write cost. While copying, the server advances
active streams every 32 MiB.

With the suffix included, reusing the SSD entry cut time to decode by
27.6× at 256k and 38.6× at 1M. Both the idle hit and every SSD hit
matched the cold IDs and all 33 logit rows byte for byte. The files
contained 5,557,764,096 and 22,167,207,936 bytes respectively.

The server now uses spare inference slots before displacing an unrelated
session. To force a disk round trip with just two alternating prompts,
use `--qwen4-max-batch 1` and a RAM budget below the longer prefix.

## Recovery and slot reuse

On a server with one slot, a 1,048,576-token context and a 24,576-token
host cache, a 1,005,226-token chat took 159.43 seconds cold on `386801f`
and 159.89 seconds on the fixed build. We first reset the socket about
2.75 seconds into an extension. After retrying the original request,
we sent an unrelated request and reset that socket during eviction.
The process had written 283,410,432 bytes on the original build and
275,021,824 on the fixed one. Neither write completed.

| Retry of the original chat | `386801f` | Fixed |
| --- | ---: | ---: |
| After an interrupted extension | 147.178 s | 0.885 s |
| After an interrupted eviction | 147.393 s | 0.848 s |
| Tokens reused on both retries | 24,576 | 1,003,520 |

These are individual recovery times through the complete HTTP response.
Both retries on both versions matched the original 32-token cold reply.
The speedup applies to recovery from the interrupted request. The
process peaked at 51.03 GiB on the original and 51.01 GiB on the fix.

With the automatic width of two at 1M and the same 24,576-token RAM
budget, a 38-token request now uses the free slot. For each decode
mode we repeated the six requests from the original live chat test
on `386801f`. The first chat used 1,048,544 input tokens. All six
request bodies and response choices matched across builds.

| Complete HTTP reply | GPU on `386801f` | GPU fixed | DFlash2 on `386801f` | DFlash2 fixed |
| --- | ---: | ---: | ---: | ---: |
| Cold chat | 164.709 s | 165.000 s | 167.560 s | 164.473 s |
| Immediate idle hit | 1.165 s | 0.919 s | 1.180 s | 0.892 s |
| First short request | 3.739 s | 0.035 s | 3.969 s | 0.042 s |
| Return to chat | 4.984 s | 0.922 s | 5.166 s | 0.853 s |
| Second short request | 0.087 s | 0.036 s | 0.091 s | 0.044 s |
| Return to chat | 5.170 s | 0.919 s | 7.867 s | 0.859 s |
| Process peak | 51.15 GiB | 51.17 GiB | 51.68 GiB | 51.86 GiB |

Both modes reused 1,046,528 tokens on every return. The original
server wrote 22,167,207,936 bytes and read the checkpoint twice in
each run. The fix kept the checkpoint in its idle slot. The physical
write counter stayed at zero and there were no SSD restores.

We also filled both slots with different chats. The first returned to
522,240 tokens and the second to 1,046,528 tokens without a spill.
A third, unrelated request displaced only the older 522,240-token
checkpoint. It took 1.527 s to write and 1.557 s to read the
11,094,245,376-byte payload. The longer chat stayed in memory through
both operations. Each chat returned its own MLX answer every time.
Peak process footprint was 61.48 GiB.

On the same Studio, each test started a fresh server with a 131,072-token
context and sent the same 106,074-token chat. Each timing is one HTTP
request through the complete reply. All replies matched the cold control.

| Operation | Cached tokens before → after | `386801f` | Fixed |
| --- | ---: | ---: | ---: |
| Retry after a reset during follow-up prefill | 24,576 → 104,448 | 8.847 s | 0.344 s |
| Retry after a reset during eviction | 24,576 → 104,448 | 8.864 s | 0.336 s |
| Unrelated 38-token request with one slot free | 0 → 0 | 1.400 s | 0.035 s |
| Return to the long session after the short request | 104,448 → 104,448 | 0.783 s | 0.333 s |
| Return after the first turn received a quarter share | 30,720 → 104,448 | 8.518 s | 0.565 s |

The reset tests used one slot and 24,576 host tokens. The client closed
the first socket 1.25 seconds into a longer prompt. For the second reset
it waited for a physical write. Both builds had written 56,918,016 bytes
at that point. The spare-slot case used width two and the same host
budget. It previously wrote and read a 2,270,478,336-byte checkpoint.
Neither transfer was needed with the fix. The last case used a
129,024-token host budget and an unrelated session already in RAM.
The first turn could use only 30,720 host tokens even though its
prompt was shorter than the total budget. It now parks the deeper
checkpoint until the session can grow into the available RAM.

A separate two-slot test ended one stream during another session's SSD
write, after 1,247,117,312 of 2,789,523,456 bytes. The first stream's
6,144-token checkpoint was available immediately and the displaced
129,024-token checkpoint reloaded from SSD. Both replies repeated exactly.

## Chat and concurrency checks

The live tests send repository excerpts followed by a SQL task, with
exactly 32 tokens left for the reply. Times below include the HTTP
exchange, tokenization, prefill and generation of all 32 tokens. To
force an eviction we used one slot, a 24,576-token RAM cache and a
32 GiB SSD quota. A different prompt displaced the first request
between hits. Each run recorded one complete write, two SSD restores
and identical response choices. An oversized control returned
`context_too_long` in every run.

| Working set | Context | Decode | Cold | Idle hit | SSD hits | Process peak |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 77.76 GiB | 131,072 | DFlash2 | 13.872 s | 0.318 s | 0.755 / 0.752 s | 33.73 GiB |
| 77.76 GiB | 1,048,576 | GPU | 163.639 s | 0.924 s | 10.617 / 4.236 s | 51.20 GiB |
| 77.76 GiB | 1,048,576 | DFlash2 | 164.633 s | 0.844 s | 4.188 / 4.212 s | 51.86 GiB |
| 38.88 GiB | 262,144 | GPU | 28.809 s | 0.452 s | 1.299 / 1.303 s | 35.66 GiB |
| 38.88 GiB | 524,288 | CPU lookup | 64.782 s | 0.582 s | 2.223 / 2.248 s | 29.84 GiB |

In each 1M run the client also interrupted the first spill after at
least 256 MiB of physical writes. Both retries reused 1,046,528 tokens
without reading from disk and matched the cold reply. The ordinary
retry took 0.931 s and the DFlash2 retry took 0.831 s. We then let
the next eviction complete. The two ordinary SSD file restores took
3.095 and 3.062 s. The first complete HTTP response took considerably
longer, as shown in the table. We did not isolate the extra delay.

To check the cost of the last prefill chunk on freshly restored
buffers, we repeated the alternating residency test with 18 SSD
reads per size. Every reply matched MLX. After two warmups, skipping
the residency request was faster in seven of eight pairs at each
size. Median paired savings were 224 ms at 512k and 410 ms at 1M.
At 1M the median HTTP time with the request was 4.705 s and without
it was 4.309 s. The slowest repeat took 5.793 s.

The last two rows simulate the budget of a 48 GiB machine by halving
only the working set reported to a test build. The Studio still has
96 GiB of physical RAM. The default width fell to three at 128k, to one
at 256k and to one with CPU embedding and PLE lookup at 512k. The server
rejected 1M even with CPU lookup. A single stream needed 40,586 MiB
against the simulated limit of 39,813 MiB. A smaller machine can have
different memory bandwidth and paging behavior.

The SQL task above gave the same answer at different lengths, so we
added a second test in which the answer depends on a cached token.
At each size, the `red` and `blue` prompts differ at exactly one
position, 5,171 tokens from the end. Each table name had to appear
in the first line of the correct SQL response. We sent each chat
four times to a one-slot server, including two forced SSD hits. The
first `red` request was cold. The first `blue` request reused the
24,576-token shared RAM prefix. All 32 replies matched their own
native MLX text. Each row below shows two idle hits and four SSD hits.

| Context | Decode | Idle HTTP time | SSD HTTP time | Process peak |
| ---: | :--- | ---: | ---: | ---: |
| 524,288 | GPU | 0.603–0.607 s | 2.275–2.397 s | 40.84 GiB |
| 524,288 | DFlash2 | 0.516–0.518 s | 2.207–2.295 s | 41.47 GiB |
| 1,048,576 | GPU | 0.925–0.940 s | 4.121–4.378 s | 51.15 GiB |
| 1,048,576 | DFlash2 | 0.827–0.830 s | 4.187–4.298 s | 51.67 GiB |

Two concurrent clients at 128k shared a 129,024-token prefix and asked
for different completions. Both used all 1,024 output tokens. The first
stream emitted 99 more SSE events between submission of the second
request and its fourth event. The streams then overlapped for 4.83 s.
During admission, including the SSD read and the remaining prefill, the
first stream's median interval between events was 5.35 ms and the longest
gap was 80.73 ms. The solo median was 4.27 ms.

The choices and usage, apart from the cached token count, matched the
cache-disabled serial controls. Replaying the
[four-agent workload](qwen4-prefix-cache.md#studio-replay-at-65536-tokens)
at the default 128k context yielded 59 hits on 60 requests and saved
1,744,896 of 2,054,598 prefill tokens (84.9%). Median time to first
token was 2.09 s, p95 was 4.58 s and peak footprint was 38.12 GiB.
All replies matched the uncached controls. The live batching and
disconnect checks passed with ordinary decode, DFlash2, SSD caching
and CPU lookup.

## Verifier memory

The speculative benchmark checked every width from 2 through 32 in
one engine across 80 prompt lengths. It crossed the single-pass and
two-pass transition at 1,024 keys and the switch to sparse attention
past 2,048 keys at every offset, then finished at 1,048,576 tokens.
Each of the 2,480 rounds committed the proposed tokens and checked an
additional scalar step against the normal generation. At 1M, all 32
generated IDs and 33 logit rows matched the native reference.

The three speculative scratch pools retained at most 219,932,720 bytes
(209.7 MiB) in this 32-row run. Its 256 MiB startup reserve left
46.3 MiB free. The [64-row verifier](qwen4-speculation.md) reserves
512 MiB. This figure measures retained scratch. The startup
check accounts for model weights, persistent draft and verifier buffers,
target KV, prefill scratch and ordinary decode scratch separately.

## Validation on the Studio

Native CI passed 142/142. All ten native suites passed 124/124 each.
The CPU lookup run on release and the ReleaseSafe run on long2 also
passed 124/124 each. Generic CI passed 139 tests and the `air64_v27`
build passed 121. Each skipped the three tests that need model fixtures.

There were nine release and long2 cases, four synthetic long prompts
and six rendered chats. Ordinary decode, DFlash2 and DFlash2 with a
handoff to ordinary decode after two rounds each matched native mlx-lm
on all 19 cases. Each mode covered 800 greedy IDs and 203,374,080 BF16
values. The standalone speculative tests passed 18/18 and the adaptive
verifier passed 1,182 stress cases.

The ten long prompts each matched the full reference on cold admission,
direct idle reuse and restore after eviction. With the two paired chats
at each of 512k and 1M, the batch of two also matched every ID and
logit. The 1M test peaked at 71.45 GiB and macOS reported elevated
memory pressure while both sequences were allocated. Use one stream
to leave more headroom on a busy Studio.

Changing one token inside the cached prefix changed the SQL table from
`red` to `blue` in both native chat pairs. The final 5,170 prompt tokens
were identical, so the suffix alone could not identify the table. The
1M synthetic reference fit with an MLX allocator peak of 58.78 GiB
and a 1 GiB limit on reusable allocations.

## Reproduce the native checks

Use the [M5 Ultra setup](qwen4-m5-ultra.md) with MLX 0.32.5, mlx-lm
`9e1accb`, the pinned 4-bit model in `MODEL`, and DFlash2 in `DRAFT`.
`GOLDENS` holds the existing native `release-m5u.json` and
`long2-m5u.json`. Use a local SSD with at least 21 GiB free for the
largest eviction test. Run the sizes one at a time. The commands use
`--error-style minimal` because Zig 0.16's verbose mode can label a
passing test that writes to stderr as a failed command. Check both the
exit status and the test counts.

For context size **L**, prefill **L − 33** rows. Use the last prompt
token to generate the first logit row, then feed each of the 32 greedy
IDs back into the model. The last row tests position **L − 1**.
Each case covers 8,194,560 BF16 values (33 × 248,320).
[The compact native references](../src/model/qwen4/testdata/long-context-m5u.json)
include the GPU and checkpoint pins, input checksum, greedy IDs and
a SHA-256 over the concatenated BF16 rows. `--expand-long` rebuilds the
deterministic SplitMix64 input, checks its digest and copies the saved
reference. It runs no target inference.

```sh
unset MLX_METAL_GPU_ARCH PEREGRINE_QWEN4_CPU_LOOKUP
export PEREGRINE_QWEN4_DIR="$MODEL"
generator=src/model/qwen4/testdata/qwen4_golden.py
work=$(mktemp -d)
for n in 131072 262144 524288 1048576
do
    python3 -I "$generator" "$MODEL" --expand-long "$n" > "$work/$n.json" || exit 1
    PEREGRINE_QWEN4_PARITY="$work/$n.json" PEREGRINE_QWEN4_SSD_TOKENS="$n" \
        zig build test -Doptimize=ReleaseFast --summary all --error-style minimal || exit 1
done
zig build bench-spec -Doptimize=ReleaseFast
./scripts/check-qwen4-spec "$MODEL" "$DRAFT" \
    "$GOLDENS/release-m5u.json" "$GOLDENS/long2-m5u.json" "$work"/*.json
./scripts/check-qwen4-spec "$MODEL" "$DRAFT" \
    "$GOLDENS/release-m5u.json" "$GOLDENS/long2-m5u.json" "$work"/*.json --handoff 2
```

To regenerate a reference directly on the M5 Ultra, replace the expansion
command for that size with the following call. It performs a new full
prefill in mlx-lm and evaluates each continuation row.

```sh
python3 -I "$generator" "$MODEL" "$((n - 33))" --steps 32 > "$work/$n.json"
```

For the paired chat inputs, use a checkout containing `386801f`. The
generator reads the source at that revision and verifies the hash of
every reconstructed token sequence. Both prompts in a pair have the
same length. One token inside the checkpoint selects a different SQL
table. The remaining 5,170 prompt tokens are identical.

```sh
for n in 524288 1048576
do
    python3 -I "$generator" "$MODEL" --expand-chat "$n" > "$work/chat-$n.json" || exit 1
    PEREGRINE_QWEN4_PARITY="$work/chat-$n.json" PEREGRINE_QWEN4_SSD_TOKENS="$n" \
        zig build test -Doptimize=ReleaseFast --summary all --error-style minimal || exit 1
done
./scripts/check-qwen4-spec "$MODEL" "$DRAFT" "$work"/chat-*.json
./scripts/check-qwen4-spec "$MODEL" "$DRAFT" "$work"/chat-*.json --handoff 2
```

The native SSD test deliberately uses a single 2,048-token RAM entry.
It uses every 32-output reference at the requested size when available.
It compares each byte after a direct idle-slot hit and an eviction
followed by an SSD read. The shorter default fixture also checks host
eviction, promotion, corruption, fallback, slot growth, multiple parked
sessions and cancellation during eviction and partial GPU prefill.
Files are private to a running process, so run cold and cached
requests against the same server.
