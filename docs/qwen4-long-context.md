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
The following limits apply to ordinary GPU decode with automatic RAM
caching, no draft model, no SSD and the default connection cap.

| Total tokens | Auto streams | Inference at auto width | Auto RAM cache | Largest verified batch | Peak at largest batch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 8 | 52,854 MiB | 532,480 tokens | 17 | 76.02 GiB |
| 262,144 | 8 | 73,974 MiB | 110,592 tokens | 9 | 77.41 GiB |
| 524,288 | 4 | 73,398 MiB | 122,880 tokens | 4 | 71.57 GiB |
| 1,048,576 | 2 | 73,110 MiB | 129,024 tokens | 2 | 71.29 GiB |

The **128k default** fits eight streams and leaves enough space to
cache four independent near-full prompts and a typical shared tools
header. At 256k, eight streams leave too little cache for even one
near-full prompt. For longer sessions, reduce `--qwen4-max-batch` to
leave more RAM for the cache, or opt in to SSD spill.

The automatic GPU batch limit is the largest width up to eight that
fits with the chosen context and cache. A fixed GPU limit can go up to
32, capped by active connections. Startup rejected 18, 10, 5 and 3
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
* Above 512k, prefill asks Metal to keep the existing KV and search
  key buffers resident as a group. On a busy Studio the ungrouped
  buffers were repeatedly compressed and reloaded between chunks.
  This optional request ends when prefill returns, including on
  cancellation. Idle cache entries hold no residency requests.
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
  keys. An unfinished block can carry up to three raw rows into the next
  step. Every 2,048-token cache boundary ends on a complete block.
  The persistent data falls from 25 to 20.625 KiB per token. This saves
  4.375 GiB at 1M, less 20 MiB of working windows for a live stream.


## Single-stream speed

The test runs on the 96 GiB Studio with the native M5 Ultra kernels and
GPU lookup. Each process warms up on a separate short sequence. A new,
empty state then prefills **L − 33** rows and runs ordinary greedy decode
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

## SSD measurements

Each run used a 24,576-token host cache and a 32 GiB SSD quota. The
server saved the clipped RAM prefix and kept the deeper checkpoint in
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

## Chat and concurrency checks

The live tests send repository excerpts followed by a SQL task, with
exactly 32 tokens left for the reply. Times below include the HTTP
exchange, tokenization, prefill and generation of all 32 tokens. Each
server has a 24,576-token RAM cache and a 32 GiB SSD quota. A different
prompt displaces the first request between hits. Each run recorded one
write, two SSD restores and identical response choices. A control
returned `context_too_long` in every run.

| Working set | Context | Decode | Cold | Idle hit | SSD hits | Process peak |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 77.76 GiB | 131,072 | DFlash2 | 14.04 s | 0.32 s | 0.81 / 0.76 s | 33.72 GiB |
| 77.76 GiB | 1,048,576 | GPU | 164.71 s | 1.17 s | 4.98 / 5.17 s | 51.15 GiB |
| 77.76 GiB | 1,048,576 | DFlash2 | 167.56 s | 1.18 s | 5.17 / 7.87 s | 51.68 GiB |
| 38.88 GiB | 262,144 | GPU | 29.03 s | 0.46 s | 1.39 / 1.44 s | 35.65 GiB |
| 38.88 GiB | 524,288 | CPU lookup | 75.04 s | 0.60 s | 2.27 / 2.28 s | 29.84 GiB |

The last two rows simulate the budget of a 48 GiB machine by halving
only the working set reported to a test build. The Studio still has
96 GiB of physical RAM. The default width fell to three at 128k, to one
at 256k and to one with CPU embedding and PLE lookup at 512k. The server
rejected 1M even with CPU lookup. A single stream needed 40,586 MiB
against the simulated limit of 39,813 MiB. A smaller machine can have
different memory bandwidth and paging behavior.

Two concurrent clients at 128k shared a 129,024-token prefix and asked
for different completions. Both used all 1,024 output tokens. The first
stream emitted 95 more SSE events between submission of the second
request and its fourth event. The streams then overlapped for 4.93 s.
During admission, including the SSD read and the remaining prefill, the
first stream's median interval between events was 5.55 ms and the longest
gap was 67.90 ms. The solo median was 4.30 ms.

The choices and usage, apart from the cached token count, matched the
cache-disabled serial controls. Replaying the
[four-agent workload](qwen4-prefix-cache.md#studio-replay-at-65536-tokens)
with the new default yielded 59 hits on 60 requests and saved 1,744,896
prefill tokens. All replies matched the uncached controls.

## Validation on the Studio

The native CI run passed all 141 tests. Each of the six native golden
suites passed 123/123. Together they checked 608 greedy IDs and
154,206,720 BF16 values. Ordinary decode, DFlash2 and a switch from
DFlash2 to ordinary decode after two rounds all matched native mlx-lm.
The two rendered chat cases at 128k and 256k were also compared to
fresh mlx-lm references, including all logits. With those two cases,
all three modes matched 672 greedy IDs and 170,595,840 BF16 values.
The 1M native reference fit with an MLX allocator peak of 58.78 GiB
and a 1 GiB limit on reusable allocations.

## Reproduce the native checks

Use the [M5 Ultra setup](qwen4-m5-ultra.md) with MLX 0.32.5, mlx-lm
`9e1accb`, the pinned 4-bit model in `MODEL`, and DFlash2 in `DRAFT`.
`GOLDENS` holds the existing native `release-m5u.json` and
`long2-m5u.json`. Use a local SSD with at least 21 GiB free for the
largest eviction test. Run the sizes one at a time.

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
        zig build test -Doptimize=ReleaseFast --summary all || exit 1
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

The native SSD test deliberately uses a single 2,048-token RAM entry.
It compares each byte after a direct idle-slot hit and an eviction
followed by an SSD read. The shorter default fixture also checks host
eviction, promotion, corruption, fallback and a request that outgrows its
slot. Files are private to a running process, so run cold and cached
requests against the same server.
