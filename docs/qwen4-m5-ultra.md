# Qwen4 on M5 Ultra

Start the server with `./peregrine serve --model qwen4 --verbose`. The startup log should show
`GPU applegpu_g17d` and `qwen4 prefill uses M5 Ultra native Metal kernels (NAX)`.
An existing server keeps its original code until restarted. A nonempty
`MLX_METAL_GPU_ARCH` overrides device detection, so unset any old
`air64_v27` override before launching.

## Measure uncached prefill

```sh
unset MLX_METAL_GPU_ARCH
./scripts/run-qwen4 bench 5 2 16 32 64 127 128 512 1024 2048 4096 8192 16384
./scripts/run-qwen4 bench --prompt-file src/model/qwen4/inventory.zig 5
```

The first number after `bench` is the number of timed samples per
length. With no arguments, `bench` takes five samples each at 128, 512,
2,048 and 8,192 tokens. Use `--repo DIR` to choose a local checkpoint.
The file variant reads UTF-8 text directly with Peregrine's tokenizer and
adds no chat template. It needs at least two tokens.

The benchmark measures elapsed time inside `Model.prefill`, including
submission and completion of GPU work. Each sample starts with fresh
sequence state and resident weights. It uses one untimed warmup per length
and reports the median, range, throughput and peak additional Metal buffer
bytes. Model loading, tokenization, state allocation, HTTP and decode are
outside the timer. No sample restores a cached prompt.

The server processes all but the last prompt token in chunks of up to
2,048 rows. For a requested length of N, the benchmark draws N + 1 token IDs
from SplitMix64 with seed 42, modulo 32,000. A file with N + 1 tokens also
reports N rows. After timing, the benchmark processes the final token and
checks the greedy token and SHA-256 digest of the full BF16 logits against
the warmup. It also checks that temporary Metal buffers have been released.

For each length, a separate decode benchmark starts from the same N
prefilled rows. It feeds the last prompt token to `Model.step` or
`Model.decodeBounded` and generates 128 tokens. Each mode runs once to warm up
and once for timing, regardless of the prefill sample count. The benchmark
checks the starting position and first generated token against the prefill
run, then compares all 128 token IDs and the final logits across modes.

## Measure decode and concurrent requests

Use the same row counts to compare builds. The first benchmark
measures prefill and single-stream decode. The loop tests each batch width.
The last command forces CPU lookup.

```sh
unset MLX_METAL_GPU_ARCH PEREGRINE_QWEN4_CPU_LOOKUP
./scripts/run-qwen4 bench 5 1 128 2048 8000
for streams in 1 2 3 4 5 6 7 8; do
  ./scripts/run-qwen4 bench --batch "$streams" 3 128 2048 8000
done
PEREGRINE_QWEN4_CPU_LOOKUP=1 ./scripts/run-qwen4 bench 3 1 2048
```

A round generates one token per active stream. The batch benchmark uses
distinct prompts with seeds starting at 42. It checks each stream's 128
tokens and final logits against independent calls to `Model.step`. After
one warmup it reports the median time per round over the requested runs.
The timer includes submitting the first command and waiting for the last,
and excludes prefill, HTTP and model loading.

The Metal line reports mean time per command and mean gap from each
command's GPU end time to the next one's GPU start time. Each timed run
contributes 128 durations and 127 gaps. The gap excludes the delay before
the first command starts. This is why GPU time plus gap can be lower than
the wall time per round.

The server defaults to up to eight decode streams with GPU lookup.
Set `--qwen4-max-batch N` on `./scripts/run-qwen4` or `peregrine serve` to
choose a fixed limit from 1 to 128. The connection limit defaults to 32 and
caps the batch. Startup refuses a batch that would exceed the working set.
For short concurrent jobs on a 96 GiB M5 Ultra, try

```sh
./scripts/run-qwen4 --max-total-tokens 8192 --qwen4-max-batch 128 --max-active-connections 128
```

For an interactive server, choose a limit
based on the slowest per-stream rate your clients can tolerate. A larger
limit helps only when that many clients are generating at once.
It also leaves less space for prefix reuse. With an 8,192-token context,
the 96 GiB Studio reserves up to 19,553 MiB for 778,240 cached tokens
at width 32 and 4,261 MiB for 167,936 tokens at width 128. These are
automatic budgets without a drafter or SSD tier. A batch that fits
Metal's recommended working set can still cause macOS to page.

Above 32 streams, a server with a backlog can admit up to four short
prompts between decode rounds. It resumes the regular schedule as soon
as the queue empties, the group reaches 512 prompt tokens or a longer
prompt arrives. It never waits for a batch to fill. This gets queued
requests started sooner at the cost of a longer gap between tokens for
active streams during a burst.

Consecutive queued prompts of 33 to 128 tokens can share one prefill on
the Ultra. The final token belongs to decode, leaving 32 to 127 prefill
rows per prompt. Each projection combines adjacent spans only when MLX
chooses the same kernel and split-K count. The routed experts keep the
vector reduction even when the combined row count exceeds 127. Each
prompt has its own n-gram history, convolution, recurrent state, attention
and RoPE positions. The worker falls back to individual admission if a
group cannot be prepared. Disk checkpoints parked in idle slots keep
their normal admission path.

To compare the same requests at every width, generate one MLX reference
file on the target GPU using the pinned environment below. This example
uses 128 distinct synthetic prompts and generates 128 tokens per request.

```sh
python3 src/model/qwen4/testdata/qwen4_golden.py "$MODEL" $(seq 64 191) --steps 128 > /tmp/qwen4-widths.json
zig build install-bench-qwen4 -Doptimize=ReleaseFast
./zig-out/bin/qwen4-bench "$MODEL" 3 --goldens /tmp/qwen4-widths.json 1 8 32 64 128
```

Use a common output length and widths that divide the number of cases.
Each width starts from fresh states. An untimed pass checks all greedy IDs
and hashes every BF16 logit row against MLX, including the row after the last
output. Each timed pass feeds back the model's own tokens and checks every
ID. The timer sums wall time over the groups, excluding prefill and model
loading. The `THROUGHPUT` columns give width, run, total generated tokens,
wall nanoseconds, GPU nanoseconds, GPU gap nanoseconds, peak tracked Metal
bytes and total tokens per second. Divide the last number by the width
for the per-stream rate while decoding.

Use `--packed-goldens` in place of `--goldens` to measure eligible
consecutive prompts together. `PACKED` reports the width and how many
prompts were grouped out of the total. `PREFILL_AND_SETUP` reports the
width, run and nanoseconds for state allocation, prefill and stream
initialization. `SCRATCH` reports the width, first case index, largest
capacity, retained bytes in each alternating pool and the limit per pool.
The decoder reclaims idle slots before growing a pool beyond this limit.
For `--batch`, the IDs and final-logit hashes cover all streams in seed
order, so different builds can compare more than the first stream.

For a pressure check on an otherwise idle Studio, use the pinned MLX
environment below. These commands generate local goldens on first use.
The default suite runs 128 distinct synthetic prompts of 8,064 tokens,
then checks 128 generated tokens and the continuation logits per prompt.
The transition suite repeats four distinct prompts per route across
independent states. The short suite covers every eligible prefill length.

```sh
./scripts/check-qwen4-wide "$MODEL" /tmp/qwen4-short.json --short
./scripts/check-qwen4-wide "$MODEL" /tmp/qwen4-transitions.json --transitions
./scripts/check-qwen4-wide "$MODEL" /tmp/qwen4-8192.json
./scripts/check-qwen4-wide "$MODEL" /tmp/qwen4-8192.json --width 64
```

The pressure check samples `vm_stat` once a second. It fails if system-wide
pageouts or swapouts increase between process launch and exit. These
counters include other processes. The benchmark holds all states for
each group until every prompt has been processed. The server instead
interleaves admission and decode, so live memory use depends on arrivals
and response lengths.

To exercise changing membership, start the server and run
`./scripts/check-qwen4-batching`. A short request joins a longer stream.
The check compares JSON, streaming chunks and token usage with isolated
requests and covers prefix reuse, cancellation and text stops. Add
`--serial` for a server using CPU lookup. Use `--wide` with a batch limit
above 32 and at least 49 connections to exercise a live stream alongside
48 new requests, including seven connection resets.

To replay the HTTP workload against a running server, start it with
`--max-total-tokens 8192 --max-active-connections 144 --qwen4-max-batch 128`.
Use Python with `tokenizers` installed. Each invocation sends one burst.

```sh
./scripts/check-qwen4-batching --port 8080 --burst "$MODEL"
```

This check reconstructs the 128 user messages from `throughput-m5u.json`,
verifies the rendered token IDs round-trip and compares each streaming
response with the expected text and usage. The timer includes queueing,
prefill, decode and HTTP. TTFT ends at the first nonempty content delta.

## Measurements

Measured on an Apple M5 Ultra with a 64-core GPU, 96 GiB of unified memory,
macOS 27.2, Xcode 27.2 and Zig 0.16.0 in `ReleaseFast`. The checkpoint was
`mlx-community/Qwen4-35B-A3B-4bit-text` at
`a273992c21ffb7ce7fdfd67c360a6497d5bb364f`. The single-stream and fixed-batch
benchmarks ran without other inference on the GPU.

### Decode on M5 Ultra

Compared `69afc21` and `61a69fe` in five paired benchmark runs,
alternating which build ran first. Each run measured five prefills
and one 128-token decode after warmup. The table gives the median
across runs for each length. The first token and both logits digests
matched across builds at every length.

| Prompt rows | Prefill before (ms) | Prefill after (ms) | Decode before (tok/s) | Decode after (tok/s) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.60 | 7.24 | 146.3 | 270.0 | 1.85× |
| 128 | 30.94 | 30.38 | 145.2 | 268.0 | 1.85× |
| 2,048 | 184.71 | 184.59 | 138.0 | 253.8 | 1.84× |
| 8,000 | 761.97 | 757.74 | 136.9 | 250.5 | 1.83× |

One-row prefill was sensitive to measurement order. In the five pairs,
the one-row medians ranged from 6.35 to 11.96 ms before and 4.27 to
7.41 ms after. Three additional pairs ran `bench 5 1 128 1 1` in each
process. The first one-row median changed from 10.91 to 4.35 ms, and
the one just after 128 rows changed from 6.47 to 4.17 ms. The table
retains the original five pairs. All runs used fresh prefill scratch.

A separate run recorded GPU timestamps and counted dispatches and
buffer barriers on submitted decode commands. GPU time and the gap
between commands are means over the timed pipeline. The counts exclude
barriers inside individual kernels.

| Prompt rows | GPU before (ms) | GPU after (ms) | Gap before (µs) | Gap after (µs) | Dispatches before → after | Barriers before → after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.129 | 3.669 | 728.4 | 0.7 | 1,358 → 717 | 895 → 544 |
| 128 | 6.139 | 3.693 | 711.2 | 0.8 | 1,358 → 717 | 895 → 544 |
| 2,048 | 6.508 | 3.889 | 733.6 | 0.8 | 1,408 → 747 | 945 → 574 |
| 8,000 | 6.572 | 3.937 | 703.2 | 0.8 | 1,408 → 747 | 945 → 574 |

With CPU lookup forced on the same M5 Ultra, a separate run of
`61a69fe` delivered 227.5 tok/s at one row and 216.3 tok/s at 2,048.
It still used the fused decode kernels. The mean gaps were 703 and
723 µs, respectively. Both native parity suites passed with this
override. Actual fallback performance depends on the GPU.

### Fixed batch throughput

Each cell gives aggregate tokens per second, followed by the rate
per stream in parentheses. Measurements use three timed runs after
one warmup at each width. This timer starts after allocating the
second rolling state for each stream. The single-stream decode timer
above includes that allocation. All streams matched serial generation.

| Streams | 128 rows | 2,048 rows | 8,000 rows |
| ---: | ---: | ---: | ---: |
| 1 | 268.5 (268.5) | 253.2 (253.2) | 251.2 (251.2) |
| 2 | 438.7 (219.3) | 408.5 (204.2) | 393.3 (196.7) |
| 3 | 535.2 (178.4) | 484.1 (161.4) | 465.5 (155.2) |
| 4 | 610.1 (152.5) | 541.2 (135.3) | 523.8 (131.0) |
| 5 | 646.8 (129.4) | 585.4 (117.1) | 561.8 (112.4) |
| 6 | 699.7 (116.6) | 629.2 (104.9) | 596.9 (99.5) |
| 7 | 709.5 (101.4) | 639.8 (91.4) | 623.0 (89.0) |
| 8 | 748.1 (93.5) | 681.0 (85.1) | 661.5 (82.7) |

### End-to-end HTTP throughput

The `fefeaf8` server used the same model and kernels as `61a69fe`.
Eight programming prompts of 44 to 46 tokens each asked for 256 output
tokens. Half used streaming responses. Each group of clients started
together on localhost. Timing includes prefill and ends once all
responses have arrived. All 45 timed responses matched the isolated
responses, including all streaming chunks, and none hit the prompt
cache.

| Concurrent requests | Median total tok/s | Tok/s per request |
| ---: | ---: | ---: |
| 1 | 260.8 | 260.8 |
| 2 | 418.7 | 209.3 |
| 4 | 563.2 | 140.8 |
| 8 | 682.7 | 85.3 |

Each width ran three times. More simultaneous requests increase total
throughput while reducing the rate each client sees.

### Wider batches on a busy server

A second test kept the number of clients fixed. Each trial started 32
streaming requests together. The 32 distinct programming prompts were
44 to 46 tokens long and each generated 256 tokens. The server used a
64-connection limit and a one-token prefix cache too small to hold a
snapshot. All 288 timed responses matched the isolated responses,
including individual streamed choices and usage. Each column reports
the median of three trials. Time to first content starts at the request
and excludes the initial role-only event from the definition of content.

| Decode limit | HTTP output tok/s | Median client time to first content | Last client's time to first content |
| ---: | ---: | ---: | ---: |
| 8 | 677.9 | 4.72 s | 9.38 s |
| 16 | 764.9 | 2.98 s | 6.02 s |
| 32 | 814.9 | 0.74 s | 1.64 s |

In a separate fixed-batch run with the wider kernels, each cell shows
aggregate tok/s followed by tok/s per stream. Wider batches shortened the
queue in the HTTP test while reducing the rate of each active stream.

| Active streams | 128 rows | 2,048 rows |
| ---: | ---: | ---: |
| 8 | 740.8 (92.6) | 679.7 (85.0) |
| 16 | 849.3 (53.1) | 785.6 (49.1) |
| 32 | 926.4 (29.0) | 848.0 (26.5) |

Run `./scripts/run-qwen4 bench --batch 32 3 128 2048` for the last row.

For a prompt-heavy test, eight clients started together at the default
decode limit. Each sent 8,197 to 8,199 uncached prompt tokens and received
64 output tokens. The server admits one prompt at a time and interleaves
decode for active clients. Over three trials the first response began at
0.79 s, the median client waited 3.94 s and the last waited 7.14 s. Total
output throughput including prefill was 68.7 tok/s. All 24 responses
matched the serial runs.

### Independent streams on the M5 Ultra

On a 96 GiB M5 Ultra, 128 distinct greedy requests each generated
128 tokens. They covered code, prose, table generation and editing in
equal numbers. Input lengths were 60 to 525 tokens. Each row replays
the same 16,384 generated tokens, with a fresh state per request and
no shared prefix cache. The baseline used the engine from `02c81fd`.
The candidate used `73cd83b`. This checkout includes the benchmark inputs.

To replay the exact inputs and check the native MLX references on the
candidate, set `MODEL` to the pinned checkpoint directory and run

```sh
zig build install-bench-qwen4 -Doptimize=ReleaseFast
suite=src/model/qwen4/testdata/throughput-m5u.json
./zig-out/bin/qwen4-bench "$MODEL" 3 --goldens "$suite" 32 64 128
```

To replay the baseline, use the benchmark driver at `37b1866` with the
same file and widths `1 32`. That commit adds the driver to `02c81fd`
and leaves the engine unchanged.

The table shows the median of three timed runs after a full audit.
Every width matched the native MLX IDs and all 16,512 BF16 logit rows,
including one continuation per request. Timings cover decode, excluding
prefill and model loading. The last column counts tracked Metal buffers.

| Engine | Active streams | Total tok/s | Tok/s per active stream | Peak GiB |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 1 | 268.5 | 268.5 | 29.37 |
| Baseline | 32 | 907.7 | 28.4 | 33.48 |
| Candidate | 32 | 1,216.8 | 38.0 | 33.50 |
| Candidate | 64 | 1,418.4 | 22.2 | 37.81 |
| Candidate | 128 | 1,570.7 | 12.3 | 46.25 |

At 32 streams, the new kernels delivered 1.34× the baseline throughput.
At 128 streams, each client received about one token every 81 ms while
the whole batch was active. The automatic limit remains eight.

The same 128 clients started together on localhost using streaming
chat completions, an 8,192-token context and a 144-connection limit.
Timing includes prefill, queueing and receiving the responses. TTFT
measures time to the first nonempty content. Each entry is the median
of three bursts. The text and both usage counts matched native MLX.

| Engine and cap | HTTP tok/s | TTFT p50 | TTFT p95 | Completion p50 | Completion p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 32 | 664.9 | 10.08 s | 20.32 s | 16.07 s | 24.58 s |
| Candidate 32 | 803.9 | 8.54 s | 17.02 s | 13.24 s | 20.32 s |
| Candidate 128 | 969.1 | 3.81 s | 8.79 s | 15.83 s | 16.89 s |

Compared with the baseline, the 128-stream cap shortened the queue.
The median time from first content to completion grew from 5.85 s
to 12.16 s. Use a lower cap for interactive workloads.

A separate comparison alternated builds for three rounds on synthetic
prompts. The paired throughput ratio for 32 streams was 1.38× at 128
rows and 1.34× at 2,048 rows. The 128-row single-prompt prefill ratio
was 0.9485×, below the 0.98× regression threshold.
A separate 128-row check with eight alternating pairs and 31 samples
per build per pair measured a prefill ratio of 0.9996×. The original
three-round comparison still failed its regression check.

### Short prompt groups and recurrent memory

On the same Studio, `cd9de24` grouped 80 of the 128 prompts in fixture
order. The other 48 ran individually. Three runs after a full MLX audit
measured 1,631.8, 1,604.7 and 1,622.3 output tokens/s during decode.
Including allocation and prefill, the median was 1,097.1 tokens/s.
At this width, throughput is the sum over all clients. Each stream
received 12.7 tokens/s during steady decode.

The HTTP rows below use three new bursts per build with the same
8,192-token context and 144-connection limit. All 768 replies matched the
MLX text and both usage counts. The earlier decode measurement is from
the identical engine at `73cd83b`. Peak memory counts Metal buffers in
the fixed-width benchmark.

| 128 active streams | Before (`a2f6495`) | After (`cd9de24`) |
| --- | ---: | ---: |
| Decode tok/s | 1,570.7 | 1,622.3 |
| Peak GiB | 46.25 | 38.74 |
| HTTP tok/s | 960.1 | 1,025.7 |
| TTFT p50 | 4.08 s | 3.48 s |
| TTFT p95 | 8.91 s | 7.69 s |
| Completion p50 | 16.16 s | 15.07 s |
| Completion p95 | 17.05 s | 15.95 s |

**Full 8K contexts still create memory pressure.** In a separate test
each of 128 prompts used 8,064 input tokens and generated 128 tokens.
All 16,384 IDs and 16,512 logit rows matched native MLX. One timed pass
after the audit gave the following results. The setup column includes
prefill for the entire set. Pageouts and swapouts count system-wide
changes over both the audit and timed pass.

| Build | Width | Setup | Decode tok/s | Peak GiB | Pageouts | Swapouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `44f1517` | 128 | 99.79 s | 1,364.3 | 68.97 | 414 | 0 |
| `f9b6322` | 64 | 97.67 s | 1,285.2 | 49.14 | 5 | 0 |
| `cd9de24` | 128 | 98.70 s | 1,319.9 | 61.52 | 149 | 0 |

All three failed the zero-paging check. At width 128 the new build used
7.45 GiB less peak memory but decoded 3.3% more slowly in this trial.
For long prompts, start at the default width of eight and measure
pressure on the intended host before raising the limit.

### Reusing temporary buffers on the server

The single-stream benchmark above allocates fresh prefill scratch for
each sample. The server keeps up to 256 MiB on the GPU lookup path and
releases it if admission needs the space. Scratch is separate from the
prompt cache. Reusing it saves allocations even for unrelated prompts.

In a separate run on `6c6ebdd`, an instrumented server alternated cold
and reused buffers in the same process. Each reused call followed one
untimed request to fill the pool. Both timed paths released the buffers
at the end of the request. At each length we discarded one warmup set
and took the median of 16 calls per path. Each request generated one
token and had zero cached prompt tokens. All 360 calls, including
warmups and setup calls, matched their repeats.

| Prompt tokens | Cold HTTP time (ms) | Reused HTTP time (ms) |
| ---: | ---: | ---: |
| 41 | 33.21 | 32.64 |
| 137 | 40.28 | 39.58 |
| 521 | 77.30 | 75.77 |
| 2,041 | 192.89 | 187.57 |
| 2,089 | 220.30 | 214.95 |
| 4,141 | 412.28 | 406.67 |

### Requests for one token

If a request arrives at an idle worker with a one-token limit, it can
decode in place. There is no next command to submit ahead, so it saves
one rolling state. A one-token request joining an active stream can
still decode in the next batch.

An instrumented build based on `61a69fe` alternated the two paths with
a one-token cache budget, too small to hold a snapshot. At each length
the test used five prompts and eight requests per prompt, including
JSON and SSE responses. The first prompt warmed up both paths.
All 280 responses matched their repeats, including usage and streamed
chunks. These are median HTTP times for 16 timed completions per path
at each length.

| Prompt tokens | With a second state (ms) | In place (ms) |
| ---: | ---: | ---: |
| 41 | 32.46 | 30.74 |
| 73 | 41.91 | 40.03 |
| 137 | 39.71 | 38.00 |
| 521 | 76.11 | 73.81 |
| 2,041 | 186.69 | 184.62 |
| 2,089 | 211.44 | 209.30 |
| 4,141 | 402.25 | 400.43 |

### A new prompt joining a stream

One or four active streams generated 96 tokens each from short
programming prompts. After ten events on each connection, a new request
sent a cold prompt and asked for one token. The table shows the longest
SSE gap across the active streams during that request and the full HTTP
time of the joining request. Values are medians of three trials.

| Active streams | New prompt tokens | Longest gap before (ms) | Longest gap after (ms) | Joining request before (ms) | Joining request after (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,095 | 212 | 40 | 256 | 273 |
| 4 | 2,095 | 210 | 43 | 265 | 303 |
| 1 | 8,239 | 240 | 44 | 903 | 970 |
| 4 | 8,239 | 252 | 54 | 926 | 1,054 |

The control admitted prompts a full chunk at a time on `e1dc499`. The
candidate used the schedule in `fdeca90`. Interleaving preserves the
prefill chunk size and gives existing streams GPU time during admission.
This increases first-token latency for the joining request. All 24
pairs of joining responses matched, and every active stream reproduced
its isolated response.

## Earlier prefill measurements

### Native builds

Both revisions below use `applegpu_g17d` and pipelined decode. The
benchmark with the full prompt check ran against each revision's model
and shaders. The first and final logits digests matched between builds
at each length.

| Prefill tokens | `635f888` median (ms) | `7d7ee24` median (ms) | `635f888` temporary MiB | `7d7ee24` temporary MiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9.0 | 8.1 | 0.6 | 0.2 |
| 128 | 43.7 | 33.4 | 141.5 | 25.5 |
| 2,048 | 262.9 | 190.3 | 1,505.8 | 283.0 |
| 4,096 | 529.1 | 390.2 | 1,533.8 | 283.0 |

### Submitting prefill in layer groups

In a separate run with seven timed samples, submitting every four layers
cut median prefill from 8.13 to 6.37 ms at one row, 33.18 to 31.10 ms at
128 rows and 188.92 to 184.53 ms at 2,048 rows. The control was
`fdb5fd6`. Peak temporary bytes and the first and final logits digests
matched at all six lengths tested (1, 16, 128, 512, 2,048 and 4,096).

### Original compatibility build

The original build was `67cbb6d` with the benchmark target and the thread
address-space qualifiers needed to compile `mlx_gemm.metal` on this Xcode.
It used `MLX_METAL_GPU_ARCH=air64_v27` as a compatibility override.

| Prefill tokens | Original median (ms) | Native median (ms) | Speedup | Native tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 18.2 | 10.8 | 1.69× | 186 |
| 16 | 31.8 | 16.8 | 1.90× | 954 |
| 32 | 44.9 | 23.8 | 1.88× | 1,343 |
| 64 | 60.0 | 33.7 | 1.78× | 1,900 |
| 127 | 109.5 | 51.9 | 2.11× | 2,445 |
| 128 | 93.0 | 32.3 | 2.88× | 3,961 |
| 512 | 246.2 | 69.3 | 3.55× | 7,392 |
| 1,024 | 451.9 | 106.3 | 4.25× | 9,635 |
| 2,048 | 845.0 | 187.8 | 4.50× | 10,904 |
| 4,096 | 1,720.8 | 384.6 | 4.47× | 10,649 |
| 8,192 | 3,509.9 | 785.3 | 4.47× | 10,431 |
| 16,384 | 7,175.9 | 1,599.7 | 4.49× | 10,242 |

For the source file above, the tokenizer produced 3,834 tokens. Processing
the first 3,833 took 1,645.4 ms originally and 368.5 ms with native kernels
(4.47×). At 2,048 synthetic tokens, peak temporary buffers dropped from
1,007 MiB to 283 MiB. This excludes the weights, sequence state and driver
overhead.

**GPU load matters.** In a separate three-sample run with other GPU work
active, the original and native builds took 891.5 and 655.9 ms at 2,048
tokens, then 8,548.5 and 2,592.7 ms at 8,192. Background demand varied
between samples. Use the range printed by `bench` to spot contention, and
compare builds with the GPU otherwise idle.

To isolate native dispatch from improvements shared by both paths, run
the current build with the compatibility override.

```sh
MLX_METAL_GPU_ARCH=air64_v27 ./scripts/run-qwen4 bench 5 128 512 2048 4096 8192
```

In this earlier comparison the override took 642.9 ms at 2,048 tokens and
2,671.6 ms at 8,192 tokens. Native dispatch was 3.42× and 3.40× faster,
respectively. A 100× improvement over the original 2,048-token measurement
would require 8.45 ms. These runs reached 187.8 ms.

## Implementation

- Decode uses the one-token reduction order for every batch width. Paired
  four-bit projections share input loads. Hyper-connection gates, expert
  activations, Gated DeltaNet and attention keep the intermediate BF16
  rounding points, including the multiply before adding a residual.
- On M5 Ultra, independent streams reuse the verifier's exact dense
  projections. Each 32-row tile retains the vector repair path for dots
  that can round differently on the Neural Accelerators. Above 32 rows,
  the router groups up to four requests for the same expert in a job.
  It scatters each result to its original slot before summing in the
  original top-eight order. The order of jobs cannot affect a logit.
- When the working set permits, the M5 Ultra keeps 29.11 GiB of weights
  on the GPU. Prompt chunks upload their token IDs and two predecessors.
  During decode, one command writes the token and its history for the
  next command to read. If there is insufficient room for the tables,
  context and scratch, CPU lookup uses 18.12 GiB of GPU weights.
- Two scratch pools and separate token, logit and convolution buffers let
  one command run ahead. Resumable streams also keep two versions of the
  Gated DeltaNet matrices. A worker configured above 32 streams updates
  those matrices in place for requests that discard their state at the end.
  This saves 60 MiB per such request. Each GPU thread owns a disjoint
  slice and consecutive commands use the same tracked buffers in order.
  The worker drains any queued successor on a stop or disconnect. A
  stream with a parked disk checkpoint always keeps both versions.
  Startup still reserves room for every slot to take that path.
- With GPU lookup, the default worker admits one prompt at a time and
  decodes up to eight streams together. A wide worker can also prefill
  groups of short prompts. During long prompts, decode runs between
  groups of four prefill layers and while copying the prefix cache.
  Each request owns its rolling state, KV cache, stops and response.
- Existing barriers also let Gated DeltaNet reuse its projection and
  convolution buffers, and PLE reuse its key and query buffers. Across
  the paired builds, temporary Metal storage fell from 283.0 to 224.7 MiB
  at 2,048 rows and from 283.0 to 250.7 MiB at 8,000 rows.
- The `applegpu_g17d` route uses Neural Accelerators (NAX) for four-bit
  projections, the MoE router, expert products, dense attention and sparse
  attention. Short inputs use shape-specific matrix-vector kernels.
  At 128 rows, the eight selected experts per token give an average of
  four slots per expert. MLX switches to grouped matrix products there,
  which explains the performance change from 127 to 128 rows.
- The GPU counts and groups expert assignments in parallel. For grouped
  products, a tile reads token rows directly, computes gate and up
  projections together, and applies SwiGLU after rounding both to BF16.
- On M5 Ultra each chunk uses one command buffer per group of three GDN
  layers and one attention layer. The CPU can encode subsequent groups
  while the GPU runs the first. The groups share a scratch pool and
  immutable scalar bindings. Each chunk waits for all groups before the
  next chunk or a snapshot. The next block applies its incoming residual
  while normalizing the hidden state.
- Sparse attention selects blocks in batches of queries. Each batch uses
  at most 64 MiB of score storage, which fits the largest temporary buffer
  already used by the experts. At 65,407 benchmark rows this reduced peak
  temporary storage from 1,723 to 283 MiB. The server defaults to
  131,072 tokens including output and supports
  [up to 1,048,576](qwen4-long-context.md). It reserves room for the
  full batch before [sizing the prefix cache](qwen4-prefix-cache.md#memory-budget).
- The indexer retains one rotated search key per complete four-token
  block. Its raw and pooled working windows are bounded at 4,096 rows.
  The last prefill layer writes KV and the indexer caches and stops
  there. Its attention output and expert output have no later consumer.
  The final prompt token still takes the full decode path.

The NAX headers under `shaders/mlx` come from
[MLX v0.32.5](https://github.com/ml-explore/mlx/tree/v0.32.5/mlx/backend/metal/kernels).
The staged kernel in `quantized_nax.h` supports per-expert row counts,
indexed inputs, bounded output stores and a paired projection epilogue.
Sparse attention follows
[mlx-lm 9e1accb](https://github.com/ml-explore/mlx-lm/blob/9e1accb/mlx_lm/kernels/sparse_attention.py).
See [the MLX license](../shaders/LICENSE-MLX).

## Check numerical parity

Use Zig 0.16.0 and full Xcode for the direct Zig commands. If the launcher
installed Zig, add `$HOME/.cache/peregrine/zig-aarch64-macos-0.16.0` to the
front of `PATH`. If the standalone Command Line Tools are selected, run
`export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` first.

For the M5 Ultra release check, use the existing `release-m5u.json` and
`long2-m5u.json` generated on the target GPU. Point `GOLDENS` at their
directory and `PEREGRINE_QWEN4_DIR` at the pinned checkpoint. The first
build runs regular CI checks. The native builds should pass all tests and
print a match for all three release cases and all six long cases, including
the long prompt restores. Check that the log reports GPU lookup. With resident tables,
the test also changes batch membership and compares every accepted logit,
the PLE history and a snapshot of each stream against independent steps
using CPU lookup. It mixes shared and separate recurrent matrices and
continues through an EOS after the last batch. The server test rejects an
invalid prompt in a group, checks queue order and allocation cleanup, then
admits two groups of four and two with a decode in flight. All six replies
must match isolated execution.

```sh
unset MLX_METAL_GPU_ARCH PEREGRINE_QWEN4_CPU_LOOKUP
unset PEREGRINE_QWEN4_DIR PEREGRINE_QWEN4_PARITY
zig build ci --summary all
export PEREGRINE_QWEN4_DIR=/path/to/Qwen4-35B-A3B-4bit-text
GOLDENS=/path/to/native-goldens
PEREGRINE_QWEN4_PARITY="$GOLDENS/release-m5u.json" zig build ci -Doptimize=ReleaseFast --summary all &&
  PEREGRINE_QWEN4_PARITY="$GOLDENS/long2-m5u.json" zig build test -Doptimize=ReleaseFast --summary all
```

Repeat the two native checks with `PEREGRINE_QWEN4_CPU_LOOKUP=1` to
verify the fallback on the same GPU. This keeps native prefill and uses
one stream at a time.

### Generate additional cases

Use Python with MLX 0.32.5, mlx-lm at `9e1accb`, NumPy and tokenizers on
the target Mac.

```sh
unset MLX_METAL_GPU_ARCH
export PEREGRINE_QWEN4_DIR=/path/to/Qwen4-35B-A3B-4bit-text
export PEREGRINE_QWEN4_PARITY="$(mktemp)"
python3 -I src/model/qwen4/testdata/qwen4_golden.py \
  "$PEREGRINE_QWEN4_DIR" 0 1 4 5 16 17 127 128 511 512 2048 2049 8192 32760 \
  --prompt-file src/model/qwen4/inventory.zig > "$PEREGRINE_QWEN4_PARITY" &&
  zig build ci -Doptimize=ReleaseFast
```

The model test checks greedy token IDs and the digest of all logits at
each tested step, including continuation from snapshots at 2,048-token
boundaries. With GPU lookup it also checks mixed batches against the
MLX digests and compares the full persistent state after a queued stop,
a consumer error and resumption at several attention transitions.
Generate the reference and run the tests with the same GPU
override. The native and compatibility paths can round reductions
differently. The example uses ASCII source, where Peregrine's tokenizer
and the checkpoint tokenizer agree. Non-ASCII pre-tokenization can
differ. The JSON contains the prompt's token IDs, so keep it local.

For a supplementary long-context check, use a separate temporary file.
At position 8,195 the single-stream selector sees 2,049 complete blocks
and switches from ranking to sorting. Starting at 8,192 crosses this
transition during decode. The 8,200-row case starts on the sort path.
The last two cases also exercise scoring beyond 4,096 complete blocks.

```sh
unset MLX_METAL_GPU_ARCH PEREGRINE_QWEN4_CPU_LOOKUP
long_cases="$(mktemp)"
python3 -I src/model/qwen4/testdata/qwen4_golden.py \
  "$PEREGRINE_QWEN4_DIR" 1023 2049 8192 8200 16400 32000 \
  --steps 32 > "$long_cases" &&
  PEREGRINE_QWEN4_PARITY="$long_cases" zig build test -Doptimize=ReleaseFast
```
