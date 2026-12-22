# Qwen4 prefix caching

`peregrine serve` and `scripts/run-qwen4` default to 131,072 tokens of
context for Qwen4, including output. The server chooses the cache budget
after loading the checkpoint. The same rule applies with
`--agent-optimized`. To override it, set `--prefix-cache-tokens N` for
the whole server. A positive value below 2,048 disables caching.

The startup summary shows the cache budget. Use `--verbose` for memory reservations.
Check `usage.prompt_tokens_details.cached_tokens` for the number of
restored prompt tokens. Set `stream_options.include_usage` for streaming
requests. Snapshots live in the server process and disappear on restart.

## Memory budget

Start with Metal's recommended working set. Subtract live GPU allocations,
including the target's resident lookup tables. Reserve KV for the full
context and two copies of rolling state per stream. Allow 512 MiB for
prefill and at least 256 MiB for decode scratch across the worker.
For wide batches the decode allowance grows with stream count and
context to cover both alternating pools, including two-pass attention
and sparse scores. With SSD caching, also reserve
the exact disk keys and a boundary copy of the rolling state and IDs
for each stream.

The automatic batch limit starts at eight streams and shrinks to fit.
Use `--qwen4-max-batch` for a fixed GPU limit. In either case
`--max-active-connections` caps the number of streams and CPU lookup
stays serial. The server rejects combinations that cannot fit before
opening a socket.

A snapshot holds 61.546875 MiB of recurrent state plus 20.625 KiB per
token. The cache also stores the exact token IDs. Each 2,048-token block
costs 41.25 MiB of KV and packed block keys, plus 8 KiB of IDs. Charge
the recurrent state once per snapshot, rounded up for allocator pages
and metadata.

The server normally sets aside half the spare bytes for the automatic
cache when choosing the batch width. It then reserves space for
[DFlash2](qwen4-speculation.md), including the verifier and draft
scratch, and for the System One caches.

If the cache cannot cover a full prompt, it can grow into the remaining
space after leaving one recurrent copy free. Check
`settings.prefix_cache_tokens` in `/status` for the token budget across
all snapshots. Several short snapshots can reach the byte limit sooner
because each needs its own recurrent state. The worker checks both
limits before copying, including any staged header and retained sessions.

An explicit `--prefix-cache-tokens` must fit even if every 2,048 tokens
form a separate snapshot. Setting it to the automatic ceiling can
therefore reduce the automatic batch width or fail with a fixed width.
Leave it unset for automatic sizing.

See [long-context measurements](qwen4-long-context.md) for the Studio's
batch and cache budgets. The replay below used the previous 65,536-token
default in `06b1f1d`, which used 25 KiB per token and budgeted for
separate single-block entries.
On a 96 GiB M5 Ultra, inference reserved 43.33 GiB of Metal's 77.76 GiB
for eight streams and GPU lookup. Half the 315 remaining blocks gave
321,536 tokens. With DFlash2 loaded the budget was 315,392 tokens.

To check the full batch, we sent a 64,576-token prompt with a 960-token
output limit, then repeated it on eight concurrent connections. All
eight restored 63,488 tokens and matched the cold response through
token 960. Their streams overlapped for 6.80 s. The process peaked at
44.84 GiB including the shared snapshot. This tests eight full KV
allocations with one cached prompt.

## Reuse across turns

1. Restore the longest exact token prefix that leaves at least one token
   for decode. The drafter sees the newly computed suffix at its original
   positions.
2. Pick the largest complete 2,048-token boundary that fits. A lone
   request can use the entire budget. When another conversation joins,
   cap its first snapshot at a quarter of the budget or one block
   beyond the matched header, whichever is larger. If the header and
   a longer snapshot cannot fit together, replace the header on growth.
3. Replace the previous private snapshot on growth. Protect up to three
   peers used in the previous three turns, counting their tokens and
   bytes. Reclaim older entries in least-recently-used order. A reasoning
   recovery counts as part of the original turn. Repeated hits on one
   header therefore cannot protect an idle conversation indefinitely.
   On a miss, leave at least the oldest entry eligible for eviction so
   a full cache can admit new work.
4. For long system messages and tool definitions, consider a second
   snapshot at the last complete boundary before the first non-system
   turn. Save it if it fits alongside the private snapshot and the
   budget can hold that header plus four such private snapshots. Role
   markers guide placement only. Every lookup compares the actual IDs.

With RAM caching alone, extending a private checkpoint keeps its existing
KV rows in place. Only the new complete chunks and the updated recurrent
state are copied. A restore reads the ranges in order. SSD-backed caches
keep the contiguous snapshot format used by the on-disk files.

The worker publishes snapshots only after prefill finishes. A disconnect
during prefill cannot publish a partial prompt. While copying, the worker
can advance other streams between KV heads roughly every 32 MiB.
Snapshot boundaries preserve prefill chunking and floating-point reductions.

The three-peer rule protects recent entries in a shared cache. It gives
no per-client reservation. If the budget can hold only one snapshot, a
new prompt can still evict the previous one.

### Consecutive turns on a DFlash2 server

With automatic RAM sizing and no SSD tier, an idle server can keep the
most recent stream's KV buffers at a complete 2,048-token boundary.
With three or more slots available it can retain a second session. It
chooses the longest exact token prefix with room for the new reply.
When a session outgrows its allocation and there is room for a larger
slot, the GPU copies the matching rows directly. Otherwise the worker
releases that slot first. A third session displaces the least recently
used slot.

These buffers use the existing batch reservation. Each key costs at
most four bytes per context token. The second key fits in the peer's
unused rolling allocation. The worker reclaims parked slots before
overlapping admissions, short prompts and System One requests.

With at least four slots free, the server can also retain the final
partial chunk of a prompt. A repeat can reuse all but the last input
token. For an extension, the M5 Ultra can resume after 1,025 to 2,046
rows of that chunk if at least two rows remain to compute. The smaller
projection dimensions must preserve every reduction used by cold
prefill. A mismatch falls back to a complete chunk. These temporary
copies cost up to 102 MiB per session for recurrent state, index keys,
token IDs and draft features, within the idle batch reservation. They
never enter the shared RAM cache or the SSD tier.

A forced continuation re-prefills the accepted thought. If RAM covers
the original prompt, that prefill can extend the idle checkpoint into
the thought. Dropped reasoning, a collapsed tool history and retries of
unclosed thoughts cannot extend it. Ordinary decode never produces a
prefix checkpoint. Reusing a deeper idle state can skip copying it into
RAM when the copy would evict another session. The saved work appears
in `reuse_tokens` on the next request.

Run `scripts/check-apis --port PORT --draft-reuse` against a fresh
Qwen4 DFlash2 server with automatic RAM sizing, no SSD tier, at least
8K context and a 750-token or larger output limit.

## Optional SSD tier

```sh
mkdir -p "$HOME/.cache/peregrine/prefixes"
./scripts/run-qwen4 --max-total-tokens 262144 --prefix-cache-tokens 24576 \
    --prefix-cache-dir "$HOME/.cache/peregrine/prefixes" --prefix-cache-disk-gib 32
```

The directory must exist and be writable. Without `--prefix-cache-dir`
the server does no SSD caching. A token budget below 2,048 disables
both tiers. On a hit, `cached_tokens` includes tokens restored from
either tier. The log gives the length, byte count and elapsed time for
each SSD eviction or restore.

* A new or growing prompt stays in memory. Write a host snapshot only
  when evicting it to make room. Skip superseded turns and identical
  snapshots already on disk.
* When the last reusable boundary exceeds a session's share of RAM,
  keep its usual host snapshot. If the SSD quota allows a deeper
  checkpoint, save the rolling state at the largest eligible 2,048-token
  boundary. KV below it stays unchanged. After decode finishes, rewind
  to that checkpoint and keep the sequence in its idle inference slot.
* Use a matching idle slot directly. Unrelated work takes a free slot
  first. Spill the oldest idle checkpoint only when every reserved slot
  is active or parked. A matching sequence that outgrows its allocation
  also goes through disk before moving into a larger slot.
* Keep the original checkpoint until its write or the new prefill
  finishes. If the requesting client disconnects, stop the write or
  wait for submitted GPU work and rewind to the original checkpoint.
  Discard the sequence if any GPU command fails.
* Choose the longest exact token match. Read directly into a fresh
  sequence in chunks of up to 8 MiB. Check the entire payload before
  use. Drop a failed or corrupt read and start from the best RAM copy
  or a cold prefill. A failed write publishes no partial file. Older
  files removed to make room within the byte quota are already gone.
* Files have mode 0600 and are unlinked before writing any prompt
  data. The worker holds the open handles, exact IDs, PLE history and
  checksums in memory. It evicts least recently used files to stay
  within the quota (32 GiB by default) and 64 entries. A pending
  restore takes priority over an eviction that would erase it. Closing the
  server releases all files. The tier does not persist across restarts.

## Studio replay at 65,536 tokens

On a 96 GiB M5 Ultra running macOS 27.2, compare `0daf733` with
`06b1f1d`. Both servers ran ReleaseFast with native kernels, GPU lookup,
`--agent-optimized`, 65,536 tokens of context and eight decode slots.
Each run used a fresh process with one warm-up request. The main replay
used ordinary greedy decode. DFlash2 was checked separately.

Four code review sessions shared 4,564 initial system and tool tokens.
Each grew from roughly 8k to 64k over 15 turns. The captured histories
include model-generated replies, tool calls and repository excerpts.
The two- and three-agent runs replayed subsets of the same request bodies.
Clients started 20 ms apart in rotating order and all finished a turn
before starting the next.

TTFT includes queueing and runs to the first visible text or tool call
in the stream. Each row below counts every request, including first
turns. The p95 uses nearest rank. Memory is the server process's lifetime
peak physical footprint reported by macOS.

| Agents | Server | Hits | Prefill tokens saved | TTFT p50 | TTFT p95 | Peak GiB |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 2 | Original | 15/30 | 307,200 | 3.71 s | 10.70 s | 33.73 |
| 2 | Revised | 29/30 | 868,352 | 1.46 s | 2.58 s | 36.43 |
| 3 | Original | 13/45 | 270,336 | 6.13 s | 15.73 s | 34.22 |
| 3 | Revised | 44/45 | 1,300,480 | 1.96 s | 4.18 s | 38.01 |
| 4 | Original | 11/60 | 253,952 | 7.96 s | 19.63 s | 33.78 |
| 4 | Revised | 59/60 | 1,744,896 | 2.35 s | 4.87 s | 39.59 |

The four-agent replay contained 2,054,598 prompt tokens. The revised
server reused 84.93% of them, including a hit on all 40 requests at or
above 26,625 tokens. The original server hit on ten of those requests.
It could still restore an earlier snapshot, but could no longer update
it at those lengths. Every reply matched a separate cache-disabled run.
Repeating the four-agent comparison in reverse build order gave the
same hit counts and saved tokens, with p95 of 19.43 s and 4.89 s for
the original and revised servers, respectively.

Raising the original server's budget alone to 321,536 tokens gave
51/60 hits, 9.30 s p95 and a 44.21 GiB peak.

Keeping the revised server at the old 24,576-token limit gave 56/60
hits across four agents. Each could reuse 6,144 tokens. This saved
344,064 tokens overall, but the 40 long requests reused the same
245,760 tokens in total as on the original server. Overall p95 was
20.02 s. With two agents the same limit gave 28/30 hits and saved
303,104 tokens, 4,096 fewer than the original. The larger budget lets
each agent reuse a much longer prefix.

With DFlash2 loaded, the four-agent replay gave the same hits and
saved tokens as ordinary decode. P95 fell from 19.78 s to 4.90 s.
Only the warm-up used speculation. The concurrent requests ran in
ordinary batches.

To exercise DFlash2 on every prompt, we also ran all 60 prompts
individually. Both ordinary cached decoding and cached DFlash2 matched
the cold greedy reference on 4,514 token IDs and all 4,574 BF16 logit
rows, including one extra continuation row per prompt. The DFlash2
pass ran 1,672 speculative rounds.

In eight groups of fresh sessions, the shared 4,096-token snapshot
served all 16 additional agents. Their median TTFT fell from 2.30 s
to 1.69 s. The first agent's median moved from 884 ms to 886 ms.
We repeated the test in reverse order with only the extra snapshot
toggled on the final build. All 16 peers started faster, with a median
of 1.71 s versus 2.29 s. The first agent's median rose from 875 ms to
895 ms. Over the full 60 requests, sharing saved an extra 12,288
tokens and elapsed time fell from 58.63 s to 57.90 s. P95 rose
slightly from 4.82 s to 4.89 s.

In a separate 65,536-token cache filled with eight previous projects,
protecting three recent entries allowed an active agent to reuse
45,056 tokens on a 64,380-token prompt. Limiting growth to free space
had pinned it to 12,288 tokens. Both recent 8,192-token projects and
the shared tools snapshot still hit afterward.

## Individual prompt sizes

Values are medians of three trials in milliseconds. Each pair shows
original / revised. The direct model test measures prefill alone, then
the cost to save or restore that many rows. It times snapshot copies
even where the original server skipped saving. Each HTTP trial sends a
new prompt, then repeats it immediately.

| Prompt | Cached boundary | Payload MiB | Cold prefill | Save | Restore | Cold TTFT | Repeat TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,193 | 8,192 | 261.55 | 776.6 / 768.3 | 34.2 / 29.9 | 38.6 / 18.4 | 846.2 / 826.9 | 44.4 / 39.0 |
| 16,385 | 16,384 | 461.55 | 1,579.1 / 1,563.7 | 60.0 / 54.5 | 46.6 / 36.3 | 1,706.5 / 1,679.4 | 88.5 / 76.0 |
| 26,625 | 26,624 | 711.55 | 2,595.5 / 2,569.0 | 89.9 / 80.5 | 73.2 / 69.6 | 2,668.5 / 2,770.2 | 2,667.4 / 129.1 |
| 40,961 | 40,960 | 1,061.55 | 4,034.9 / 4,003.7 | 132.3 / 122.9 | 117.3 / 87.1 | 4,134.7 / 4,278.2 | 4,142.5 / 190.9 |
| 65,504 | 63,488 | 1,611.55 | 6,565.6 / 6,500.9 | 210.5 / 187.2 | 173.6 / 139.8 | 6,708.1 / 6,907.6 | 6,707.0 / 458.3 |

The first four prompts leave exactly one token for decode after a full
chunk. The 65,504-token prompt leaves room for output at the context
limit. A hit there still needs 2,015 prefill rows after restore.
The revised server pays for a snapshot on the first long turn. In the
largest case this added about 200 ms to cold TTFT.

## Active streams during a save

A 960-token stream was decoding when a second request arrived. Clock
reads around the copy in a separate instrumented build identify the
overlapping SSE gaps. Each visible chunk held one token. Each figure
is the median of three trials. The original server needed a 131,072-token
override for the large save, which it would otherwise skip.

| Snapshot tokens | Original gap | Revised gap | Isolated gap on revised server |
| ---: | ---: | ---: | ---: |
| 24,576 | 10.64 ms | 5.64 ms | 3.83 ms |
| 63,488 | 22.07 ms | 6.46 ms | 3.84 ms |

The large save took 328 ms with another stream active, up from 224 ms.
During that copy the other stream delivered 49 tokens, up from nine.
With a 65,504-token joining prompt the entire 960-token stream took
10.40 s compared with 10.32 s with caching disabled. Its median gap
during the joining prefill itself was about 45 ms.

Repeating with a 262,144-token limit on both servers gave median
gaps of 23.43 ms and 6.40 ms during the 63,488-token save. The full
stream took 10.61 s and 10.72 s, respectively. Interleaving improves
token delivery during the copy. Total stream duration varied by more
than that difference across runs.

## Native regression

The test uses a 24,576-token budget. It submits 27,001 tokens, continues
to 29,021, then checks the hit count and every BF16 logit for 16 greedy
steps against an independent cold prefill. Run it on a native M5 Ultra
with the Qwen4 checkpoint.

```sh
PEREGRINE_QWEN4_DIR="$CKPT" zig build test -Doptimize=ReleaseFast --summary all
```

Set `PEREGRINE_QWEN4_PARITY` to a golden JSON file generated on the same
GPU to include the mlx-lm parity suite. The [Qwen4 setup guide](qwen4-serving.md#checks)
describes how to generate one.
