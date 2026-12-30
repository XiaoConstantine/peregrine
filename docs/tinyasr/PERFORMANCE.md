# TinyASR latency and CPU cost

On a 96 GiB M5 Ultra, **dictation finished in 25 ms instead of 82 ms**
after the last packet. **Short WAVs took 35 ms instead of 188 ms**.
Gains above 100× occurred only when a pause gave the recognizer time
to finish before the end marker.

December 30, 2026. All arrows compare [a5808d7](RESULTS.md) → `d66dcf5`
with identical synthetic audio, model files and final beam search.

## Dictation in real time

We played 44 synthetic utterances at their original pace with no added
pause. Each clip ran once per build, half in reverse order. All 44 finished
sooner on the new build. The client sent 100 ms packets, draining events
with a ping after each packet. Stop includes the final event and socket
close. The table gives times in milliseconds.

| Automatic language | Median | p95 |
| --- | ---: | ---: |
| First nonempty partial after `ready`, 41 pairs | 2,157 → 1,009 | 2,177 → 2,111 |
| End marker to close | 75.1 → 24.5 | 173.3 → 51.4 |
| Last audio packet to close | 81.9 → 25.2 | 173.4 → 51.5 |
| Total elapsed after `ready` minus audio duration | 84.8 → 28.5 | 173.8 → 59.9 |

Over 176.62 s of audio, total elapsed time fell from 181.02 to 178.08 s.
CPU time fell from 16.72 to 3.72 s (94.6 → 21.1 ms per second of audio).
All 44 finished within 100 ms of the last packet, up from 26. None
finished within 2 ms. Two cases had five seconds of leading silence.
Both builds took more than six seconds to show text on those.

### Two longer clips

E11 is 9.265 s of English and Z05 is 8.968 s of Mandarin. These separate
measurements show the effect of supplying a language. Medians of three
runs in milliseconds.

| Clip | First, auto | First, language supplied | Stop, auto | Stop, language supplied |
| --- | ---: | ---: | ---: | ---: |
| E11 | 2,162 → 810 | 808 → 806 | 175.7 → 50.3 | 178.1 → 50.1 |
| Z05 | 2,177 → 714 | 718 → 613 | 215.6 → 71.0 | 220.3 → 73.0 |

Sending the marker immediately behind the last packet gave 177 → 51 ms
and 214 → 73 ms from that packet to close. A 100× earlier first word
would require predicting before one packet arrived. At this cadence,
automatic detection starts at packet seven (640 ms minimum). The streaming
encoder needs 458 ms of English or 778 ms of Mandarin for its first window.
A short greedy pass can preview one word or character with at least 280 ms
of voice. Here the first automatic previews were “The” and “第”.

### When the speaker pauses

The same clips with two seconds of digital silence added to **both** builds
show the difference between the final wait and total time.

| Auto | Marker to close, ms | Last packet to close, ms | Total after ready, s |
| --- | ---: | ---: | ---: |
| E11 | 97.23 → 0.187 | 97.59 → 0.562 | 11.366 → 11.270 |
| Z05 | 251.99 → 0.257 | 252.35 → 0.594 | 11.222 → 10.973 |

**Send the marker promptly.** Without added silence the new build finished
in 9.320 and 9.047 s including playback. Sub-millisecond times are sensitive
to scheduling.

English can score an ending after 240 ms of detected quiet. Resumed speech
can invalidate the proposal. After 1.6 s of quiet with the last 0.8 s muted,
either language can prepare tokens. Reuse requires a bit-for-bit match of
the decoder's compressed PCM. The actual cut determines timestamps.

In a separate control with two seconds of low noise (uniform PCM16 from
−100 to 100), last-packet time fell from 94.9 to 0.32 ms on E11 but only
242 to 82.3 ms on Z05. Mandarin has no endpoint head and the changed samples
prevented reuse.

One run per clip sent faster than real time showed how a short marker time
can hide a slow last packet.

| Added silence | Last packet to close, median ms | Under 2 ms from last packet | Under 2 ms from marker |
| --- | ---: | ---: | ---: |
| English +100 ms | 33.14 → 15.21 | 0/16 | 10/16 |
| English +200 ms | 57.14 → 0.44 | 11/16 | 15/16 |
| English +2 s | 33.15 → 0.42 | 11/16 | 15/16 |
| Mandarin +800 ms | 92.34 → 35.29 | 0/8 | 0/8 |
| Mandarin +2 s | 116.31 → 0.44 | 7/8 | 8/8 |

## Files and sustained work

The original 26 spoken clips ran three times per build. File times include
HTTP and conversion. Overall median file time fell from 188.35 to 34.50 ms
and p95 from 321.8 to 93.1 ms. File CPU fell from 54.6 to 15.4 ms per
second of audio. Both routes received the same PCM as fast as they
accepted it. Live measurements include previews and finalization.

| WAV set | File median, ms | File p95, ms | File CPU, ms/s | Live CPU, ms/s |
| --- | ---: | ---: | ---: | ---: |
| English, 16 × 3 | 179.6 → 32.2 | 319 → 91 | 51.9 → 16.6 | 93.4 → 22.2 |
| Mandarin, 8 × 3 | 210.0 → 41.5 | 367 → 112 | 60.9 → 13.3 | 108.1 → 19.3 |
| Mixed, 2 × 3 | 224.3 → 49.9 | 253 → 62 | 51.1 → 14.5 | 95.5 → 19.4 |

Each 60 s clip repeats E11 or Z05 and stops at 960,000 samples.

| 60 s | File median, s | Live median, s | File CPU, ms/s | Live CPU, ms/s |
| --- | ---: | ---: | ---: | ---: |
| English | 1.142 → 0.691 | 5.932 → 1.154 | 19.0 → 11.5 | 96.8 → 17.2 |
| Mandarin | 1.379 → 0.720 | 6.666 → 1.106 | 23.1 → 12.0 | 111.0 → 16.5 |

With the language supplied, 60 s files took 924.6 → 560.6 ms in English
and 1,159.1 → 599.5 ms in Mandarin. That is 107× and 100× real time, or
**1.65× and 1.93× faster** than the same hinted inputs on the original.
These are two runs per build. The two Mandarin times were 596.4 and 602.6 ms.

A 100× CPU reduction would allow 0.97–1.11 ms/s live. Recognizing the
same audio by file still takes about 12 ms/s without previews.

## Memory and reliability

Reusing the helper trades idle memory for speed. The unchanged parent
limit is 512 MiB per worker.

| Measure | Original | New |
| --- | ---: | ---: |
| Fixture startup including model check, median of 12 | 206.7 ms | 199.0 ms |
| Worker footprint just after startup | 0 | 218 MiB |
| Peak during matched E11, Z05 and 60 s sequence | 281 MiB | 357 MiB |
| Worker after E11 and Z05, 30 s idle | 0 | 280 MiB |
| Worker after 61 s idle | 0 | 0 |
| CPU consumed during 64 s idle | 0 ms | 0.03 ms |
| First Z05 file after expiry, single run | 362 ms | 223 ms |

A shuffled run of 138 requests through the same worker peaked at 338 MiB.
Requesting allocator pressure relief after each reply in an earlier trial
saved less than 1 MiB, so we left it out. The 60 s timer reaps the entire
process. The worker drops audio and decoder objects before acknowledging
each request. Freed heap pages can remain allocated until exit.

The fault checks covered malformed and over-limit clips, busy and
disconnected clients, a killed worker and missing, corrupt or symlinked
model files. A helper blocked for the full deadline returned 503
after 90.010 s and was reaped. The next request succeeded in 139 ms.
No request fell back to Apple.

## Profiling and tradeoffs

Original per-clip helper costs, median of three instrumented runs in ms.
Voice activity detection (VAD) overlaps language selection and recognition.

| Original | Start/exit | Read | SHA-256 | Parse/unpack | Language | VAD | Recognition | WAV codec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E01 | 6.5 | 4.2 | 13.8 | 76.1 | 9.9 | 3.4 | 51.1 | 10.7 |
| Z01 | 5.5 | 5.4 | 17.2 | 86.6 | 11.9 | 4.1 | 75.0 | 10.6 |

The new startup check took 187.7 ms inside the worker. Reads took 9.0 ms
and SHA-256 took 30.2 ms. Warm requests skipped reading, hashing and
parsing unchanged model files.

| Warm file | Worker, ms | Language, ms | Recognition, ms | Of which beam search, ms |
| --- | ---: | ---: | ---: | ---: |
| E01 | 29.0 | 7.1 | 21.9 | 2.0 |
| Z01 | 41.8 | 8.2 | 33.5 | 12.9 |
| English 60 s | 685.7 | 137.9 | 548.0 | 43.7 |
| Mandarin 60 s | 718.2 | 136.2 | 581.8 | 206.0 |

A 100× short-file improvement would require 1.9 ms for everything.
Even language identification alone exceeded that. For live E11 and
Z05, the final full-context encoder and search still need the last
samples. Without a pause, the instrumented worker spent 47.9 and 72.6 ms
finishing. The causal preview uses a different attention mask, so reusing
its attention output would change what the final decoder sees.

- The worker keeps verified weights. It hashes the same bytes it parses
  and discards the bank on file identity, size or change-time differences.
  Canonical mono PCM16LE WAV at 16 kHz skips the external codec.
- Each recording starts fresh. Language selection and segmentation share
  VAD scores. Small groups share a matrix pass while the recurrent state
  advances one step at a time. Streaming previews replace full decodes that took
  470 and 603 ms on E11 and Z05. The file decoder handles confirmed pieces.
- Arm’s Scalable Matrix Extension (SME) accelerates integer dot products
  and float projections, preserving scale groups, accumulation order and
  bias. Unsupported shapes and platforms use the original kernels.
- Within one recording, the file encoder reuses convolution rows only
  where the input samples and their neighborhoods match bit for bit.
  It recomputes changed boundaries and all full-context attention.
- For short English endings, scoring and beam search can overlap. This
  costs extra CPU if the beam supplies punctuation. Mandarin skips the
  unused scoring pass.

**Rejected trials.** Native compiler tuning and forced i8mm did not help.
Always using two threads nearly doubled 60 s English live CPU from 19.1
to 36.9 ms/s at the same 1.273 s elapsed. The best of nine additional
matrix variants improved the microbenchmark by under 1% over the repeated
control. A vector activation experiment made file and live times 13–15%
worse. Skipping unlikely vocabulary blocks in Mandarin did little for live
time. We rejected speculative whole sentences due to false words.

## Recognition checks

- All 26 original spoken clips and 18 held-out clips matched the old
  final text and language, by file and live. The two 60 s cases matched
  too. The new examples included five seconds of leading silence,
  synthetic noise at 9 dB SNR, abrupt cuts and changes of speaker.
  Silence returned `no_speech`.
- Original errors stayed at 4/176 English words, 0/115 Mandarin characters
  and 3/65 mixed characters. The new clips scored 3/107, 1/100 and 14/126
  on the same normalization. Held-out file medians fell from 200 to 40 ms
  (8 English), 223 to 54 ms (6 Mandarin) and 244 to 59 ms (4 mixed).
- Code-switching remains unreliable. On a new synthesized recording of
  “请把这个 pull request 合并到 main 分支，然后重启 server。” both builds
  returned “请把这个 to request 合并到 min 分之，然后重启 server。”
- Across the 44 spoken clips, 41 → 43 showed a nonempty preview before
  the marker. The first preview started with the final first word or
  character on 40 clips in each build. One provisional “Stop” became
  “Start” on completion. Only act on `done`. Live language selection
  happens earlier, so a different onset or packet size may affect it.

Additional checks on the new build covered 96 interrupted or resumed
dictations with a language hint and 132 with automatic selection. Each
matched the file transcript. All 208 digital pause variants and eight
background-noise variants matched the corresponding old transcript.
Packets of 320, 3,169 and 8,000 samples gave the same text and language
on all 44 clips. The shuffled run matched the one-shot transcripts.
MP3, stereo, extra WAV chunks, Traditional Chinese and four-clip Chat
requests matched the original text or rendered prompt hashes.

Separately, we stressed the internal 20 s cut with 40 clips of 19.96–60 s.
Both file builds and the new live path agreed on 30 transcripts and ten
`no_speech` rejections. All ten rejections looped the middle of the same
English sentence. The live recognizer showed provisional text on those
inputs before returning an error. All 20 varied-sentence controls succeeded.

The matrix check compared 135 quantized and 72 floating-point cases against
stock TinyASR, including partial panels, fallback paths and sentinel columns.
It also checked 16 entire encoder results plus the VAD scores and state.

In a separate instrumented build, we ran the optimized and original
operations side by side on the actual activations for all 44 clips and
both 60 s cases, by file and live. All 6.69 billion scalar comparisons
matched bit for bit across accelerated matrix outputs, voice scores and
state, and the outputs of tiled or reused encoder passes. This check ran
separately from the timings.

A build without SME and a build with the feature check forced off each
matched all 58 original, silence and long file/live results. On this Mac
the portable build took 44 and 57 ms per short file (medians, one run
per clip). Older Macs have not been tested.

CPU CI passed 91/91 steps (430 tests passed, 71 skipped) with the basic
build and 94/94 (431 passed, 70 skipped) with speech and vision enabled.
The long integration check below also passed. Metal tests were off.

## Reproduce the real-time cases

After [speech setup](../glimmer.md#speech-input), use a Mac with the
Samantha and Tingting voices installed. This CPU-only ReleaseSafe check
binds a temporary loopback port.

```sh
zig build check-dictation -Dspeech=true -Dmetal-tests=false -- --long --tiles --timings
```

The optional timings print JSON with audio and transcript hashes. Compare
matching WAVs. System voices can change between macOS builds. To compare
an earlier fixture, run the new `scripts/check-tinyasr PATH_TO_FIXTURE --timings`
with its own helper and worker installed.

The main latency and throughput runs used two ReleaseFast fixtures
serially in A/B/B/A/A/B order with the Mac's normal servers running.
One-minute load averages at launch ranged from 3.27 to 7.56. Each set
started at readiness. File p95 uses nearest rank. Darwin user
and system time include the fixture and its workers, excluding the
driving client. Footprint was sampled every 4 ms in a separate pass.
Microphone quality, energy, concurrent GPU decode and Glimmer answers
were outside these tests.
