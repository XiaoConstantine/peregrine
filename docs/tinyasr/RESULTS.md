# TinyASR dictation checks

This is the **original baseline** at `a5808d7`. See
[current performance and checks](PERFORMANCE.md) for worker reuse,
incremental recognition, word timing and memory use in the current build.

December 30, 2026 on a 96 GiB M5 Ultra, based on `efb4c54`. The test fixture
bound an ephemeral loopback port. It used the production speech helpers,
HTTP transport, audio parser and Glimmer prompt renderer with a minimal
template. It compared prompt bytes by SHA-256. No Glimmer weights, GPU
inference, user recordings or traffic to the running server were involved.
Generated answers, actual model token counts and the effect on concurrent
GPU decode remain unmeasured.

**Recommendation.** Enable speech with [the new setup command](../glimmer.md#speech-input).
The old `--glimmer-speech en-US` launch now gets TinyASR automatic English or
Chinese. Add `--glimmer-speech-engine apple` to retain Apple's installed US
English recognizer. Give a language hint for faster live partials. Check
names and commands before acting on them, especially when switching
languages.

## Accuracy and latency

One word separated the two English scores. Apple returned the median clip
about 50 ms sooner and recognized the product name. TinyASR correctly heard
the noisy backup instruction Apple got wrong. With only 176 synthetic words
this does not establish which engine will work better for a person's speech.
These clips lack real room acoustics, overlapping speakers, conversational
hesitations and microphone errors.

| Input and engine | Clips | Scored errors | Median file time | p95 file time |
| --- | ---: | ---: | ---: | ---: |
| English, TinyASR auto | 16 | 4/176 words (2.27%) | 172 ms | 310 ms |
| Same English, Apple en-US | 16 | 3/176 words (1.70%) | 122 ms | 194 ms |
| Mandarin, TinyASR auto | 8 | 0/115 characters | 203 ms | 355 ms |
| Mixed, TinyASR auto | 2 | 3/65 characters (4.62%) | 221 ms | 246 ms |

The Mandarin Apple locale was absent. No Apple assets were installed.
Each file was sent three times. Times include HTTP, helper startup, codec,
model verification and recognition. They exclude server startup. Each engine
had a fresh fixture per pass and the order alternated. p95 is nearest rank.
All three transcripts agreed byte for byte for each engine and clip.
Accuracy counts each clip once. All 24 single-language clips got the correct
language. Both engines returned 422 `no_speech` on two seconds of silence
in all three passes.

**Scoring.** Use total Levenshtein edits divided by total reference units,
NFKC, case folding and no punctuation. English uses words. Mandarin and
mixed speech use alphanumeric characters, including individual Latin letters.
For E06 and Z03 only, expand the digits of `729406` to their spoken words or
characters. Without that expansion the counts are 10/176 for TinyASR English,
9/176 for Apple and 6/115 for Mandarin.

### Every scored WAV error

| Engine | Clip | Reference → transcript |
| --- | --- | --- |
| TinyASR | E01 | “the meeting” → “a meeting” |
| TinyASR | E08 | “Peregrine” → “paragrine” |
| TinyASR | E09 | “git diff” → “GitTIF” (two edits) |
| Apple | E09 | Both occurrences of “git” → “get” |
| Apple | E16 | “delete” → “believe” at +5 dB |
| TinyASR | M02 | English selected. “Please send the file to 王小明 before the meeting.” → “Please send the file too. Before the meeting.” |

M01 selected Chinese and retained “the Python server”. M02 lost the
recipient. Per-clip language selection cannot guarantee faithful code-switching.
An explicit language selects a recognizer even if it does not match the speech.
Forcing `zh` on E01 selected the Chinese model and still returned English words.
Explicit `zh-Hant` on Z01 produced “請把今天的會議記錄發給大家。”

**MP3 spot check.** The system converter could decode but could not encode MP3.
A local test encoder produced 32 kHz mono MPEG-1 Layer III frames from the
synthetic WAVs (160 kb/s, about 14 dB reconstruction SNR). TinyASR on E01,
E11, Z01 and Z05 and Apple on E01 and E11 all succeeded. Each inline Chat
prompt matched the corresponding transcript typed as text. E01 retained its
WAV scores. On E11 TinyASR changed “because a file” to “because of file” and
Apple rendered “first” as “1st”. Both Mandarin clips still matched.
These six extra checks are separate from the WAV table.

## Live dictation

All 26 spoken WAVs gave the same final text live and by file. In 25 cases the
client saw a nonempty partial before the end marker. The 1.20 s English command
E02 needed the end marker. Silence yielded `no_speech`. A partial can be wrong
even when the final text is right. For example, Z05 briefly displayed “第一个测试结果。”
before the final correction. The English multi-sentence clip produced an
end-of-turn event. Z05 produced none. An empty binary frame explicitly
finishes either case.

The following four individual runs used one 100 ms frame every 100 ms.
First partial is time from starting audio after `ready`. Finalization is
time after the end marker to server close.

| Clip | Language | First nonempty partial | Finalization |
| --- | --- | ---: | ---: |
| E11 | auto | 2,151 ms | 164 ms |
| E11 | en | 805 ms | 168 ms |
| Z05 | auto | 2,182 ms | 199 ms |
| Z05 | zh | 717 ms | 201 ms |

**Memory.** Peak physical footprint of one child sampled every 5 ms with
Darwin `proc_pid_rusage` in separate checks. The codec and recognizer run
sequentially. The table excludes the parent and any Apple system services,
so the Apple helper number alone cannot establish total Apple memory usage.

| Clip | Swift codec | TinyASR file | TinyASR live | Apple file helper |
| --- | ---: | ---: | ---: | ---: |
| E11, 9.27 s | 3.6 MiB | 138.6 MiB | 155.7 MiB | 6.2 MiB |
| Z05, 8.97 s | <5 MiB | 157.1 MiB | 220.2 MiB | unavailable |
| E11 repeated to 60 s | 10.4 MiB | 223.4 MiB | 248.4 MiB | 16.5 MiB |
| Z05 repeated to 60 s | 10.4 MiB | 238.0 MiB | 274.5 MiB | unavailable |

The worker's startup check took 181 ms and peaked at 166 MiB in one run.
On the two 60 s clips the fixture completed English and Chinese files in
1.10 and 1.34 s. Sending the same PCM faster than real time took 5.67 and
6.46 s through the live route, including 0.79 and 1.02 s after the end
marker. Each final result matched its file transcript.

### Issues found during testing

- An initial codec check tried to read a clip. The explicit startup probe
  now runs in speech CI.
- Immediate reconnects could see a busy slot after a terminal event. The
  server now reaps the worker and releases the slot before that event.
- A standalone uninterrupted Chinese live test crossed 1.5 GiB RSS and
  was stopped. Low-CPU mode alone tripped a 512 MiB external footprint
  guard. Eight-second live windows plus low-CPU mode kept the measured
  60 s cases below 275 MiB. The final pass uses at most 60 s of original PCM.
- An E11 cut at 8 s produced “and rock…” live instead of the file decoder's
  “and write a short summer…”. The final event now uses the file decoder
  even for short clips. Retests at 8.0, 8.1 and 16.01 s and with 9 s of
  leading silence matched. Cutting a word can still damage recognition.

## Safety and verification

- Reviewed [TinyASR at c2e03f2](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84).
  This revision has no crate dependencies or build script. Only the Rust
  library with the `std` feature is built. The optional C API is disabled.
  The adapter checks model length and SHA-256 in memory before parsing.
  Native math kernels contain unsafe code, so a private process with a
  fresh environment handles each clip. The worker uses the default
  single-threaded path. No network calls were found in that path.
- Checked setup with a fresh private home using only already-downloaded
  artifacts. Verified both Rust archives, 23 source and metadata files,
  and five models in both compressed and unpacked forms. Offline setup
  refused missing or corrupt data. A repair replaced only the bad model.
  A second offline build replaced a non-executable worker.
- A same-length changed model, missing model and model symlink were rejected
  at startup. Corrupting one model after startup and killing a disposable
  helper produced 503 `speech_unavailable` on files. Live helper failure
  produced a terminal error. Fresh valid requests then worked. No fallback.
- Wrong file types, truncated WAV and malformed MP3 returned 400. An 8 MiB
  plus one byte file and 61 s WAV returned 413. Silent MP3 returned 422.
  Unsupported language or model names returned 400. A busy worker returned
  429 to files, inline audio and WebSocket upgrade. Plain prompt rendering
  remained available. Foreign origins and hosts were refused.
- Abandoning a live socket released the slot. A reset during a simulated
  stuck file worker allowed a successful new request in 193–208 ms including
  transcription. Twelve immediate reconnects after rejected frames passed.
  An ordinary HTTP read half-close still completed correctly.
  A TCP FIN alone cannot distinguish a client still awaiting a response
  from a graceful disconnect. That case can run to completion or timeout.
- Plain CPU CI passed 91/91 steps, 426 tests passed and 71 skipped.
  Speech and vision CPU CI passed 94/94 steps, 427 passed and 70 skipped.
  The separate long integration target passed 5/5 steps. Metal tests were
  disabled in both builds.

```sh
./peregrine setup --tinyasr
zig build ci -Dmetal-tests=false --summary all
zig build ci -Dmetal-tests=false -Dspeech=true -Dvision-python="$VISION_PYTHON" --summary all
zig build check-dictation -Dspeech=true -Dmetal-tests=false -- --long
```

The last command is a synthetic regression check with installed Samantha and
Tingting voices. It requires no chat weights. To reproduce the score inputs,
use `say -v VOICE -o clip.wav --file-format=WAVE --data-format=LEI16@16000 TEXT`
with the following phrases. The noisy versions add Gaussian noise scaled to
the whole clean clip's RMS, resetting Python's `random.Random(20261230)`
for each clip. Round and clamp to signed 16-bit samples. Mixed clips
concatenate the three voice segments in order without added silence.
Exact synthetic voices may vary with macOS.

<details>
<summary>Frozen synthetic phrases</summary>

| Clip | Voice | Phrase |
| --- | --- | --- |
| E01 | Samantha | Send the meeting notes to the team before lunch. |
| E02 | Samantha | Cancel the timer. |
| E03 | Daniel | Tomorrow morning please remind me to call the dentist. |
| E04 | Karen | Put the blue folder on the desk next to the window. |
| E05 | Moira | Can you find the last email from the university? |
| E06 | Samantha | The access code is seven two nine four zero six. |
| E07 | Daniel | Send the report to Maya Patel and Alex Morgan in Seattle. |
| E08 | Samantha | Open Peregrine and check the latest build on GitHub. |
| E09 | Samantha | Run git status and then run git diff before you commit. |
| E10 | Daniel | Start the Python server and check the JSON response. |
| E11 | Samantha | The first test passed. The next one failed because a file was missing. Please fix the path, run both tests again, and write a short summary of the results. |
| E12 | Karen | This is the final draft. Please check the dates carefully. If anything looks wrong, call me before you send it. |
| E13 | Samantha | Move my meeting with Sarah to Friday afternoon. |
| E14 | Samantha | Do not delete the backup until we verify the copy. |
| E15 | Samantha +12 dB | Move my meeting with Sarah to Friday afternoon. |
| E16 | Samantha +5 dB | Do not delete the backup until we verify the copy. |
| Z01 | Tingting | 请把今天的会议记录发给大家。 |
| Z02 | Tingting | 停止播放。 |
| Z03 | Tingting | 我的验证码是七二九四零六。 |
| Z04 | Tingting | 请给王小明和李芳打电话。 |
| Z05 | Tingting | 第一个测试通过了。第二个测试因为文件不存在而失败。请修改路径，然后重新运行测试。 |
| Z06 | Tingting | 今天下午我们去公园散步。 |
| Z07 | Tingting | 记得明天早上带上电脑和充电器。 |
| Z08 | Tingting +8 dB | 记得明天早上带上电脑和充电器。 |
| M01 | Tingting / Samantha / Tingting | 请帮我检查 / the Python server / 然后告诉我结果。 |
| M02 | Daniel / Tingting / Daniel | Please send the file to / 王小明 / before the meeting. |
| S01 | Digital silence | Two seconds of zeros |

</details>
