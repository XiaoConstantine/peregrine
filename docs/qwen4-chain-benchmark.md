# Qwen4 verifier timing on M5 Ultra

This page describes the original verifier experiment at `2f17443`.
For the current server and its separate 2–32 row stress test, see
[Qwen4 speculative decoding](qwen4-speculation.md). Check out the
original revision in a separate worktree to reproduce the figures below.

The original benchmark accepts two to eight target inputs per round. Input zero
is the correction or bonus returned by the previous round. The rest
are recorded candidate IDs. The target decides how many outputs to
retain after every round.

The measured result on the 64-core M5 Ultra was a stop. Selective
grouping took 7.320 ms per code round and 6.915 ms per table round.
With an assumed 1.50 ms of extra work, the limits for a 10% margin
over the local Splash medians were 6.370 and 6.667 ms. No end-to-end
speculative speed was measured. The code is for reproducing the
experiment only.

## Run the oracle

Use Zig 0.16.0, Xcode 27 with Metal and the mlx-community
Qwen4-35B-A3B-4bit-text snapshot
`a273992c21ffb7ce7fdfd67c360a6497d5bb364f`.
The native M5 Ultra route must be available and the input and PLE
tables must fit on the GPU. These two modes generate their own data.
The last positional argument is unused by these modes.

```sh
unset MLX_METAL_GPU_ARCH PEREGRINE_QWEN4_CPU_LOOKUP
zig build bench-chain -Doptimize=ReleaseFast
./zig-out/bin/qwen4-chain "$MODEL" adaptive 1 oracle 1 .
./zig-out/bin/qwen4-chain "$MODEL" plain 1 widths 3 .
```

The arguments after the snapshot are mode, command split, action,
repetitions and input directory. Use split 1 for the original six
submissions within a round. Wait for the entire round before the next
one. The oracle injects errors at every candidate position and checks
all BF16 scores, accepted state and ordinary decode resumption. The
width sweep uses a perfect continuation and timed samples of 128
rounds per width. It checks every prediction and audits all scores
in a separate warmup.

## Replay the recorded workload

The companion archive `qwen4-m5u-splash-chain.zip` includes the input
folder, logs, CPU checks, review diagnostics and measurements. The
same inputs can be regenerated from the extracted Qwen4 G2 archive
with SHA-256
`dba023a57a98cafc30f6a174545f1b62e4257104bf9cd7101e21542a8f9b4793`.

```sh
python3 -IB scripts/qwen4-chain-inputs.py "$EXTRACTED_G2" "$INPUTS"
./zig-out/bin/qwen4-chain "$MODEL" adaptive 1 check 1 "$INPUTS" 2>audit.log
./zig-out/bin/qwen4-chain "$MODEL" adaptive 1 time 1 "$INPUTS" 2>timing.log
```

The first command is optional when the prepared inputs are available.
The check action hashes every logit row, including rejected candidates,
and captures the GPU group descriptors for independent comparison.
Time reads its reference IDs after the final state flush. Both actions
use 12 code and 12 table requests unless individual labels are passed
after the input directory.

| Mode | Recurrence | Routed projections |
|---|---|---|
| plain | Serial per row | Regular |
| rolling | Parallel convolution and serial updates | Regular |
| store | One kernel with full checkpoints | Regular |
| retain | One kernel with retained update terms | Regular |
| grouped | Retained | Group both input and output projections up to four rows |
| adaptive | Retained | Group gate and up for widths at least four, cap groups at three |

Plain, retain, grouped and adaptive use exactly the same issued
proposals. The last name refers only to the grouping choice here.
The actual acceptance count and the last retained state come from
the target. No step reads a recorded acceptance count or route.
