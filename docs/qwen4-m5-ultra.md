# Qwen4 prefill on M5 Ultra

Start the server with `./scripts/run-qwen4`. The startup log should show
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
`Model.decode` and generates 128 tokens. Each mode runs once to warm up
and once for timing, regardless of the prefill sample count. The benchmark
checks the starting position and first generated token against the prefill
run, then compares all 128 token IDs and the final logits across modes.

## Measurements

Measured on one 64-core Apple M5 Ultra with 96 GiB of unified memory,
macOS 27.2, Xcode 27.2 and Zig 0.16.0 in `ReleaseFast`. The checkpoint was
`mlx-community/Qwen4-35B-A3B-4bit-text` at
`a273992c21ffb7ce7fdfd67c360a6497d5bb364f`. Each comparison used the same
benchmark on both builds, five timed samples per row count, and no
concurrent inference.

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

With this override the current build took 642.9 ms at 2,048 tokens and
2,671.6 ms at 8,192 tokens. Native dispatch was 3.42× and 3.40× faster,
respectively. A 100× improvement over the original 2,048-token measurement
would require 8.45 ms. These runs reached 187.8 ms.

## Implementation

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
  temporary storage from 1,723 to 283 MiB. The default server context
  remains 32,768 tokens.
- The last prefill layer writes the key, value and two index caches and
  stops there. Its attention output and expert output have no later
  consumer. The final prompt token still takes the full decode path.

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
directory and `PEREGRINE_QWEN4_DIR` at the pinned checkpoint. Both runs
should print a match for every case, including the long prompt restores.

```sh
unset MLX_METAL_GPU_ARCH
export PEREGRINE_QWEN4_DIR=/path/to/Qwen4-35B-A3B-4bit-text
GOLDENS=/path/to/native-goldens
PEREGRINE_QWEN4_PARITY="$GOLDENS/release-m5u.json" zig build ci -Doptimize=ReleaseFast --summary all &&
  PEREGRINE_QWEN4_PARITY="$GOLDENS/long2-m5u.json" zig build test -Doptimize=ReleaseFast --summary all
```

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
boundaries. Generate the reference and run the tests with the same GPU
override. The native and compatibility paths can round reductions
differently. The example uses ASCII source, where Peregrine's tokenizer
and the checkpoint tokenizer agree. Non-ASCII pre-tokenization can
differ. The JSON contains the prompt's token IDs, so keep it local.
