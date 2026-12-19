// MLX v0.32.5's kernels for Qwen4's batched prefill, from the unmodified
// sources under shaders/mlx (MIT, see LICENSE-MLX). Only the variants that
// MLX's dispatch picks for Qwen4's shapes are instantiated, under MLX's names.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk.h"

// q4 group-64 projections (quantized.cpp dispatch_qmm_t).
#define qwen4_qmv(name, pr, K_FAST) \
  instantiate_kernel("affine_" #name "_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_" #pr "_r_4", affine_##name, bfloat16_t, 64, 4, false, false, pr, 4)
qwen4_qmv(qmv_fast, 0, 1)
qwen4_qmv(qmv_fast, 1, 1)
qwen4_qmv(qmv, 0, 0)

// Affine wide vector tiles on recent GPUs, with eight lanes per output.
#define qwen4_wide(nv) \
  instantiate_kernel("qwen4_qmv_wide_" #nv, affine_qmv_wide, bfloat16_t, 64, 4, nv, 8, false)
qwen4_wide(2)
qwen4_wide(3)
qwen4_wide(4)
qwen4_wide(5)
qwen4_wide(6)
qwen4_wide(7)
qwen4_wide(8)
#undef qwen4_wide

#define qwen4_qmv_mma(bn, tm) \
  instantiate_kernel("affine_qmv_mma_bfloat16_t_gs_64_b_4_wk_4_bn_" #bn "_tm_" #tm, affine_qmv_mma, bfloat16_t, 64, 4, 4, bn, tm)
qwen4_qmv_mma(32, 1)
qwen4_qmv_mma(16, 1)
qwen4_qmv_mma(16, 2)

#define qwen4_qmm(name, aligned) \
  instantiate_kernel("affine_" #name "_bfloat16_t_gs_64_b_4_hgs_0_alN_" #aligned "_batch_0_bm_32_bn_32", affine_##name, bfloat16_t, 64, 4, false, aligned, false, 32, 32, 32)
qwen4_qmm(qmm_t, 0)
qwen4_qmm(qmm_t, 1)
qwen4_qmm(qmm_t_splitk, 0)
qwen4_qmm(qmm_t_splitk, 1)

instantiate_kernel("steel_gemm_splitk_accum_bfloat16_float32", gemm_splitk_accum, float, bfloat16_t)

// The experts from 128 rows, over slots sorted by expert (quantized.cpp
// gather_qmm_rhs; align_N and align_K are function constants 201 and 202).
instantiate_kernel("affine_gather_qmm_rhs_bfloat16_t_gs_64_b_4_hgs_0_t_1", affine_gather_qmm_rhs, bfloat16_t, 64, 4, false, true)
// clang-format on

// The MoE router over several rows (matmul.cpp steel_gemm_splitk_axpby): f32
// x [M, 2048] times the f32 router weight [256, 2048] transposed.
#define qwen4_router_splitk(bm, mn, mn_aligned) \
  instantiate_kernel("steel_gemm_splitk_nt_float32_float32_bm" #bm "_bn32_bk16_wm2_wn2_MN_" #mn "aligned_K_taligned", gemm_splitk, float, float, bm, 32, 16, 2, 2, false, true, mn_aligned, true)
// clang-format off
qwen4_router_splitk(16, t, true)
qwen4_router_splitk(16, n, false)
qwen4_router_splitk(32, t, true)
qwen4_router_splitk(32, n, false)
instantiate_kernel("steel_gemm_splitk_accum_float32_float32", gemm_splitk_accum, float, float)
// clang-format on

// The shared expert gate has a single output. GDN's two gates have 32.
// Give each SIMD group one 8x8 MLX float MMA tile and one K partition.
// All the partitions of a tile finish in the same threadgroup, so their
// ordered FP32 reduction needs neither a second dispatch nor a global buffer.
kernel void qwen4_gate_splitk(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    constant uint &m [[buffer(6)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint parts [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 2048;
    using F = mlx::steel::BaseMMAFrag<float, 8, 8>;
    const short2 rc = F::get_coord(lane);
    const uint row = tile.y * 8 + rc.y;
    const uint col = tile.x * 8 + rc.x;
    const uint step = K / parts;
    x += min(row, m - 1) * K + rc.x;
    float2 acc = 0;
    for (uint base = sg * step; base < (sg + 1) * step; base += 64) {
        float2 sc, bias;
        for (uint i = 0; i < 2; ++i) {
            const uint channel = min(col + i, n - 1);
            const uint group = (channel * K + base) / 64;
            sc[i] = float(scales[group]) / ((rc.y & 1) ? 16.0f : 1.0f);
            bias[i] = float(biases[group]);
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 64; k += 8) {
            float2 a = float2(*(device const bfloat2 *)(x + base + k));
            float2 b;
            for (uint i = 0; i < 2; ++i) {
                const uint channel = min(col + i, n - 1);
                const uchar byte = w[(channel * K + base + k + rc.y) / 2];
                const uint bits = byte & ((rc.y & 1) ? 0xf0u : 0x0fu);
                b[i] = float(bfloat(sc[i] * float(half(bits)) + bias[i]));
            }
            F::mma(acc, a, b, acc);
        }
    }
    threadgroup float2 partial[32][32];
    partial[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || row >= m || col >= n) return;
    float2 result = 0;
    for (uint p = 0; p < parts; ++p) result += partial[p][lane];
    y[row * n + col] = bfloat(result.x);
    if (col + 1 < n) y[row * n + col + 1] = bfloat(result.y);
}
