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
// clang-format on
