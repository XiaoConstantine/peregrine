// MLX v0.32.5's kernels for Qwen4 attention over 5 or more query rows, from
// the unmodified sources under shaders/mlx (MIT, see LICENSE-MLX), under
// MLX's names. fast.cpp's unfused SDPA computes scores = q kᵀ and out =
// probs v as bf16 steel GEMMs (matmul.cpp steel_matmul_regular_axpby with
// medium-device tiles) and the precise softmax (softmax.cpp) between them.
// Its own file: quantized.h declares the same function constants.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused.h"
#include "mlx/backend/metal/kernels/softmax.h"

instantiate_kernel("steel_gemm_fused_nt_bfloat16_bfloat16_bm64_bn64_bk16_wm2_wn2", gemm, bfloat16_t, 64, 64, 16, 2, 2, false, true, float)
instantiate_kernel("steel_gemm_fused_nn_bfloat16_bfloat16_bm64_bn64_bk16_wm2_wn2", gemm, bfloat16_t, 64, 64, 16, 2, 2, false, false, float)
instantiate_kernel("block_softmax_precise_bfloat16", softmax_single_row, bfloat16_t, float)
// The f32 MoE router past split-K's tile budget (more than 1024 rows on
// medium devices), with the same tiles.
instantiate_kernel("steel_gemm_fused_nt_float32_float32_bm64_bn64_bk16_wm2_wn2", gemm, float, 64, 64, 16, 2, 2, false, true, float)
// clang-format on
