// MLX v0.32.5, kernels/quantized_nax.metal (MIT, see LICENSE-MLX).
// Only the affine BF16, group-64, four-bit variants used by Qwen4.
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"

// clang-format off
instantiate_kernel("qwen4_qmv_nax", affine_qmv_nax, bfloat16_t, 64, 4, 8, 32)
instantiate_kernel("qwen4_qmm_nax", affine_qmm_t_nax, bfloat16_t, 64, 4, false, true, false, 64, 64, 64, 4, 1)
instantiate_kernel("qwen4_qmm_nax_splitk", affine_qmm_t_nax_splitk, bfloat16_t, 64, 4, false, true, false, 64, 64, 64, 4, 1)
instantiate_kernel("qwen4_qmm_nax_tail32", affine_qmm_t_nax, bfloat16_t, 64, 4, false, false, false, 32, 64, 64, 2, 2)
instantiate_kernel("qwen4_qmm_nax_tail64", affine_qmm_t_nax, bfloat16_t, 64, 4, false, false, false, 64, 64, 64, 2, 2)
instantiate_kernel("qwen4_experts_nax_32", affine_gather_qmm_rhs_nax, bfloat16_t, 64, 4, false, true, 32, 64, 64, 2, 2)
instantiate_kernel("qwen4_experts_nax_64", affine_gather_qmm_rhs_nax, bfloat16_t, 64, 4, false, true, 64, 64, 64, 2, 2)
// clang-format on
#endif
