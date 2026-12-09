// MLX v0.32.5's fused full attention for Qwen4 prefill, from the unmodified
// sources under shaders/mlx (MIT, see LICENSE-MLX), under MLX's name.
// use_fallback keeps a causal bf16 query of 2048 or more rows with head dim
// 256 and as many keys on this kernel off NAX; outside 'd' devices it takes
// bk 16. Its own file: steel_attention.h declares function constants that
// clash with the GEMM's.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"

instantiate_kernel("steel_attention_bfloat16_bq32_bk16_bd256_bv256_wm4_wn2_maskbfloat16", attention, bfloat16_t, 32, 16, 256, 256, 4, 2, bfloat16_t, float)
// clang-format on
