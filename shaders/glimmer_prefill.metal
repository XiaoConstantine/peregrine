// MLX v0.32.5, MIT (see LICENSE-MLX).
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"
instantiate_kernel("glimmer_attn", attention, bfloat16_t, 32, 16, 128, 128, 4, 1, bfloat16_t, float)
instantiate_kernel("glimmer_split_attention", attention_split, bfloat16_t, 32, 32, 128, 4, 2, float)
