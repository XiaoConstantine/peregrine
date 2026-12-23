// MLX v0.32.5, MIT (see LICENSE-MLX).
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"
instantiate_kernel("glimmer_attn_nax", attention_nax, bfloat, 64, 32, 128, 128, 4, 1, bfloat, float, true)
instantiate_kernel("glimmer_split_attention_nax", attention_split_nax, bfloat, 32, 128, 1, float)

instantiate_kernel("glimmer_tree_attention_nax", attention_split_nax, bfloat, 32, 128, 1, float, true)
#endif
