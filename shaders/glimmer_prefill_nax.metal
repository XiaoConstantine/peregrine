// MLX v0.32.5, MIT (see LICENSE-MLX).
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"
instantiate_kernel("glimmer_attn_nax", attention_nax, bfloat, 32, 32, 128, 128, 2, 1, bfloat, float, true)
instantiate_kernel("glimmer_global_nax", attention_nax, bfloat, 32, 32, 128, 128, 2, 1, bfloat, float, true, 4096, 256)
instantiate_kernel("glimmer_values_nax", attention_nax, bfloat, 32, 32, 128, 64, 2, 1, bfloat, float, true, 4096, 256)
instantiate_kernel("glimmer_draft_values_nax", attention_nax, bfloat, 32, 32, 128, 32, 2, 1, bfloat, float, true, 4096, 1024)
instantiate_kernel("glimmer_split_attention_nax", attention_split_nax, bfloat, 32, 128, 1, float)

instantiate_kernel("glimmer_tree_attention_nax", attention_split_nax, bfloat, 32, 128, 1, float, true)
instantiate_kernel("glimmer_one_tile_nax", attention_split_nax, bfloat, 32, 128, 1, float, true, false, 1, true)
instantiate_kernel("glimmer_global_tree_nax", attention_split_nax, bfloat, 32, 128, 1, float, true, true)
instantiate_kernel("glimmer_one_values_nax", attention_split_nax, bfloat, 32, 128, 1, float, false, false, 4)
instantiate_kernel("glimmer_local_values_nax", attention_split_nax, bfloat, 32, 128, 1, float, true, false, 2)
#endif
