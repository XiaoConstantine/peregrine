// MLX v0.32.5, steel/attn/kernels/steel_attention_nax.metal (MIT).
// Causal, head dimension 256, split over two SIMD groups.
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"

instantiate_kernel("qwen4_attention_nax", attention_nax_dsplit, bfloat, 64, 32, 256, 4, 2, bfloat, float)
#endif
