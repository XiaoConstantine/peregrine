// MLX v0.32.5, MIT (see LICENSE-MLX). The four-bit versions are
// already part of the library. Both models use group-64 BF16 affine.
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"

instantiate_kernel("glimmer_qmv_nax_8", affine_qmv_nax, bfloat16_t, 64, 8, 8, 32)
instantiate_kernel("glimmer_qmm_nax_8", affine_qmm_t_nax, bfloat16_t, 64, 8, false, true, false, 64, 64, 64, 4, 1)
instantiate_kernel("glimmer_split_nax_8", affine_qmm_t_nax_splitk, bfloat16_t, 64, 8, false, true, false, 64, 64, 64, 4, 1)

#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"

// Unfused probabilities x V on a short, explicitly masked tail.
kernel void glimmer_tail_pv_nax(
    const device bfloat *probs, const device bfloat *v,
    device bfloat *out, constant uint &rows, constant uint &keys,
    uint3 tile [[threadgroup_position_in_grid]]) {
    const uint col = tile.x * 32, head = tile.z;
    auto d = mlx::steel::gemm_loop<bfloat, 32, 32, 32, 512, false, false, false, true, false>(
        probs + head * rows * keys, v + (head / 16) * 128 + col,
        keys, 256, keys, keys / 512, short(rows), 32);
    d.store_rows(out + head * 128 + col, 4096, short(rows));
}
#endif
