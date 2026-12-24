// MLX v0.32.5, MIT (see LICENSE-MLX). The four-bit versions are
// already part of the library. Both models use group-64 BF16 affine.
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"
#include "swiglu_nax.h"
#include "glimmer_verify32.h"

instantiate_kernel("glimmer_qmv_nax_8", affine_qmv_nax, bfloat16_t, 64, 8, 8, 32)
instantiate_kernel("glimmer_half_mma", affine_qmv_nax, bfloat16_t, 64, 8, 8, 32, 8)
instantiate_kernel("glimmer_qmm_nax_8", affine_qmm_t_nax, bfloat16_t, 64, 8, false, true, false, 64, 64, 64, 4, 1, true)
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

// Each tile combines the same 32 columns of gate and up. The first
// two SIMD groups read gate rows, the other two read the up rows.
kernel void glimmer_mlp8(
    device const uint *w, device const bfloat *scales, device const bfloat *biases,
    device const bfloat *x, device bfloat *out,
    constant int &K, constant int &N, constant int &M,
    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat weights[2 * 64 * 72];
    const int offset = sg >= 2 ? K * N : 0;
    qmm_t_nax_staged_impl<bfloat, 64, 8, bfloat, 64, 64, 64, 16, NaxSwiGLU, true, true>(
        w + offset / 4, scales + offset / 64, biases + offset / 64,
        x, out, weights, K, N, M, K, tile, sg, lane);
}
instantiate_kernel("glimmer_tile_qmv", affine_qmv_nax, bfloat16_t, 64, 8, 8, 32, 16, true)
instantiate_kernel("glimmer_tile_half", affine_qmv_nax, bfloat16_t, 64, 8, 8, 32, 8, true)

// Only the 52 target layers use tiles. No assistant, embedding or
// vocabulary input ever changes format. K partitions start on 128.
template <bool fused>
[[kernel]] void glimmer_tile_mm(
    device const uint *w, device const bfloat *scales, device const bfloat *biases,
    device const bfloat *x, device bfloat *out,
    constant int &K, constant int &N, constant int &M,
    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat weights[2 * 64 * 72];
    if constexpr (fused) {
        const int offset = sg >= 2 ? (K / 64) * N * 17 : 0;
        qmm_t_nax_staged_impl<bfloat, 64, 8, bfloat, 64, 64, 64, 16, NaxSwiGLU, true, false, true>(
            w + offset, scales, biases, x, out, weights, K, N, M, K, tile, sg, lane);
    } else {
        qmm_t_nax_staged_impl<bfloat, 64, 8, bfloat, 64, 64, 64, 16, void, false, false, true>(
            w, scales, biases, x, out, weights, K, N, M, K, tile, sg, lane);
    }
}
instantiate_kernel("glimmer_tile_matrix", glimmer_tile_mm, false)
instantiate_kernel("glimmer_tile_mlp", glimmer_tile_mm, true)

kernel void glimmer_tile_split(
    device const uint *w, device const bfloat *scales, device const bfloat *biases,
    device const bfloat *x, device float *out,
    constant int &K, constant int &N, constant int &M,
    constant int &width, constant int &stride,
    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat weights[2 * 64 * 72];
    const uint start = tile.z * width;
    qmm_t_nax_staged_impl<bfloat, 64, 8, float, 64, 64, 64, 16, void, false, false, true>(
        w + (start / 128) * 1088, scales, biases, x + start, out + tile.z * stride,
        weights, K, N, M, width, tile, sg, lane);
}
#endif
