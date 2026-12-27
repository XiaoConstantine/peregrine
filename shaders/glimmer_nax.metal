// MLX v0.32.5, MIT (see LICENSE-MLX). The four-bit versions are
// already part of the library. Both models use group-64 BF16 affine.
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"
#include "swiglu_nax.h"
#include "glimmer_verify32.h"
#include "glimmer_decision.h"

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

// A single 16x16x32 operation consumes the same pair of consecutive
// K fragments as the 32-channel path. Save half the threadgroup memory.
static inline void glimmer_mma16(
    thread BaseNAXFrag::dtype_frag_t<float>& acc, const thread vec<bfloat, 8>* data,
    const thread uint2* words, const thread float* scale, const thread float* bias) {
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
        remove_addrspace_t<decltype(b)>, float>();
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; ++r) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 8; ++j) {
            const short i = 8 * (j / 4) + 4 * r + j % 4;
            a[i] = data[r][j];
            const uint q = (words[r][j / 4] >> (8 * (j % 4))) & 255;
            b[i] = bfloat(scale[r] * float(q) + bias[r]);
        }
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8; ++i) c[i] = acc[i];
    op.run(a, b, c);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8; ++i) acc[i] = c[i];
}

// Up to 16 target rows. Each of eight simdgroups accumulates the same
// K stripes as affine_qmv_nax. Load a quarter of each lane's 32 values
// at a time so unpack and MMA can overlap without staging entire rows.
template <short Rows, short Cols = 32, bool Split = false>
[[kernel]] void glimmer_tile_vector(
    device const uint *w, device const bfloat *scales, device const bfloat *biases,
    device const bfloat *x, device bfloat *y, constant int &K, constant int &N,
    constant int &rows, uint3 tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    using Frag = BaseNAXFrag;
    using Fragment = Frag::dtype_frag_t<bfloat>;
    const short2 coord = Frag::get_coord();
    const short fm = coord.y;
    const int sub = coord.x / 4;
    const int linear = 4 * fm + sub;
    // For the interleaved wide KV input, one group takes rows 0..15,
    // its neighbor rows 16..31, both computing the same 32 channels.
    static_assert(Cols == 16 || Cols == 32);
    static_assert(!Split || (Rows == 16 && Cols == 32));
    constexpr short groups = Cols / 8;
    const int block_id = Split ? tile.x / 2 : tile.x;
    const int panel = Split ? tile.x % 2 : 0;
    const int M = rows - panel * 16;
    const int side = block_id * Cols % 32;
    x += Split ? linear * 8 + panel * 512 : fm * K + sub * 32;
    y += block_id * Cols + panel * 16 * N;
    w += (block_id * Cols / 32) * (K / 128) * 1088;
    NAXTile<float, 1, Cols / 16> sums;
    sums.clear();
    for (int k = sg * 128; k < K; k += 8 * 128) {
        // A 32 x 128 tile ends with 64 affine pairs, one per group of 64.
        const device uint *group = w + (k / 128) * 1088;
        float scale[groups], bias[groups];
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < groups; ++r) {
            const uint pair = group[1024 + 2 * side + 16 * r + (linear >> 1)];
            scale[r] = float(as_type<bfloat>(ushort(pair)));
            bias[r] = float(as_type<bfloat>(ushort(pair >> 16)));
        }
        STEEL_PRAGMA_UNROLL
        for (short phase = 0; phase < 4; ++phase) {
            uint2 words[groups];
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < groups; ++r) {
                const device uint *src = group + side * 32 + r * 256 + linear * 4 + (phase / 2) * 128;
                words[r] = *(const device uint2*)(src + 2 * (phase % 2));
            }
            vec<bfloat, 8> data[2];
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < 2; ++r) {
                const int off = Split ? (k / 128) * 4096 + phase * 1024 + r * 256
                                      : k + phase * 8 + r * 8 * K;
                data[r] = (8 * r < Rows && fm + 8 * r < M)
                    ? *(const device vec<bfloat, 8>*)(x + off) : vec<bfloat, 8>(0);
            }
            if constexpr (Cols == 16) {
                glimmer_mma16(sums.frag_at(0, 0), data, words, scale, bias);
            } else {
                STEEL_PRAGMA_UNROLL
                for (short f = 0; f < 2; ++f) {
                    Fragment a, b[2];
                    STEEL_PRAGMA_UNROLL
                    for (short r = 0; r < 2; ++r) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < 4; ++j) a[r * 4 + j] = data[r][4 * f + j];
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short p = 0; p < 2; ++p) {
                        STEEL_PRAGMA_UNROLL
                        for (short r = 0; r < 2; ++r) {
                            const short i = 2 * p + r;
                            const uint word = words[i][f];
                            STEEL_PRAGMA_UNROLL
                            for (short j = 0; j < 4; ++j)
                                b[p][4 * r + j] = bfloat(scale[i] * float((word >> (8 * j)) & 255) + bias[i]);
                        }
                    }
                    Frag::mma(sums.frag_at(0, 0), sums.frag_at(0, 1),
                        a, metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
                }
            }
        }
    }

    // The same increasing K stripe order and one BF16 rounding.
    constexpr int block = 16 * Cols;
    using Result = conditional_t<Cols == 16, float, float2>;
    using Out = conditional_t<Cols == 16, bfloat, bfloat2>;
    threadgroup Result parts[8 * 256];
    sums.template store<float, Cols, 1>((threadgroup float*)parts + sg * block);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int r = 2 * sg + lane / 16;
    if (r >= M) return;
    const int col = (lane % 16) * (Cols / 16);
    const threadgroup Result *pair = parts + sg * 32 + lane;
    Result v = pair[0];
    STEEL_PRAGMA_UNROLL
    for (short p = 1; p < 8; ++p) v += pair[p * 256];
    *(device Out*)(y + r * N + col) = Out(v);
}
instantiate_kernel("glimmer_tile_qmv", glimmer_tile_vector, 16)
instantiate_kernel("glimmer_tile_half", glimmer_tile_vector, 8)
instantiate_kernel("glimmer_tile_narrow", glimmer_tile_vector, 16, 16)
instantiate_kernel("glimmer_tile_panels", glimmer_tile_vector, 16, 32, true)

// The embedding still indexes ordinary rows. All tiled matrix reads
// use complete 128-column K partitions, including split projections.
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
