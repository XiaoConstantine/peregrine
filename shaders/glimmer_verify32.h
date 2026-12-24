// Q8 verification of 17 to 32 rows. Adapted from MLX v0.32.5
// affine_qmv_nax (MIT, see LICENSE-MLX). Transpose both operands and
// the accumulator. Work on 32 output channels per group except on the
// small KV projection, where more groups keep the GPU occupied.
#pragma once

template <bool tiled, short planes, bool row_major = false>
[[kernel]] void glimmer_verify32(
    device const uint *w, device const bfloat *scale, device const bfloat *bias,
    device const bfloat *x, device bfloat *y,
    constant int &K, constant int &N, constant int &M,
    uint3 tid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    using Frag = BaseNAXFrag;
    using Fragment = Frag::dtype_frag_t<bfloat>;
    using Accum = NAXTile<float, planes, 2>;
    constexpr int cols = 16 * planes;
    const short2 coord = Frag::get_coord();
    const int channel = tid.x * cols;
    const short fm = coord.y;
    const int sub = coord.x / 4;
    const bool valid[4] = { fm < M, fm + 8 < M, fm + 16 < M, fm + 24 < M };
    const int linear = 4 * fm + sub;
    // Assistant projections consume ordinary rows. Verification uses
    // interleaved operands written by the preceding pointwise kernels.
    x += row_major ? fm * K + sub * 32 : linear * 8;
    y += channel;
    Accum sums;
    sums.clear();
    for (int k = sg * 128; k < K; k += 8 * 128) {
        float scales[planes * 2], biases[planes * 2];
        const device uint *tile = w;
        if constexpr (tiled) tile += ((channel / 32) * (K / 128) + k / 128) * 1088;
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < planes * 2; ++r) {
            if constexpr (tiled) {
                const uint first = channel % 32 + 8 * r;
                const uint pair = tile[1024 + first * 2 + (linear >> 1)];
                scales[r] = float(as_type<bfloat>(ushort(pair)));
                biases[r] = float(as_type<bfloat>(ushort(pair >> 16)));
            } else {
                const uint g = ((channel + fm + 8 * r) * K + k) / 64 + sub / 2;
                scales[r] = float(scale[g]);
                biases[r] = float(bias[g]);
            }
        }
        // Keep only one quarter of a 128-wide activation in registers.
        // Pair two adjacent quarter loads for each half weight tile.
        #pragma clang loop unroll(disable)
        for (short phase = 0; phase < 2; ++phase) {
            STEEL_PRAGMA_UNROLL
            for (short half_tile = 0; half_tile < 2; ++half_tile) {
                const short q0 = 2 * phase + half_tile;
                uint2 words[planes * 2];
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < planes * 2; ++r) {
                    const device uint *src;
                    if constexpr (tiled) {
                        src = tile + (channel % 32 + 8 * r) * 32 + linear * 4 + phase * 128;
                    } else {
                        src = w + ((channel + fm + 8 * r) * K + k) / 4 + sub * 8 + phase * 4;
                    }
                    words[r] = *(const device uint2*)(src + 2 * half_tile);
                }
                vec<bfloat, 8> data[4];
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < 4; ++r) {
                    const int offset = row_major ? k + q0 * 8 + r * 8 * K
                                                 : (k / 128) * 4096 + q0 * 1024 + r * 256;
                    data[r] = valid[r] ? *(const device vec<bfloat, 8>*)(x + offset) : vec<bfloat, 8>(0);
                }
                STEEL_PRAGMA_UNROLL
                for (short f = 0; f < 2; ++f) {
                    Fragment a[2], b;
                    STEEL_PRAGMA_UNROLL
                    for (short r = 0; r < 2; ++r) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < 4; ++j) {
                            a[0][r * 4 + j] = data[r][4 * f + j];
                            a[1][r * 4 + j] = data[r + 2][4 * f + j];
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short t = 0; t < planes; ++t) {
                        STEEL_PRAGMA_UNROLL
                        for (short r = 0; r < 2; ++r) {
                            const short i = t * 2 + r;
                            const uint word = words[i][f];
                            STEEL_PRAGMA_UNROLL
                            for (short j = 0; j < 4; ++j)
                                b[r * 4 + j] = bfloat(scales[i] * float((word >> (8 * j)) & 255) + biases[i]);
                        }
                        Frag::mma(sums.frag_at(t, 0), sums.frag_at(t, 1),
                                  b, metal::bool_constant<false>{}, a[0], a[1], metal::bool_constant<true>{});
                    }
                }
            }
        }
    }
    // Transpose the eight K stripes into contiguous channels in shared
    // memory. Each thread finishes four outputs in isolation's sum order.
    // 32 channels use all 32 KiB. The 16-channel KV kernel uses half.
    constexpr int stripe = cols * 32 / 4;
    threadgroup float4 parts[8 * stripe];
    sums.template store<float, 1, cols>((threadgroup float*)parts + sg * stripe * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int i = sg * 32 + lane;
    const int row = (4 * i) / cols;
    if (row >= M) return;
    float4 v = parts[i];
    STEEL_PRAGMA_UNROLL
    for (short j = 1; j < 8; ++j) v += parts[i + j * stripe];
    *(device bfloat4*)(y + row * N + 4 * i % cols) = bfloat4(v);
}

instantiate_kernel("glimmer_draft32", glimmer_verify32, false, 2, true)
instantiate_kernel("glimmer_draft32_tiled", glimmer_verify32, true, 2, true)
instantiate_kernel("glimmer_verify32_linear", glimmer_verify32, false, 2)
instantiate_kernel("glimmer_verify32_tiled", glimmer_verify32, true, 2)
instantiate_kernel("glimmer_verify32_kv_linear", glimmer_verify32, false, 1)
instantiate_kernel("glimmer_verify32_kv_tiled", glimmer_verify32, true, 1)
