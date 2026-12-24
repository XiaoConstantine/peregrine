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
    uint3 tid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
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
    // The eight K partitions and order of FP32 sums must match the
    // verifier used by a request in isolation.
    constexpr int block = cols * 32;
    threadgroup float parts[7 * block];
    if (sg > 0) sums.template store<float, 32, 1>(parts + (sg - 1) * block);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (short i = 0; i < 7; ++i) {
        Accum other;
        other.template load<float, 32, 1>(parts + i * block);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < sums.kNumFrags; ++j) sums.val_frags[j] += other.val_frags[j];
    }
    STEEL_PRAGMA_UNROLL
    for (short u = 0; u < planes; ++u) {
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < 2; ++t) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
                const int dst = t * 16 + coord.x + j;
                if (dst < M) {
                    y[N * dst + fm + u * 16] = bfloat(sums.frag_at(u, t)[j]);
                    y[N * dst + fm + u * 16 + 8] = bfloat(sums.frag_at(u, t)[j + 4]);
                }
            }
        }
    }
}
instantiate_kernel("glimmer_draft32", glimmer_verify32, false, 2, true)
instantiate_kernel("glimmer_verify32_linear", glimmer_verify32, false, 2)
instantiate_kernel("glimmer_verify32_tiled", glimmer_verify32, true, 2)
instantiate_kernel("glimmer_verify32_kv_linear", glimmer_verify32, false, 1)
instantiate_kernel("glimmer_verify32_kv_tiled", glimmer_verify32, true, 1)
