// Multi-stream Q8 verification only. Adapted from MLX v0.32.5
// affine_qmv_nax (MIT, see LICENSE-MLX). Transpose both operands and
// the accumulator. One 16-output by 32-query tile reads each weight
// once. The K partition, individual MMA products and final sequence of
// eight FP32 additions per output are the same as in the 16-row path.
#pragma once
template <bool tiled>
[[kernel]] void glimmer_verify32(
    device const uint *w, device const bfloat *scale, device const bfloat *bias,
    device const bfloat *x, device bfloat *y,
    constant int &K, constant int &N, constant int &M,
    uint3 tid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using Frag = BaseNAXFrag;
    using Fragment = Frag::dtype_frag_t<bfloat>;
    using Accum = NAXTile<float, 1, 2>;
    const short2 coord = Frag::get_coord();
    const int channel = tid.x * 16;
    const short fm = coord.y;
    const int sub = coord.x / 4;
    const bool valid[4] = { fm < M, fm + 8 < M, fm + 16 < M, fm + 24 < M };
    const int linear = 4 * fm + sub;
    x += linear * 8;
    y += channel;
    Accum sums;
    sums.clear();
    for (int k = sg * 128; k < K; k += 8 * 128) {
        uint words[2][8];
        float scales[2], biases[2];
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
            const uint row = channel + fm + 8 * r;
            const device uint* src;
            if constexpr (tiled) {
                const device uint* tile = w + ((tid.x / 2) * (K / 128) + k / 128) * 1088;
                const uint first = (tid.x & 1) * 16 + 8 * r;
                src = tile + first * 32 + linear * 4;
                const uint pair = tile[1024 + first * 2 + (linear >> 1)];
                scales[r] = float(as_type<bfloat>(ushort(pair)));
                biases[r] = float(as_type<bfloat>(ushort(pair >> 16)));
            } else {
                src = w + (row * K + k) / 4 + sub * 8;
                const uint g = (row * K + k) / 64 + sub / 2;
                scales[r] = float(scale[g]);
                biases[r] = float(bias[g]);
            }
            STEEL_PRAGMA_UNROLL
            for (short part = 0; part < 2; ++part) {
                const uint4 a = *(const device uint4*)(src + part * (tiled ? 128 : 4));
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) words[r][4 * part + j] = a[j];
            }
        }
        // Split activation loads to keep the live register set bounded.
        // glimmer_wide_offset puts each vector in contiguous lane order.
        #pragma clang loop unroll(disable)
        for (short q0 = 0; q0 < 4; q0 += 2) {
            vec<bfloat, 8> data[4][2];
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < 4; ++r) {
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; ++i) {
                    const int offset = (k / 128) * 4096 + (q0 + i) * 1024 + r * 256;
                    data[r][i] = valid[r]
                        ? *(const device vec<bfloat, 8>*)(x + offset) : vec<bfloat, 8>(0);
                }
            }
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 4; ++f) {
                Fragment a[2], b;
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < 2; ++r) {

                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        const short i = r * 4 + j;
                        a[0][i] = data[r][f / 2][4 * (f % 2) + j];
                        a[1][i] = data[r + 2][f / 2][4 * (f % 2) + j];
                    }
                }
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < 2; ++r) {
                    const uint word = words[r][q0 * 2 + f];
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        b[r * 4 + j] = bfloat(scales[r] * float((word >> (8 * j)) & 255) + biases[r]);
                    }
                }
                Frag::mma(sums.frag_at(0, 0), sums.frag_at(0, 1),
                          b, metal::bool_constant<false>{}, a[0], a[1], metal::bool_constant<true>{});
            }
        }
    }
    threadgroup float parts[7 * 512];
    if (sg > 0) sums.store<float, 32, 1>(parts + (sg - 1) * 512);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (short i = 0; i < 7; ++i) {
        Accum other;
        other.load<float, 32, 1>(parts + i * 512);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < sums.kNumFrags; ++j) sums.val_frags[j] += other.val_frags[j];
    }
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < 2; ++t) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
            const int dst = t * 16 + coord.x + j;
            if (dst < M) {
                y[N * dst + fm] = bfloat(sums.val_frags[t][j]);
                y[N * dst + fm + 8] = bfloat(sums.val_frags[t][j + 4]);
            }
        }
    }
}
instantiate_kernel("glimmer_verify32_linear", glimmer_verify32, false)
instantiate_kernel("glimmer_verify32_tiled", glimmer_verify32, true)
