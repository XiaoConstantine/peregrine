#pragma once

// First 1..4 physical rows are final message markers. Four SIMD groups
// compute the normal prefill tile. One extra group uses its staged
// weights to reproduce glimmer_tile_vector exactly on the marker rows.
// The verifier orders K in 128-column stripes across eight accumulators.
// Inside each stripe its first four columns come from 0, 32, 64 and 96
// in the four sublanes. A prefill dot product changes both orders.
template <bool striped>
struct GlimmerMarkers {
    using Frag = BaseNAXFrag;
    using Tile = NAXTile<float, 1, 4>;
    threadgroup float4 *parts;
    short2 coord;
    short count;

    // Each lane with coord.y < count owns the same four outputs
    // per fragment throughout. Its second row (coord.y+8) is unused.
    void accumulate(const device bfloat *x, const threadgroup bfloat *weights,
                    int k, int K, int M) const thread {
        const int stripe = ((k / 128) & 7) * 64;
        Tile sums;
        sums.clear();
        if (k >= 1024 && coord.y < count) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
                const float4 prior = parts[stripe + j];
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 4; ++i) sums.val_frags[j][i] = prior[i];
            }
        }
        // Each of the two staged 64x64 BF16 panels has pitch 72.
        const int sub = coord.x / 4;
        const threadgroup bfloat *panel = weights + (sub / 2) * 64 * 72 +
            coord.y * 72 + (sub % 2) * 32;
        STEEL_PRAGMA_UNROLL
        for (short phase = 0; phase < 8; ++phase) {
            using Fragment = Frag::dtype_frag_t<bfloat>;
            const int col = k + sub * 32 + 4 * phase;
            const int off = striped ? (col / 16) * (M * 16) + coord.y * 16 + col % 16
                                    : coord.y * K + col;
            Fragment a = Fragment(0);
            if (coord.y < count) {
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 4; ++i) a[i] = x[off+i];
            }
            STEEL_PRAGMA_UNROLL
            for (short pair = 0; pair < 4; pair += 2) {
                Fragment b[2];
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 2; ++j) {
                    STEEL_PRAGMA_UNROLL
                    for (short h = 0; h < 2; ++h) {
                        const threadgroup bfloat *src = panel +
                            ((pair + j) * 16 + h * 8) * 72 + phase * 4;
                        STEEL_PRAGMA_UNROLL
                        for (short i = 0; i < 4; ++i) b[j][4*h+i] = src[i];
                    }
                }
                Frag::mma(sums.frag_at(0, pair), sums.frag_at(0, pair+1),
                    a, metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
            }
        }
        if (coord.y < count) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
                float4 v;
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 4; ++i) v[i] = sums.val_frags[j][i];
                parts[stripe+j] = v;
            }
        }
    }

    // After the staging barrier, group zero adds the eight stripes in
    // verifier order before the existing BF16 (or BF16 SwiGLU) epilogue.
    void finish(thread Tile& acc) const thread {
        if (coord.y >= count) return;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
            float4 v = parts[j];
            STEEL_PRAGMA_UNROLL
            for (short p = 1; p < 8; ++p) v += parts[p * 64 + j];
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 4; ++i) acc.val_frags[j][i] = v[i];
        }
    }
};

// QG, attention output, gate/up and down all have K >= 1024 and
// K % 128 == 0. The narrow KV products keep their original kernels.
// 8 KiB for stripes plus 18 KiB for double-buffered weights.
template <bool fused>
[[kernel]] void glimmer_decision_tile(
    device const uint *w, device const bfloat *x, device bfloat *out,
    constant int &K, constant int &N, constant int &M, constant int &count,
    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat weights[2 * 64 * 72];
    threadgroup float4 parts[8 * 64];
    // Exactly lanes 0..15 have coord.y < 4 in a BaseNAXFrag.
    GlimmerMarkers<fused> markers{parts + (lane % 16) * 4,
                                  BaseNAXFrag::get_coord(), short(count)};
    const int offset = fused && sg >= 2 && sg < 4 ? (K / 64) * N * 17 : 0;
    const device bfloat* unused = (const device bfloat*)w;
    using Epilogue = conditional_t<fused, NaxSwiGLU, void>;
    qmm_t_nax_staged_impl<bfloat, 64, 8, bfloat, 64, 64, 64, 16,
                          Epilogue, fused, false, true, GlimmerMarkers<fused>>(
        w + offset, unused, unused, x, out, weights,
        K, N, M, K, tile, sg, lane, nullptr, 64, &markers);
}
instantiate_kernel("glimmer_decision_matrix", glimmer_decision_tile, false)
instantiate_kernel("glimmer_decision_mlp", glimmer_decision_tile, true)
