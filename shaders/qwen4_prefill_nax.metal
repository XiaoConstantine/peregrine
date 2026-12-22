// MLX v0.32.5, kernels/quantized_nax.metal (MIT, see LICENSE-MLX).
// Only the affine BF16, group-64, four-bit variants used by Qwen4.
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"
#include "qwen4.h"

// clang-format off
instantiate_kernel("qwen4_qmv_nax", affine_qmv_nax, bfloat16_t, 64, 4, 8, 32)
instantiate_kernel("qwen4_qmm_nax", affine_qmm_t_nax, bfloat16_t, 64, 4, false, true, false, 64, 64, 64, 4, 1)
instantiate_kernel("qwen4_qmm_nax_splitk", affine_qmm_t_nax_splitk, bfloat16_t, 64, 4, false, true, false, 64, 64, 64, 4, 1)
instantiate_kernel("qwen4_qmm_nax_tail32", affine_qmm_t_nax, bfloat16_t, 64, 4, false, false, false, 32, 64, 64, 2, 2)
// clang-format on

// The hyper-connection projection has 260 outputs. Shift the last 64-column
// tile left to fit the weights, shortening the preceding store to four
// columns. Each destination is written exactly once, with no padded weights.
kernel void qwen4_qmm_nax_tail64(
    const device uint *w [[buffer(0)]],
    const device bfloat *scales [[buffer(1)]],
    const device bfloat *biases [[buffer(2)]],
    const device bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant int &k [[buffer(5)]],
    constant int &n [[buffer(6)]],
    constant int &m [[buffer(7)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int col = min(int(tile.x) * 64, n - 64);
    const int count = col == n - 64 ? 64 : min(64, n - 64 - col);
    threadgroup bfloat weights[2 * 64 * (64 + 8)];
    const size_t base = size_t(col) * k;
    qmm_t_nax_staged_impl<bfloat, 64, 4>(
        w + base / 8, scales + base / 64, biases + base / 64,
        x, y + col, weights, k, n, m, k, uint3(0, tile.y, 0), sg, lane, nullptr, count);
}

// Schedule MLX's grouped product one expert at a time, but use the staged
// 64x64 kernel within each tile. Four SIMD groups share two weight tiles,
// prefetching the next 64 columns during the current matrix product.
// The two halves of one 64-column tile hold 32 gate and 32 up
// outputs. Round each projection to BF16 before the activation as usual.
struct ExpertSwiGLU {
    static inline void store(const thread NAXTile<float, 1, 4>& tile,
                             device bfloat* out, int stride, int rows) {
        NAXTile<bfloat, 1, 2> act;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 8; ++j) {
                const bfloat gate = bfloat(tile.val_frags[i][j]);
                const bfloat up = bfloat(tile.val_frags[i + 2][j]);
                act.val_frags[i][j] = qwen4_silu(gate) * up;
            }
        }
        act.store_rows(out, stride, rows);
    }
};

constant bool gather_tokens [[function_constant(203)]];

// With only a few rows per expert, let each SIMD group own the whole
// 16x32 matrix product. Keeping the Q4 tile in registers avoids staging
// it for three other SIMD groups that often have no rows. The two halves
// of a gathered product give 16 gate and 16 up columns for the same rows.
METAL_FUNC void qwen4_expert_fragment(
    const device bfloat *x, const device uint *w,
    const device bfloat *scales, const device bfloat *biases, device bfloat *y,
    int n, int k, const device uint *tokens, const device uint *up_w,
    const device bfloat *up_s, const device bfloat *up_b,
    uint expert, uint row, uint count, uint col_group) {
    using F = mlx::steel::BaseNAXFrag;
    using Frag = F::dtype_frag_t<bfloat>;
    const short2 coord = F::get_coord();
    const uint col = col_group * (gather_tokens ? 16 : 32);
    const uint r0 = row + min(uint(coord.y), count - 1);
    const uint r1 = row + min(uint(coord.y) + 8, count - 1);
    device const bfloat *x0 = x + (gather_tokens ? tokens[r0] : r0) * k + coord.x;
    device const bfloat *x1 = x + (gather_tokens ? tokens[r1] : r1) * k + coord.x;
    NAXTile<float, 1, 2> acc;
    acc.clear();
    #pragma clang loop unroll(disable)
    for (uint start = 0; start < uint(k); start += 64) {
        // Each lane contributes two rows to each 16x16 weight fragment.
        // Use the same low/high nibble arithmetic as MLX's dequantize.
        bfloat2 affine[2][2];
        for (uint i = 0; i < 2; ++i) {
            const bool up = gather_tokens && i == 1;
            for (uint h = 0; h < 2; ++h) {
                const uint channel = expert * n + col + (gather_tokens ? 0 : i * 16) + coord.y + 8 * h;
                const uint idx = (channel * k + start) / 64;
                affine[i][h] = bfloat2((up ? up_s : scales)[idx], (up ? up_b : biases)[idx]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            const uint first = start + 16 * j;
            Frag a, b[2];
            const bfloat4 v0 = *(device const bfloat4 *)(x0 + first);
            const bfloat4 v1 = *(device const bfloat4 *)(x1 + first);
            for (uint l = 0; l < 4; ++l) {
                a[l] = v0[l];
                a[l + 4] = v1[l];
            }
            for (uint i = 0; i < 2; ++i) {
                device const ushort *words = (device const ushort *)(gather_tokens && i == 1 ? up_w : w);
                for (uint h = 0; h < 2; ++h) {
                    const uint channel = expert * n + col + (gather_tokens ? 0 : i * 16) + coord.y + 8 * h;
                    const ushort bits = words[(channel * k + first + coord.x) / 4];
                    const float scale = affine[i][h].x, bias = affine[i][h].y;
                    for (uint l = 0; l < 4; ++l) {
                        const ushort byte = bits >> (8 * (l / 2));
                        const float sc = (l & 1) ? scale / 16.0f : scale;
                        b[i][4 * h + l] = bfloat(sc * float(half(byte & ((l & 1) ? 0xf0 : 0x0f))) + bias);
                    }
                }
            }
            F::mma(acc.frag_at(0, 0), acc.frag_at(0, 1), a, metal::bool_constant<false>{},
                   b[0], b[1], metal::bool_constant<true>{});
        }
    }
    y += row * n + col;
    if (gather_tokens) {
        NAXTile<bfloat, 1, 1> act;
        for (uint j = 0; j < 8; ++j) {
            const bfloat gate = bfloat(acc.val_frags[0][j]);
            const bfloat up = bfloat(acc.val_frags[1][j]);
            act.val_frags[0][j] = qwen4_silu(gate) * up;
        }
        act.store_rows(y, n, count);
    } else acc.store_rows(y, n, count);
}

kernel void qwen4_experts_nax(
    const device bfloat *x [[buffer(0)]],
    const device uint *w [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    const device uint4 *tiles [[buffer(4)]],
    device bfloat *y [[buffer(5)]],
    constant int &n [[buffer(7)]],
    constant int &k [[buffer(8)]],
    const device uint *tokens [[buffer(10), function_constant(gather_tokens)]],
    const device uint *up_w [[buffer(11), function_constant(gather_tokens)]],
    const device bfloat *up_s [[buffer(12), function_constant(gather_tokens)]],
    const device bfloat *up_b [[buffer(13), function_constant(gather_tokens)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tile.y >= tiles[0].x) return;
    const uint4 desc = tiles[tile.y + 1];
    const uint expert = desc.x, row = desc.y, count = desc.z;
    // A short expert tail needs no shared weight tile. Each of the
    // four SIMD groups owns 16 paired or 32 unpaired columns, so an
    // even threadgroup covers its neighbor too. The 64-column aligned
    // gate/up width and 2048-column down width both give whole pairs.
    if (count <= 16) {
        if ((tile.x & 1u) == 0)
            qwen4_expert_fragment(x, w, scales, biases, y, n, k, tokens, up_w, up_s, up_b,
                                  expert, row, count, tile.x * 2 + sg);
        return;
    }
    threadgroup bfloat weights[2 * 64 * (64 + 8)];
    const size_t base = size_t(expert) * k * n;
    if (gather_tokens) {
        qmm_t_nax_staged_impl<bfloat, 64, 4, bfloat, 64, 64, 64, 16, ExpertSwiGLU>(
            (sg >= 2 ? up_w : w) + base / 8,
            (sg >= 2 ? up_s : scales) + base / 64,
            (sg >= 2 ? up_b : biases) + base / 64,
            x, y + row * n, weights, k, n, count, k,
            uint3(tile.x, 0, 0), sg, lane, tokens + row);
    } else {
        qmm_t_nax_staged_impl<bfloat, 64, 4>(
            w + base / 8, scales + base / 64, biases + base / 64,
            x + row * k, y + row * n, weights, k, n, count, k,
            uint3(tile.x, 0, 0), sg, lane);
    }
}

kernel void qwen4_experts_small_nax(
    const device bfloat *x [[buffer(0)]],
    const device uint *w [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    const device uint4 *tiles [[buffer(4)]],
    device bfloat *y [[buffer(5)]],
    constant int &n [[buffer(7)]],
    constant int &k [[buffer(8)]],
    const device uint *tokens [[buffer(10), function_constant(gather_tokens)]],
    const device uint *up_w [[buffer(11), function_constant(gather_tokens)]],
    const device bfloat *up_s [[buffer(12), function_constant(gather_tokens)]],
    const device bfloat *up_b [[buffer(13), function_constant(gather_tokens)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]]) {
    if (tile.y >= tiles[0].x) return;
    const uint4 desc = tiles[tile.y + 1];
    const uint expert = desc.x, row = desc.y, count = desc.z;
    qwen4_expert_fragment(x, w, scales, biases, y, n, k, tokens, up_w, up_s, up_b,
                          expert, row, count, tile.x * simds + sg);
}
#endif
