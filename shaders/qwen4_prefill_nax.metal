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
#endif
