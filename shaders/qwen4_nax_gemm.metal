// Fixed Qwen4 dimensions, using MLX's Steel NAX tiles (see LICENSE-MLX).
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"

using namespace mlx::steel;

// BF16 inputs widen exactly. Keep both partial sums on the same SIMD group
// when MLX splits the router's reduction into two 1024-column products.
template <bool Full>
kernel void qwen4_router(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *w [[buffer(1)]],
    device float *logits [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]) {
    const uint row = tile.y * 32, col = tile.x * 32;
    const short rm = short(min(rows - row, 32u));
    x += row * 2048;
    w += col * 2048;
    // A resumed tile has fewer physical rows but the same K reduction.
    const int k = Full || rows >= 1024 ? 2048 : 1024;
    auto d = gemm_loop<bfloat, 32, 32, 32, 256, false, true, false, true, true>(
        x, w, 2048, 2048, k, k / 256, rm, 32);
    if (k == 1024) {
        auto tail = gemm_loop<bfloat, 32, 32, 32, 256, false, true, false, true, true>(
            x + k, w + k, 2048, 2048, k, k / 256, rm, 32);
        for (int i = 0; i < 4; ++i) d.val_frags[i] += tail.val_frags[i];
    }
    d.store_rows(logits + row * 256 + col, 256, rm);
}

template [[host_name("qwen4_router_nax")]] kernel decltype(qwen4_router<false>) qwen4_router<false>;
template [[host_name("qwen4_router_full_nax")]] kernel decltype(qwen4_router<true>) qwen4_router<true>;

// Grouped-query attention. Q and output are [row,head,256], scores are
// [head,row,key], and eight query heads share a KV cache head.
kernel void qwen4_qk_nax(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k [[buffer(1)]],
    device bfloat *scores [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &keys [[buffer(4)]],
    constant uint &kv_stride [[buffer(5)]],
    uint3 tile [[threadgroup_position_in_grid]]) {
    const uint row = tile.y * 32, col = tile.x * 32, h = tile.z;
    const short rm = short(min(rows - row, 32u)), rn = short(min(keys - col, 32u));
    auto s = gemm_loop<bfloat, 32, 32, 32, 256, false, true, false, false, true>(
        q + row * 4096 + h * 256, k + (h / 8) * kv_stride + col * 256,
        4096, 256, 256, 1, rm, rn);
    s.store_safe(scores + (h * rows + row) * keys + col, keys, short2(rn, rm));
}

// For 5..15 rows MLX uses gemv_wide with 16 or 32 lanes per dot product.
kernel void qwen4_qk_wide(
    const device bfloat4 *q [[buffer(0)]],
    const device bfloat4 *k [[buffer(1)]],
    device bfloat *scores [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &keys [[buffer(4)]],
    constant uint &kv_stride [[buffer(5)]],
    uint3 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tile.y, col = tile.x, h = tile.z;
    q += (row * 16 + h) * 64;
    k += (h / 8) * (kv_stride / 4) + col * 64;
    const ushort lanes = (rows <= 5 || keys <= 64) ? 32 : 16;
    float sum = 0;
    for (ushort i = lane; i < 64; i += lanes) sum += dot(float4(k[i]), float4(q[i]));
    for (ushort off = lanes / 2; off > 0; off >>= 1) sum += simd_shuffle_down(sum, off);
    if (lane == 0) scores[(h * rows + row) * keys + col] = bfloat(sum);
}

kernel void qwen4_pv_nax(
    const device bfloat *probs [[buffer(0)]],
    const device bfloat *v [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &keys [[buffer(4)]],
    constant uint &kv_stride [[buffer(5)]],
    uint3 tile [[threadgroup_position_in_grid]]) {
    const uint row = tile.y * 32, col = tile.x * 32, h = tile.z;
    const short rm = short(min(rows - row, 32u));
    auto d = gemm_loop<bfloat, 32, 32, 32, 256, false, false, false, true, false>(
        probs + (h * rows + row) * keys, v + (h / 8) * kv_stride + col,
        keys, 256, keys, keys / 256, rm, 32);
    d.store_rows(out + row * 4096 + h * 256 + col, 4096, rm);
}

// Each query has four heads. Prefill shares a 32-block key tile over
// 16 queries. Keep the smaller tile for short inputs. Both reductions
// add heads in the same FP32 order before MLX's top-512 selection.
template <uint Queries>
kernel void qwen4_index_tile(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *keys [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tile.y * Queries, block = tile.x * 32;
    const short rm = short(min(rows - row, Queries)), rn = short(min(n - block, 32u));
    auto d = gemm_loop<bfloat, Queries * 4, 32, 32, 128, false, true, false, false, true>(
        q + row * 512, keys + block * 128, 128, 128, 128, 1, rm * 4, rn);
    threadgroup float dots[Queries * 4 * 32];
    d.template store<float, 32, 1>(dots);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= rn) return;
    for (short i = 0; i < rm; ++i) {
        float sum = 0.0f;
        for (short h = 0; h < 4; ++h) sum += max(dots[(i * 4 + h) * 32 + lane], 0.0f);
        scores[(row + i) * n + block + lane] = sum / 11.313708498984761f;
    }
}

template [[host_name("qwen4_index_scores_nax")]] kernel decltype(qwen4_index_tile<4>) qwen4_index_tile<4>;
template [[host_name("qwen4_index_scores_prefill_nax")]] kernel decltype(qwen4_index_tile<16>) qwen4_index_tile<16>;
#endif
