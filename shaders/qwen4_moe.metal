#include "qwen4_qmv.h"

// Qwen4 sparse MoE for one decode token (mlx-lm qwen4_exp SparseMoeBlock):
//   logits = x.astype(f32) @ router.T                     [256] f32
//   idx    = argpartition(-logits)[:8]                    MLX sorts: stable
//   w      = softmax(logits[idx])                         [8] f32
//   out    = sum_i(f32(expert_idx[i](x)) * w[i]).astype(bf16)
//   y      = out + sigmoid(shared_expert_gate(x)) * shared_expert(x)
// Decode fuses the q4 projections with SwiGLU and the final weighted sum.

constant constexpr uint QWEN4_TOP_K = 8;

// MLX's gemv for M=1 with a transposed f32 matrix (kernels/gemv.h,
// GEMVKernel<float, float, BM=4, BN=1, SM=1, SN=32, TM=4, TN=4>; MIT, see
// LICENSE-MLX), which matmul picks for N=256, K=2048. The BF16 router weight
// and input widen to f32 exactly, as their astype does. Give each row
// its own SIMD group for parallelism, keeping k = 128i + 4l + t per lane.
kernel void qwen4_router_f32(
    device const bfloat *mat [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device float *logits [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x * simds + sg;
    x += tg.y * 2048;
    logits += tg.y * 256;
    mat += row * 2048;
    float result = 0;
    for (uint k = lane * 4; k < 2048; k += 128) {
        for (uint t = 0; t < 4; t++) result += float(mat[k + t]) * float(x[k + t]);
    }
    for (ushort sn = 16; sn >= 1; sn >>= 1) result += simd_shuffle_down(result, sn);
    if (lane == 0) logits[row] = result;
}

// Unsigned keys let a SIMD maximum find the winning logit. NaNs sort
// below -inf, signed zeros tie, and 0 is reserved for removed experts.
static inline uint qwen4_logit_key(float v) {
    if (isnan(v)) return 1;
    const uint bits = as_type<uint>(v == 0 ? 0.0f : v);
    return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}

// Cache the row in registers. Resolve ties by reducing the original
// indices of all lanes with a winning key, then remove just that index.
template <uint N>
METAL_FUNC void qwen4_pick_experts(device const float *logits, device uint *experts,
                                    thread float *picked, uint count, uint lane) {
    uint keys[N];
    for (uint j = 0; j < N; ++j) {
        const uint i = lane + 32 * j;
        keys[j] = i < count ? qwen4_logit_key(logits[i]) : 0;
    }
    for (uint k = 0; k < QWEN4_TOP_K; ++k) {
        uint key = 0;
        for (uint j = 0; j < N; ++j) key = max(key, keys[j]);
        key = simd_max(key);
        uint i = UINT_MAX;
        for (uint j = 0; j < N; ++j) if (key == keys[j]) i = min(i, lane + 32 * j);
        i = simd_min(i);
        for (uint j = 0; j < N; ++j) if (i == lane + 32 * j) keys[j] = 0;
        picked[k] = logits[i];
        if (lane == 0) experts[k] = i;
    }
}

// One SIMD group per row: the top 8 experts in MLX's order, then MLX's softmax over
// their logits (softmax_single_row<float> for axis 8: lanes 0 and 1 hold 4
// values each, the rest -inf).
METAL_FUNC void qwen4_topk(
    device const float *logits, device uint *experts, device float *weights,
    uint count, uint lane)
{
    float picked[QWEN4_TOP_K];
    if (count == 256) qwen4_pick_experts<8>(logits, experts, picked, 256, lane);
    else qwen4_pick_experts<32>(logits, experts, picked, count, lane);

    float ld[4];
    for (uint i = 0; i < 4; i++) ld[i] = lane < 2 ? picked[lane * 4 + i] : -INFINITY;
    float maxval = -FLT_MAX;
    for (uint i = 0; i < 4; i++) maxval = (maxval < ld[i]) ? ld[i] : maxval;
    maxval = simd_max(maxval);
    float normalizer = 0;
    for (uint i = 0; i < 4; i++) {
        const float exp_x = fast::exp(ld[i] - maxval);
        ld[i] = exp_x;
        normalizer += exp_x;
    }
    normalizer = 1 / simd_sum(normalizer);
    if (lane < 2) {
        for (uint i = 0; i < 4; i++) weights[lane * 4 + i] = ld[i] * normalizer;
    }
}

kernel void qwen4_moe_topk_f32(
    device const float *logits [[buffer(0)]],
    device uint *experts [[buffer(1)]],
    device float *weights [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    logits += row * count;
    experts += row * QWEN4_TOP_K;
    weights += row * QWEN4_TOP_K;
    qwen4_topk(logits, experts, weights, count, lane);
}

// One SIMD group selects the experts. The other computes the shared
// expert's single gate with the same four 512-wide blocks as qmv_fast.
// Both can run alongside the shared expert's down projection.
kernel void qwen4_moe_route_gate(
    device const float *logits [[buffer(0)]],
    device uint *experts [[buffer(1)]],
    device float *weights [[buffer(2)]],
    device const uchar *w [[buffer(3)]],
    device const bfloat *scales [[buffer(4)]],
    device const bfloat *biases [[buffer(5)]],
    device const bfloat *x [[buffer(6)]],
    device bfloat *gate [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (sg == 0) {
        qwen4_topk(logits + row * 256, experts + row * QWEN4_TOP_K,
                   weights + row * QWEN4_TOP_K, 256, lane);
        return;
    }
    float result = 0;
    for (uint k = lane * 16; k < 2048; k += 512) {
        float xv[16];
        const float sum = qwen4_load_x<16>(x + row * 2048 + k, xv);
        result += qwen4_qdot<16>(w + k / 2, xv, scales[k / 64], biases[k / 64], sum);
    }
    result = simd_sum(result);
    if (lane == 0) gate[row] = bfloat(result);
}

// out = silu(gate) * up, all BF16 (mlx-lm swiglu).
kernel void qwen4_swiglu_bf16(
    device const bfloat *gate [[buffer(0)]],
    device const bfloat *up [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const bfloat act = qwen4_silu(gate[i]);
    out[i] = act * up[i];
}

// Sort slots by expert. order[p] is the token at sorted position p and
// inv[s] is the position of slot s. Native kernels also get a tile list
// (expert, start, count) so they never have to scan all expert offsets.
// With tile_rows == 0 the MLX gather kernel needs only the offsets.
// Order within each expert has no effect on the dot products.
kernel void qwen4_moe_sort(
    device const uint *ids [[buffer(0)]],
    device uint *order [[buffer(1)]],
    device uint *inv [[buffer(2)]],
    device uint *groups [[buffer(3)]],
    constant uint &slots [[buffer(4)]],
    constant uint &tile_rows [[buffer(5)]],
    uint experts [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint counts[1024];
    threadgroup uint2 totals[32];
    const uint e = simd * 32 + lane;
    atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = e; s < slots; s += experts)
        atomic_fetch_add_explicit(&counts[ids[s]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = atomic_load_explicit(&counts[e], memory_order_relaxed);
    const uint2 sizes = uint2(n, tile_rows ? (n + tile_rows - 1) / tile_rows : 0);
    uint2 p = simd_prefix_exclusive_sum(sizes);
    const uint2 total = simd_sum(sizes);
    if (lane == 0) totals[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < simd; ++i) p += totals[i];
    if (tile_rows == 0) {
        groups[e] = p.x;
    } else {
        device uint4 *tiles = (device uint4 *)groups;
        for (uint i = 0; i < sizes.y; ++i)
            tiles[1 + p.y + i] = uint4(e, p.x + tile_rows * i, min(n - tile_rows * i, tile_rows), 0);
        if (e + 1 == experts) tiles[0] = uint4(p.y + sizes.y, 0, 0, 0);
    }
    atomic_store_explicit(&counts[e], p.x, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = e; s < slots; s += experts) {
        const uint dst = atomic_fetch_add_explicit(&counts[ids[s]], 1, memory_order_relaxed);
        order[dst] = s / QWEN4_TOP_K;
        inv[s] = dst;
    }
}

// xs[p, d] = x[order[p], d]: each sorted slot's token row.
kernel void qwen4_moe_gather_rows_bf16(
    device const bfloat4 *x [[buffer(0)]],
    device const uint *order [[buffer(1)]],
    device bfloat4 *xs [[buffer(2)]],
    constant uint &hidden [[buffer(3)]],
    constant uint &count [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    xs[i] = x[order[i / hidden] * hidden + i % hidden];
}

// Whether `routed` is in sorted slot order (gather_qmm_rhs), read back
// through `inv` as mlx-lm's _scatter_unsort does.
constant bool qwen4_sorted [[function_constant(2)]];

// y[r, d] = bf16(sum_i f32(routed[r, i, d]) * w[r, i]) + sigmoid(gate[r]) *
// shared[r, d]; `count` is rows * hidden.
// MLX multiplies in one kernel, then col_reduce_small sums the 8 terms in
// order, each first added to 0, so every step stays a separate statement.
kernel void qwen4_moe_combine_bf16(
    device const bfloat *routed [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device const bfloat *shared [[buffer(2)]],
    device const bfloat *shared_gate [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &hidden [[buffer(5)]],
    constant uint &count [[buffer(6)]],
    device const uint *inv [[buffer(7), function_constant(qwen4_sorted)]],
    uint i_out [[thread_position_in_grid]])
{
    if (i_out >= count) return;
    const uint r = i_out / hidden, d = i_out % hidden;
    weights += r * QWEN4_TOP_K;
    float total = 0;
    for (uint i = 0; i < QWEN4_TOP_K; i++) {
        const uint slot = r * QWEN4_TOP_K + i;
        const uint row = qwen4_sorted ? inv[slot] : slot;
        const float product = float(routed[row * hidden + d]) * weights[i];
        const float term = product + 0.0f;
        total = term + total;
    }
    const bfloat scaled = qwen4_sigmoid(shared_gate[r]) * shared[i_out];
    y[i_out] = bfloat(total) + scaled;
}

// Single-token decode. Reuse each 512-element input block between
// projections, rounding both results to BF16 before applying SwiGLU.
constant bool qwen4_routed [[function_constant(3)]];

kernel void qwen4_moe_pair(
    device const uchar *gate [[buffer(0)]],
    device const bfloat *gs [[buffer(1)]],
    device const bfloat *gb [[buffer(2)]],
    device const uchar *up [[buffer(3)]],
    device const bfloat *us [[buffer(4)]],
    device const bfloat *ub [[buffer(5)]],
    device const bfloat *x [[buffer(6)]],
    device bfloat *act [[buffer(7)]],
    device const uint *ids [[buffer(8), function_constant(qwen4_routed)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint out = tg.x * simds + sg;
    x += tg.y * 2048;
    act += tg.y * (qwen4_routed ? QWEN4_TOP_K : 1) * 512;
    if (qwen4_routed) ids += tg.y * QWEN4_TOP_K;
    const uint row = qwen4_routed ? ids[out / 512] * 512 + out % 512 : out;
    const bfloat2 v = qwen4_qmv_pair(gate, gs, gb, up, us, ub, x, row, lane);
    if (lane == 0) act[out] = qwen4_silu(v.x) * v.y;
}

// One SIMD group owns R output features through all eight experts.
// Keep the rounded projections in registers and accumulate in the
// original slot order, including the separately rounded products.
template<uint R>
kernel void qwen4_moe_down_combine(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const uint *ids [[buffer(3)]],
    device const bfloat *act [[buffer(4)]],
    device const float *weights [[buffer(5)]],
    device const bfloat *shared [[buffer(6)]],
    device const bfloat *shared_gate [[buffer(7)]],
    device bfloat *y [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint out = (tg.x * simds + sg) * R;
    ids += tg.y * QWEN4_TOP_K;
    act += tg.y * QWEN4_TOP_K * 512;
    weights += tg.y * QWEN4_TOP_K;
    shared += tg.y * 2048;
    shared_gate += tg.y;
    y += tg.y * 2048;
    float total[R] = {};
    #pragma clang loop unroll(disable)
    for (uint slot = 0; slot < QWEN4_TOP_K; ++slot) {
        const uint row = ids[slot] * 2048 + out;
        float xv[16];
        const float sum = qwen4_load_x<16>(act + slot * 512 + lane * 16, xv);
        for (uint r = 0; r < R; ++r) {
            const uint i = (row + r) * 8 + lane / 4;
            const float v = qwen4_qdot<16>(w + (row + r) * 256 + lane * 8, xv, scales[i], biases[i], sum);
            const bfloat result = bfloat(simd_sum(v));
            const float product = float(result) * weights[slot];
            const float term = product + 0.0f;
            total[r] = term + total[r];
        }
    }
    if (lane == 0) {
        const bfloat gate = qwen4_sigmoid(shared_gate[0]);
        for (uint r = 0; r < R; ++r) {
            const bfloat scaled = gate * shared[out + r];
            y[out + r] = bfloat(total[r]) + scaled;
        }
    }
}

template [[host_name("qwen4_moe_down_2")]] kernel decltype(qwen4_moe_down_combine<2>) qwen4_moe_down_combine<2>;
template [[host_name("qwen4_moe_down_4")]] kernel decltype(qwen4_moe_down_combine<4>) qwen4_moe_down_combine<4>;
