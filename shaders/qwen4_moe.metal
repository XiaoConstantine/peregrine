#include "qwen4.h"

// Qwen4 sparse MoE for one decode token (mlx-lm qwen4_exp SparseMoeBlock):
//   logits = x.astype(f32) @ router.T                     [256] f32
//   idx    = argpartition(-logits)[:8]                    MLX sorts: stable
//   w      = softmax(logits[idx])                         [8] f32
//   out    = sum_i(f32(expert_idx[i](x)) * w[i]).astype(bf16)
//   y      = out + sigmoid(shared_expert_gate(x)) * shared_expert(x)
// The q4 projections run in qwen4_linear.metal.

constant constexpr uint QWEN4_TOP_K = 8;

// MLX's gemv for M=1 with a transposed f32 matrix (kernels/gemv.h,
// GEMVKernel<float, float, BM=4, BN=1, SM=1, SN=32, TM=4, TN=4>; MIT, see
// LICENSE-MLX), which matmul picks for N=256, K=2048. The BF16 router weight
// and input widen to f32 exactly, as their astype does. Each 128-thread
// threadgroup is four SIMD groups of 4 rows; lane l reads k = 128i + 4l + t.
// Requires in_dim % 128 == 0 and out_dim % 4 == 0.
kernel void qwen4_router_f32(
    device const bfloat *mat [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device float *logits [[buffer(2)]],
    constant uint &in_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int TM = 4;
    constexpr int TN = 4;
    uint out_row = tg * 16 + simd_gid * TM;
    if (out_row >= out_dim) return;
    mat += ulong(out_row) * in_dim;

    float result[TM] = {0};
    float inter[TN];
    float v_coeff[TN];
    for (uint bn = lane * TN; bn < in_dim; bn += 32 * TN) {
        for (int tn = 0; tn < TN; tn++) v_coeff[tn] = float(x[bn + tn]);
        for (int tm = 0; tm < TM; tm++) {
            for (int tn = 0; tn < TN; tn++) inter[tn] = float(mat[tm * in_dim + bn + tn]);
            for (int tn = 0; tn < TN; tn++) {
                result[tm] += inter[tn] * v_coeff[tn];
            }
        }
    }

    for (int tm = 0; tm < TM; tm++) {
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            result[tm] += simd_shuffle_down(result[tm], sn);
        }
    }
    if (lane == 0) {
        for (int tm = 0; tm < TM; tm++) logits[out_row + tm] = result[tm];
    }
}

// Whether expert (a, ia) sorts before (b, ib) in MLX's stable ascending sort
// of -logits: larger logits first, NaN last, ties by index.
static inline bool qwen4_precedes(float a, uint ia, float b, uint ib) {
    const bool an = isnan(a);
    const bool bn = isnan(b);
    if (an != bn) return bn;
    if (!an && a != b) return a > b;
    return ia < ib;
}

// One SIMD group per row: the top 8 experts in MLX's order, then MLX's softmax over
// their logits (softmax_single_row<float> for axis 8: lanes 0 and 1 hold 4
// values each, the rest -inf).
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
    float picked[QWEN4_TOP_K];
    uint taken = 0; // bit j: expert lane + 32j is already picked
    for (uint k = 0; k < QWEN4_TOP_K; k++) {
        float best = NAN;
        uint best_i = UINT_MAX;
        for (uint j = 0, i = lane; i < count; j++, i += 32) {
            if (!(taken & (1u << j)) && (best_i == UINT_MAX || qwen4_precedes(logits[i], i, best, best_i))) {
                best = logits[i];
                best_i = i;
            }
        }
        for (ushort m = 16; m >= 1; m >>= 1) {
            const float other = simd_shuffle_xor(best, m);
            const uint other_i = simd_shuffle_xor(best_i, m);
            if (other_i != UINT_MAX && (best_i == UINT_MAX || qwen4_precedes(other, other_i, best, best_i))) {
                best = other;
                best_i = other_i;
            }
        }
        if (best_i % 32 == lane) taken |= 1u << (best_i / 32);
        picked[k] = best;
        if (lane == 0) experts[k] = best_i;
    }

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
