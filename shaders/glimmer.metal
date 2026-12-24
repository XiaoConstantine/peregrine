// Glimmer 1.5. Preserve MLX's operand types including BF16 rounding
// between norm, gate, activation and residual operations. Reduction order
// follows MLX 0.32.5 (MIT, see LICENSE-MLX).
#include "qwen4.h"

constant constexpr uint D = 6656;
constant constexpr uint Q = 4096;
constant constexpr uint F = 19968;
constant constexpr uint KV = 256;
constant constexpr uint G = 2 * Q;
constant constexpr uint H = 128;

kernel void glimmer_embed(
    device const uchar *w, device const bfloat *s, device const bfloat *b,
    device const uint *ids, device bfloat *x, constant uint &bits,
    uint i [[thread_position_in_grid]]) {
    uint j = ids[i / D] * D + i % D;
    uchar q = bits == 8 ? w[j] : (w[j >> 1] >> ((j & 1) * 4)) & 15;
    x[i] = s[j / 64] * q + b[j / 64];
}

// Each lane owns the same four (or eight) values as rms_looped.
// Exactly 32 simdgroups participate.
static inline float gl_inv(thread const bfloat *a, float eps,
                           threadgroup float *sums, uint lid, uint lane, uint sg) {
    float sum = 0;
    for (uint i = 0; i < 8; ++i) {
        float x = float(a[i]);
        sum += x * x;
    }
    sum = simd_sum(sum);
    if (lane == 0) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = precise::rsqrt(simd_sum(sums[lane]) / float(D) + eps);
    return inv;
}

// Wide verification consumes 32 rows at a time. Transpose 8-value
// runs inside each 32x128 tile so all lanes read adjacent bytes. This
// permutation is applied at the existing store, never in-place.
static inline uint glimmer_wide_offset(uint row, uint col) {
    return (col >> 7) * 4096 + (col >> 3 & 3) * 1024 + (row >> 3) * 256 +
           (row & 7) * 32 + (col >> 5 & 3) * 8 + (col & 7);
}

// Mode 3 is mode 1 with a wide output layout.
// mode 0: scaleless embedding. 1: zero-centered. 2: regular learned.
kernel void glimmer_norm(
    device const bfloat *x, device const bfloat *w, device bfloat *out,
    constant uint &mode,
    uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[32];
    uint k = lid * 4;
    x += row * D;
    out += mode == 3 ? 0 : row * D;
    bfloat vals[8] = {};
    for (uint i = 0; i < 8; ++i) {
        uint j = k + (i / 4) * 4096 + (i % 4);
        if (j < D) vals[i] = x[j];
    }
    float inv = gl_inv(vals, 1e-5f, sums, lid, lane, sg);
    for (uint i = 0; i < 8; ++i) {
        uint j = k + (i / 4) * 4096 + (i % 4);
        if (j < D) {
            bfloat h = bfloat(vals[i] * inv);
            const uint dst = mode == 3 ? glimmer_wide_offset(row, j) : j;
            out[dst] = mode == 0 ? h : ((mode == 1 || mode == 3) ? bfloat(1) + w[j] : w[j]) * h;
        }
    }
}

// Merge both normalizations at a branch boundary. The next sublayer
// consumes pre, the residual and optional hidden-state taps consume x.
kernel void glimmer_residual(
    device bfloat *x, device const bfloat *branch, device const bfloat *post,
    device const bfloat *next, device bfloat *pre, constant uint &layout,
    uint rows [[threadgroups_per_grid]],
    uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[32], next_sums[32];
    uint k = lid * 4;
    x += row * D;
    branch += row * D;
    // 0 feeds the next layer, 1 the vocabulary head, 2 the tiled MLP.
    // Independent scratch lets each reduction use a single barrier.
    const bool striped = layout == 2;
    const bool wide = layout == 3 || layout == 4;
    pre += wide ? 0 : row * (striped ? 16 : D);
    bfloat v[8] = {};
    for (uint i = 0; i < 8; ++i) {
        uint j = k + (i / 4) * 4096 + (i % 4);
        if (j < D) v[i] = branch[j];
    }
    float inv = gl_inv(v, 1e-8f, sums, lid, lane, sg);
    for (uint i = 0; i < 8; ++i) {
        uint j = k + (i / 4) * 4096 + (i % 4);
        if (j < D) {
            bfloat h = bfloat(v[i] * inv);
            // MLX materializes the BF16 RMSNorm result before the add.
            // Metal may contract a single BF16 expression even without fast math.
            bfloat scaled = (bfloat(1) + post[j]) * h;
            v[i] = x[j] + scaled;
            x[j] = v[i];
        }
    }
    inv = gl_inv(v, 1e-5f, next_sums, lid, lane, sg);
    for (uint i = 0; i < 8; ++i) {
        uint j = k + (i / 4) * 4096 + (i % 4);
        if (j < D) {
            uint out = striped ? (j & ~15u) * rows + (j % 16) : j;
            if (wide) out = glimmer_wide_offset(row, j);
            pre[out] = ((layout == 1 || layout == 4) ? next[j] : bfloat(1) + next[j]) * bfloat(v[i] * inv);
        }
    }
}

// Half-split RoPE, with absolute (never window-relative) position.
static inline bfloat gl_rope(float x, uint col, uint pos) {
    float other = simd_shuffle_xor(x, ushort(16));
    float theta = float(pos) * exp2(-(float(col & 63) / 64.0f) * 18.931568569324174f);
    float c = fast::cos(theta);
    float s = fast::sin(theta);
    return bfloat(col < 64 ? x * c - other * s : other * s + x * c);
}

// A threadgroup is one head. The two K groups also append V.
// Prefill uses a different K reduction for the much narrower K/V
// projections, so only projections sharing a reduction are paired.
kernel void glimmer_qk(
    device const bfloat *proj, device const bfloat *kv, device bfloat *q, device bfloat *k, device bfloat *v,
    constant uint &offset, constant uint &mode, device const uint *depth,
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // 0 global, 1 sliding, 2 final global layer during prompt prefill.
    // 3 sliding verification, where sibling rows use the same position.
    const bool kv_only = mode == 2;
    uint row = kv_only ? group / 2 : group / 34;
    uint head = kv_only ? 32 + group % 2 : group % 34;
    uint col = lane * 4;
    const uint position = offset + (mode == 3 ? (depth[row] & 255u) : row);
    bool key = head >= 32;
    uint qidx = row * Q + head * H + col;
    uint kidx = row * KV + (head % 2) * H + col;
    device const bfloat *src = key ? kv + row * KV + kidx : proj + row * G + head * H + col;
    device bfloat *dst = key ? k + kidx : q + qidx;
    float sum = 0;
    for (uint i = 0; i < 4; ++i) {
        float x = float(src[i]);
        sum += x * x;
    }
    float inv = precise::rsqrt(simd_sum(sum) / 128.0f + 1e-5f);
    for (uint i = 0; i < 4; ++i) {
        bfloat x = bfloat(float(src[i]) * inv);
        if (!key) x *= bfloat(3.87f);
        dst[i] = (mode & 1) ? gl_rope(float(x), col + i, position) : x;
        if (key) v[kidx + i] = src[KV + i];
    }
}

kernel void glimmer_gate(
    device bfloat *attn, device const bfloat *proj,
    uint i [[thread_position_in_grid]]) {
    bfloat gate = proj[(i / Q) * G + Q + (i % Q)];
    attn[i] *= qwen4_sigmoid(gate);
}

kernel void glimmer_swiglu(
    device const bfloat *gu, device bfloat *act,
    uint i [[thread_position_in_grid]]) {
    uint j = (i / F) * (2 * F) + i % F;
    act[i] = qwen4_silu(gu[j]) * gu[j + F];
}

kernel void glimmer_gate32(
    device const bfloat *attn, device const bfloat *proj, device bfloat *out,
    uint i [[thread_position_in_grid]]) {
    const bfloat gate = proj[(i / Q) * G + Q + (i % Q)];
    out[glimmer_wide_offset(i / Q, i % Q)] = attn[i] * qwen4_sigmoid(gate);
}

kernel void glimmer_swiglu32(
    device const bfloat *gu, device bfloat *act,
    uint i [[thread_position_in_grid]]) {
    const uint j = (i / F) * (2 * F) + i % F;
    act[glimmer_wide_offset(i / F, i % F)] = qwen4_silu(gu[j]) * gu[j + F];
}

// The hidden state captured after a layer is the unnormalized residual.
kernel void glimmer_tap(
    device const bfloat4 *x, device bfloat4 *features, constant uint &row_stride,
    uint i [[thread_position_in_grid]]) {
    features[(i / (D/4)) * (row_stride/4) + i % (D/4)] = x[i];
}

// Apply the output multiplier and cap before the shared BF16
// log-probability reduction, including its tie-breaking rule.
kernel void glimmer_logits(device bfloat *out, uint i [[thread_position_in_grid]]) {
    bfloat scaled = out[i] * bfloat(0.19611613513818404f);
    out[i] = bfloat(precise::tanh(float(scaled / bfloat(20)))) * bfloat(20);
}

// The sliding layers and optional DFlash captures are contiguous slabs.
// Compact past data in one dispatch. The source and destination spans are
// always disjoint, including at exactly two complete windows.
kernel void glimmer_copy_rows(
    device const uint4 *src, device uint4 *dst, constant uint &span,
    constant uint &src_stride, constant uint &dst_stride,
    uint i [[thread_position_in_grid]]) {
    uint group = i / span;
    dst[group * dst_stride + i % span] = src[group * src_stride + i % span];
}

// Only the lead stream is already in place. Publish the other streams'
// verified rows to their own shared storage before releasing the batch.
kernel void glimmer_publish(
    device const uint4 *logits, device const uint *best,
    device uint4 *out, device uint *ids,
    constant uint &first, constant uint &rows, uint i [[thread_position_in_grid]]) {
    out[i] = logits[first * (202048 / 8) + i];
    if (i < rows) ids[i] = best[first + i];
}
