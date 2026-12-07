#include "qwen4.h"

// Qwen4 full attention for one decode token (mlx-lm qwen4_exp Attention, mask
// None, no image positions), up to the indexer budget, where every key is
// read. 16 query heads and 2 KV heads of 256; RoPE on the first 64 dims.
// The indexer cache is kept up to date on every token.

// mx.fast.rms_norm(x, w) per row (rms_single_row: 4 reads per thread, f32
// sums, then out = w * T(x * inv)). One width/4-thread threadgroup per row;
// row r reads x + r * in_stride and writes out + out_offset + r * out_stride.
kernel void qwen4_rms_rows_bf16(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant float &eps [[buffer(3)]],
    constant uint &width [[buffer(4)]],
    constant uint &in_stride [[buffer(5)]],
    constant uint &out_stride [[buffer(6)]],
    constant uint &out_offset [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    threadgroup float local_inv[1];
    threadgroup float local_sums[32];

    x += row * in_stride + lid * 4;
    float v[4];
    float acc = 0;
    for (uint i = 0; i < 4; i++) {
        v[i] = x[i];
        acc += v[i] * v[i];
    }
    acc = simd_sum(acc);
    if (simd_gid == 0) local_sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) local_sums[simd_gid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
        acc = simd_sum(local_sums[lane]);
        if (lane == 0) local_inv[0] = metal::precise::rsqrt(acc / width + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    out += out_offset + row * out_stride + lid * 4;
    for (uint i = 0; i < 4; i++) {
        out[i] = w[lid * 4 + i] * bfloat(v[i] * local_inv[0]);
    }
}

// mx.fast.rope (rope_single, non-traditional, forward, scale 1) in place on
// the first 64 dims of each row: thread (i, r) rotates dims i and i + 32 of
// row x + base + r * stride at position `pos`. log2_base is log2(theta).
kernel void qwen4_rope_bf16(
    device bfloat *x [[buffer(0)]],
    constant int &pos [[buffer(1)]],
    constant uint &stride [[buffer(2)]],
    constant uint &base [[buffer(3)]],
    constant float &log2_base [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    const uint i = tid % 32;
    const uint r = tid / 32;
    if (r >= rows) return;
    const float d = static_cast<float>(i) / static_cast<float>(32);
    const float inv_freq = metal::exp2(-d * log2_base);
    const float L = 1.0f * static_cast<float>(pos);
    const float theta = L * inv_freq;
    const float costheta = metal::fast::cos(theta);
    const float sintheta = metal::fast::sin(theta);
    device bfloat *row = x + base + r * stride;
    const float x1 = static_cast<float>(row[i]);
    const float x2 = static_cast<float>(row[i + 32]);
    const float rx1 = x1 * costheta - x2 * sintheta;
    const float rx2 = x1 * sintheta + x2 * costheta;
    row[i] = static_cast<bfloat>(rx1);
    row[i + 32] = static_cast<bfloat>(rx2);
}

// dst[dst_offset + r * dst_stride + c] = src[src_offset + r * width + c].
kernel void qwen4_copy_rows_bf16(
    device const bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &width [[buffer(2)]],
    constant uint &src_offset [[buffer(3)]],
    constant uint &dst_stride [[buffer(4)]],
    constant uint &dst_offset [[buffer(5)]],
    constant uint &count [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= count) return;
    const uint r = tid / width;
    const uint c = tid % width;
    dst[dst_offset + r * dst_stride + c] = src[src_offset + tid];
}

// The indexer's block key for the window of 4 raw keys ending at `pos`
// (rows before 0 are zeros): f32 mean as MLX's col_reduce_small sums it (each
// row added to 0, then rows 1..3 added in order), times 1/4, to BF16.
kernel void qwen4_index_pool_bf16(
    device const bfloat *keys [[buffer(0)]],
    device bfloat *pooled [[buffer(1)]],
    constant int &pos [[buffer(2)]],
    uint d [[thread_position_in_grid]])
{
    if (d >= 128) return;
    float rows[4];
    for (int j = 0; j < 4; j++) {
        const int t = pos - 3 + j;
        const float v = t >= 0 ? static_cast<float>(keys[t * 128 + d]) : 0.0f;
        rows[j] = v + 0.0f;
    }
    float total = rows[0];
    for (int j = 1; j < 4; j++) total = rows[j] + total;
    const float mean = total * 0.25f;
    pooled[d] = bfloat(mean);
}

// sdpa_vector (kernels/sdpa_vector.h; MIT, see LICENSE-MLX) for D = V = 256,
// one query token, no mask, no sinks, no window: one 1024-thread threadgroup
// per query head. Key i of KV head h is k + h * head_stride + i * 256.
kernel void qwen4_sdpa_vector_bf16(
    device const bfloat *queries [[buffer(0)]],
    device const bfloat *keys [[buffer(1)]],
    device const bfloat *values [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant int &gqa_factor [[buffer(4)]],
    constant int &N [[buffer(5)]],
    constant uint &head_stride [[buffer(6)]],
    constant float &scale [[buffer(7)]],
    uint head [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
    constexpr int D = 256;
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = D / BD;
    constexpr int inner_stride = BN * D;

    typedef float U;
    thread U q[qk_per_thread];
    thread U k[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    const int kv_head_idx = head / gqa_factor;
    queries += head * D + simd_lid * qk_per_thread;
    keys += kv_head_idx * head_stride + simd_gid * D + simd_lid * qk_per_thread;
    values += kv_head_idx * head_stride + simd_gid * D + simd_lid * v_per_thread;
    out += head * D + simd_gid * v_per_thread;

    for (int i = 0; i < qk_per_thread; i++) q[i] = static_cast<U>(scale) * queries[i];
    for (int i = 0; i < v_per_thread; i++) o[i] = 0;

    U max_score = -FLT_MAX; // Limits<float>::finite_min
    U sum_exp_score = 0;
    for (int i = simd_gid; i < N; i += BN) {
        for (int j = 0; j < qk_per_thread; j++) k[j] = keys[j];
        U score = 0;
        for (int j = 0; j < qk_per_thread; j++) score += q[j] * k[j];
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < v_per_thread; j++) o[j] = o[j] * factor + exp_score * values[j];

        keys += inner_stride;
        values += inner_stride;
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
        for (int i = 0; i < v_per_thread; i++) out[i] = static_cast<bfloat>(o[i]);
    }
}

// sdpa_vector_2pass_1 (kernels/sdpa_vector.h; MIT, see LICENSE-MLX) for
// D = V = 256, GQA 8, one query token, no mask, no sinks, no window. MLX's
// grid is (KV head, block) with one SIMD group per query head; block b reads
// keys b, b + blocks, ... (MLX loads them 4 at a time, in the same order).
// Per query head and block: the BF16 partial output, f32 sum and max.
kernel void qwen4_sdpa_2pass_1_bf16(
    device const bfloat *queries [[buffer(0)]],
    device const bfloat *keys [[buffer(1)]],
    device const bfloat *values [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    device float *sums [[buffer(4)]],
    device float *maxs [[buffer(5)]],
    constant int &blocks [[buffer(6)]],
    constant int &N [[buffer(7)]],
    constant uint &head_stride [[buffer(8)]],
    constant float &scale [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
    constexpr int D = 256;
    constexpr int BD = 32;
    constexpr int per_thread = D / BD;
    constexpr int gqa_factor = 8;

    typedef float U;
    thread U q[per_thread];
    thread U o[per_thread];

    const int kv_head_idx = tg / blocks;
    const int block_idx = tg % blocks;
    const int q_head_idx = gqa_factor * kv_head_idx + simd_gid;
    queries += q_head_idx * D + simd_lid * per_thread;
    keys += kv_head_idx * head_stride + block_idx * D + simd_lid * per_thread;
    values += kv_head_idx * head_stride + block_idx * D + simd_lid * per_thread;
    out += (q_head_idx * blocks + block_idx) * D + simd_lid * per_thread;
    sums += q_head_idx * blocks + block_idx;
    maxs += q_head_idx * blocks + block_idx;

    for (int i = 0; i < per_thread; i++) q[i] = static_cast<U>(scale) * queries[i];
    for (int i = 0; i < per_thread; i++) o[i] = 0;

    U max_score = -FLT_MAX; // Limits<float>::finite_min
    U sum_exp_score = 0;
    for (int i = block_idx; i < N; i += blocks) {
        U score = 0;
        for (int j = 0; j < per_thread; j++) score += q[j] * static_cast<U>(keys[j]);
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < per_thread; j++) o[j] = o[j] * factor + exp_score * static_cast<U>(values[j]);

        keys += blocks * D;
        values += blocks * D;
    }

    if (simd_lid == 0) {
        sums[0] = sum_exp_score;
        maxs[0] = max_score;
    }
    for (int i = 0; i < per_thread; i++) out[i] = static_cast<bfloat>(o[i]);
}

// sdpa_vector_2pass_2 (kernels/sdpa_vector.h; MIT, see LICENSE-MLX) for
// D = 256: one 1024-thread threadgroup per query head merges its `blocks`
// partials (a multiple of 32); SIMD group g takes blocks g, g + 32, ...
kernel void qwen4_sdpa_2pass_2_bf16(
    device const bfloat *partials [[buffer(0)]],
    device const float *sums [[buffer(1)]],
    device const float *maxs [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant int &blocks [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
    constexpr int D = 256;
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;

    typedef float U;
    thread U o[elem_per_thread];
    threadgroup U outputs[BN * BD];

    partials += head * blocks * D + simd_gid * D + simd_lid * elem_per_thread;
    sums += head * blocks;
    maxs += head * blocks;
    out += head * D + simd_gid * elem_per_thread;
    for (int i = 0; i < elem_per_thread; i++) o[i] = 0;

    U sum_exp_score = 0.0;
    U max_score = -FLT_MAX; // Limits<float>::finite_min
    for (int b = 0; b < blocks / BN; ++b) max_score = max(max_score, maxs[simd_lid + BN * b]);
    max_score = simd_max(max_score);

    for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sums[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(maxs[simd_gid] - max_score);
        for (int i = 0; i < elem_per_thread; i++) o[i] += factor * static_cast<U>(partials[i]);
        maxs += BN;
        sums += BN;
        partials += BN * D;
    }

    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) out[i] = static_cast<bfloat>(o[i]);
    }
}

// out[h, d] = attn[h, d] * sigmoid(gate), the gate being dims 256..511 of
// q_proj's 512-wide head h; both BF16.
kernel void qwen4_attn_gate_bf16(
    device const bfloat *attn [[buffer(0)]],
    device const bfloat *qg [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= 16 * 256) return;
    const bfloat g = qwen4_sigmoid(qg[(i / 256) * 512 + 256 + i % 256]);
    out[i] = attn[i] * g;
}
