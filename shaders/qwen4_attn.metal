#include "qwen4.h"
#include <metal_simdgroup_matrix>

// Sparse attention reads key `rows[i]` for its i-th key, skipping rows of
// ~0u (MLX's mask), instead of key i.
constant bool qwen4_sparse [[function_constant(1)]];

// Qwen4 full attention for one decode token (mlx-lm qwen4_exp Attention, mask
// None, no image positions), up to the indexer budget, where every key is
// read. 16 query heads and 2 KV heads of 256; RoPE on the first 64 dims.
// The indexer cache is kept up to date on every token.

// mx.fast.rms_norm(x, w) per row (rms_single_row: 4 reads per thread, f32
// sums, then out = w * T(x * inv)). One width/4-thread threadgroup per row;
// row r reads x + in_offset + r * in_stride and writes out + out_offset +
// r * out_stride.
kernel void qwen4_rms_rows_bf16(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant float &eps [[buffer(3)]],
    constant uint &width [[buffer(4)]],
    constant uint &in_stride [[buffer(5)]],
    constant uint &out_stride [[buffer(6)]],
    constant uint &out_offset [[buffer(7)]],
    constant uint &in_offset [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    threadgroup float local_sums[2];

    x += in_offset + row * in_stride + lid * 4;
    float v[4];
    float acc = 0;
    for (uint i = 0; i < 4; i++) {
        v[i] = x[i];
        acc += v[i] * v[i];
    }
    acc = simd_sum(acc);
    // Head width is 128 or 256. Only the first one or two lanes
    // contribute to the second reduction, just as in rms_single_row.
    if (lane == 0) local_sums[simd_gid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = simd_sum(lane < width / 128 ? local_sums[lane] : 0.0f);
    const float inv = metal::precise::rsqrt(acc / width + eps);

    out += out_offset + row * out_stride + lid * 4;
    for (uint i = 0; i < 4; i++) {
        out[i] = w[lid * 4 + i] * bfloat(v[i] * inv);
    }
}

static inline bfloat2 qwen4_rotate(float x1, float x2, uint i, float pos, float log2_base) {
    const float d = static_cast<float>(i) / static_cast<float>(32);
    const float inv_freq = metal::exp2(-d * log2_base);
    const float theta = pos * inv_freq;
    const float costheta = metal::fast::cos(theta);
    const float sintheta = metal::fast::sin(theta);
    const float rx1 = x1 * costheta - x2 * sintheta;
    const float rx2 = x1 * sintheta + x2 * costheta;
    return bfloat2(bfloat(rx1), bfloat(rx2));
}

// mx.fast.rope (rope_single, non-traditional, forward, scale 1) in place on
// the first 64 dims of each row: thread (i, r) rotates dims i and i + 32 of
// row x + base + r * stride at position pos + r / per_pos, as MLX's rope
// does for row r / per_pos of a sequence. log2_base is log2(theta).
kernel void qwen4_rope_bf16(
    device bfloat *x [[buffer(0)]],
    constant int &pos [[buffer(1)]],
    constant uint &stride [[buffer(2)]],
    constant uint &base [[buffer(3)]],
    constant float &log2_base [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &per_pos [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    const uint i = tid % 32;
    const uint r = tid / 32;
    if (r >= rows) return;
    // Over several positions MLX's rope adds the row to the offset as uint
    // (rope.metal: pos.y + offset), so a negative position wraps to near
    // 2^32; rope_single, for one position, keeps it signed.
    const float L = 1.0f * (rows > per_pos ? static_cast<float>(uint(pos) + r / per_pos) : static_cast<float>(pos));
    device bfloat *row = x + base + r * stride;
    const bfloat2 pair = qwen4_rotate(row[i], row[i + 32], i, L, log2_base);
    row[i] = pair.x;
    row[i + 32] = pair.y;
}

// dst[dst_offset + r * dst_stride + c] = src[src_offset + r * src_stride + c].
kernel void qwen4_copy_rows_bf16(
    device const bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &width [[buffer(2)]],
    constant uint &src_offset [[buffer(3)]],
    constant uint &src_stride [[buffer(4)]],
    constant uint &dst_stride [[buffer(5)]],
    constant uint &dst_offset [[buffer(6)]],
    constant uint &count [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= count) return;
    const uint r = tid / width;
    const uint c = tid % width;
    dst[dst_offset + r * dst_stride + c] = src[src_offset + r * src_stride + c];
}

// A raw key can only participate in its own four-token block. Keep
// enough rows for a prefill of 2048 plus the previous three, including
// across a wrap. Matches attention.index_window in Zig.
constant constexpr uint qwen4_window_mask = 4095;

// Decode has the newest raw key in registers. Prefill has it in cache.
// MLX col_reduce_small adds each row to zero, then sums in order.
static inline bfloat qwen4_pool_key(device const bfloat *keys, int pos, uint d, bfloat last) {
    float rows[4];
    for (int j = 0; j < 3; j++) {
        const int t = pos - 3 + j;
        const float v = t >= 0 ? static_cast<float>(keys[(uint(t) & qwen4_window_mask) * 128 + d]) : 0.0f;
        rows[j] = v + 0.0f;
    }
    rows[3] = float(last) + 0.0f;
    float total = rows[0];
    for (int j = 1; j < 4; j++) total = rows[j] + total;
    const float mean = total * 0.25f;
    return bfloat(mean);
}

// The indexer's block key for each window of 4 raw keys ending at pos + r.
kernel void qwen4_index_pool_bf16(
    device const bfloat *keys [[buffer(0)]],
    device bfloat *pooled [[buffer(1)]],
    constant int &first [[buffer(2)]],
    constant uint &n_rows [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    const uint d = tid % 128;
    const uint r = tid / 128;
    if (r >= n_rows) return;
    const int pos = first + int(r);
    pooled[r * 128 + d] = qwen4_pool_key(keys, pos, d, keys[(uint(pos) & qwen4_window_mask) * 128 + d]);
}

struct Qwen4DecodeParams {
    uint pos;
    uint kv_stride;
    float eps;
    float log2_base;
};

// One threadgroup per decode head: 16 Q, 2 KV, one pooled index key,
// then (past the index budget) four index queries. The pool reads its
// newest row from the projection so no head depends on another's stores.
kernel void qwen4_prepare_decode(
    device const bfloat *qg [[buffer(0)]],
    device const bfloat *k [[buffer(1)]],
    device const bfloat *v [[buffer(2)]],
    device const bfloat *iqk [[buffer(3)]],
    device const bfloat *q_norm [[buffer(4)]],
    device const bfloat *k_norm [[buffer(5)]],
    device const bfloat *ik_norm [[buffer(6)]],
    device const bfloat *iq_norm [[buffer(7)]],
    device bfloat *q [[buffer(8)]],
    device bfloat *keys [[buffer(9)]],
    device bfloat *values [[buffer(10)]],
    device bfloat *index_keys [[buffer(11)]],
    device bfloat *index_values [[buffer(12)]],
    device bfloat *iq [[buffer(13)]],
    constant Qwen4DecodeParams &start [[buffer(14)]],
    device bfloat *blocks [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint d = tid * 4;
    // A verification grid shares the cache. Each y slice handles the
    // next consecutive position. Independent streams dispatch with y=0.
    const uint head = grid.x;
    Qwen4DecodeParams p = start;
    p.pos += grid.y;
    qg += grid.y * 8192;
    q += grid.y * 4096;
    k += grid.y * 512;
    v += grid.y * 512;
    iq += grid.y * 512;
    const uint width = head < 18 ? 256 : 128;
    int pos = int(p.pos);
    device const bfloat *block = iqk;
    iqk += grid.y * (5 * 128);
    device const bfloat *w;
    device bfloat *dst;
    float x[4] = {};
    if (head < 16) {
        w = q_norm;
        dst = q + head * 256;
        for (uint i = 0; i < 4; ++i) x[i] = qg[head * 512 + d + i];
    } else if (head < 18) {
        const uint h = head - 16;
        const uint off = h * p.kv_stride + p.pos * 256;
        w = k_norm;
        dst = keys + off;
        for (uint i = 0; i < 4; ++i) {
            x[i] = k[h * 256 + d + i];
            values[off + d + i] = v[h * 256 + d + i];
        }
    } else if (head == 18) {
        w = ik_norm;
        dst = index_values + (p.pos & qwen4_window_mask) * 128;
        pos -= 3; // single-position RoPE keeps the window start signed
        if (d < width) {
            for (uint i = 0; i < 4; ++i) {
                const bfloat last = iqk[4 * 128 + d + i];
                index_keys[(p.pos & qwen4_window_mask) * 128 + d + i] = last;
                // Rows in this dispatch share KV. Read any earlier raw keys of
                // this round from the completed projection, never a concurrent
                // cache append, even when this row closes a selection block.
                const int first = int(start.pos);
                float taps[4];
                for (int j = 0; j < 3; ++j) {
                    const int t = int(p.pos) - 3 + j;
                    float val = 0;
                    if (t >= first) val = float(block[(t - first) * 640 + 512 + d + i]);
                    else if (t >= 0) val = float(index_keys[(uint(t) & qwen4_window_mask) * 128 + d + i]);
                    taps[j] = val + 0.0f;
                }
                taps[3] = float(last) + 0.0f;
                float total = taps[0];
                for (int j = 1; j < 4; ++j) total = taps[j] + total;
                x[i] = float(bfloat(total * 0.25f));
            }
        }
    } else {
        w = iq_norm;
        dst = iq + (head - 19) * 128;
        if (d < width) {
            for (uint i = 0; i < 4; ++i) x[i] = iqk[(head - 19) * 128 + d + i];
        }
    }

    // Match rms_single_row's two reductions including the zero padding.
    threadgroup float sums[2];
    float acc = 0;
    for (uint i = 0; i < 4; ++i) acc += x[i] * x[i];
    acc = simd_sum(acc);
    if (lane == 0) sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(simd_sum(lane < 2 ? sums[lane] : 0.0f) / width + p.eps);

    // Only the window ending at 4*b + 3 becomes a searchable key.
    // Write the same rounded values to the compact block table.
    const bool complete = head == 18 && p.pos % 4 == 3;
    threadgroup bfloat rotated[64];
    if (d < width) {
        for (uint i = 0; i < 4; ++i) {
            const bfloat normed = w[d + i] * bfloat(x[i] * inv);
            if (d < 64) rotated[d + i] = normed;
            else {
                dst[d + i] = normed;
                if (complete) blocks[(p.pos / 4) * 128 + d + i] = normed;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        const bfloat2 pair = qwen4_rotate(rotated[tid], rotated[tid + 32], tid, float(pos), p.log2_base);
        dst[tid] = pair.x;
        dst[tid + 32] = pair.y;
        if (complete) {
            blocks[(p.pos / 4) * 128 + tid] = pair.x;
            blocks[(p.pos / 4) * 128 + tid + 32] = pair.y;
        }
    }
}

// sdpa_vector (kernels/sdpa_vector.h; MIT, see LICENSE-MLX) for D = V = 256,
// 16 query heads, no mask, no sinks, no window: one 1024-thread threadgroup
// per query row and head. Key i of KV head h is k + h * head_stride + i * 256.
// Queries and outputs are [rows, 16, 256]; threadgroup g is row g / 16, head
// g % 16. Over several rows it is MLX's do_causal: row s reads keys up to
// N - rows + s, which skips the same keys in the same order as MLX's test.
kernel void qwen4_sdpa_vector_bf16(
    device const bfloat *queries [[buffer(0)]],
    device const bfloat *keys [[buffer(1)]],
    device const bfloat *values [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant int &gqa_factor [[buffer(4)]],
    constant int &N [[buffer(5)]],
    constant uint &head_stride [[buffer(6)]],
    constant float &scale [[buffer(7)]],
    device const bfloat *qg [[buffer(8)]],
    device const uint *rows [[buffer(9), function_constant(qwen4_sparse)]],
    uint group [[threadgroup_position_in_grid]],
    uint groups [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
    constexpr int D = 256;
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = D / BD;

    typedef float U;
    thread U q[qk_per_thread];
    thread U k[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup float4 outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    const int kv_head_idx = (group % 16) / gqa_factor;
    const int last = N - int(groups / 16) + int(group / 16);
    queries += group * D + simd_lid * qk_per_thread;
    keys += kv_head_idx * head_stride + simd_lid * qk_per_thread;
    values += kv_head_idx * head_stride + simd_lid * v_per_thread;
    out += group * D + simd_gid * v_per_thread;

    for (int i = 0; i < qk_per_thread; i++) q[i] = static_cast<U>(scale) * queries[i];
    for (int i = 0; i < v_per_thread; i++) o[i] = 0;

    U max_score = -FLT_MAX; // Limits<float>::finite_min
    U sum_exp_score = 0;
    for (int i = simd_gid; i <= last; i += BN) {
        const uint row = qwen4_sparse ? rows[i] : uint(i);
        if (row == ~0u) continue;
        for (int j = 0; j < qk_per_thread; j++) k[j] = keys[row * D + j];
        U score = 0;
        for (int j = 0; j < qk_per_thread; j++) score += q[j] * k[j];
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < v_per_thread; j++) o[j] = o[j] * factor + exp_score * values[row * D + j];
    }

    // Transpose four components at a time. Publish the first half
    // alongside the scores so both can use the same barrier.
    const uint src = simd_lid * BN + simd_gid;
    const uint dst = simd_gid * BD + simd_lid;
    outputs[src] = float4(o[0], o[1], o[2], o[3]);
    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_score = max_scores[simd_lid];
    U factor = fast::exp(max_score - simd_max(max_score));
    sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);
    float4 lo = simd_sum(outputs[dst] * factor);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    outputs[src] = float4(o[4], o[5], o[6], o[7]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 hi = simd_sum(outputs[dst] * factor);
    if (sum_exp_score != 0) {
        lo /= sum_exp_score;
        hi /= sum_exp_score;
    }
    // Apply the sigmoid gate only after rounding to BF16.
    if (simd_lid < 4) {
        device const bfloat *gate = qg + group * 512 + 256 + simd_gid * v_per_thread;
        out[simd_lid] = bfloat(lo[simd_lid]) * qwen4_sigmoid(gate[simd_lid]);
        out[simd_lid + 4] = bfloat(hi[simd_lid]) * qwen4_sigmoid(gate[simd_lid + 4]);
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
    device const uint *rows [[buffer(10), function_constant(qwen4_sparse)]],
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
    keys += kv_head_idx * head_stride + simd_lid * per_thread;
    values += kv_head_idx * head_stride + simd_lid * per_thread;
    out += (q_head_idx * blocks + block_idx) * D + simd_lid * per_thread;
    sums += q_head_idx * blocks + block_idx;
    maxs += q_head_idx * blocks + block_idx;

    for (int i = 0; i < per_thread; i++) q[i] = static_cast<U>(scale) * queries[i];
    for (int i = 0; i < per_thread; i++) o[i] = 0;

    U max_score = -FLT_MAX; // Limits<float>::finite_min
    U sum_exp_score = 0;
    for (int i = block_idx; i < N; i += blocks) {
        const uint row = qwen4_sparse ? rows[i] : uint(i);
        if (row == ~0u) continue;
        U score = 0;
        for (int j = 0; j < per_thread; j++) score += q[j] * static_cast<U>(keys[row * D + j]);
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < per_thread; j++) o[j] = o[j] * factor + exp_score * static_cast<U>(values[row * D + j]);
    }

    if (simd_lid == 0) {
        sums[0] = sum_exp_score;
        maxs[0] = max_score;
    }
    for (int i = 0; i < per_thread; i++) out[i] = static_cast<bfloat>(o[i]);
}

// Two consecutive dense verifier rows share each K/V read. Assign
// two query heads to each threadgroup. Neighboring threadgroups walk
// the same KV block for other pairs of tokens. Match the scalar block
// order, causal limit, FP32 softmax and BF16 partials above.
kernel void verify_sdpa_pairs(
    device const bfloat *queries [[buffer(0)]],
    device const bfloat *keys [[buffer(1)]],
    device const bfloat *values [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    device float *sums [[buffer(4)]],
    device float *maxs [[buffer(5)]],
    constant uint &blocks [[buffer(6)]],
    constant uint &initial [[buffer(7)]],
    constant uint &stride [[buffer(8)]],
    constant uint &count [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint kv = tg.y / (blocks * 4);
    const uint block = tg.y / 4 % blocks;
    const uint head = kv * 8 + (tg.y % 4) * 2 + sg;
    // Overlap an odd tail by one query, without writing it twice.
    const uint first = min(tg.x * 2, count - 2);
    const uint end = initial + first;
    keys += kv * stride + lane * 8;
    values += kv * stride + lane * 8;
    float q[2][8], o[2][8] = {}, best[2] = {-FLT_MAX, -FLT_MAX}, total[2] = {};
    for (uint t = 0; t < 2; ++t) {
        const uint src = ((first + t) * 16 + head) * 256 + lane * 8;
        for (uint j = 0; j < 8; ++j) q[t][j] = (1.0f / 16.0f) * float(queries[src + j]);
    }
    for (uint i = block; i <= end; i += blocks) {
        float k[8], v[8];
        for (uint j = 0; j < 8; ++j) {
            k[j] = float(keys[i * 256 + j]);
            v[j] = float(values[i * 256 + j]);
        }
        for (uint t = 0; t < 2; ++t) {
            if (t == 0 && i == end) continue;
            float score = 0;
            for (uint j = 0; j < 8; ++j) score += q[t][j] * k[j];
            score = simd_sum(score);
            const float next = max(best[t], score);
            const float factor = fast::exp(best[t] - next);
            const float e = fast::exp(score - next);
            best[t] = next;
            total[t] = total[t] * factor + e;
            for (uint j = 0; j < 8; ++j) o[t][j] = o[t][j] * factor + e * v[j];
        }
    }
    for (uint t = 0; t < 2; ++t) {
        if (first + t < tg.x * 2) continue;
        const uint dst = ((first + t) * 16 + head) * blocks + block;
        if (lane == 0) {
            sums[dst] = total[t];
            maxs[dst] = best[t];
        }
        for (uint j = 0; j < 8; ++j)
            out[dst * 256 + lane * 8 + j] = bfloat(o[t][j]);
    }
}

// sdpa_vector_2pass_2 (kernels/sdpa_vector.h; MIT, see LICENSE-MLX) for
// D = 256. A SIMD group merges four features. Give lane i the same
// blocks i, i + 32, ... as the reference reduction. Loading four
// consecutive partials per lane avoids a threadgroup transpose.
kernel void qwen4_sdpa_2pass_2_bf16(
    device const bfloat4 *partials [[buffer(0)]],
    device const float *sums [[buffer(1)]],
    device const float *maxs [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant int &blocks [[buffer(4)]],
    device const bfloat *qg [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = 256;
    constexpr uint features = 4;
    const uint offset = tg.y * 16 * D + (tg.x * simds + sg) * features;
    const uint head = offset / D;
    const uint d = offset % D;
    sums += head * blocks;
    maxs += head * blocks;
    partials += (head * blocks * D + d) / features;

    float maximum = -FLT_MAX;
    for (uint i = lane; i < uint(blocks); i += 32) maximum = max(maximum, maxs[i]);
    maximum = simd_max(maximum);
    float normalizer = 0;
    float4 v = 0;
    for (uint i = lane; i < uint(blocks); i += 32) {
        const float factor = fast::exp(maxs[i] - maximum);
        normalizer += factor * sums[i];
        v += factor * float4(partials[i * (D / features)]);
    }
    normalizer = simd_sum(normalizer);
    v = simd_sum(v);
    if (normalizer != 0) v /= normalizer;
    if (lane < features) out[offset + lane] = bfloat(v[lane]) * qwen4_sigmoid(qg[head * 512 + 256 + d + lane]);
}

// The indexer's score of each complete key block for each query row: the sum
// over its 4 heads of relu(q . block key), over sqrt(128), in f32. MLX runs
// q [4 * rows, 128] @ keys^T as a steel GEMM (8x8 simdgroup MMAs over k in
// order, from 0), then maximum, a 4-row col_reduce_small and a divide.
// Row r's q is [4, 128] at q + 512 r, its scores [n] at scores + n r. Block
// b's key is packed in row b of `keys`. 4 SIMD groups of 8 blocks per
// threadgroup, (n + 31) / 32 threadgroups per row.
kernel void qwen4_index_scores(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *keys [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
    threadgroup float qf[8 * 128];      // rows 4..7 are zero
    threadgroup float kt[4][8 * 128];   // 8 block keys per SIMD group
    threadgroup float dots[4][8 * 8];   // [head][block]
    const uint tiles = (n + 31) / 32;
    const uint row = tg / tiles;
    q += row * 4 * 128;
    scores += row * n;
    for (uint i = tid; i < 8 * 128; i += 128) qf[i] = i < 4 * 128 ? static_cast<float>(q[i]) : 0.0f;
    const uint first = tg % tiles * 32 + simd_gid * 8;
    for (uint i = simd_lid; i < 8 * 128; i += 32) {
        const uint b = first + i / 128;
        kt[simd_gid][i] = b < n ? static_cast<float>(keys[b * 128 + i % 128]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a, b;
    for (uint k = 0; k < 128; k += 8) {
        simdgroup_load(a, qf + k, 128);
        simdgroup_load(b, kt[simd_gid] + k, 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_store(acc, dots[simd_gid], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint blk = first + simd_lid;
    if (simd_lid >= 8 || blk >= n) return;
    float rows[4];
    for (int h = 0; h < 4; h++) {
        const float x = dots[simd_gid][h * 8 + simd_lid];
        rows[h] = (x > 0.0f ? x : 0.0f) + 0.0f;
    }
    float total = rows[0];
    for (int h = 1; h < 4; h++) total = rows[h] + total;
    scores[blk] = total / 11.313708498984761f; // f32(sqrt(128))
}

// Block i's selection key, unique and larger for better blocks: the score's
// bits plus 1 (scores are >= 0; -0 counts as 0), or 0 for a block not
// complete before the query (MLX's -inf), then ~i, so ties go to lower i.
static ulong qwen4_index_key(device const float *scores, uint i, uint complete)
{
    const float s = scores[i];
    const uint bits = i >= complete ? 0u : s == 0.0f ? 1u : as_type<uint>(s) + 1;
    return (ulong(bits) << 32) | ulong(~i);
}

// For a short decode row, rank complete blocks in parallel. A group
// counts how many keys precede its block. The low half of the selection
// key breaks ties by increasing block index, so all stores are disjoint.
kernel void qwen4_index_rank(
    device const float *scores [[buffer(0)]],
    device uint *rows [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &pos [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (block < 8) {
        const uint i = block * 32 + lane;
        const uint token = n * 4 + i;
        rows[2048 + i] = token <= pos ? token : ~0u;
    }
    const uint score = uint(qwen4_index_key(scores, block, n) >> 32);
    uint before = 0;
    // Overlap independent score loads on the longer decode rows.
    #pragma clang loop unroll_count(4)
    for (uint i = lane; i < n; i += 32) {
        const uint other = uint(qwen4_index_key(scores, i, n) >> 32);
        before += uint(other > score || (other == score && i < block));
    }
    const uint rank = simd_sum(before);
    if (rank < 512 && lane < 4) rows[rank * 4 + lane] = block * 4 + lane;
}

// A 1024-thread group sorts one row by descending (score, ~block).
// Comparisons within a SIMD group need no threadgroup memory or barriers.
// Both halves sort independently when count is 512.
static inline ulong qwen4_sort_blocks(
    ulong v, uint tid, uint count, threadgroup ulong *scratch)
{
    for (uint span = 2; span <= count; span *= 2) {
        for (uint step = span / 2; step > 0; step /= 2) {
            ulong other;
            if (step >= 32) {
                scratch[tid] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                other = scratch[tid ^ step];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                other = as_type<ulong>(simd_shuffle_xor(as_type<uint2>(v), ushort(step)));
            }
            const bool high = ((tid & span) == 0) == ((tid & step) == 0);
            v = high ? max(v, other) : min(v, other);
        }
    }
    return v;
}

// Sort small rows directly. For long rows try to gather the top 512
// with two linear passes. Radix selection covers intermediate sizes and
// any overflowing gather. Every path breaks ties by block number.
// Each 2304-entry result ends with the query's own partial block and padding.
kernel void qwen4_index_select(
    device const float *scores [[buffer(0)]],
    device uint *rows [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &pos [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint threads = 1024;
    constexpr uint stride = 2304;
    const uint tid = sg * 32 + lane;
    const uint k = min(n, 512u);
    const uint q_pos = pos + row;
    const uint complete = (q_pos + 1) / 4;
    scores += row * n;
    rows += row * stride;
    threadgroup ulong picked[threads];
    threadgroup atomic_uint hist[256];
    threadgroup uint totals[8];
    threadgroup uint found_digit, found_want, found_count;
    threadgroup atomic_uint count;

    threadgroup ulong threshold[1];
    ulong v = 0;
    bool direct = n <= threads;
    if (direct) {
        if (tid < n) v = qwen4_index_key(scores, tid, complete);
    } else if (n > 16384) {
        // The 512th largest of a subset is a lower bound on the full
        // row's cutoff. Take one maximum per thread. Rotate each stripe
        // by an odd stride to spread peaks in periodically repeated text.
        ulong winner = 0;
        for (uint base = 0; base < n; base += threads) {
            const uint i = base + (tid + (base / threads) * 391) % threads;
            if (i < n) winner = max(winner, qwen4_index_key(scores, i, complete));
        }
        const ulong candidate = qwen4_sort_blocks(winner, tid, threads, picked);
        if (tid == k - 1) threshold[0] = candidate;
        if (tid == 0) atomic_store_explicit(&count, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong lower = threshold[0];
        for (uint i = tid; i < n; i += threads) {
            const ulong key = qwen4_index_key(scores, i, complete);
            if (key >= lower) {
                const uint at = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
                if (at < threads) picked[at] = key;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Use the list only when every candidate fit, regardless of
        // atomic ordering. Otherwise redo selection on the original row.
        const uint got = atomic_load_explicit(&count, memory_order_relaxed);
        direct = got <= threads;
        if (direct && tid < got) v = picked[tid];
    }
    if (!direct) {
        ulong prefix = 0, mask = 0;
        uint want = k;
        for (int shift = 56; shift >= 0; shift -= 8) {
            // All block numbers have the same leading zero bytes.
            if (shift < 32 && n <= (1u << min(shift, 24))) {
                prefix |= ulong(255) << shift;
                mask |= ulong(255) << shift;
                continue;
            }
            if (tid < 256) atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < n; i += threads) {
                const ulong key = qwen4_index_key(scores, i, complete);
                if ((key & mask) == prefix)
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 255], 1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Count larger keys first, using a two-level prefix sum.
            uint bin = 0, before = 0;
            if (tid < 256) {
                bin = atomic_load_explicit(&hist[255 - tid], memory_order_relaxed);
                before = simd_prefix_exclusive_sum(bin);
                const uint total = simd_sum(bin);
                if (lane == 0) totals[sg] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 256) {
                for (uint i = 0; i < sg; ++i) before += totals[i];
                if (before < want && want <= before + bin) {
                    found_digit = 255 - tid;
                    found_want = want - before;
                    found_count = bin;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= ulong(found_digit) << shift;
            mask |= ulong(255) << shift;
            want = found_want;
            if (found_count == 1) break;
        }

        // Unique keys guarantee exactly k entries at or above the cutoff.
        if (tid == 0) atomic_store_explicit(&count, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += threads) {
            const ulong key = qwen4_index_key(scores, i, complete);
            if (key >= prefix) picked[atomic_fetch_add_explicit(&count, 1, memory_order_relaxed)] = key;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < k) v = picked[tid];
    }
    v = qwen4_sort_blocks(v, tid, direct ? threads : 512, picked);
    if (tid < k) {
        const uint block = ~uint(v);
        for (uint c = 0; c < 4; c++) rows[tid * 4 + c] = v >> 32 == 0 ? ~0u : block * 4 + c;
    } else if (tid < k + 4) {
        const uint t = complete * 4 + (tid - k);
        rows[k * 4 + (tid - k)] = t <= q_pos ? t : ~0u;
    }
    for (uint j = k * 4 + 4 + tid; j < stride; j += threads) rows[j] = ~0u;
}

// out[r, h, d] = attn[r, h, d] * sigmoid(gate), the gate being dims
// 256..511 of q_proj's 512-wide head h of row r; both BF16.
kernel void qwen4_attn_gate_bf16(
    device const bfloat *attn [[buffer(0)]],
    device const bfloat *qg [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    const bfloat g = qwen4_sigmoid(qg[(i / 256) * 512 + 256 + i % 256]);
    out[i] = attn[i] * g;
}

// q * bfloat(scale), as fast.cpp's unfused SDPA scales q before q kᵀ.
kernel void qwen4_scale_bf16(
    device const bfloat *x [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant float &scale [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i < count) out[i] = x[i] * bfloat(scale);
}

// fast.cpp's causal mask on scores [heads, rows, keys]: where(q_idx >= k_idx,
// scores, finfo(bfloat16).min), with q_idx = keys - rows + row.
kernel void qwen4_causal_mask_bf16(
    device bfloat *scores [[buffer(0)]],
    constant uint &keys [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    const uint key = i % keys;
    const uint row = (i / keys) % rows;
    if (key > keys - rows + row) scores[i] = as_type<bfloat>(ushort(0xff7f));
}
