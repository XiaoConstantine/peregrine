// Specializations of MLX v0.32.5 sdpa_vector.h (MIT, see LICENSE-MLX).
// Every verifier row visits keys in exactly the order a one-token decode
// would, even across a local-cache wrap. Different queries don't share
// softmax reductions. The last old window stays intact until acceptance.
#include "qwen4.h"
#include "glimmer_layout.h"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#pragma METAL fp math_mode(safe)

struct VectorArgs {
    uint previous; // previous target keys, or all keys for the bidirectional draft
    uint rotation; // next physical slot in a full rotating cache
    uint sliding;
    uint blocks;
};
constant constexpr float scale = 0.08838834764831844f;
constant constexpr uint kv_width = 256;

// 32 lanes x 4 head dimensions. Every product accumulates in order.
struct Partial {
    float4 out;
    float peak, sum;
    inline void init() thread {
        out = 0;
        peak = -FLT_MAX;
        sum = 0;
    }
    inline void add(float4 q, float4 k, float4 v) thread {
        float score = 0;
        for (uint d = 0; d < 4; ++d) score += q[d] * k[d];
        score = simd_sum(score);
        float next = max(peak, score);
        float a = fast::exp(peak - next), b = fast::exp(score - next);
        peak = next;
        sum = sum * a + b;
        out = out * a + b * v;
    }
};

static inline float4 read_row(const device bfloat *p) {
    return float4(*((device const bfloat4*)p));
}

static inline void write_row(device bfloat *p, float4 x) {
    *((device bfloat4*)p) = bfloat4(x);
}

static inline float4 query(device const bfloat *q, uint r, uint head, uint lane) {
    return scale * read_row(q + (r * 32 + head) * 128 + lane * 4);
}

// Exchange the SIMD and lane axes so simd_sum reduces over key chunks.
// Each SIMD group writes four adjacent dimensions.
static inline void finish(device bfloat *dst, threadgroup float *transpose,
                          float4 o, float factor, float denom, uint sg, uint lane) {
    float4 result;
    for (uint d = 0; d < 4; ++d) {
        transpose[lane * 32 + sg] = o[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v = simd_sum(transpose[sg * 32 + lane] * factor);
        result[d] = denom == 0 ? v : v / denom;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) write_row(dst + sg * 4, result);
}

template <bool Draft>
kernel void glimmer_vector_short(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device bfloat *out, constant VectorArgs &a,
    uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float transpose[1024], sums[32], peaks[32];
    uint row = g.y, head = g.x;
    const uint end = Draft ? a.previous : a.previous + row + 1;
    constexpr uint stride = Draft ? 1024 : kv_width;
    uint off = (head / (Draft ? 4 : 16)) * 128 + lane * 4;
    float4 x = query(q, row, head, lane);
    Partial p;
    p.init();
    for (uint i = sg; i < end; i += 32) {
        uint j = off + i * stride;
        p.add(x, read_row(k+j), read_row(v+j));
    }
    if (lane == 0) { sums[sg] = p.sum; peaks[sg] = p.peak; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = peaks[lane];
    float factor = fast::exp(peak - simd_max(peak));
    float norm = simd_sum(sums[lane] * factor);
    finish(out + (row * 32 + head) * 128, transpose, p.out, factor, norm, sg, lane);
}
template [[host_name("glimmer_sdpa_short")]] kernel decltype(glimmer_vector_short<false>) glimmer_vector_short<false>;
template [[host_name("glimmer_draft_short")]] kernel decltype(glimmer_vector_short<true>) glimmer_vector_short<true>;

template <bool Draft>
kernel void glimmer_vector_partial(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device bfloat *partial, device float2 *stats, constant VectorArgs &a,
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = g.y, head = g.x * 16 + sg;
    uint end = Draft ? a.previous : a.previous + row + 1;
    // Multi-row prefill sees a chronological concatenation, even in a
    // local layer. Only single-token decode rotates the physical slots.
    uint n = a.sliding == 1 ? min(end, 2048u) : end;
    uint rotation = a.sliding == 1 && n == 2048 ? a.rotation + row + 1 : 0;
    constexpr uint stride = Draft ? 1024 : kv_width;
    uint off = (end - n) * stride + (Draft ? head / 4 : g.x) * 128 + lane * 4;
    float4 x = query(q, row, head, lane);
    Partial p;
    p.init();
    for (uint i = g.z; i < n; i += a.blocks) {
        if (a.sliding == 2 && i + 2048 < end) continue;
        uint t = rotation ? ((i - rotation) & 2047) : i;
        uint j = off + t * stride;
        p.add(x, read_row(k+j), read_row(v+j));
    }
    uint slot = (row * 32 + head) * a.blocks + g.z;
    if (lane == 0) stats[slot] = float2(p.sum, p.peak);
    write_row(partial + slot * 128 + lane * 4, p.out);
}
template [[host_name("glimmer_sdpa_partial")]] kernel decltype(glimmer_vector_partial<false>) glimmer_vector_partial<false>;
template [[host_name("glimmer_draft_partial")]] kernel decltype(glimmer_vector_partial<true>) glimmer_vector_partial<true>;

// Short bidirectional assistant blocks have four query heads per KV
// head. One SIMD group reads each pair of K and V vectors once. Keep
// the same 128 stripes, per-head update order and BF16 partial store.
kernel void glimmer_draft_grouped(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device bfloat *partial, device float2 *stats, constant VectorArgs &a,
    uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g.y, first = g.x * 4, off = g.x * 128 + lane * 4;
    float4 x[4];
    Partial p[4];
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 4; ++h) {
        x[h] = query(q, row, first + h, lane);
        p[h].init();
    }
    for (uint i = g.z; i < a.previous; i += 128) {
        const uint j = off + i * 1024;
        float4 key = read_row(k + j), val = read_row(v + j);
        #pragma clang loop unroll(full)
        for (uint h = 0; h < 4; ++h) p[h].add(x[h], key, val);
    }
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 4; ++h) {
        uint slot = (row * 32 + first + h) * 128 + g.z;
        if (lane == 0) stats[slot] = float2(p[h].sum, p[h].peak);
        write_row(partial + slot * 128 + lane * 4, p[h].out);
    }
}

// Each lane now reads the four stripes previously assigned to a SIMD
// group. This leaves the same 32 sums in the same lanes for simd_sum
// without the shared-memory transpose and its eight barriers.
kernel void glimmer_draft_reduce(
    device const bfloat *partial, device const float2 *stats,
    device bfloat *out, uint g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    float2 h[4];
    float peak = -FLT_MAX;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        h[i] = stats[g * 128 + lane + i * 32];
        peak = max(peak, h[i].y);
    }
    peak = simd_max(peak);
    float sum = 0;
    float4 o = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        float weight = fast::exp(h[i].y - peak);
        sum += weight * h[i].x;
        o += weight * read_row(partial + (g * 128 + lane + i * 32) * 128 + sg * 4);
    }
    sum = simd_sum(sum);
    o = simd_sum(o);
    if (lane == 0) write_row(out + g * 128 + sg * 4, sum == 0 ? o : o / sum);
}

// At 8K keys and above stock MLX splits each block into two halves.
// Share one KV read across four query heads. The two halves still
// normalize independently before the ordered merge and BF16 store.
kernel void glimmer_sdpa_gqa(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device bfloat *partial, device float2 *stats, constant VectorArgs &a,
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 results[32 * 32];
    threadgroup float2 meta[32];
    const uint row = g.y, head = g.x * 16, first = (sg % 4) * 4;
    const uint half_index = sg / 4;
    uint n = a.previous + row + 1;
    uint chunk = (n + a.blocks - 1) / a.blocks;
    uint sub = (chunk + 1) / 2;
    uint start = g.z * chunk + half_index * sub;
    uint end = min(min(start + sub, (g.z + 1) * chunk), n);
    uint off = g.x * 128 + lane * 4;
    float4 x[4];
    Partial p[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        x[j] = query(q, row, head + first + j, lane);
        p[j].init();
    }
    for (uint t = start; t < end; ++t) {
        float4 key = read_row(k + off + t * kv_width);
        float4 val = read_row(v + off + t * kv_width);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) p[j].add(x[j], key, val);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        uint i = (first + j) * 2 + half_index;
        float inv = p[j].sum > 0 ? 1.0f / p[j].sum : 0;
        results[i * 32 + lane] = p[j].out * inv;
        if (lane == 0) meta[i] = float2(p[j].sum, p[j].peak);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Eight SIMD groups each merge two of the sixteen output heads.
    #pragma clang loop unroll(full)
    for (uint output = 0; output < 2; ++output) {
        const uint i = sg + output * 8;
        float peak = max(meta[i*2].y, meta[i*2+1].y);
        float sum = 0;
        float4 o = 0;
        for (uint j = i*2; j < i*2 + 2; ++j) {
            float w = meta[j].x * fast::exp(meta[j].y - peak);
            sum += w;
            o += w * results[j * 32 + lane];
        }
        uint slot = (row * 32 + head + i) * a.blocks + g.z;
        if (lane == 0) stats[slot] = float2(sum, peak);
        write_row(partial + slot * 128 + lane * 4, o);
    }
}

kernel void glimmer_sdpa_reduce(
    device const bfloat *partial, device const float2 *stats,
    device bfloat *out, constant VectorArgs &a,
    uint g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float transpose[1024];
    stats += g * a.blocks;
    partial += g * a.blocks * 128;
    float peak = -FLT_MAX;
    for (uint i = lane; i < a.blocks; i += 32) peak = max(peak, stats[i].y);
    peak = simd_max(peak);
    float sum = 0;
    for (uint i = lane; i < a.blocks; i += 32)
        sum += fast::exp(stats[i].y - peak) * stats[i].x;
    sum = simd_sum(sum);
    float4 o = 0;
    for (uint i = sg; i < a.blocks; i += 32)
        o += fast::exp(stats[i].y - peak) * read_row(partial + i*128 + lane*4);
    finish(out + g * 128, transpose, o, 1, sum, sg, lane);
}

// At 3..8 prompt rows the 16 query heads per KV head no longer fit the
// vector kernel. MLX uses an unfused BF16 attention for small or masked
// keys. Keep the BF16 scale, dot reduction and probability rounding.
kernel void glimmer_tail_score(
    device const bfloat4 *q, device const bfloat4 *k,
    device bfloat *scores, constant uint &rows, constant uint &keys,
    uint3 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint col = g.x, row = g.y, head = g.z;
    uint j = (head * rows + row) * keys + col;
    uint last = keys - rows + row;
    if (col > last || col + 2048 <= last) {
        if (lane == 0) scores[j] = as_type<bfloat>(ushort(0xff7f));
        return;
    }
    q += (row * 32 + head) * 32;
    k += (col * 2 + head / 16) * 32;
    const ushort lanes = (rows <= 5 || keys <= 64) ? 32 : 16;
    float sum = 0;
    for (ushort i = lane; i < 32; i += lanes)
        sum += dot(float4(k[i]), float4(q[i] * bfloat(scale)));
    for (ushort off = lanes / 2; off > 0; off >>= 1)
        sum += simd_shuffle_down(sum, off);
    if (lane == 0) scores[j] = bfloat(sum);
}

// MLX split SDPA reduces the per-block numerators in order and the
// denominators across the SIMD group. Round once before any gating.
static inline bfloat4 glimmer_merge_splits(
    device const float4 *partial, device const float *sums, device const float *peaks,
    uint blocks, uint3 g, uint3 grid, uint lane) {
    uint base = ((g.z * grid.y + g.y) * grid.x + g.x) * blocks;
    float peak = -FLT_MAX;
    for (uint i = lane; i < blocks; i += 32) peak = max(peak, peaks[base + i]);
    peak = simd_max(peak);
    float sum = 0;
    for (uint i = lane; i < blocks; i += 32)
        sum += fast::exp(peaks[base + i] - peak) * sums[base + i];
    sum = simd_sum(sum);
    float4 acc = 0;
    // Overlap reads from adjacent splits. Preserve the sequential FP32 sum.
    #pragma clang loop unroll_count(4)
    for (uint i = 0; i < blocks; ++i)
        acc += fast::exp(peaks[base + i] - peak) * partial[(base + i) * 32 + lane];
    return bfloat4(acc * (sum == 0 ? 0 : 1 / sum));
}

kernel void glimmer_split_reduce(
    device const float4 *partial, device const float *sums, device const float *peaks,
    device bfloat4 *out, constant uint &blocks, uint3 g [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    out[((g.z * grid.x + g.x) * 32 + g.y) * 32 + lane] =
        glimmer_merge_splits(partial, sums, peaks, blocks, g, grid, lane);
}

// Single verification stream. The split barrier has released Q, so a
// wide verifier can reuse it for the interleaved projection input.
template <bool Wide>
kernel void glimmer_gated_merge(
    device const float4 *partial, device const float *sums, device const float *peaks,
    device bfloat4 *out, constant uint &blocks, device const bfloat4 *qg,
    uint3 g [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g.z * grid.x + g.x;
    const uint col = g.y * 32 + lane;
    const bfloat4 value = glimmer_merge_splits(partial, sums, peaks, blocks, g, grid, lane);
    bfloat4 gate = qg[row * 2048 + 1024 + col];
    for (uint j = 0; j < 4; ++j) gate[j] = qwen4_sigmoid(gate[j]);
    out[Wide ? glimmer_wide_offset(row, col * 4) / 4 : row * 1024 + col] = value * gate;
}

template [[host_name("glimmer_gated_merge")]] kernel decltype(glimmer_gated_merge<false>) glimmer_gated_merge<false>;
template [[host_name("glimmer_gated_merge32")]] kernel decltype(glimmer_gated_merge<true>) glimmer_gated_merge<true>;
