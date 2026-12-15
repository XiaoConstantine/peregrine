#include "qwen4.h"

// The ends of one Qwen4 decode step (mlx-lm qwen4_exp Model and
// generate_step): the token's embedding tiled over the 4 hyper streams, and
// the greedy pick from logprobs = logits - logsumexp(logits), in BF16.

static inline void qwen4_embed_byte(
    device const uint8_t *w, device const bfloat *scales, device const bfloat *biases,
    device bfloat *hyper, ulong row, uint i) {
    const bfloat scale = scales[row * 32 + i / 32];
    const bfloat bias = biases[row * 32 + i / 32];
    const uint val = w[row * 1024 + i];
    for (int j = 0; j < 2; j++) {
        uint8_t d;
        d = (val >> (4 * j)) & 0x0f;
        const bfloat v = scale * d + bias;
        for (uint s = 0; s < 4; s++) hyper[s * 2048 + i * 2 + j] = v;
    }
}

// QuantizedEmbedding (affine_dequantize, 4 bits, group 64) of `count`
// tokens whose q4 rows were staged in order from the [vocab, 2048] table,
// row t written to all 4 streams of hyper row t (mx.tile). One thread per
// byte of each row.
kernel void qwen4_embed_bf16(
    device const uint8_t *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device bfloat *hyper [[buffer(3)]],
    constant uint &count [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    const uint t = tid / 1024, i = tid % 1024;
    if (t >= count) return;
    const ulong row = t;
    hyper += t * 4 * 2048;
    qwen4_embed_byte(w, scales, biases, hyper, row, i);
}

struct Qwen4LookupParams {
    ulong multipliers[3];
    uint rows[16];
    uint offsets[16];
    uint eos;
};

// Each SIMD group dequantizes 64 embedding values. The first sixteen
// also gather one packed PLE row each in the same layout as ple.gather.
// The sampler later fills next[0]. Only this kernel writes next[1..2].
// The decode buffer is [current, previous, older]. A prefill grid
// reads overlapping triples from [older, previous, prompt ...].
constant bool qwen4_lookup_step [[function_constant(6)]];

kernel void qwen4_lookup(
    device const uint8_t *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const uint *pw [[buffer(3)]],
    device const uint *ps [[buffer(4)]],
    device const uint *pb [[buffer(5)]],
    device const uint *input [[buffer(6)]],
    device bfloat *hyper [[buffer(7)]],
    device uint *staged [[buffer(8)]],
    constant Qwen4LookupParams &p [[buffer(9)]],
    device uint *next [[buffer(10), function_constant(qwen4_lookup_step)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = group.x;
    if (!qwen4_lookup_step) {
        input += group.y;
        hyper += group.y * 8192;
        staged += group.y * 16 * 18;
    }
    const uint id = input[qwen4_lookup_step ? 0 : 2];
    qwen4_embed_byte(w, scales, biases, hyper, id, h * 32 + lane);
    if (h >= 16) return;
    const uint prev = input[1];
    if (qwen4_lookup_step && h == 0 && lane == 0) {
        next[1] = id;
        next[2] = prev;
    }
    // ple.nextRows: eight heads hash bigrams and eight hash trigrams.
    // No n-gram can look across an EOS.
    const uint older = prev == p.eos ? p.eos : input[qwen4_lookup_step ? 2 : 0];
    ulong mixed = ulong(id) * p.multipliers[0] ^ ulong(prev) * p.multipliers[1];
    if (h >= 8) mixed ^= ulong(older) * p.multipliers[2];
    const uint row = p.offsets[h] + uint(mixed % p.rows[h]);
    staged += h * 18;
    if (lane < 16) staged[lane] = pw[ulong(row) * 16 + lane];
    if (lane == 16) staged[16] = ps[row];
    if (lane == 17) staged[17] = pb[row];
}

// Preserve MLX's 1024-way loop and its exact two SIMD reductions. The
// first 32 SIMD groups can run on separate cores.
kernel void qwen4_lse_tiles(
    device const bfloat *in [[buffer(0)]],
    device float2 *partial [[buffer(1)]],
    constant int &axis_size [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    // The second grid dimension is a contiguous verifier row, or
    // zero for scalar decode and separately bound batch streams.
    const uint group = tg.x;
    in += tg.y * axis_size;
    partial += tg.y * 32;
    constexpr int N_READS = 4;
    constexpr uint lsize = 1024;
    const uint lid = group * 32 + lane;
    float prevmax;
    float maxval = -FLT_MAX; // Limits<float>::finite_min
    float normalizer = 0;
    const int rounds = (axis_size + N_READS * int(lsize) - 1) / (N_READS * int(lsize));
    for (int r = 0; r < rounds; r++) {
        int offset = r * lsize * N_READS + lid * N_READS;
        float vals[N_READS];
        if (offset + N_READS <= axis_size) {
            for (int i = 0; i < N_READS; i++) vals[i] = float(in[offset + i]);
        } else {
            for (int i = 0; i < N_READS; i++) vals[i] = (offset + i < axis_size) ? float(in[offset + i]) : -INFINITY;
        }
        prevmax = maxval;
        for (int i = 0; i < N_READS; i++) maxval = (maxval < vals[i]) ? vals[i] : maxval;
        normalizer *= fast::exp(prevmax - maxval);
        for (int i = 0; i < N_READS; i++) normalizer += fast::exp(vals[i] - maxval);
    }
    prevmax = maxval;
    maxval = simd_max(maxval);
    normalizer *= fast::exp(prevmax - maxval);
    normalizer = simd_sum(normalizer);

    if (lane == 0) partial[group] = float2(maxval, normalizer);
}

// Increasing BF16 keys, with signed zeros tied and all NaNs first.
// A score of zero sorts below -inf, so empty lanes never win.
static inline uint qwen4_rank(bfloat v) {
    const uint bits = as_type<ushort>(v);
    const uint mag = bits & 0x7fffu;
    if (mag > 0x7f80u) return 0xffffu;
    return bits >> 15 ? 0x8000u - mag : 0x8000u + mag;
}

static inline uint2 qwen4_simd_best(uint2 v) {
    const uint key = simd_max(v.x);
    return uint2(key, simd_min(key == v.x ? v.y : UINT_MAX));
}

kernel void qwen4_arg_tiles(
    device const bfloat *logits [[buffer(0)]],
    device const float2 *partial [[buffer(1)]],
    device uint2 *best [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    device bfloat *lse [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint group = tg.x;
    const uint groups = grid.x;
    logits += tg.y * n;
    partial += tg.y * 32;
    best += tg.y * groups;
    lse += tg.y;
    // Finish logsumexp independently in each SIMD group. The second
    // reduction has the same lane order as MLX, including the rounding
    // of l before subtracting it from each logit.
    const float2 p = partial[lane];
    const float maximum = simd_max(p.x);
    const float normalizer = simd_sum(p.y * fast::exp(p.x - maximum));
    const bfloat l = isinf(maximum) ? bfloat(maximum) : bfloat(log(normalizer) + maximum);
    if (group == 0 && lane == 0) lse[0] = l;
    uint2 b(0, UINT_MAX);
    for (uint i = group * 32 + lane; i < n; i += groups * 32) {
        const uint key = qwen4_rank(logits[i] - l);
        if (key > b.x) b = uint2(key, i);
    }
    b = qwen4_simd_best(b);
    if (lane == 0) best[group] = b;
}

// Take the smallest winning id even across tiles.
kernel void qwen4_arg_merge(
    device const uint2 *best [[buffer(0)]],
    device uint *next [[buffer(1)]],
    constant uint &groups [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint2 b(0, UINT_MAX);
    best += tg.y * groups;
    next += tg.y;
    for (uint i = lane; i < groups; i += 32) {
        const uint2 other = best[i];
        if (other.x > b.x || (other.x == b.x && other.y < b.y)) b = other;
    }
    b = qwen4_simd_best(b);
    if (lane == 0) next[0] = b.y;
}
