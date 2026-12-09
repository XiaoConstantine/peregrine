#include "qwen4.h"

// The ends of one Qwen4 decode step (mlx-lm qwen4_exp Model and
// generate_step): the token's embedding tiled over the 4 hyper streams, and
// the greedy pick from logprobs = logits - logsumexp(logits), in BF16.

// QuantizedEmbedding rows ids[t] (affine_dequantize, 4 bits, group 64) of a
// [vocab, 2048] table, each written to all 4 streams of hyper row t
// (mx.tile). One thread per byte of each of `count` tokens.
kernel void qwen4_embed_bf16(
    device const uint8_t *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const uint *ids [[buffer(3)]],
    device bfloat *hyper [[buffer(4)]],
    constant uint &count [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    const uint t = tid / 1024, i = tid % 1024;
    if (t >= count) return;
    const ulong row = ids[t];
    hyper += t * 4 * 2048;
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

// mx.logsumexp over the logits (logsumexp_looped, N_READS 4, f32). MLX
// launches its pipeline's maximum; launch exactly 1024 threads, since the
// final simd_max and simd_sum read all 32 slots of local_max and
// local_normalizer.
kernel void qwen4_logsumexp_bf16(
    device const bfloat *in [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant int &axis_size [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]])
{
    constexpr int N_READS = 4;
    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];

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

    prevmax = maxval;
    if (simd_lane_id == 0) local_max[simd_group_id] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = simd_max(local_max[simd_lane_id]);
    normalizer *= fast::exp(prevmax - maxval);
    if (simd_lane_id == 0) local_normalizer[simd_group_id] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = simd_sum(local_normalizer[simd_lane_id]);

    if (lid == 0) out[0] = isinf(maxval) ? bfloat(maxval) : bfloat(log(normalizer) + maxval);
}

// MLX's ArgMax order (arg_reduce.metal): NaN beats any number, and ties,
// NaN with NaN included, go to the smaller id. It is a total order, so the
// reduction order cannot change the pick.
static inline bool qwen4_argmax_better(bfloat v, uint i, bfloat bv, uint bi)
{
    return (isnan(float(v)) && (!isnan(float(bv)) || i < bi)) ||
           (!isnan(float(bv)) && (v > bv || (v == bv && i < bi)));
}

// mx.argmax of logits - lse, both BF16, so the subtraction rounds and can tie
// distinct logits. One 1024-thread threadgroup.
kernel void qwen4_logprob_argmax(
    device const bfloat *logits [[buffer(0)]],
    device const bfloat *lse [[buffer(1)]],
    device uint *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat best_v[1024];
    threadgroup uint best_i[1024];
    const bfloat l = lse[0];
    bfloat bv = bfloat(-INFINITY);
    uint bi = 0;
    for (uint i = tid; i < n; i += 1024) {
        const bfloat v = logits[i] - l;
        if (qwen4_argmax_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    best_v[tid] = bv;
    best_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 512; stride > 0; stride /= 2) {
        if (tid < stride) {
            const bfloat v = best_v[tid + stride];
            const uint i = best_i[tid + stride];
            if (qwen4_argmax_better(v, i, best_v[tid], best_i[tid])) {
                best_v[tid] = v;
                best_i[tid] = i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out[0] = best_i[0];
}
