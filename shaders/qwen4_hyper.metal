#include "qwen4_qmv.h"

// Qwen4 hyper connections (mlx-lm qwen4_exp GatedResidual and _inject) over
// one or more rows. Each row's hyper state is 4 streams of 2048, stored as
// one [8192] row; MLX computes every row as it does for one.
//   normed = hc_norm(hyper)                     per-stream RMSNorm, then * (1+w)
//   down   = W_down(normed)                     [256 rank | 4 inject]
//   w      = sigmoid(W_up(silu(down[:256] / 4)))
//   mixed  = mean_s(w_s * normed_s)
//   inject = 2 * sigmoid(down[256:] / 4)
//   hyper += concat_s(inject_s * y)             after the block computes y

constant constexpr uint QWEN4_HC_STREAMS = 4;
constant constexpr uint QWEN4_HIDDEN = 2048;
constant constexpr uint QWEN4_HC_RANK = 256;
constant constexpr uint QWEN4_HC_NORM_READS = 4;

// One 512-thread threadgroup per row and stream, as mx.fast.rms_norm(x, None) over the
// 2048-wide groups (rms_single_row: 4 reads per thread, FP32 sums), then
// * weight.
// Between blocks, apply the previous residual before normalizing. Keep
// each BF16 rounding point and write back the updated state for later blocks.
constant bool inject_first [[function_constant(4)]];
kernel void qwen4_hc_norm_bf16(
    device bfloat *hyper [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *normed [[buffer(2)]],
    constant float &eps [[buffer(3)]],
    device const bfloat *y [[buffer(4), function_constant(inject_first)]],
    device const bfloat *inject [[buffer(5), function_constant(inject_first)]],
    uint stream [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    threadgroup float local_inv[1];
    threadgroup float local_sums[16];

    const uint base = stream * QWEN4_HIDDEN + lid * QWEN4_HC_NORM_READS;
    float x[QWEN4_HC_NORM_READS];
    float acc = 0;
    for (uint i = 0; i < QWEN4_HC_NORM_READS; i++) {
        bfloat value = hyper[base + i];
        if (inject_first) {
            const uint row = stream / QWEN4_HC_STREAMS;
            const bfloat scaled = y[row * QWEN4_HIDDEN + lid * QWEN4_HC_NORM_READS + i] * inject[stream];
            value += scaled;
            hyper[base + i] = value;
        }
        x[i] = value;
        acc += x[i] * x[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) local_sums[simd_gid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
        acc = simd_sum(lane < 16 ? local_sums[lane] : 0.0f);
        if (lane == 0) local_inv[0] = metal::precise::rsqrt(acc / QWEN4_HIDDEN + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < QWEN4_HC_NORM_READS; i++) {
        normed[base + i] = bfloat(x[i] * local_inv[0]) * weight[(base + i) % (QWEN4_HC_STREAMS * QWEN4_HIDDEN)];
    }
}

// Per row, down [width: 260, or 256 without inject rows] -> act [256] =
// silu(down / 4), inject [4] = 2 * sigmoid(down / 4).
kernel void qwen4_hc_gate_bf16(
    device const bfloat *down [[buffer(0)]],
    device bfloat *act [[buffer(1)]],
    device bfloat *inject [[buffer(2)]],
    constant uint &width [[buffer(3)]],
    constant uint &count [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    const uint r = i / width;
    const uint j = i % width;
    const bfloat v = down[i] / bfloat(QWEN4_HC_STREAMS);
    if (j < QWEN4_HC_RANK) {
        act[r * QWEN4_HC_RANK + j] = qwen4_silu(v);
    } else {
        inject[r * QWEN4_HC_STREAMS + j - QWEN4_HC_RANK] = 2 * qwen4_sigmoid(v);
    }
}

// mixed[d] = mean_s(sigmoid(up[s, d]) * normed[s, d]). MLX sums BF16 in BF16,
// stream by stream, then multiplies by 1/4.
kernel void qwen4_hc_mix_bf16(
    device const bfloat *up [[buffer(0)]],
    device const bfloat *normed [[buffer(1)]],
    device bfloat *mixed [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint d [[thread_position_in_grid]])
{
    if (d >= count) return;
    const uint row = (d / QWEN4_HIDDEN) * QWEN4_HC_STREAMS * QWEN4_HIDDEN;
    bfloat sum = 0;
    for (uint s = 0; s < QWEN4_HC_STREAMS; s++) {
        const uint i = row + s * QWEN4_HIDDEN + d % QWEN4_HIDDEN;
        const bfloat product = qwen4_sigmoid(up[i]) * normed[i];
        sum += product;
    }
    mixed[d] = sum * bfloat(1.0f / QWEN4_HC_STREAMS);
}

// hyper[r, s, d] += inject[r, s] * y[r, d].
kernel void qwen4_hc_inject_bf16(
    device bfloat4 *hyper [[buffer(0)]],
    device const bfloat4 *y [[buffer(1)]],
    device const bfloat *inject [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    constexpr uint cols = QWEN4_HIDDEN / 4;
    const uint r = i / (QWEN4_HC_STREAMS * cols);
    const bfloat4 scaled = y[r * cols + i % cols] * inject[i / cols];
    hyper[i] += scaled;
}

// Each SIMD group handles one 512-element block of the 8192-wide QMV.
// Share the packed weights across B independent tokens. For each token,
// add the 16 blocks in MLX's order before the lane reduction and round
// the projection to BF16 before applying the gate.
template<uint B>
kernel void qwen4_hc_down_gate(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *act [[buffer(4)]],
    device bfloat *inject [[buffer(5)]],
    constant uint &count [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = group.x;
    const uint first = B == 1 ? group.y : min(group.y * B, count - B);
    const uint skip = group.y * B - first;
    threadgroup float partial[B][16][32];
    const uint k = sg * 512 + lane * 16;
    const uint base = row * 8192 + k;
    const ushort4 bits = *((device const ushort4 *)(w + base / 2));
    const float scale = scales[base / 64], bias = biases[base / 64];
    for (uint b = 0; b < B; ++b) {
        float xv[16];
        const float sum = qwen4_load_x<16>(x + (first + b) * 8192 + k, xv);
        partial[b][sg][lane] = qwen4_qdot_words<16>(bits, xv, scale, bias, sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // On an odd count, only the first group stores the overlapping row.
    if (sg >= B || sg < skip) return;
    float y = 0;
    for (uint block = 0; block < 16; ++block) y += partial[sg][block][lane];
    const bfloat v = bfloat(simd_sum(y)) / bfloat(QWEN4_HC_STREAMS);
    if (lane == 0) {
        const uint token = first + sg;
        if (row < QWEN4_HC_RANK) act[token * QWEN4_HC_RANK + row] = qwen4_silu(v);
        else inject[token * QWEN4_HC_STREAMS + row - QWEN4_HC_RANK] = 2 * qwen4_sigmoid(v);
    }
}

// A SIMD group produces two features for B tokens. Assign one lane
// to each (token, feature, stream) so all four gates can run together.
// Every dot still uses the slow QMV's eight values per lane.
template<uint B>
kernel void qwen4_hc_up_mix(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *act [[buffer(3)]],
    device const bfloat *normed [[buffer(4)]],
    device bfloat *mixed [[buffer(5)]],
    constant uint &count [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint features = 2;
    constexpr uint per_token = features * QWEN4_HC_STREAMS;
    static_assert(B * per_token <= 32);
    const uint d = (tg.x * 4 + sg) * features;
    const uint first = B == 1 ? tg.y : min(tg.y * B, count - B);
    const uint skip = tg.y * B - first;
    float xv[B][8], sum[B];
    for (uint b = 0; b < B; ++b)
        sum[b] = qwen4_load_x<8>(act + (first + b) * QWEN4_HC_RANK + lane * 8, xv[b]);

    float selected = 0;
    for (uint s = 0; s < QWEN4_HC_STREAMS; ++s) {
        for (uint r = 0; r < features; ++r) {
            const uint row = s * QWEN4_HIDDEN + d + r;
            const uint base = row * QWEN4_HC_RANK + lane * 8;
            const ushort2 bits = *((device const ushort2 *)(w + base / 2));
            const float scale = scales[base / 64], bias = biases[base / 64];
            for (uint b = 0; b < B; ++b) {
                const float dot = qwen4_qdot_words<8>(bits, xv[b], scale, bias, sum[b]);
                const float value = simd_sum(dot);
                if (lane == b * per_token + r * QWEN4_HC_STREAMS + s) selected = value;
            }
        }
    }

    // Keep inactive lanes on a valid input. Shuffle the *rounded* BF16
    // products and add in stream order, including the initial zero.
    const uint b = min(lane / per_token, B - 1);
    const uint feature = d + lane / QWEN4_HC_STREAMS % features;
    const uint stream = lane % QWEN4_HC_STREAMS;
    const uint row = (first + b) * 8192 + stream * QWEN4_HIDDEN + feature;
    const bfloat product = qwen4_sigmoid(bfloat(selected)) * normed[row];
    bfloat output = 0;
    for (uint s = 0; s < QWEN4_HC_STREAMS; ++s) {
        const ushort src = ushort(lane - stream + s);
        output += as_type<bfloat>(simd_shuffle(as_type<ushort>(product), src));
    }
    if (lane < B * per_token && stream == 0 && b >= skip)
        mixed[(first + b) * QWEN4_HIDDEN + feature] = output * bfloat(1.0f / QWEN4_HC_STREAMS);
}

template [[host_name("qwen4_hc_down_gate_1")]] kernel decltype(qwen4_hc_down_gate<1>) qwen4_hc_down_gate<1>;
template [[host_name("qwen4_hc_down_gate_2")]] kernel decltype(qwen4_hc_down_gate<2>) qwen4_hc_down_gate<2>;
template [[host_name("qwen4_hc_down_gate_3")]] kernel decltype(qwen4_hc_down_gate<3>) qwen4_hc_down_gate<3>;
template [[host_name("qwen4_hc_down_gate_4")]] kernel decltype(qwen4_hc_down_gate<4>) qwen4_hc_down_gate<4>;

template [[host_name("qwen4_hc_up_mix_1")]] kernel decltype(qwen4_hc_up_mix<1>) qwen4_hc_up_mix<1>;
template [[host_name("qwen4_hc_up_mix_2")]] kernel decltype(qwen4_hc_up_mix<2>) qwen4_hc_up_mix<2>;
template [[host_name("qwen4_hc_up_mix_3")]] kernel decltype(qwen4_hc_up_mix<3>) qwen4_hc_up_mix<3>;
template [[host_name("qwen4_hc_up_mix_4")]] kernel decltype(qwen4_hc_up_mix<4>) qwen4_hc_up_mix<4>;
