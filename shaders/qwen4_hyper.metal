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

// One decode row. Each SIMD group handles one 512-element block of the
// 8192-wide QMV. Add the 16 blocks in MLX's order before the lane reduction
// and round the projection to BF16 before applying the gate.
kernel void qwen4_hc_down_gate(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *act [[buffer(4)]],
    device bfloat *inject [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = group.x;
    x += group.y * 8192;
    act += group.y * QWEN4_HC_RANK;
    inject += group.y * QWEN4_HC_STREAMS;
    threadgroup float partial[16][32];
    float xv[16];
    const uint k = sg * 512 + lane * 16;
    const float sum = qwen4_load_x<16>(x + k, xv);
    const uint base = row * 8192 + k;
    partial[sg][lane] = qwen4_qdot<16>(w + base / 2, xv, scales[base / 64], biases[base / 64], sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float y = 0;
    for (uint block = 0; block < 16; ++block) y += partial[block][lane];
    const bfloat v = bfloat(simd_sum(y)) / bfloat(QWEN4_HC_STREAMS);
    if (lane == 0) {
        if (row < QWEN4_HC_RANK) act[row] = qwen4_silu(v);
        else inject[row - QWEN4_HC_RANK] = 2 * qwen4_sigmoid(v);
    }
}

// All four streams of one feature share the same 256 inputs. Keep the
// slow QMV's eight values per lane and sum the four BF16 products in order.
kernel void qwen4_hc_up_mix(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *act [[buffer(3)]],
    device const bfloat *normed [[buffer(4)]],
    device bfloat *mixed [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint d = tg.x * 2 + sg;
    act += tg.y * QWEN4_HC_RANK;
    normed += tg.y * 8192;
    mixed += tg.y * QWEN4_HIDDEN;
    float xv[8];
    const float sum = qwen4_load_x<8>(act + lane * 8, xv);
    bfloat output = 0;
    for (uint s = 0; s < QWEN4_HC_STREAMS; s++) {
        const uint row = s * QWEN4_HIDDEN + d;
        const uint base = row * QWEN4_HC_RANK + lane * 8;
        const float dot = qwen4_qdot<8>(w + base / 2, xv, scales[base / 64], biases[base / 64], sum);
        const bfloat up = bfloat(simd_sum(dot));
        const bfloat product = qwen4_sigmoid(up) * normed[row];
        output += product;
    }
    if (lane == 0) mixed[d] = output * bfloat(1.0f / QWEN4_HC_STREAMS);
}
