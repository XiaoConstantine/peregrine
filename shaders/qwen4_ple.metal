#include "qwen4.h"
#include <metal_simdgroup_matrix>

// Qwen4 PLE (per-layer n-gram embedding; mlx-lm qwen4_exp PLELayer) over one
// or more tokens. Each token's hyper state is 4 streams of 2048, one [8192]
// row.
//   emb    = 16 n-gram table rows, dequantized         [2048]
//   gate_s = signed sqrt(norm_key(key_proj(emb))_s . norm_query(hyper)_s / sqrt(2048))
//   gated  = concat_s(sigmoid(gate_s) * value_proj(emb))
//   hyper += gated + silu(conv(norm_conv(gated)))      depthwise, 4 taps, dilation 3

constant constexpr uint QWEN4_PLE_HIDDEN = 2048;
constant constexpr uint QWEN4_PLE_WIDTH = 4 * 2048;
// The conv keeps the last 9 normed inputs; its taps read rows 0, 3, 6, 9.
constant constexpr uint QWEN4_PLE_STATE = 9;

// mx.dequantize of the 16 gathered rows (affine_dequantize, 4 bits, group 64):
// each row is 16 words, then 2 BF16 scales, then 2 BF16 biases (72 bytes).
// One thread per byte writes its 2 values; token t's rows follow token t-1's.
kernel void qwen4_ple_embed_bf16(
    device const uint8_t *rows [[buffer(0)]],
    device bfloat *emb [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    const uint head = i / 64, byte = i % 64;
    device const uint8_t *row = rows + head * 72;
    const uint group = byte / 32;
    const bfloat scale = reinterpret_cast<device const bfloat *>(row + 64)[group];
    const bfloat bias = reinterpret_cast<device const bfloat *>(row + 68)[group];
    const uint val = row[byte];
    device bfloat *out = emb + head * 128 + byte * 2;
    for (int j = 0; j < 2; j++) {
        uint8_t d;
        d = (val >> (4 * j)) & 0x0f;
        out[j] = scale * d + bias;
    }
}

// gated[r, s, d] = sigmoid(gate_rs) * value[r, d]. One 512-thread threadgroup
// per token and stream. From 8 tokens MLX sums with row_reduce_simple instead
// of row_reduce_looped; for 2048-wide rows both add the same values in the
// same order. The dot is (key * query) in BF16, then .sum(-1) as MLX's
// row_reduce_looped sums BF16 (4 reads per thread in BF16, simd_sum, then
// across the 16 SIMD groups), then each op of the gate rounds to BF16.
kernel void qwen4_ple_gate_bf16(
    device const bfloat *key [[buffer(0)]],
    device const bfloat *query [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device bfloat *gated [[buffer(3)]],
    uint stream [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat shared_vals[32];
    threadgroup bfloat gate;

    const uint base = stream * QWEN4_PLE_HIDDEN + lid * 4;
    bfloat row_total = 0;
    for (uint j = 0; j < 4; j++) {
        const bfloat product = key[base + j] * query[base + j];
        row_total = product + row_total;
    }
    bfloat total = 0;
    total = total + row_total;
    total = bfloat(simd_sum(float(total))); // bf16_math.h's simd_sum
    if (simd_lid == 0) shared_vals[simd_gid] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every SIMD group sums, as reduce_row.h does: which group holds lid 0
    // is up to the GPU.
    {
        const bfloat v = lid < 16 ? shared_vals[lid] : bfloat(0);
        total = bfloat(simd_sum(float(v)));
        if (lid == 0) {
            bfloat g = total / bfloat(45.254833995939045f); // math.sqrt(2048)
            const bfloat a = bfloat(metal::abs(float(g)));
            const bfloat lo = bfloat(1e-6f);
            const bfloat m = isnan(a) ? a : (a > lo ? a : lo);
            const bfloat root = bfloat(metal::precise::sqrt(float(m)));
            const bfloat sign = bfloat((g > bfloat(0)) - (g < bfloat(0)));
            gate = qwen4_sigmoid(root * sign);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 4; j++) {
        const uint d = lid * 4 + j;
        gated[stream * QWEN4_PLE_HIDDEN + d] = gate * value[(stream / 4) * QWEN4_PLE_HIDDEN + d];
    }
}


constant bool qwen4_ple_next [[function_constant(5)]];

// hyper[c] += gated[c] + silu(conv[c]): the depthwise conv of normed[c] and
// the state, as MLX runs nn.Conv1d(dilation 3, groups 8192): its implicit
// GEMM conv with one input channel, taps as k 0..3 of a 16-wide k tile, two
// 8x8 f32 simdgroup MMAs per output, cast to BF16. One SIMD group per
// channel computes eight tokens per matrix product. State is untouched
// until every SIMD lane has finished reading the original nine rows.
kernel void qwen4_ple_conv_bf16(
    device const bfloat *normed [[buffer(0)]],
    device bfloat *state [[buffer(1)]],
    device const bfloat *w [[buffer(2)]],
    device const bfloat *gated [[buffer(3)]],
    device bfloat *hyper [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    device bfloat *next [[buffer(6), function_constant(qwen4_ple_next)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
    threadgroup float a[4][64];
    threadgroup float b[4][64];
    threadgroup float c[4][64];
    const uint ch = tg * 4 + simd_gid;
    if (ch >= QWEN4_PLE_WIDTH) return;

    // B^T: the first row holds this channel's weights.
    for (uint i = simd_lid; i < 64; i += 32)
        b[simd_gid][i] = i < 4 ? float(w[ch * 4 + i]) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> bm;
    simdgroup_load(bm, b[simd_gid], 8, ulong2(0, 0), true);
    const auto zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint t = 0; t < tokens; t += 8) {
        // A: eight tokens by four taps, with zero padding in columns 4..7.
        const uint r = simd_lid / 4, tap = simd_lid % 4;
        const uint src = t + r + 3 * tap;
        float val = 0.0f;
        if (t + r < tokens) {
            val = src < QWEN4_PLE_STATE ? float(state[src * QWEN4_PLE_WIDTH + ch])
                : float(normed[(src - QWEN4_PLE_STATE) * QWEN4_PLE_WIDTH + ch]);
        }
        a[simd_gid][r * 8 + tap] = val;
        a[simd_gid][r * 8 + tap + 4] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> am, acc = zero;
        simdgroup_load(am, a[simd_gid], 8);
        simdgroup_multiply_accumulate(acc, am, bm, acc);
        simdgroup_multiply_accumulate(acc, zero, zero, acc);
        simdgroup_store(acc, c[simd_gid], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid < 8 && t + simd_lid < tokens) {
            const uint at = (t + simd_lid) * QWEN4_PLE_WIDTH + ch;
            const bfloat conv = bfloat(c[simd_gid][simd_lid * 8]);
            const bfloat ple = gated[at] + qwen4_silu(conv);
            hyper[at] = hyper[at] + ple;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (qwen4_ple_next && tokens > 1) {
        // Retain the whole window. The next round reads nine rows starting
        // at the accepted count, including across consecutive rejections.
        if (simd_lid < QWEN4_PLE_STATE + tokens) {
            const uint at = simd_lid * QWEN4_PLE_WIDTH + ch;
            next[at] = simd_lid < QWEN4_PLE_STATE ? state[at]
                : normed[at - QWEN4_PLE_STATE * QWEN4_PLE_WIDTH];
        }
        return;
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (simd_lid == 0) {
        device bfloat *dst = qwen4_ple_next ? next : state;
        for (uint r = 0; r < QWEN4_PLE_STATE; ++r) {
            const uint src = tokens + r;
            dst[r * QWEN4_PLE_WIDTH + ch] = src < QWEN4_PLE_STATE
                ? state[src * QWEN4_PLE_WIDTH + ch]
                : normed[(src - QWEN4_PLE_STATE) * QWEN4_PLE_WIDTH + ch];
        }
    }
}
