#pragma once
#include "qwen4.h"

// Decode helpers from MLX v0.32.5, kernels/quantized.h (MIT, see LICENSE-MLX).
// load_vector<bits=4>: x_thread is pre-scaled so qdot can multiply by the
// unshifted nibble masks.
template <uint N>
METAL_FUNC float qwen4_load_x(device const bfloat *x, thread float *x_thread) {
    float sum = 0;
    for (uint i = 0; i < N; i += 4) {
        sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
        x_thread[i] = x[i];
        x_thread[i + 1] = x[i + 1] / 16.0f;
        x_thread[i + 2] = x[i + 2] / 256.0f;
        x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
    return sum;
}

// qdot<bits=4>, from a buffer or a packed row already held in registers.
// Each masked integer is j*2^(4*i), with j <= 15 and i <= 3. These
// numbers (up to 61440) are exactly representable even in binary16.
// Widen the decoded integer before multiplying. All arithmetic remains
// in float, with the original input scaling and order of additions.
template <uint N, typename Words>
METAL_FUNC float qwen4_qdot_words(Words ws, const thread float *x_thread, float scale, float bias, float sum) {
    float accum = 0;
    for (uint i = 0; i < N / 4; i++) {
        accum +=
            (x_thread[4 * i] * float(half(ws[i] & 0x000f)) +
             x_thread[4 * i + 1] * float(half(ws[i] & 0x00f0)) +
             x_thread[4 * i + 2] * float(half(ws[i] & 0x0f00)) +
             x_thread[4 * i + 3] * float(half(ws[i] & 0xf000)));
    }
    return scale * accum + sum * bias;
}

template <uint N>
METAL_FUNC float qwen4_qdot(device const uchar *w, const thread float *x_thread, float scale, float bias, float sum) {
    return qwen4_qdot_words<N>((device const ushort *)w, x_thread, scale, bias, sum);
}

// Two projections of the same 2048-wide input, one output per SIMD group.
// Keep the BF16 boundary between qmv_fast and the pointwise consumer.
METAL_FUNC bfloat2 qwen4_qmv_pair(
    device const uchar *gate, device const bfloat *gs, device const bfloat *gb,
    device const uchar *up, device const bfloat *us, device const bfloat *ub,
    device const bfloat *x, uint row, uint lane) {
    float g = 0, u = 0;
    for (uint k = lane * 16; k < 2048; k += 512) {
        float xv[16];
        const float sum = qwen4_load_x<16>(x + k, xv);
        const uint offset = row * 2048 + k;
        const uint i = offset / 64;
        g += qwen4_qdot<16>(gate + offset / 2, xv, gs[i], gb[i], sum);
        u += qwen4_qdot<16>(up + offset / 2, xv, us[i], ub[i], sum);
    }
    return bfloat2(bfloat(simd_sum(g)), bfloat(simd_sum(u)));
}

// The same MLX lane input feeds many Q4 rows. On M5 Ultra the binary
// power-of-two shifts of a BF16 lane are representable in BF16 (including
// Metal's flush to zero). Keep the four-term bias sums in FP32.
// Lay out the four vectors separately so adjacent lanes read together.
struct Qwen4Prepared {
    bfloat4 x[4][32];
    float sum[32];
};

METAL_FUNC float qwen4_read_prepared(device const Qwen4Prepared *x, uint offset, thread float *v) {
    const uint lane = (offset / 16) % 32;
    x += offset / 512;
    for (uint j = 0; j < 4; ++j) {
        const float4 a = float4(x->x[j][lane]);
        for (uint k = 0; k < 4; ++k) v[4 * j + k] = a[k];
    }
    return x->sum[lane];
}
