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
template <uint N, typename Words>
METAL_FUNC float qwen4_qdot_words(Words ws, const thread float *x_thread, float scale, float bias, float sum) {
    float accum = 0;
    for (uint i = 0; i < N / 4; i++) {
        accum +=
            (x_thread[4 * i] * (ws[i] & 0x000f) +
             x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
             x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
             x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
    return scale * accum + sum * bias;
}

template <uint N>
METAL_FUNC float qwen4_qdot(device const uchar *w, const thread float *x_thread, float scale, float bias, float sum) {
    return qwen4_qdot_words<N>((device const ushort *)w, x_thread, scale, bias, sum);
}
