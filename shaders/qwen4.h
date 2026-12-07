// Qwen4 kernels adapt code from MLX (https://github.com/ml-explore/mlx),
// Copyright © 2023 Apple Inc., under the MIT License in LICENSE-MLX.
#pragma once
#include <metal_stdlib>
using namespace metal;

// Qwen4 kernels follow MLX's arithmetic, which builds its kernels with
// -fno-fast-math; greedy decode must match mlx-lm token for token. Where MLX
// runs a multiply and an add as separate ops, keep them in separate
// statements so the compiler cannot fuse them into one rounding.
#pragma METAL fp math_mode(safe)

// MLX's BF16 sigmoid (kernels/unary_ops.h on bfloat16_t): exp in float,
// then the rest in bfloat, which rounds at every step.
static inline bfloat qwen4_sigmoid(bfloat x) {
    bfloat y = 1 / (1 + bfloat(metal::precise::exp(abs(float(x)))));
    return (x < 0) ? y : 1 - y;
}

// mlx.nn.silu: x * sigmoid(x), both in bfloat.
static inline bfloat qwen4_silu(bfloat x) { return x * qwen4_sigmoid(x); }

// mlx.nn.softplus = logaddexp(x, 0) on bfloat (kernels/binary_ops.h
// LogAddExp, with utils.h's bfloat log1p).
static inline bfloat qwen4_softplus(bfloat x) {
    if (isnan(x)) return x;
    const bfloat maxval = x > 0 ? x : bfloat(0);
    const bfloat minval = x > 0 ? bfloat(0) : x;
    if (minval == -INFINITY || maxval == INFINITY) return maxval;
    const bfloat u = bfloat(metal::exp(float(minval - maxval)));
    const float xp1 = 1.0f + float(u);
    const bfloat l = xp1 == 1.0f ? u : bfloat(float(u) * (metal::log(xp1) / (xp1 - 1.0f)));
    return maxval + l;
}
