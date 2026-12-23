// Group-64 affine, adapted from MLX v0.32.5 (MIT, see LICENSE-MLX).
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

instantiate_kernel("glimmer_qmm_8", affine_qmm_t, bfloat16_t, 64, 8, false, true, false, 32, 32, 32)
instantiate_kernel("glimmer_split_8", affine_qmm_t_splitk, bfloat16_t, 64, 8, false, true, false, 32, 32, 32)
instantiate_kernel("glimmer_qmv_8", affine_qmv_fast, bfloat16_t, 64, 8, false, false, 0, 4)

#define GL_WIDE(n) instantiate_kernel("glimmer_wide_8_" #n, affine_qmv_wide, bfloat16_t, 64, 8, n, 8, false)
GL_WIDE(2)
GL_WIDE(3)
GL_WIDE(4)
GL_WIDE(5)
GL_WIDE(6)
GL_WIDE(7)
GL_WIDE(8)

// Verify several candidate tokens with the scalar kernel's K partition,
// accumulation order and BF16 store. Reuse the loaded weight rows across
// queries. All Glimmer dimensions are multiples of 512 (K) and 64 (N).
template<int bits, int rows, int outputs>
[[kernel]] void glimmer_verify(
    device const uchar *w [[buffer(0)]],
    device const bfloat *s [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant int &K [[buffer(5)]],
    constant int &N [[buffer(6)]],
    constant int &M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr int step = 64 / bits;
    const int first = tid.x * rows;
    const int col = (tid.y * 2 + sg) * outputs;
    const int stride = K * bits / 8;
    float acc[rows][outputs] = {};
    w += col * stride + lane * 8;
    s += col * (K / 64) + lane * step / 64;
    b += col * (K / 64) + lane * step / 64;
    x += first * K + lane * step;
    for (int i = 0; i < K; i += 32 * step) {
        if (bits == 8) {
            // A padded row reuses the last valid activation. This allows a
            // straight-line dot product. Only valid rows are stored below.
            float a[rows][step], sum[rows];
            #pragma clang loop unroll(full)
            for (int m = 0; m < rows; ++m) {
                const int row = min(m, M - first - 1);
                sum[m] = load_vector<bfloat, float, step, bits>(x + i + row * K, a[m]);
            }
            #pragma clang loop unroll(full)
            for (int n = 0; n < outputs; ++n) {
                const int offset = n * K + i;
                const float scale = float(s[offset / 64]);
                const float bias = float(b[offset / 64]);
                uchar bytes[8];
                *((thread uint2 *)bytes) = *((device const uint2 *)(w + offset));
                // Convert each weight once, accumulating independent rows
                // in the same lane and K order as the one-token MLX dot.
                float value[rows] = {};
                #pragma clang loop unroll(full)
                for (int j = 0; j < step; ++j) {
                    const float weight = float(bytes[j]);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < rows; ++m) value[m] += a[m][j] * weight;
                }
                #pragma clang loop unroll(full)
                for (int m = 0; m < rows; ++m) acc[m][n] += scale * value[m] + sum[m] * bias;
            }
            continue;
        }
        uint2 words[outputs];
        float scales[outputs], biases[outputs];
        #pragma clang loop unroll(full)
        for (int n = 0; n < outputs; n++) {
            words[n] = *((device const uint2 *)(w + n * stride + i * bits / 8));
            scales[n] = float(s[n * (K / 64) + i / 64]);
            biases[n] = float(b[n * (K / 64) + i / 64]);
        }
        #pragma clang loop unroll(full)
        for (int m = 0; m < rows; ++m) {
            if (first + m >= M) continue;
            float a[step];
            float sum = load_vector<bfloat, float, step, bits>(x + i + m * K, a);
            #pragma clang loop unroll(full)
            for (int n = 0; n < outputs; n++) {
                float value = 0;
                const ushort4 packed = as_type<ushort4>(words[n]);
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    value += (a[4*j] * float(half(packed[j] & 15)) +
                              a[4*j+1] * float(half(packed[j] & 240)) +
                              a[4*j+2] * float(half(packed[j] & 3840)) +
                              a[4*j+3] * float(half(packed[j] & 61440)));
                }
                acc[m][n] += scales[n] * value + sum * biases[n];
            }
        }
    }
    for (int m = 0; m < rows && first + m < M; ++m) {
        for (int n = 0; n < outputs; ++n) {
            float value = simd_sum(acc[m][n]);
            if (lane == 0) y[(first + m) * N + col + n] = bfloat(value);
        }
    }
}
#define GL_VERIFY(b, r, n) instantiate_kernel("glimmer_verify_" #b "_" #r, glimmer_verify, b, r, n)
GL_VERIFY(8, 2, 4)
GL_VERIFY(8, 4, 4)
GL_VERIFY(8, 6, 4)
GL_VERIFY(4, 2, 4)
GL_VERIFY(4, 4, 4)
GL_VERIFY(4, 8, 2)
