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

// A small final prefill fragment uses MLX's vector reductions,
// not the NAX reduction used by target verification. Change only the
// addresses, including the scalar route's 8-value affine dot product.
template <int rows>
[[kernel]] void glimmer_tile_tail(
    device const uint *weights, device const bfloat *scales, device const bfloat *biases,
    device const bfloat *x, device bfloat *y,
    constant int &K, constant int &N, constant int &M,
    uint3 tid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint first = tid.y * 8 + sg * 4;
    weights += (first / 32) * (K / 128) * 1088;
    const uint stripe = (first / 8 % 4) * 256;
    if constexpr (rows == 1) {
        float result[4] = {};
        for (uint k = lane * 8; k < uint(K); k += 256) {
            float v[8];
            float sum = load_vector<bfloat, float, 8, 8>(x + k, v);
            const device uint *tile = weights + (k / 128) * 1088;
            const uint offset = stripe + (k / 16 % 2) * 128 + (k / 32 % 4) * 4 + (k % 16) / 4;
            for (uint r = 0; r < 4; ++r) {
                const uint row = first + r;
                const uint pair = tile[1024 + (row % 32) * 2 + (k / 64 % 2)];
                const device uchar *data = (const device uchar*)(tile + offset + (row % 8) * 16);
                result[r] += qdot<float, 8, 8>(data, v, float(as_type<bfloat>(ushort(pair))),
                                                float(as_type<bfloat>(ushort(pair >> 16))), sum);
            }
        }
        for (uint r = 0; r < 4; ++r) {
            const float total = simd_sum(result[r]);
            if (lane == 0) y[first + r] = bfloat(total);
        }
    } else {
        const uint row = first + lane / 8;
        const uint begin = tid.x * rows;
        // A lane keeps the same half of a group pair for every 512
        // columns. Resolve row addresses once, outside the inner dots.
        const uint offset = stripe + (row % 8) * 16 + (lane % 2) * 8;
        const uint meta = 1024 + (row % 32) * 2 + lane % 2;
        const device bfloat *xv[rows];
        for (uint r = 0; r < rows; ++r) xv[r] = x + min(begin + r, uint(M) - 1) * K;
        float result[rows] = {};
        for (uint g = lane % 8; g < uint(K) / 64; g += 8) {
            const device uint *tile = weights + (g / 2) * 1088;
            const uint pair = tile[meta];
            const float s = float(as_type<bfloat>(ushort(pair)));
            const float b = float(as_type<bfloat>(ushort(pair >> 16)));
            #pragma clang loop unroll_count(4)
            for (uint sc = 0; sc < 8; ++sc) {
                const uint k = g * 64 + sc * 8;
                const uint word = offset + (sc / 2 % 2) * 128 + (sc / 4) * 4 + (sc & 1) * 2;
                float v[8];
                dequantize<float, 8, 8>((const device uchar*)(tile + word), s, b, v);
                #pragma unroll
                for (uint r = 0; r < rows; ++r) {
                    float sum = 0;
                    #pragma unroll
                    for (uint j = 0; j < 8; ++j) sum += float(xv[r][k + j]) * v[j];
                    result[r] += sum;
                }
            }
        }
        for (uint r = 0; r < rows; ++r) {
            float v = result[r];
            v += simd_shuffle_down(v, 4);
            v += simd_shuffle_down(v, 2);
            v += simd_shuffle_down(v, 1);
            if (lane % 8 == 0 && begin + r < uint(M)) y[(begin + r) * N + row] = bfloat(v);
        }
    }
}
#define GL_TILE_TAIL(n) instantiate_kernel("glimmer_tile_tail_" #n, glimmer_tile_tail, n)
GL_TILE_TAIL(1)
GL_TILE_TAIL(2)
GL_TILE_TAIL(3)
GL_TILE_TAIL(4)
GL_TILE_TAIL(5)
GL_TILE_TAIL(6)
GL_TILE_TAIL(7)
GL_TILE_TAIL(8)
