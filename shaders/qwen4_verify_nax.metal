// Q4 projection for wide Qwen4 verification. Use the matrix unit only for
// the 16 integer-weight products of a single MLX lane. The affine terms,
// accumulation across 512-wide blocks and final SIMD reduction stay FP32.
#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"
#include "qwen4_qmv.h"

struct VerifyInput {
    // Unlike qwen4_prepare, the column here is the token index. All 32
    // tokens at the same 16-wide offset feed one matrix operation.
    Qwen4Prepared block;
    uint repair;
    uint pad[3];
};
static_assert(sizeof(VerifyInput) == 1168);

// Each nonzero finite BF16 value is a multiple of 2^(e-127-7+tz),
// where e is its biased exponent and tz counts trailing mantissa zeros.
// Let u be the smallest such unit in the 16 inputs. Every partial sum
// of nibble products is an integer multiple of u. As the nibbles
// are nonnegative, its magnitude is bounded by 15 times the larger
// of the positive and negative input masses. Use 16 instead of 15
// for slack in the FP32 sum. If floor(log2(mass)) + 4 - log2(u) < 24,
// every addition is exact in FP32, independently of the order. The
// exponent limits keep shifts and sums away from underflow/overflow.
static inline bool exact_lane(device const bfloat *x) {
    uint lo = 255, hi = 0, unit = 255;
    float pos = 0, neg = 0;
    for (uint i = 0; i < 16; ++i) {
        const uint bits = as_type<ushort>(x[i]) & 32767;
        const uint e = bits >> 7;
        lo = min(lo, bits == 0 ? 255u : e);
        hi = max(hi, e);
        unit = min(unit, bits == 0 ? 255u : e + ctz((bits & 127) | 128u));
        pos += max(float(x[i]), 0.0f);
        neg += max(-float(x[i]), 0.0f);
    }
    return lo >= 64 && hi < 190 && (as_type<uint>(max(pos, neg)) >> 23) <= unit + 12;
}

kernel void verify_prepare_wide(
    device const bfloat *x [[buffer(0)]],
    device VerifyInput *dst [[buffer(1)]],
    constant uint &width [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group.x, token = group.y * 32 + lane;
    // Duplicate a valid row for padding. No padded output is stored.
    x += min(token, count - 1) * width + slot * 16;
    dst += slot + group.y * (width / 16);
    float v[16];
    dst->block.sum[lane] = qwen4_load_x<16>(x, v);
    for (uint j = 0; j < 4; ++j)
        dst->block.x[j][lane] = bfloat4(float4(v[4*j], v[4*j+1], v[4*j+2], v[4*j+3]));
    const uint mask = simd_sum((token >= count || exact_lane(x)) ? 0u : (1u << lane));
    if (lane == 0) dst->repair = mask;
}

// Return 16 dot products per lane. The startup arithmetic check exercises
// this same code before the affine terms or BF16 rounding can hide errors.
METAL_FUNC void verify_dot_block(
    device const ushort *w, device const VerifyInput *cur, uint k,
    uint off, uint lane, thread float *result) {
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> mm;
    auto a = mm.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = mm.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    // The two 16x16 register tiles follow the same layout as MLX Steel.
    const short2 coord = mlx::steel::BaseNAXFrag::get_coord();
    for (uint i = 0; i < 2; ++i) {
        const uint r = coord.y + 8 * i;
        const ushort bits = w[(r * k + off + coord.x) / 4];
        const bfloat4 row = cur->block.x[coord.x / 4][r];
        const bfloat4 row2 = cur->block.x[coord.x / 4][r + 16];
        for (uint l = 0; l < 4; ++l) {
            // A shifted nibble is exactly representable in BF16.
            a[4*i+l] = bfloat(float(half(bits & (15u << (l * 4)))));
            b[4*i+l] = row[l];
            b[4*i+l+8] = row2[l];
            c[4*i+l] = c[4*i+l+8] = 0.0f;
        }
    }
    mm.run(a, b, c);

    // Recompute uncertified dots in the original order before any
    // scale or bias is applied. Each half SIMD group repairs a token.
    uint mask = cur->repair;
    while (mask) {
        const uint t0 = ctz(mask);
        mask &= mask - 1;
        const uint t1 = mask ? ctz(mask) : 32;
        mask &= mask - 1;
        const uint t = (lane < 16 || t1 == 32) ? t0 : t1;
        float xv[16];
        qwen4_read_prepared(&cur->block, t * 16, xv);
        const ushort4 words = *(device const ushort4 *)(w + ((lane % 16) * k + off) / 4);
        const float dot = qwen4_qdot_words<16>(words, xv, 1, 0, 0);
        for (uint i = 0; i < 2; ++i) {
            const float val0 = simd_shuffle(dot, ushort(coord.y + i * 8));
            const float val1 = simd_shuffle(dot, ushort(coord.y + i * 8 + 16));
            for (uint u = 0; u < 2; ++u) {
                for (uint l = 0; l < 4; ++l) {
                    if (t0 == coord.x + u * 16 + l) c[u*8+i*4+l] = val0;
                    if (t1 == coord.x + u * 16 + l) c[u*8+i*4+l] = val1;
                }
            }
        }
    }
    // qwen4_qdot_words starts with positive zero. The cooperative
    // product alone can produce negative zero for an all -0 input.
    for (uint i = 0; i < 16; ++i) result[i] = 0.0f + c[i];
}

// Write the probe in [output, token, slot] order.
kernel void verify_probe_wide(
    device const ushort *w [[buffer(0)]],
    device const VerifyInput *x [[buffer(1)]],
    device float *result [[buffer(2)]],
    constant uint &k [[buffer(3)]],
    uint slot [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float dots[16];
    verify_dot_block(w, x + slot, k, slot * 16, lane, dots);
    for (short i = 0; i < 16; ++i) {
        const short2 coord = mlx::steel::BaseNAXFrag::get_coord(i % 8);
        const uint out = coord.x + (i / 8) * 16;
        result[(coord.y * 32 + out) * (k / 16) + slot] = dots[i];
    }
}

// 32 SIMD groups represent the 32 lanes of qmv_fast. Each group
// calculates one 16-element dot for 16 output channels and 32 tokens,
// then advances by 512 in K, accumulating the affine results in order.
kernel void verify_project_wide(
    device const ushort *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const VerifyInput *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &k [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &count [[buffer(7)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const short2 coord = mlx::steel::BaseNAXFrag::get_coord();
    // The hyper gate has 260 columns. Shift a partial tile back to
    // read only valid weights and suppress its overlapping stores.
    const uint col = min(tile.x * 16, n - 16);
    x += tile.y * (k / 16);
    float v[16] = {};
    #pragma clang loop unroll(disable)
    for (uint j = 0; j < k / 512; ++j) {
        const uint off = sg * 16 + j * 512;
        device const VerifyInput *cur = x + sg + j * 32;
        float dots[16];
        verify_dot_block(w + col * (k / 4), cur, k, off, lane, dots);

        for (uint i = 0; i < 2; ++i) {
            const uint idx = ((col + coord.y + 8 * i) * k + off) / 64;
            const float sc = scales[idx], bi = biases[idx];
            for (uint t = 0; t < 2; ++t) {
                for (uint l = 0; l < 4; ++l) {
                    const float sum = cur->block.sum[coord.x + l + 16 * t];
                    v[8*t+4*i+l] += sc * dots[8*t+4*i+l] + bi * sum;
                }
            }
        }
    }

    // Transpose each half in 32 KiB. XOR spreads both directions
    // across banks. The original lane order is restored for simd_sum.
    threadgroup float4 part[2][32][32];
    for (uint t = 0; t < 2; ++t) {
        if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2; ++i) {
            const uint j = t * 8 + i * 4;
            part[i][lane][sg ^ lane] = float4(v[j], v[j+1], v[j+2], v[j+3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2; ++i) {
            const float4 reduced = simd_sum(part[i][sg][lane ^ sg]);
            const uint row = ((sg >> 1) & 3) + ((sg >> 2) & 4) + i * 8;
            const uint first = tile.y * 32 + t * 16 + (((sg >> 2) & 2) | (sg & 1)) * 4;
            for (uint j = 0; j < 4; ++j) {
                if (lane == 0 && first + j < count && col + row >= tile.x * 16)
                    y[(first + j) * n + col + row] = bfloat(reduced[j]);
            }
        }
    }
}
#endif
