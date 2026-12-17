#include "qwen4_qmv.h"

// Q4 group-64 affine matrix-vector products for one decode token, mirroring
// MLX's qmv_fast_impl and qmv_impl (kernels/quantized.h, v0.32.5; MIT, see
// LICENSE-MLX) for bits=4: the same lane split and summation order, so
// outputs match MLX bit for bit.
// Each 64-thread threadgroup is two SIMD groups of four output rows.

constant constexpr uint QWEN4_QMV_ROWS = 4;

// For short prefills MLX uses gather_qmv_fast. Reuse eight packed output
// rows across up to three slots of one expert, keeping the reduction order.
kernel void qwen4_grouped_qmv(
    const device bfloat *x [[buffer(0)]],
    const device uchar *w [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    const device uint4 *tiles [[buffer(4)]],
    device bfloat *y [[buffer(5)]],
    constant uint &n [[buffer(7)]],
    constant uint &k [[buffer(8)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tile.y >= tiles[0].x) return;
    const uint4 desc = tiles[tile.y + 1];
    const uint expert = desc.x, start = desc.y, count = desc.z;
    const uint col = (tile.x * 2 + sg) * 8;
    const uint row = expert * n + col;
    w += row * (k / 2) + lane * 8;
    scales += row * (k / 64) + lane / 4;
    biases += row * (k / 64) + lane / 4;
    x += start * k + lane * 16;
    y += start * n + col;
    float result[3][8] = {};
    for (uint curr = 0; curr < k; curr += 512) {
        ushort4 bits[8];
        float scale[8], bias[8];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 8; ++r) {
            bits[r] = *((const device ushort4 *)(w + r * (k / 2) + curr / 2));
            scale[r] = float(scales[r * (k / 64) + curr / 64]);
            bias[r] = float(biases[r * (k / 64) + curr / 64]);
        }
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 3; ++s) {
            if (s >= count) continue;
            float xv[16];
            const float sum = qwen4_load_x<16>(x + s * k + curr, xv);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; ++r) {
                result[s][r] += qwen4_qdot_words<16>(bits[r], xv, scale[r], bias[r], sum);
            }
        }
    }
    for (uint s = 0; s < 3; ++s) {
        if (s >= count) continue;
        for (uint r = 0; r < 8; ++r) {
            const float v = simd_sum(result[s][r]);
            if (lane == 0) y[s * n + r] = bfloat(v);
        }
    }
}

// Dense decode, one SIMD group per pair of output rows. All rows are valid.
kernel void qwen4_qmv_aligned(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &width [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint R = 2;
    const uint row = tg * R;
    float result[R] = {};
    for (uint k = lane * 16; k < width; k += 512) {
        float xv[16];
        const float sum = qwen4_load_x<16>(x + k, xv);
        for (uint r = 0; r < R; ++r) {
            const uint offset = (row + r) * width + k;
            const uint group = offset / 64;
            result[r] += qwen4_qdot<16>(w + offset / 2, xv, scales[group], biases[group], sum);
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float value = simd_sum(result[r]);
        if (lane == 0) y[row + r] = bfloat(value);
    }
}

// Prefix state buffers are 16-byte aligned and all dispatches cover
// complete vectors. Copy the stored bits, including the FP32 recurrence.
kernel void qwen4_fork_buffer(
    device const uint4 *src [[buffer(0)]],
    device uint4 *dst [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    dst[i] = src[i];
}

// System One scores a few named labels. Keep the same 16 values per lane,
// accumulation order and BF16 rounding as qwen4_qmv_aligned above.
kernel void qwen4_qmv_labels(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &width [[buffer(5)]],
    device const uint *ids [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = ids[tg];
    float result = 0;
    for (uint k = lane * 16; k < width; k += 512) {
        float xv[16];
        const float sum = qwen4_load_x<16>(x + k, xv);
        const uint offset = row * width + k;
        const uint group = offset / 64;
        result += qwen4_qdot<16>(w + offset / 2, xv, scales[group], biases[group], sum);
    }
    const float value = simd_sum(result);
    if (lane == 0) y[tg] = bfloat(value);
}

// Independent decode streams share weights. Each stream keeps its own
// qmv_fast accumulator, 16 values per lane and increasing 512-wide blocks.
// In particular, never switch to the prefill QMM for a larger batch.
template<uint B, uint R, bool Prepared>
METAL_FUNC void qwen4_qmv_tile(
    device const ushort4 *w, device const bfloat *scales, device const bfloat *biases,
    device const bfloat *x, device bfloat *y, uint k, uint n, uint col, uint lane)
{
    float result[B][R] = {};
    for (uint base = lane * 16; base < k; base += 512) {
        ushort4 bits[R];
        float scale[R], bias[R];
        for (uint r = 0; r < R; ++r) {
            const uint off = min(col + r, n - 1) * k + base;
            bits[r] = w[off / 16];
            scale[r] = float(scales[off / 64]);
            bias[r] = float(biases[off / 64]);
        }
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B; ++b) {
            float xv[16];
            const float sum = Prepared
                ? qwen4_read_prepared((device const Qwen4Prepared *)x, b * k + base, xv)
                : qwen4_load_x<16>(x + b * k + base, xv);
            for (uint r = 0; r < R; ++r)
                result[b][r] += qwen4_qdot_words<16>(bits[r], xv, scale[r], bias[r], sum);
        }
    }
    for (uint b = 0; b < B; ++b) {
        for (uint r = 0; r < R; ++r) {
            const float value = simd_sum(result[b][r]);
            if (lane == 0 && col + r < n) y[b * n + col + r] = bfloat(value);
        }
    }
}

template<uint B>
kernel void qwen4_qmv_batch(
    device const ushort4 *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &k [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &count [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // Divide the rows as evenly as possible between groups of up to
    // four streams. Give the first groups B rows and the rest B - 1.
    const uint full = count - ((count + 3) / 4) * (B - 1);
    const uint first = sg * (B - 1) + min(sg, full);
    x += first * k;
    y += first * n;
    if (B > 2 && sg >= full)
        qwen4_qmv_tile<B - 1, 2, false>(w, scales, biases, x, y, k, n, tg * 2, lane);
    else
        qwen4_qmv_tile<B, 2, false>(w, scales, biases, x, y, k, n, tg * 2, lane);
}

template [[host_name("qwen4_qmv_batch_2")]] kernel decltype(qwen4_qmv_batch<2>) qwen4_qmv_batch<2>;
template [[host_name("qwen4_qmv_batch_3")]] kernel decltype(qwen4_qmv_batch<3>) qwen4_qmv_batch<3>;
template [[host_name("qwen4_qmv_batch_4")]] kernel decltype(qwen4_qmv_batch<4>) qwen4_qmv_batch<4>;

kernel void qwen4_prepare(device const bfloat *x [[buffer(0)]],
                          device Qwen4Prepared *dst [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    float v[16];
    const float sum = qwen4_load_x<16>(x + i * 16, v);
    const uint lane = i % 32;
    dst += i / 32;
    dst->sum[lane] = sum;
    for (uint j = 0; j < 4; ++j) {
        dst->x[j][lane] = bfloat4(float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]));
    }
}

// Tile prepared projections along both axes. A SIMD group handles
// four vocabulary logits for up to eight rows, or two features for
// up to four rows on the narrower gated-delta projections.
template<uint B, uint R>
kernel void qwen4_prepared(
    device const ushort4 *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &k [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &count [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint cap = R == 4 ? 8 : 4;
    const uint tiles = (count + cap - 1) / cap;
    const uint full = count - tiles * (B - 1);
    const uint first = tg.y * (B - 1) + min(tg.y, full);
    const uint col = (tg.x * simds + sg) * R;
    x += first * (k + k / 8);
    y += first * n;
    if (tg.y >= full)
        qwen4_qmv_tile<B - 1, R, true>(w, scales, biases, x, y, k, n, col, lane);
    else
        qwen4_qmv_tile<B, R, true>(w, scales, biases, x, y, k, n, col, lane);
}

template [[host_name("qwen4_prepared_2")]] kernel decltype(qwen4_prepared<2, 2>) qwen4_prepared<2, 2>;
template [[host_name("qwen4_prepared_3")]] kernel decltype(qwen4_prepared<3, 2>) qwen4_prepared<3, 2>;
template [[host_name("qwen4_prepared_4")]] kernel decltype(qwen4_prepared<4, 2>) qwen4_prepared<4, 2>;
template [[host_name("qwen4_packed_head_4")]] kernel decltype(qwen4_prepared<4, 4>) qwen4_prepared<4, 4>;
template [[host_name("qwen4_packed_head_5")]] kernel decltype(qwen4_prepared<5, 4>) qwen4_prepared<5, 4>;
template [[host_name("qwen4_packed_head_6")]] kernel decltype(qwen4_prepared<6, 4>) qwen4_prepared<6, 4>;
template [[host_name("qwen4_packed_head_7")]] kernel decltype(qwen4_prepared<7, 4>) qwen4_prepared<7, 4>;
template [[host_name("qwen4_packed_head_8")]] kernel decltype(qwen4_prepared<8, 4>) qwen4_prepared<8, 4>;

// True for the gather (expert) specialization; dense projections bind no
// expert ids or input stride and skip the slot arithmetic.
constant bool qwen4_gather [[function_constant(0)]];

// qmv_fast with partial rows: in_dim % 512 == 0, any out_dim. Rows past the
// output reuse the last valid row's weights and are not stored.
// gather_qmv_fast is the same per expert: slot i reads expert experts[i] of a
// stacked [experts, out_dim, in_dim] weight and x + (i / x_group) * x_stride,
// and writes
// y + i * out_dim. A dense projection is one slot of expert 0.
kernel void qwen4_qmv_fast_bf16(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &in_dim [[buffer(5)]],
    constant uint &out_dim [[buffer(6)]],
    device const uint *experts [[buffer(7), function_constant(qwen4_gather)]],
    constant uint &x_stride [[buffer(8), function_constant(qwen4_gather)]],
    constant uint &x_group [[buffer(9), function_constant(qwen4_gather)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint values_per_thread = 16;
    constexpr uint block_size = values_per_thread * 32;
    const uint slot_groups = (out_dim + 2 * QWEN4_QMV_ROWS - 1) / (2 * QWEN4_QMV_ROWS);
    const uint slot = qwen4_gather ? tg / slot_groups : 0;
    const uint row_group = qwen4_gather ? tg % slot_groups : tg;
    const uint out_row = row_group * 2 * QWEN4_QMV_ROWS + simd_gid * QWEN4_QMV_ROWS;
    if (out_row >= out_dim) return;
    const uint last_row = min(QWEN4_QMV_ROWS - 1, out_dim - 1 - out_row);
    const uint row_bytes = in_dim / 2;
    const uint row_groups = in_dim / 64;
    const ulong expert_rows = qwen4_gather ? ulong(experts[slot]) * out_dim : 0;

    w += (expert_rows + out_row) * row_bytes + lane * 8;
    scales += (expert_rows + out_row) * row_groups + lane / 4;
    biases += (expert_rows + out_row) * row_groups + lane / 4;
    x += (qwen4_gather ? (slot / x_group) * x_stride : 0) + lane * values_per_thread;
    y += slot * out_dim;

    float x_thread[values_per_thread];
    float result[QWEN4_QMV_ROWS] = {0};
    for (uint k = 0; k < in_dim; k += block_size) {
        const float sum = qwen4_load_x<values_per_thread>(x, x_thread);
        for (uint row = 0; row < QWEN4_QMV_ROWS; row++) {
            const uint src = min(row, last_row);
            result[row] += qwen4_qdot<values_per_thread>(
                w + src * row_bytes, x_thread, scales[src * row_groups], biases[src * row_groups], sum);
        }
        w += block_size / 2;
        scales += block_size / 64;
        biases += block_size / 64;
        x += block_size;
    }

    for (uint row = 0; row < QWEN4_QMV_ROWS; row++) {
        result[row] = simd_sum(result[row]);
        if (lane == 0 && row <= last_row) y[out_row + row] = bfloat(result[row]);
    }
}

// qmv: MLX's route for in_dim % 512 != 0 except 64 and 128 (qmv_quad).
// linear.zig allows it only for in_dim % 256 == 0 and out_dim % 8 == 0, where
// MLX's last-tile shift is a no-op and no two SIMD groups share a row.
kernel void qwen4_qmv_bf16(
    device const uchar *w [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &in_dim [[buffer(5)]],
    constant uint &out_dim [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint values_per_thread = 8;
    constexpr uint block_size = values_per_thread * 32;
    const uint out_row = tg * 2 * QWEN4_QMV_ROWS + simd_gid * QWEN4_QMV_ROWS;
    if (out_row >= out_dim) return;
    const uint row_bytes = in_dim / 2;
    const uint row_groups = in_dim / 64;

    w += out_row * row_bytes + lane * 4;
    scales += out_row * row_groups + lane / 8;
    biases += out_row * row_groups + lane / 8;
    x += lane * values_per_thread;

    float x_thread[values_per_thread];
    float result[QWEN4_QMV_ROWS] = {0};
    for (uint k = 0; k < in_dim; k += block_size) {
        const float sum = qwen4_load_x<values_per_thread>(x, x_thread);
        for (uint row = 0; row < QWEN4_QMV_ROWS; row++) {
            result[row] += qwen4_qdot<values_per_thread>(
                w + row * row_bytes, x_thread, scales[row * row_groups], biases[row * row_groups], sum);
        }
        w += block_size / 2;
        scales += block_size / 64;
        biases += block_size / 64;
        x += block_size;
    }

    for (uint row = 0; row < QWEN4_QMV_ROWS; row++) {
        result[row] = simd_sum(result[row]);
        if (lane == 0) y[out_row + row] = bfloat(result[row]);
    }
}
