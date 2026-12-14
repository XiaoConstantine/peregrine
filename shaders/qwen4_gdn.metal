#include "qwen4_qmv.h"

// Qwen4 Gated DeltaNet over `rows` tokens (mlx-lm qwen4_exp GatedDeltaNet,
// mask None). Each kernel computes a row as MLX does for any row count. Shapes are the 35B-A3B ones: 16 key heads and 32 value heads of
// 128, conv kernel 4.
//   conv  = silu(conv1d([state; qkv]))           depthwise, kernels/conv.metal
//   q, k  = normalize_qk(conv[:2048], conv[2048:4096])
//   g     = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b)
//   y     = gated delta step (mlx_lm/kernels/gated_delta.py, packed kernel)
//   out   = rms_norm(y, w) * sigmoid(f32(z))     RMSNormGated

constant constexpr uint QWEN4_GDN_CONV_DIM = 8192;
constant constexpr uint QWEN4_GDN_KEY_DIM = 2048;
constant constexpr uint QWEN4_GDN_HEAD_DIM = 128;
constant constexpr uint QWEN4_GDN_K_HEADS = 16;
constant constexpr uint QWEN4_GDN_V_HEADS = 32;

// One thread per channel and 16 output rows. Only the first tile reads or
// writes the rolling state. Later tiles read the three preceding inputs
// directly from qkv, so no inter-tile synchronization is needed.
kernel void qwen4_gdn_conv_bf16(
    device const bfloat *qkv [[buffer(0)]],
    device bfloat *conv_state [[buffer(1)]],
    device const bfloat *w [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    constexpr uint width = QWEN4_GDN_CONV_DIM;
    const uint c = gid % width, start = (gid / width) * 16;
    const device bfloat *prev = start == 0 ? conv_state : qkv + (start - 3) * width;
    bfloat in[4] = {prev[c], prev[width + c], prev[2 * width + c], 0};
    const bfloat4 taps = ((const device bfloat4 *)w)[c];
    for (uint t = start; t < min(start + 16, rows); ++t) {
        in[3] = qkv[t * QWEN4_GDN_CONV_DIM + c];
        float acc = 0.0;
        for (int i = 0; i < 4; ++i) {
            acc += static_cast<float>(in[i]) * taps[i];
        }
        out[t * QWEN4_GDN_CONV_DIM + c] = qwen4_silu(bfloat(acc));
        for (int i = 0; i < 3; ++i) in[i] = in[i + 1];
    }
    if (start == 0) {
        for (uint i = 0; i < 3; ++i)
            conv_state[i * width + c] = rows <= 16 ? in[i] : qkv[(rows - 3 + i) * width + c];
    }
}

static inline float qwen4_decay(bfloat a, float a_log, bfloat dt_bias) {
    const bfloat x = a + dt_bias;
    const float decay_rate = -metal::precise::exp(a_log);
    return metal::precise::exp(decay_rate * float(qwen4_softplus(x)));
}

// g (f32) and beta (BF16) per row and value head (`count` of them);
// compute_g is mx.compile'd, so each op rounds to its own dtype.
kernel void qwen4_gdn_gates(
    device const bfloat *a [[buffer(0)]],
    device const bfloat *b [[buffer(1)]],
    device const float *a_log [[buffer(2)]],
    device const bfloat *dt_bias [[buffer(3)]],
    device float *g [[buffer(4)]],
    device bfloat *beta [[buffer(5)]],
    constant uint &count [[buffer(6)]],
    uint h [[thread_position_in_grid]])
{
    if (h >= count) return;
    const uint head = h % QWEN4_GDN_V_HEADS;
    g[h] = qwen4_decay(a[h], a_log[head], dt_bias[head]);
    beta[h] = qwen4_sigmoid(b[h]);
}

// Single token: one SIMD group per head. Both projections round before
// the bias, softplus and sigmoid, just as the standalone kernels do.
kernel void qwen4_gdn_project_gates(
    device const uchar *a [[buffer(0)]],
    device const bfloat *as [[buffer(1)]],
    device const bfloat *ab [[buffer(2)]],
    device const uchar *b [[buffer(3)]],
    device const bfloat *bs [[buffer(4)]],
    device const bfloat *bb [[buffer(5)]],
    device const bfloat *x [[buffer(6)]],
    device const float *a_log [[buffer(7)]],
    device const bfloat *dt_bias [[buffer(8)]],
    device float *g [[buffer(9)]],
    device bfloat *beta [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = tg.x;
    x += tg.y * 2048;
    g += tg.y * QWEN4_GDN_V_HEADS;
    beta += tg.y * QWEN4_GDN_V_HEADS;
    const bfloat2 v = qwen4_qmv_pair(a, as, ab, b, bs, bb, x, head, lane);
    if (lane == 0) {
        g[head] = qwen4_decay(v.x, a_log[head], dt_bias[head]);
        beta[head] = qwen4_sigmoid(v.y);
    }
}

// MLX rms_single_row for a 128-wide row: one SIMD group, 4 values per lane,
// f32 sums. Returns rsqrt(mean(x^2) + eps) and leaves the values in v.
template<typename Input>
static inline float qwen4_head_rms(Input x, thread float *v, float eps) {
    float acc = 0;
    for (int i = 0; i < 4; i++) {
        v[i] = x[i];
        acc += v[i] * v[i];
    }
    acc = simd_sum(acc);
    return metal::precise::rsqrt(acc / QWEN4_GDN_HEAD_DIM + eps);
}

template<typename Input>
METAL_FUNC void qwen4_normalize_qk(Input x, uint head, float eps) {
    float v[4];
    const float inv = qwen4_head_rms(x, v, eps);
    const bfloat scale = head < QWEN4_GDN_K_HEADS ? bfloat(1.0f / 128.0f) : bfloat(0.08838834764831845f);
    for (int i = 0; i < 4; i++) {
        const bfloat n = bfloat(v[i] * inv);
        x[i] = n * scale;
    }
}

// normalize_qk in place on conv[r, 0:4096], one 32-thread threadgroup per
// row and head (16 q heads, then 16 k heads): rms_norm(x, None, eps / 128), then the BF16
// multiply by 1/128 for q and by 128^-0.5 for k.
kernel void qwen4_gdn_qk_norm_bf16(
    device bfloat *qk [[buffer(0)]],
    constant float &eps [[buffer(1)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = head / (2 * QWEN4_GDN_K_HEADS);
    head %= 2 * QWEN4_GDN_K_HEADS;
    device bfloat *x = qk + row * QWEN4_GDN_CONV_DIM + head * QWEN4_GDN_HEAD_DIM + lane * 4;
    qwen4_normalize_qk(x, head, eps);
}

// A command queued ahead of its consumer writes a separate state. If the
// consumer stops early the completed input state is still usable.
constant bool qwen4_gdn_next [[function_constant(5)]];

// Each lane convolves the four consecutive channels it will contribute
// to the RMS reduction. Keep the rounded SiLU and both BF16 norm steps.
METAL_FUNC void qwen4_conv_head(
    device const bfloat *qkv, device const bfloat *state, device const bfloat4 *taps,
    device bfloat *dst, bool write_state, uint head, uint lane, float eps, thread bfloat *values)
{
    constexpr uint width = QWEN4_GDN_CONV_DIM;
    const uint base = head * QWEN4_GDN_HEAD_DIM + lane * 4;
    for (uint i = 0; i < 4; ++i) {
        const uint c = base + i;
        const bfloat4 in(state[c], state[width + c], state[2 * width + c], qkv[c]);
        const bfloat4 w = taps[c];
        float acc = 0;
        for (uint t = 0; t < 4; ++t) acc += float(in[t]) * w[t];
        values[i] = qwen4_silu(bfloat(acc));
        if (write_state) {
            for (uint t = 0; t < 3; ++t) dst[t * width + c] = in[t + 1];
        }
    }
    if (head < 2 * QWEN4_GDN_K_HEADS) qwen4_normalize_qk(values, head, eps);
}

// Updating history in place requires a single writer for each Q/K head.
kernel void qwen4_gdn_conv_norm(
    device const bfloat *qkv [[buffer(0)]],
    device bfloat *state [[buffer(1)]],
    device const bfloat4 *taps [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    bfloat values[4];
    qwen4_conv_head(qkv, state, taps, state, true, head, lane, eps, values);
    const uint base = head * QWEN4_GDN_HEAD_DIM + lane * 4;
    for (uint i = 0; i < 4; ++i) out[base + i] = values[i];
}

template<typename Input>
METAL_FUNC void qwen4_gated_norm(Input y, device const bfloat *z, device const bfloat *weight,
                                 device bfloat *out, float eps, uint lane) {
    float v[4];
    const float inv = qwen4_head_rms(y, v, eps);
    for (int i = 0; i < 4; i++) {
        const bfloat n = weight[lane * 4 + i] * bfloat(v[i] * inv);
        const float gate = z[i];
        const float e = 1 / (1 + metal::precise::exp(metal::abs(gate)));
        const float sig = (gate < 0) ? e : 1 - e;
        out[i] = bfloat(float(n) * sig);
    }
}

constant bool qwen4_fuse_norm [[function_constant(4)]];

// A queued command reads the head built locally for this token. Other
// routes consume the materialized convolution one row at a time.
METAL_FUNC float qwen4_gdn_input(
    threadgroup const bfloat *local, device const bfloat *conv, uint t, uint i)
{
    return qwen4_gdn_next ? float(local[i]) : float(conv[t * QWEN4_GDN_CONV_DIM + i]);
}

// The packed gated-delta kernel (gated_delta_step_packed_btree; MIT, see
// LICENSE-MLX). On Ultra, eight lanes share a value row to reduce register
// pressure. The last level of the local reduction moves to a shuffle, keeping
// exactly the same FP32 addition tree. Each thread owns consecutive groups
// of four state elements through the entire chunk.
template <int lanes_per_row>
kernel void qwen4_gdn_recurrence(
    device const bfloat *conv [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device const bfloat *beta [[buffer(2)]],
    device float *state [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    device const bfloat *z [[buffer(6), function_constant(qwen4_fuse_norm)]],
    device const bfloat *weight [[buffer(7), function_constant(qwen4_fuse_norm)]],
    constant float &eps [[buffer(8), function_constant(qwen4_fuse_norm)]],
    device float *next [[buffer(9), function_constant(qwen4_gdn_next)]],
    device const bfloat *history [[buffer(10), function_constant(qwen4_gdn_next)]],
    device const bfloat4 *taps [[buffer(11), function_constant(qwen4_gdn_next)]],
    device bfloat *updated [[buffer(12), function_constant(qwen4_gdn_next)]],
    constant float &qk_eps [[buffer(13), function_constant(qwen4_gdn_next)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    static_assert(lanes_per_row == 4 || lanes_per_row == 8);
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = QWEN4_GDN_HEAD_DIM / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    constexpr uint row_groups = QWEN4_GDN_HEAD_DIM / rows_per_simdgroup;

    // From the SIMD-group index, not tid / 32: which threads form a SIMD group
    // is implementation-defined, and the lane must belong to this row group.
    const uint simd = simds * tg + simd_gid;
    const uint hv_idx = simd / row_groups;
    if (hv_idx >= QWEN4_GDN_V_HEADS) return;
    const uint hk_idx = hv_idx / (QWEN4_GDN_V_HEADS / QWEN4_GDN_K_HEADS);
    const uint lane_in_row = lane & (lanes_per_row - 1);
    const uint dv_idx = (simd % row_groups) * rows_per_simdgroup + lane / lanes_per_row;

    device const bfloat *q_ = conv + hk_idx * QWEN4_GDN_HEAD_DIM + lane_in_row * values_per_lane;
    device const bfloat *k_ = q_ + QWEN4_GDN_KEY_DIM;
    device const bfloat *v_ = conv + 2 * QWEN4_GDN_KEY_DIM + hv_idx * QWEN4_GDN_HEAD_DIM;
    const uint offset = (hv_idx * QWEN4_GDN_HEAD_DIM + dv_idx) * QWEN4_GDN_HEAD_DIM + lane_in_row * values_per_lane;
    device float *s_ = state + offset;
    device float *dst = qwen4_gdn_next ? next + offset : s_;

    // Queued decode has separate input and output histories. Three SIMD
    // groups can prepare Q, K and V locally while the others load state.
    // Two value heads consume each Q/K head. Only the first updates it.
    threadgroup bfloat local[3][QWEN4_GDN_HEAD_DIM];
    if (qwen4_gdn_next && simd_gid < 3) {
        const uint head = simd_gid < 2 ? simd_gid * QWEN4_GDN_K_HEADS + hk_idx
                                     : 2 * QWEN4_GDN_K_HEADS + hv_idx;
        static_assert(QWEN4_GDN_V_HEADS == 2 * QWEN4_GDN_K_HEADS);
        const bool write = simd_gid == 2 || (hv_idx & 1) == 0;
        bfloat values[4];
        qwen4_conv_head(conv, history, taps, updated, write, head, lane, qk_eps, values);
        for (uint i = 0; i < 4; ++i) local[simd_gid][lane * 4 + i] = values[i];
    }
    threadgroup bfloat core[QWEN4_GDN_HEAD_DIM];
    float st[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) st[i] = s_[i];
    if (qwen4_gdn_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const bfloat *q_local = local[0] + lane_in_row * values_per_lane;
    threadgroup const bfloat *k_local = local[1] + lane_in_row * values_per_lane;

    for (uint t = 0; t < (qwen4_fuse_norm ? 1u : rows); ++t) {
        const float gt = g[t * QWEN4_GDN_V_HEADS + hv_idx];
        float part[partials_per_lane];
        for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int e = pb * 4 + i;
                st[e] = st[e] * gt;
                acc += st[e] * qwen4_gdn_input(k_local, k_, t, e);
            }
            part[pb] = acc;
        }
        float kv_mem = (part[0] + part[1]) + (part[2] + part[3]);
        if constexpr (lanes_per_row == 4) kv_mem += (part[4] + part[5]) + (part[6] + part[7]);
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);
        if constexpr (lanes_per_row == 8) kv_mem += simd_shuffle_xor(kv_mem, 4);

        auto delta = (qwen4_gdn_input(local[2], v_, t, dv_idx) - kv_mem) * static_cast<float>(beta[t * QWEN4_GDN_V_HEADS + hv_idx]);

        for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int e = pb * 4 + i;
                st[e] = st[e] + qwen4_gdn_input(k_local, k_, t, e) * delta;
                acc += st[e] * qwen4_gdn_input(q_local, q_, t, e);
            }
            part[pb] = acc;
        }
        float out = (part[0] + part[1]) + (part[2] + part[3]);
        if constexpr (lanes_per_row == 4) out += (part[4] + part[5]) + (part[6] + part[7]);
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);
        if constexpr (lanes_per_row == 8) out += simd_shuffle_xor(out, 4);
        if (lane_in_row == 0) {
            if (qwen4_fuse_norm) core[dv_idx] = bfloat(out);
            else y[(t * QWEN4_GDN_V_HEADS + hv_idx) * QWEN4_GDN_HEAD_DIM + dv_idx] = bfloat(out);
        }
    }

    for (int i = 0; i < values_per_lane; ++i) dst[i] = st[i];

    // In single-token mode the whole threadgroup owns one value head.
    if (qwen4_fuse_norm) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0) {
            const uint base = hv_idx * QWEN4_GDN_HEAD_DIM + lane * 4;
            qwen4_gated_norm(core + lane * 4, z + base, weight, y + base, eps, lane);
        }
    }
}

template [[host_name("qwen4_gdn_recurrence_bf16")]] kernel decltype(qwen4_gdn_recurrence<4>) qwen4_gdn_recurrence<4>;
template [[host_name("qwen4_gdn_recurrence_8_bf16")]] kernel decltype(qwen4_gdn_recurrence<8>) qwen4_gdn_recurrence<8>;

// RMSNormGated with a sigmoid gate, one 32-thread threadgroup per row and
// value head (y and z are [rows, 32, 128]):
// rms_norm(y, w) in BF16, then times mx.sigmoid on f32(z), cast to BF16.
kernel void qwen4_gdn_norm_bf16(
    device const bfloat *y [[buffer(0)]],
    device const bfloat *z [[buffer(1)]],
    device const bfloat *weight [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint base = head * QWEN4_GDN_HEAD_DIM + lane * 4;
    qwen4_gated_norm(y + base, z + base, weight, out + base, eps, lane);
}
