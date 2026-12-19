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
constant bool qwen4_gdn_separate [[function_constant(7)]];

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

template<typename Input, typename Output>
METAL_FUNC void qwen4_gated_norm(Input y, device const bfloat *z, device const bfloat *weight,
                                 Output out, float eps, uint lane) {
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
// On wide terminal streams, save three successive rank-one updates
// before writing the large FP32 state. Replay the pending updates in
// registers, in order, before computing this step. Phase zero is the
// original materialized path. Phases 1..4 use buffer 13 for the updates.
struct Qwen4GdnUpdate {
    float delta[QWEN4_GDN_V_HEADS][QWEN4_GDN_HEAD_DIM];
    float scale[QWEN4_GDN_V_HEADS];
    bfloat key[QWEN4_GDN_K_HEADS][QWEN4_GDN_HEAD_DIM];
};
static_assert(sizeof(Qwen4GdnUpdate) == 20608);

template <int lanes_per_row, int Phase = 0>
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
    device const bfloat *history [[buffer(9), function_constant(qwen4_gdn_next)]],
    device const bfloat4 *taps [[buffer(10), function_constant(qwen4_gdn_next)]],
    device bfloat *updated [[buffer(11), function_constant(qwen4_gdn_next)]],
    constant float &qk_eps [[buffer(12), function_constant(qwen4_gdn_next)]],
    device float *next [[buffer(13), function_constant(qwen4_gdn_separate)]],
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
    // Each thread owns its state slice. Only a resumable stream needs
    // the old matrix after a successor has run ahead of the CPU.
    device float *dst = Phase == 0 && qwen4_gdn_separate ? next + offset : s_;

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
        if constexpr (Phase > 0 && Phase < 4) {
            // Just one of the two value heads publishes their shared key.
            if (simd_gid == 1 && write) {
                device auto &record = ((device Qwen4GdnUpdate *)next)[Phase - 1];
                for (uint i = 0; i < 4; ++i) record.key[hk_idx][lane * 4 + i] = values[i];
            }
        }
    }
    threadgroup bfloat core[QWEN4_GDN_HEAD_DIM];
    float st[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) st[i] = s_[i];
    if constexpr (Phase > 1) {
        #pragma clang loop unroll(full)
        for (int prev = 0; prev < Phase - 1; ++prev) {
            device const auto &record = ((device const Qwen4GdnUpdate *)next)[prev];
            const float scale = record.scale[hv_idx];
            const float delta = record.delta[hv_idx][dv_idx];
            for (int i = 0; i < values_per_lane; ++i) {
                const float key = record.key[hk_idx][lane_in_row * values_per_lane + i];
                st[i] = st[i] * scale;
                st[i] = st[i] + key * delta;
            }
        }
    }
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
        if constexpr (Phase > 0 && Phase < 4) {
            device auto &record = ((device Qwen4GdnUpdate *)next)[Phase - 1];
            if (lane_in_row == 0) record.delta[hv_idx][dv_idx] = delta;
            if (simd_gid == 0 && lane == 0) record.scale[hv_idx] = gt;
        }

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

    if constexpr (Phase == 0 || Phase == 4) {
        for (int i = 0; i < values_per_lane; ++i) dst[i] = st[i];
    }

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

template [[host_name("qwen4_gdn_update_1")]] kernel decltype(qwen4_gdn_recurrence<8, 1>) qwen4_gdn_recurrence<8, 1>;
template [[host_name("qwen4_gdn_update_2")]] kernel decltype(qwen4_gdn_recurrence<8, 2>) qwen4_gdn_recurrence<8, 2>;
template [[host_name("qwen4_gdn_update_3")]] kernel decltype(qwen4_gdn_recurrence<8, 3>) qwen4_gdn_recurrence<8, 3>;
template [[host_name("qwen4_gdn_update_4")]] kernel decltype(qwen4_gdn_recurrence<8, 4>) qwen4_gdn_recurrence<8, 4>;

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

// The verifier keeps three input rows followed by every proposed raw row.
// A subsequent verification can bind the window at the accepted offset.
// Normalized convolution rows are independent once all QKV projections land.
kernel void verify_conv(device const bfloat *qkv [[buffer(0)]], device const bfloat *history [[buffer(1)]],
                        device const bfloat4 *taps [[buffer(2)]], device bfloat *window [[buffer(3)]],
                        device bfloat *conv [[buffer(4)]], constant float &eps [[buffer(5)]],
                        constant uint &accepted [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width = QWEN4_GDN_CONV_DIM;
    const uint t = tg.y, head = tg.x, first = head * 128 + lane * 4;
    history += accepted * width;
    bfloat values[4];
    for (uint i = 0; i < 4; ++i) {
        const uint c = first + i;
        const bfloat4 w = taps[c];
        float sum = 0;
        for (uint j = 0; j < 4; ++j) {
            uint at = t + j;
            bfloat x = at < 3 ? history[at * width + c] : qkv[(at - 3) * width + c];
            sum += float(x) * w[j];
            if (t == 0 || j == 3)
                window[at * width + c] = x;
        }
        values[i] = qwen4_silu(bfloat(sum));
    }
    if (head < 32)
        qwen4_normalize_qk(values, head, eps);
    for (uint i = 0; i < 4; ++i)
        conv[t * width + first + i] = values[i];
}

// Eight lanes own a 128-wide state row. Preserve the four products per
// partial and the exact scalar addition tree through both reductions.
METAL_FUNC float verify_state_dot(thread const float *s, device const bfloat *x) {
    float part[4];
    for (uint j = 0; j < 4; ++j) {
        float sum = 0;
        for (uint i = 0; i < 4; ++i)
            sum += s[4 * j + i] * float(x[4 * j + i]);
        part[j] = sum;
    }
    float total = (part[0] + part[1]) + (part[2] + part[3]);
    total += simd_shuffle_xor(total, 1);
    total += simd_shuffle_xor(total, 2);
    total += simd_shuffle_xor(total, 4);
    return total;
}

// The separate-state control launches once per position. It reads and
// writes a complete FP32 state per row, with a barrier between positions.
kernel void verify_step(device const bfloat *conv [[buffer(0)]], device const float *g [[buffer(1)]],
                        device const bfloat *beta [[buffer(2)]], device const float *src [[buffer(3)]],
                        device bfloat *core [[buffer(4)]], device float *dst [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint v = (tg * simds + sg) * 4 + lane / 8, h = v / 128, c = (lane % 8) * 16;
    device const bfloat *q = conv + (h / 2) * 128 + c;
    device const bfloat *k = q + 2048;
    float s[16];
    const float gt = g[h];
    for (uint i = 0; i < 16; ++i)
        s[i] = src[v * 128 + c + i] * gt;
    const float delta = (float(conv[4096 + v]) - verify_state_dot(s, k)) * float(beta[h]);
    for (uint i = 0; i < 16; ++i) {
        s[i] = s[i] + float(k[i]) * delta;
        dst[v * 128 + c + i] = s[i];
    }
    const float val = verify_state_dot(s, q);
    if (c == 0)
        core[v] = bfloat(val);
}

// One full register row after the anchor is always committed. For a
// nonempty accepted suffix, replay its scale and rank-one update in
// exactly the same order as the forward pass. No inverse or subtraction.
METAL_FUNC void verify_replay(thread float *s, device const bfloat *old, device const float *g,
                              device const float *delta, uint accepted, uint v, uint c) {
    const uint h = v / 128;
    for (uint t = 1; t < accepted; ++t) {
        const float scale = g[t * 32 + h];
        const float d = delta[t * 4096 + v];
        device const bfloat *k = old + t * 8192 + 2048 + (h / 2) * 128 + c;
        for (uint i = 0; i < 16; ++i) {
            s[i] = s[i] * scale;
            s[i] = s[i] + float(k[i]) * d;
        }
    }
}

// Emit the exact Q4 input while the four rounded gated values are
// still in registers. Each group of four lanes owns one qmv_fast sum.
METAL_FUNC void verify_pack(device Qwen4Prepared *dst, const thread bfloat *v,
                            uint offset, uint lane) {
    const float4 a = float4(bfloat4(v[0], v[1], v[2], v[3]));
    dst += offset / 512;
    const uint col = offset / 16 % 32;
    dst->x[lane % 4][col] = bfloat4(a * float4(1.0f, 1.0f / 16, 1.0f / 256, 1.0f / 4096));
    const float partial = a.x + a.y + a.z + a.w;
    float sum = 0;
    for (ushort j = 0; j < 4; ++j) sum += simd_shuffle(partial, ushort((lane / 4) * 4 + j));
    if (lane % 4 == 0) dst->sum[col] = sum;
}

// The full-checkpoint control materializes every row. The retained
// variant writes just the committed anchor plus per-row rank-one terms.
// For short drafts one 1024-thread group owns an entire 128-value
// head. Each lane group stores one rounded value. After the barrier,
// SIMD group t normalizes the t-th row and, optionally, packs the result.
template <bool Keep, bool Fuse = false, bool Pack = false>
kernel void verify_chain(device const bfloat *conv [[buffer(0)]], device const float *g [[buffer(1)]],
                         device const bfloat *beta [[buffer(2)]], device float *state [[buffer(3)]],
                         device bfloat *core [[buffer(4)]], device float *checkpoints [[buffer(5)]],
                         device const bfloat *old [[buffer(6)]], device const float *oldg [[buffer(7)]],
                         device const float *olddelta [[buffer(8)]], device float *newdelta [[buffer(9)]],
                         constant uint &accepted [[buffer(10)]], constant uint &count [[buffer(11)]],
                         device const bfloat *z [[buffer(12)]], device const bfloat *weight [[buffer(13)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat values[Fuse ? 8 : 1][128];
    const uint v = (tg * simds + sg) * 4 + lane / 8, h = v / 128, c = (lane % 8) * 16;
    constexpr uint size = 4096 * 128;
    const uint offset = v * 128 + c;
    // Each thread reads and writes just its own disjoint 16 values.
    device const float *src = Keep || !accepted ? state : checkpoints + (accepted - 1) * size;
    float s[16];
    for (uint i = 0; i < 16; ++i)
        s[i] = src[offset + i];
    if constexpr (Keep)
        verify_replay(s, old, oldg, olddelta, accepted, v, c);
    for (uint t = 0; t < count; ++t) {
        device const bfloat *q = conv + t * 8192 + (h / 2) * 128 + c;
        device const bfloat *k = q + 2048;
        const float scale = g[t * 32 + h];
        for (uint i = 0; i < 16; ++i)
            s[i] = s[i] * scale;
        const float delta = (float(conv[t * 8192 + 4096 + v]) - verify_state_dot(s, k)) * float(beta[t * 32 + h]);
        for (uint i = 0; i < 16; ++i)
            s[i] = s[i] + float(k[i]) * delta;
        if constexpr (Keep) {
            if (t == 0) {
                for (uint i = 0; i < 16; ++i)
                    state[offset + i] = s[i];
            } else if (c == 0)
                newdelta[t * 4096 + v] = delta;
        } else {
            for (uint i = 0; i < 16; ++i)
                checkpoints[t * size + offset + i] = s[i];
        }
        const float val = verify_state_dot(s, q);
        if (c == 0) {
            if constexpr (Fuse) values[t][v % 128] = bfloat(val);
            else core[t * 4096 + v] = bfloat(val);
        }
    }
    if constexpr (Fuse) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= count) return;
        const uint at = sg * 4096 + tg * 128 + lane * 4;
        if constexpr (Pack) {
            bfloat normalized[4];
            qwen4_gated_norm(values[sg] + lane * 4, z + at, weight, normalized, 1e-6f, lane);
            verify_pack((device Qwen4Prepared *)core, normalized, at, lane);
        } else {
            qwen4_gated_norm(values[sg] + lane * 4, z + at, weight, core + at, 1e-6f, lane);
        }
    }
}
template [[host_name("verify_norm")]] kernel decltype(verify_chain<true, true>) verify_chain<true, true>;
template [[host_name("verify_pack_norm")]] kernel decltype(verify_chain<true, true, true>) verify_chain<true, true, true>;
template [[host_name("verify_store")]] kernel decltype(verify_chain<false>) verify_chain<false>;
template [[host_name("verify_retain")]] kernel decltype(verify_chain<true>) verify_chain<true>;

// Restore the scalar layout for a snapshot or scalar continuation. Charge
// the final materialization to the request, even if it is ending at length.
kernel void verify_flush(device float *state [[buffer(0)]], device const bfloat *old [[buffer(1)]],
                         device const float *g [[buffer(2)]], device const float *delta [[buffer(3)]],
                         constant uint &n [[buffer(4)]], device bfloat *conv [[buffer(5)]],
                         device const bfloat *window [[buffer(6)]], device const float *checkpoints [[buffer(7)]],
                         constant uint &keep [[buffer(8)]], uint idx [[thread_position_in_grid]]) {
    const uint v = idx / 8, c = (idx % 8) * 16;
    if (idx < 3 * 8192)
        conv[idx] = window[n * 8192 + idx];
    if (keep && n == 1)
        return;
    device const float *src = keep ? state : checkpoints + (n - 1) * 4096 * 128;
    float s[16];
    for (uint i = 0; i < 16; ++i)
        s[i] = src[idx * 16 + i];
    if (keep)
        verify_replay(s, old, g, delta, n, v, c);
    for (uint i = 0; i < 16; ++i)
        state[idx * 16 + i] = s[i];
}

kernel void qwen4_prepare_gdn(
    device const bfloat *y [[buffer(0)]],
    device const bfloat *z [[buffer(1)]],
    device const bfloat *weight [[buffer(2)]],
    device Qwen4Prepared *dst [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint offset = head * QWEN4_GDN_HEAD_DIM + lane * 4;
    bfloat v[4];
    qwen4_gated_norm(y + offset, z + offset, weight, v, eps, lane);
    verify_pack(dst, v, offset, lane);
}
