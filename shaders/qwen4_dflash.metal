// Qwen4 DFlash2 proposal model. Only the target can commit a token.
// The three logical blocks are the committed context, the anchor, and seven masks.
#include "qwen4.h"

#if __METAL_VERSION__ >= 400
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"

using namespace mlx::steel;

// BF16 projection for a long prompt or a large group of accepted tokens.
kernel void df_mm(device const bfloat *x [[buffer(0)]],
                  device const bfloat *w [[buffer(1)]],
                  device bfloat *out [[buffer(2)]],
                  constant uint4 &dims [[buffer(3)]],
                  uint3 pos [[threadgroup_position_in_grid]]) {
    const uint m = dims.x, n = dims.y, k = dims.z;
    const uint row = pos.y * 16, col = pos.x * 32;
    const short valid = short(min(16u, m - row));
    auto acc = gemm_loop<bfloat, 16, 32, 64, 256, false, true, false, true, true>(x + row * k, w + col * k, k,
                                                                                  k, k, k / 256, valid, 32);
    acc.store_rows(out + row * n + col, n, valid);
}
#endif

// Collect the mixed attn inputs at layers 20,24,28,32,36. The same
// layout is used for the prompt and for the accepted part of a round.
kernel void df_tap(device const bfloat4 *x [[buffer(0)]],
                   device bfloat4 *taps [[buffer(1)]],
                   constant uint &offset [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    taps[offset + (i / 512) * 2560 + i % 512] = x[i];
}

// Copy eight BF16 values per thread, leaving the individual target taps
// intact for a future continuation or an overlapping proposal.
kernel void df_gather(device const uint4 *taps [[buffer(0)]],
                      device uint4 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = taps[i];
}

// State for the next proposal block. Only confirmed target rows
// may update KV, even though we project a fixed tile of eight rows.
struct DraftPosition {
    uint anchor, now, before;
};
kernel void df_advance(device const uint *next [[buffer(0)]],
                       constant uint *input [[buffer(1)]],
                       device DraftPosition &out [[buffer(2)]]) {
    uint accepted = 1;
    while (accepted < input[1] && next[accepted - 1] == input[1 + accepted]) accepted++;
    out = DraftPosition{next[accepted - 1], input[0] + accepted, input[0]};
}

kernel void df_embed(device const uchar *w [[buffer(0)]],
                     device const bfloat *s [[buffer(1)]],
                     device const bfloat *b [[buffer(2)]],
                     device bfloat2 *x [[buffer(3)]],
                     constant DraftPosition &state [[buffer(4)]],
                     uint i [[thread_position_in_grid]]) {
    const uint id = i < 1024 ? state.anchor : 248077;
    const uint at = id * 1024 + i % 1024;
    const uchar v = w[at];
    x[i] = bfloat2(v & 15, v >> 4) * s[at / 32] + b[at / 32];
}

kernel void df_norm(device const bfloat4 *x [[buffer(0)]],
                    device const bfloat4 *w [[buffer(1)]],
                    device bfloat4 *out [[buffer(2)]],
                    uint r [[threadgroup_position_in_grid]],
                    uint t [[thread_position_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[16];
    const float4 v = float4(x[512 * r + t]);
    const float s = simd_sum(dot(v, v));
    if (lane == 0) sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float f = rsqrt(simd_sum(lane < 16 ? sums[lane] : 0.f) / 2048.f + 1.e-6f);
    out[512 * r + t] = bfloat4(v * f * float4(w[t]));
}

// Both dynamic filters are computed from the same normalized sublayer
// input. Apply each only within this block, starting with a zero history.
inline bfloat4 df_filter(device const bfloat4 *x, device const bfloat4 *base, device const bfloat *d, uint i) {
    const uint r = i / 512, j = i % 512;
    d += r * 512 + j / 4;
    bfloat4 v = x[i];
    bfloat4 z = v * base[j] + v * d[0];
    // Every eighth row is an anchor. Never read the preceding client.
    if (r % 8 != 0) {
        v = x[i - 512];
        z += v * base[j + 512];
        z += v * d[128];
    }
    return z;
}

kernel void df_pre(device const bfloat4 *x [[buffer(0)]],
                   device const bfloat4 *base [[buffer(1)]],
                   device const bfloat *d [[buffer(2)]],
                   device bfloat4 *z [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    z[i] = df_filter(x, base, d, i);
}

// A post-filtered value is rounded to BF16 before applying the next
// sublayer's RMS norm. No other thread reads its residual.
kernel void df_post(device const bfloat4 *x [[buffer(0)]],
                    device const bfloat4 *base [[buffer(1)]],
                    device const bfloat *d [[buffer(2)]],
                    device bfloat4 *residual [[buffer(3)]],
                    device const bfloat4 *w [[buffer(4)]],
                    device bfloat4 *out [[buffer(5)]],
                    constant uint &skip [[buffer(6)]],
                    uint i [[thread_position_in_grid]],
                    uint t [[thread_position_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    const bfloat4 value = residual[i] + df_filter(x, base + 1024, d + 256, i);
    residual[i] = value;
    // The final pass drops one anchor from each eight-row block.
    constexpr uint block = 8 * 512;
    if (i % block < skip) return;
    threadgroup float sums[16];
    const float4 v = float4(value);
    const float s = simd_sum(dot(v, v));
    if (lane == 0) sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float f = rsqrt(simd_sum(lane < 16 ? sums[lane] : 0.f) / 2048.f + 1.e-6f);
    out[i - (i / block + 1) * skip] = bfloat4(v * f * float4(w[t]));
}

kernel void df_silu(device const bfloat *gate [[buffer(0)]],
                    device const bfloat *up [[buffer(1)]],
                    device bfloat *out [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    out[i] = qwen4_silu(gate[i]) * up[i];
}

inline void
df_rope(device const bfloat2 *x, device const bfloat2 *w, device bfloat2 *dst, uint pos, uint lane) {
    const float2 a = float2(x[lane]), b = float2(x[32 + lane]);
    const float inv = rsqrt(simd_sum(dot(a, a) + dot(b, b)) / 128.f + 1.e-6f);
    const float2 lo = float2(bfloat2(a * inv * float2(w[lane])));
    const float2 hi = float2(bfloat2(b * inv * float2(w[32 + lane])));
    const float2 angle = float(pos) * exp(float2(2 * lane, 2 * lane + 1) * (-16.11809565095832f / 64.f));
    const float2 cs = cos(angle), sn = sin(angle);
    dst[lane] = bfloat2(lo * cs - hi * sn);
    dst[32 + lane] = bfloat2(lo * sn + hi * cs);
}

// The cache is a 2048-position ring. Temporary proposal KV lives
// outside it, including the anchor. Only target features enter the ring.
kernel void df_keys(device const bfloat2 *k [[buffer(0)]],
                    device const bfloat2 *v [[buffer(1)]],
                    device const bfloat2 *w [[buffer(2)]],
                    device bfloat2 *kv [[buffer(3)]],
                    constant DraftPosition &state [[buffer(4)]],
                    constant uint &tmp [[buffer(5)]],
                    uint h [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    if (!tmp && h / 2 >= state.now - state.before) return;
    const uint pos = (tmp ? state.now : state.before) + h / 2;
    const uint row = tmp ? 2048 + h / 2 : pos % 2048;
    device bfloat2 *dst = kv + row * 256 + (h % 2) * 64;
    df_rope(k + h * 64, w, dst, pos, lane);
    dst[128 + lane] = v[h * 64 + lane];
    dst[160 + lane] = v[h * 64 + 32 + lane];
}

kernel void df_query(device bfloat2 *q [[buffer(0)]],
                     device const bfloat2 *w [[buffer(1)]],
                     constant DraftPosition &state [[buffer(2)]],
                     uint h [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    df_rope(q + h * 64, w, q + h * 64, state.now + h / 16, lane);
}

// Row-wise online softmax. Each SIMD group handles one disjoint set
// of keys and outputs an unnormalized 128-vector with its two statistics.
kernel void df_attn(device const bfloat4 *q [[buffer(0)]],
                    device const bfloat4 *kv [[buffer(1)]],
                    device float4 *partials [[buffer(2)]],
                    device float2 *stats [[buffer(3)]],
                    constant DraftPosition &state [[buffer(4)]],
                    constant uint &parts [[buffer(5)]],
                    constant uint &origin [[buffer(6)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group / parts, query = h / 16;
    const uint offset = state.now;
    // Restoring a target prefix does not restore draft keys. Positions
    // below origin can belong to a completely different request.
    const uint old = min(offset - origin, 2047u - query);
    const float4 x = float4(q[32 * h + lane]) * 0.08838834764831845f;
    float high = -INFINITY, den = 0;
    float4 acc(0);
    for (uint j = group % parts; j < old + query + 1; j += parts) {
        const uint row = j < old ? (offset - old + j) % 2048 : 2048 + j - old;
        device const bfloat4 *src = kv + 128 * row + (h % 16) / 8 * 32 + lane;
        const float4 k = float4(src[0]);
        const float4 v = float4(src[64]);
        const float score = simd_sum(dot(x, k));
        const float next = max(score, high);
        const float a = fast::exp(high - next), b = fast::exp(score - next);
        den = den * a + b;
        acc = acc * a + v * b;
        high = next;
    }
    if (lane == 0) stats[group] = float2(high, den);
    partials[group * 32 + lane] = acc;
}

kernel void df_merge(device const float4 *partials [[buffer(0)]],
                     device const float2 *stats [[buffer(1)]],
                     device bfloat4 *y [[buffer(2)]],
                     constant uint &parts [[buffer(3)]],
                     uint h [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const float2 s = lane < parts ? stats[h * parts + lane] : float2(-INFINITY, 0);
    const float a = fast::exp(s.x - simd_max(s.x));
    const float den = simd_sum(s.y * a);
    float4 acc(0);
    for (uint i = 0; i < parts; ++i) acc += partials[(h * parts + i) * 32 + lane] * simd_shuffle(a, i);
    y[h * 32 + lane] = bfloat4(acc / den);
}

// Keep 16 candidates per 256 columns. Repeating the same operation
// on those lists produces the global shortlist for each draft step.
struct Candidate {
    float score;
    uint id;
};

// Glimmer selects the last sixteen entries of MLX's stable ascending
// sort. Retain the larger token IDs on a tie at the shortlist cutoff.
// Keep Qwen's original per-lane tie order in its own specializations.
template <bool First, bool StableSuffix = false>
kernel void df_top(device const bfloat *input [[buffer(0)]],
                   device Candidate *out [[buffer(1)]],
                   constant uint &n [[buffer(2)]],
                   uint2 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint col = tile.x * 256 + lane;
    Candidate x[8];
    for (uint i = 0; i < 8; ++i) {
        const uint idx = col + i * 32, offset = tile.y * n + idx;
        if (idx >= n)
            x[i] = Candidate{-INFINITY, UINT_MAX};
        else if (First)
            x[i] = Candidate{float(input[offset]), idx};
        else
            x[i] = ((device const Candidate *)input)[offset];
        if ((as_type<uint>(x[i].score) & 0x7f800000u) == 0x7f800000u) x[i] = Candidate{-INFINITY, 0};
    }
    out += (tile.y * ((n + 255) / 256) + tile.x) * 16;
    for (uint j = 0; j < 16; ++j) {
        float hi = x[0].score;
        uint slot = 0, token = x[0].id;
        for (uint i = 1; i < 8; ++i) {
            const bool take = x[i].score > hi ||
                (StableSuffix && x[i].score == hi && x[i].id > token);
            slot = take ? i : slot;
            token = take ? x[i].id : token;
            hi = max(hi, x[i].score);
        }
        const float top = simd_max(hi);
        const uint last = StableSuffix ? simd_max(hi == top ? token : 0u) : 0u;
        const uint from = min(simd_min(hi == top && (!StableSuffix || token == last) ? lane : 32u), 31u);
        uint id = UINT_MAX;
        for (uint i = 0; i < 8; ++i) {
            if (i == slot) id = x[i].id;
            if (lane == from && i == slot) x[i].score = -INFINITY;
        }
        if (lane == from) out[j] = Candidate{top, id};
    }
}
template [[host_name("df_first")]] kernel decltype(df_top<true>) df_top<true>;
template [[host_name("df_other")]] kernel decltype(df_top<false>) df_top<false>;
template [[host_name("glimmer_df_first")]] kernel decltype(df_top<true, true>) df_top<true, true>;
template [[host_name("glimmer_df_other")]] kernel decltype(df_top<false, true>) df_top<false, true>;

// The first verifier layer may be enqueued before the CPU sees this
// proposal. Use the same out-of-range substitution as Draft.output.
kernel void df_input(device const Candidate *path [[buffer(0)]],
                     constant uint *history [[buffer(1)]],
                     device uint *input [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < 3)
        input[i] = history[i];
    else if (i < 10) {
        const uint id = path[i - 3].id;
        input[i] = id < 248320u ? id : 0u;
    }
}

// One group of 16 SIMD groups walks the autoregressive selector
// across the seven parallel proposals. Return the top token and log odds.
kernel void df_select(device const Candidate *candidates [[buffer(0)]],
                      device const bfloat *proj [[buffer(1)]],
                      device const bfloat *pred [[buffer(2)]],
                      device const bfloat *succ [[buffer(3)]],
                      device Candidate *path [[buffer(4)]],
                      constant DraftPosition &state [[buffer(5)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[16];
    uint prev = state.anchor;
    for (uint pos = 0; pos < 7; pos++) {
        const Candidate cand = candidates[pos * 16 + sg];
        const uint id = cand.id < 248320u ? cand.id : 0u;
        float total = 0;
        for (uint j = lane; j < 256; j += 32) {
            const bfloat act = pred[prev * 256 + j] * proj[pos * 256 + j];
            total += float(act * succ[id * 256 + j]);
        }
        const bfloat edge = bfloat(simd_sum(total));
        if (lane == 0) scores[sg] = float(bfloat(cand.score) + edge);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = lane < 16 ? scores[lane] : -INFINITY;
        const float high = simd_max(score);
        const uint choice = simd_min(score == high ? lane : 32u);
        const float denom = simd_sum(lane == choice ? 0.f : fast::exp(score - high));
        prev = candidates[pos * 16 + min(choice, 15u)].id;
        const bool bad = prev >= 248320u || choice >= 16 || (as_type<uint>(high) & 0x7f800000u) == 0x7f800000u;
        if (bad) prev = 0;
        if (sg == 0 && lane == 0)
            path[pos] = Candidate{bad ? as_type<float>(0x7fc00000u) : -log(max(denom, 1.e-12f)), prev};
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if __METAL_VERSION__ >= 400

instantiate_kernel("df_int8", affine_qmv_nax, bfloat16_t, 64, 8, 8, 32)
instantiate_kernel("df_int4", affine_qmv_nax, bfloat16_t, 64, 4, 8, 32)

// One SIMD group quantizes 64 BF16 weights with an affine scale.
kernel void df_pack(device const bfloat2 *w [[buffer(0)]],
                    device uchar *out [[buffer(1)]],
                    constant uint &size [[buffer(2)]],
                    constant uint &bits [[buffer(3)]],
                    uint g [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint idx = g * 32 + lane;
    const float2 v = float2(w[idx]);
    const float lo = simd_min(min(v.x, v.y)), hi = simd_max(max(v.x, v.y));
    const uint levels = (1 << bits) - 1;
    const bool reverse = abs(lo) > abs(hi);
    const float bias = reverse ? lo : hi;
    const float scale = (reverse ? 1.f : -1.f) * max((hi - lo) / levels, 1.e-9f);
    const uint2 q = uint2(clamp(rint((v - bias) / scale), 0.f, float(levels)));
    if (bits == 4)
        out[idx] = uchar(q.x + 16 * q.y);
    else
        ((device uchar2 *)out)[idx] = uchar2(q);
    if (!lane) {
        device bfloat *s = (device bfloat *)(out + size * bits / 8);
        s[g] = bfloat(scale);
        s[g + size / 64] = bfloat(bias);
    }
}
#endif
