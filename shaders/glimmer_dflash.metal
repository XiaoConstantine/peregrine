// DFlash2 for Glimmer 1.5. Dynamic grouped convolution surrounds
// both sublayers. There is no convolution across proposal blocks.
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#pragma METAL fp math_mode(safe)

constant constexpr uint D = 6656, H = 128, groups = D/16;
constant constexpr uint rank = 256, vocab = 202048;

kernel void glimmer_draft_conv(
    device const bfloat *src, device const bfloat *base, device const bfloat *dynamic,
    device bfloat *dst, constant uint &post, uint i [[thread_position_in_grid]]) {
    uint row = i / D, col = i % D;
    base += post * 2 * D + col;
    dynamic += (row * 4 + post * 2) * groups + col / 16;
    bfloat value = (base[0] + dynamic[0]) * src[i];
    if (row) {
        // Each tap is a BF16 product before MLX adds it to the accumulator.
        bfloat tail = (base[D] + dynamic[groups]) * src[i-D];
        value += tail;
    }
    if (post) value += dst[i];
    dst[i] = value;
}

// The draft uses a learned head norm for Q and K, no target Q scaling,
// and half-split RoPE in all layers. K and V share a packed projection.
static inline void gl_draft_head(device const bfloat *src, device const bfloat *weight,
                                 device bfloat *out, uint lane, uint position) {
    float sum = 0;
    for (uint i=0; i<4; ++i) {
        float v = float(src[i]);
        sum += v * v;
    }
    float inv = precise::rsqrt(simd_sum(sum)/128.0f + 1e-5f);
    for (uint i=0; i<4; ++i) {
        uint col = lane*4+i;
        float x = float(weight[col] * bfloat(float(src[i]) * inv));
        float other = simd_shuffle_xor(x, ushort(16));
        float theta = float(position) * exp2(-(float(col & 63)/64.0f)*18.931568569324174f);
        float c = fast::cos(theta), s = fast::sin(theta);
        out[i] = bfloat(col < 64 ? x*c - other*s : other*s + x*c);
    }
}

kernel void glimmer_draft_query(
    device bfloat *q, device const bfloat *weight, constant uint &pos,
    uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    q += g * H + lane*4;
    gl_draft_head(q,weight,q,lane,pos+g/32);
}

kernel void glimmer_draft_kv(
    device const bfloat *src, device const bfloat *weight, device bfloat *k,
    device bfloat *v, constant uint &pos, uint g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint row = g/8, j = g*H + lane*4;
    src += row * 1024 + j;
    gl_draft_head(src,weight,k+j,lane,pos+row);
    for (uint i=0; i<4; ++i) v[j+i]=src[1024+i];
}

struct Candidate { float score; uint id; };

// One SIMD group per candidate. Walk the shortlist autoregressively,
// keeping the anchor in slot zero and handing the IDs directly to the
// target embedding kernel. The score never participates in target sampling.
kernel void glimmer_draft_select(
    device const Candidate *candidates, device const bfloat *proj,
    device const bfloat *pred, device const bfloat *succ,
    device uint *ids, constant uint &n, device uint *depth, constant uint &tree,
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[16][16];
    uint prev = ids[0];
    for (uint row=0; row<n; ++row) {
        Candidate cand = candidates[row*16+sg];
        uint id = cand.id < vocab ? cand.id : 0;
        // Match the reference BF16 row reduction. Each lane accumulates
        // two groups of four neighboring products, then the SIMD sum.
        bfloat edge = 0;
        for (uint base = 4*lane; base < rank; base += 128) {
            for (uint j = 0; j < 4; ++j) {
                const uint col = base + j;
                const bfloat x = pred[prev*rank+col] * proj[row*rank+col];
                const bfloat product = x * succ[id*rank+col];
                edge += product;
            }
        }
        bfloat affinity = bfloat(simd_sum(float(edge)));
        if (lane==0) scores[row][sg] = float(bfloat(cand.score)+affinity);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = lane<16 ? scores[row][lane] : -INFINITY;
        float peak = simd_max(score);
        // We keep the shortlist in reverse MLX order, so the first
        // maximum in the reference is the last tied lane here.
        uint best = simd_max(lane < 16 && peak == score ? lane : 0u);
        prev = candidates[row*16+best].id;
        if (prev>=vocab) prev = 0;
        if (!tree && sg==0 && lane==0) ids[row+1]=prev;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!tree) return;
    // A few uncertain early tokens can be worth more than a long tail.
    // Score a prefix and up to three alternative leaves per position.
    threadgroup float costs[64], step[16];
    threadgroup uint choices[64];
    if (sg<n) {
        // Costs affect proposal order only. Keep them finite and
        // monotonic even for a degenerate shortlist.
        float s = lane<16 ? clamp(scores[sg][lane], -1e10f, 1e10f) : -INFINITY;
        float best = simd_max(s);
        float mass = 0;
        for (uint i=0; i<4; ++i) {
            const float z = simd_max(s);
            const uint at = simd_max(lane < 16 && s == z ? lane : 0u);
            const float gap = min(80.0f, (best-z)*(1.0f/1.5f));
            mass += fast::exp(-gap);
            if (!lane) {
                costs[sg*4+i] = gap + (i ? 0.2f : 0.0f);
                choices[sg*4+i] = candidates[sg*16+at].id;
            }
            if (lane==at) s = -INFINITY;
        }
        // Negative log probability plus a small penalty for depth.
        // A leaf costs at least as much as the main token at this depth.
        if (!lane) step[sg] = fast::log(mass) + 0.08f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Keep the first three main tokens. Rank at most 60 candidates
    // in parallel, breaking exact ties by earlier depth then logit rank.
    const uint t = sg*32 + lane;
    if (t<n*4) {
        float z = costs[t];
        for (uint j=0; j<=t/4; j++) z += step[j];
        costs[t] = (t%4==0 && t/4<3) ? 0 : z;
    }
    if (!t) depth[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<n*4) {
        const float v = costs[t];
        uint rank = 0, leaves = 0;
        for (uint j=0; j<n*4; ++j) {
            const bool before = (costs[j]<v) || (costs[j]==v && j<t);
            rank += before;
            leaves += before && (j%4!=0);
        }
        if (rank<n) {
            const uint d = t/4+1;
            // Main rows grow from the anchor and leaves from the end.
            // Every selected leaf has a main parent at d-1.
            const uint dst = t%4==0 ? d : n-leaves;
            depth[dst]=d;
            ids[dst]=choices[t]<vocab ? choices[t] : 0;
        }
    }
}
