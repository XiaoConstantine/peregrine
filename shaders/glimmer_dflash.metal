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

static inline bfloat glimmer_edge(device const bfloat *proj, device const bfloat *pred,
                                    device const bfloat *succ, uint row, uint prev, uint id, uint lane) {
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
    return bfloat(simd_sum(float(edge)));
}

kernel void glimmer_draft_select(
    device const Candidate *candidates, device const bfloat *proj,
    device const bfloat *pred, device const bfloat *succ,
    device uint *ids, constant uint &n,
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[16][16];
    uint prev = ids[0];
    for (uint row=0; row<n; ++row) {
        Candidate cand = candidates[row*16+sg];
        uint id = cand.id < vocab ? cand.id : 0;
        const bfloat affinity = glimmer_edge(proj, pred, succ, row, prev, id, lane);
        if (lane==0) scores[row][sg] = float(bfloat(cand.score)+affinity);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = lane<16 ? scores[row][lane] : -INFINITY;
        float peak = simd_max(score);
        // We keep the shortlist in reverse MLX order, so the first
        // maximum in the reference is the last tied lane here.
        uint best = simd_max(lane < 16 && peak == score ? lane : 0u);
        prev = candidates[row*16+best].id;
        if (prev>=vocab) prev = 0;
        if (sg==0 && lane==0) ids[row+1]=prev;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

}

struct GlimmerChoice { uint candidate; float cost; };

// For each depth and predecessor, rank the possible next tokens using
// the assistant's conditional selector. Scores affect proposal order only.
kernel void glimmer_options(
    device const Candidate *candidates, device const bfloat *proj,
    device const bfloat *pred, device const bfloat *succ,
    device const uint *ids, device GlimmerChoice *choices,
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group / 16, parent = group % 16;
    if (!row && parent) return;
    const uint prev = row ? candidates[(row - 1) * 16 + parent].id : ids[0];
    const Candidate c = candidates[row * 16 + sg];
    threadgroup float scores[16];
    const bfloat affinity = glimmer_edge(proj, pred, succ, row, prev, c.id, lane);
    if (!lane) scores[sg] = float(bfloat(c.score) + affinity);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float s = lane < 16 ? clamp(scores[lane], -1e10f, 1e10f) : -INFINITY;
    const float best = simd_max(s);
    // A softened top-four distribution estimates branch utility. A
    // small depth cost favors shallow forks when confidences are close.
    float mass = 0;
    uint token = 0;
    float cost = 0;
    for (uint i = 0; i < 4; i++) {
        const float z = simd_max(s);
        const uint at = simd_max(lane < 16 && s == z ? lane : 0u);
        const float gap = min(80.0f, (best - z) * (1.0f / 1.75f));
        mass += fast::exp(-gap);
        if (lane == i) {
            token = at;
            cost = gap;
        }
        if (lane == at) s = -INFINITY;
    }
    if (lane < 4) choices[group * 4 + lane] = {token, cost + fast::log(mass) + 0.08f};
}

// Maintain one candidate per parent in a SIMD lane. Main-path nodes
// may select siblings, each sibling may follow its own most likely path.
kernel void glimmer_paths(
    device const Candidate *candidates, device const GlimmerChoice *choices,
    device uint *ids, constant uint &n, device uint *meta,
    uint lane [[thread_index_in_simdgroup]]) {
    // Lane zero is the anchor. A three- or four-proposal segment
    // can spend its last rows on siblings of a low-confidence choice.
    // Full trees retain the original three-token main path.
    const uint trunk = n < 5 ? 1u : 3u;
    uint d = 0, parent = 0, choice = 0, branch = 0, span = 0;
    float cost = 0;
    bool active = !lane;
    for (uint i = 1; i <= n; ++i) {
        GlimmerChoice opt = {0, INFINITY};
        if (active) opt = choices[(d * 16 + parent) * 4 + choice];
        float trial = cost + opt.cost;
        const float key = active && d < trunk && !branch && !choice ? 0.0f : trial;
        const float low = simd_min(key);
        const ushort owner = ushort(simd_min(key == low ? lane : 32u));
        const uint dep = simd_broadcast(d, owner) + 1;
        const uint next = simd_broadcast(opt.candidate, owner);
        const uint stem = simd_broadcast(branch ? branch : (choice ? i : 0u), owner);
        const uint count = stem ? simd_broadcast(span, owner) + 1 : 0;
        const float path_cost = simd_broadcast(trial, owner);
        if (lane == owner) {
            ++choice;
            active = !branch && choice < 4;
        }
        if (lane == i) {
            parent = next;
            d = dep;
            cost = path_cost;
            branch = stem;
            span = count;
            choice = 0;
            // The 32-row verifier may buy more branches from the
            // same 15 levels. Never read a sixteenth prediction.
            active = dep < min(n, 15u);
        }
    }
    // Pack one contiguous run per branch. Logical positions stay in
    // the low byte. A positive high byte counts preceding branch rows.
    const uint order = branch * 16 + d;
    uint dst = 0;
    for (ushort j = 0; j <= n; ++j) dst += simd_broadcast(order,j) < order;
    if (lane && lane <= n) {
        ids[dst] = candidates[(d - 1) * 16 + parent].id;
        meta[dst] = d | ((max(span, 1u) - 1) << 8);
    }
    if (!lane) meta[0] = 0;
}
