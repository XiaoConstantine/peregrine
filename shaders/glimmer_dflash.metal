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
    if (row) value += (base[D] + dynamic[groups]) * src[i-D];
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
    device uint *ids, constant uint &n,
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[16];
    uint prev = ids[0];
    for (uint row=0; row<n; ++row) {
        Candidate cand = candidates[row*16+sg];
        uint id = cand.id < vocab ? cand.id : 0;
        float edge = 0;
        for (uint col=lane; col<rank; col+=32) {
            bfloat x = pred[prev*rank+col] * proj[row*rank+col];
            edge += float(x * succ[id*rank+col]);
        }
        bfloat affinity = bfloat(simd_sum(edge));
        if (lane==0) scores[sg] = float(bfloat(cand.score)+affinity);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = lane<16 ? scores[lane] : -INFINITY;
        float peak = simd_max(score);
        uint best = min(simd_min(peak==score ? lane : 32u),15u);
        prev = candidates[row*16+best].id;
        if (prev>=vocab) prev = 0;
        if (sg==0 && lane==0) ids[row+1]=prev;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
