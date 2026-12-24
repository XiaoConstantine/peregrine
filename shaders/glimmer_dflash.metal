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

// Partials contain disjoint contiguous source ranges. Within each range
// the results are already best first. Reverse that lane index on ties
// so that a single unsigned reduction preserves the stable ID order.
template<bool First, uint K>
kernel void glimmer_compact_top(
    device const bfloat *source, device Candidate *dst, constant uint &n,
    uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint ranks[8];
    for (uint i = 0; i < 8; ++i) {
        const uint col = lane + 32 * i;
        const uint index = tile.x * 256 + col;
        const uint src = tile.y * n + index;
        const ushort x = index >= n ? 0x7f80 : First ? as_type<ushort>(source[src])
              : ushort(as_type<uint>(((device const Candidate *)source)[src].score) >> 16);
        const ushort raw = x & 0x7fff;
        // Sort finite BF16 words as unsigned integers. Both zeros
        // compare equal. Invalid words and padding never beat a real ID.
        const uint order = raw == 0 ? 0x8000 : (x & 0x8000) ? (uint(x) ^ 0xffff) : (uint(x) | 0x8000);
        const uint tie = First ? col : col ^ (K - 1);
        ranks[i] = (raw < 0x7f80 ? order << 8 : 0) | tie;
    }
    dst += (tile.y * ((n + 255) / 256) + tile.x) * K;
    uint result = 0;
    for (uint step = 0; step < K; ++step) {
        uint hi = ranks[0];
        for (uint i = 1; i < 8; ++i) hi = max(hi, ranks[i]);
        const uint win = simd_max(hi);
        if (lane == step) result = win;
        for (uint i = 0; i < 8; ++i) if (ranks[i] == win) ranks[i] = 0;
    }
    if (lane < K) {
        const uint col = (result & 255) ^ (First ? 0u : (K - 1));
        const uint index = tile.x * 256 + col;
        const uint src = tile.y * n + index;
        dst[lane] = result < 256 ? Candidate{-INFINITY,0} :
            First ? Candidate{float(source[src]), index} : ((device const Candidate *)source)[src];
    }
}
template [[host_name("glimmer_rank16_first")]] kernel decltype(glimmer_compact_top<true,16>) glimmer_compact_top<true,16>;
template [[host_name("glimmer_rank16_other")]] kernel decltype(glimmer_compact_top<false,16>) glimmer_compact_top<false,16>;
template [[host_name("glimmer_rank32_first")]] kernel decltype(glimmer_compact_top<true,32>) glimmer_compact_top<true,32>;
template [[host_name("glimmer_rank32_other")]] kernel decltype(glimmer_compact_top<false,32>) glimmer_compact_top<false,32>;

struct GlimmerChoice { uint candidate; float cost; };

// For each depth and predecessor, rank the possible next tokens using
// the assistant's conditional selector. Scores affect proposal order only.
template<uint K>
kernel void glimmer_options(
    device const Candidate *candidates, device const bfloat *proj,
    device const bfloat *pred, device const bfloat *succ,
    device const uint *ids, device GlimmerChoice *choices,
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group / K, parent = group % K;
    if (!row && parent) return;
    const uint prev = row ? candidates[(row - 1) * K + parent].id : ids[0];
    threadgroup float scores[K];
    for (uint i = sg; i < K; i += 16) {
        const Candidate c = candidates[row * K + i];
        const bfloat affinity = glimmer_edge(proj, pred, succ, row, prev, c.id, lane);
        if (!lane) scores[i] = float(bfloat(c.score) + affinity);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float s = lane < K ? clamp(scores[lane], -1e10f, 1e10f) : -INFINITY;
    const float best = simd_max(s);
    // A softened top-four distribution estimates branch utility. A
    // small depth cost favors shallow forks when confidences are close.
    float mass = 0;
    uint token = 0;
    float cost = 0;
    for (uint i = 0; i < 4; i++) {
        const float z = simd_max(s);
        const uint at = simd_max(lane < K && s == z ? lane : 0u);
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
template<uint K>
kernel void glimmer_paths(
    device const Candidate *candidates, device const GlimmerChoice *choices,
    device uint *ids, constant uint &plan, device uint *meta,
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n = plan & 255u;
    const uint levels = plan >> 16;
    // Lane zero is the anchor. A three- or four-proposal segment
    // can spend its last rows on siblings of a low-confidence choice.
    // Full trees retain the original three-token main path.
    const uint trunk = n < 5 ? 1u : 3u;
    uint d = 0, parent = 0, choice = 0, branch = 0, span = 0;
    float cost = 0;
    bool active = !lane;
    for (uint i = 1; i <= n; ++i) {
        GlimmerChoice opt = {0, INFINITY};
        if (active) opt = choices[(d * K + parent) * 4 + choice];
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
            // A short forecast can supply many branches. The depth
            // bound is the number of produced score rows, independent
            // of the verification budget.
            active = dep < levels;
        }
    }
    // Pack one contiguous run per branch. Logical positions stay in
    // the low byte. A positive high byte counts preceding branch rows.
    const uint order = branch * 32 + d;
    uint dst = 0;
    for (ushort j = 0; j <= n; ++j) dst += simd_broadcast(order,j) < order;
    if (lane && lane <= n) {
        ids[dst] = candidates[(d - 1) * K + parent].id;
        meta[dst] = d | ((max(span, 1u) - 1) << 8) | ((plan & 256u) ? lane << 16 : 0u);
    }
    if (!lane) meta[0] = 0;
}

template [[host_name("glimmer_options")]] kernel decltype(glimmer_options<16>) glimmer_options<16>;
template [[host_name("glimmer_paths")]] kernel decltype(glimmer_paths<16>) glimmer_paths<16>;
template [[host_name("glimmer_options32")]] kernel decltype(glimmer_options<32>) glimmer_options<32>;
template [[host_name("glimmer_paths32")]] kernel decltype(glimmer_paths<32>) glimmer_paths<32>;

// All sources of extra proposals use the same ancestry and priority rules.
// t=32 disables insertion but still strips temporary priority bits before
// verification. Even a disabled source supplies one valid word.
static inline void glimmer_attach(device uint *ids, device uint *meta, device const uint *hint,
                                  uint rows, uint limit, uint cap, uint min_overlap, uint t,
                                  device uint *stats, uint lane) {
    const bool active = lane < rows;
    const uint id = active ? ids[lane] : 0;
    const uint node = active ? meta[lane] : 0;
    const uint rank = node >> 16;
    const uint depth = node & 65535;
    const uint main = simd_max(active && depth == lane ? lane : 0u);
    const uint off = min(lane - min(lane, t), limit - 1);
    const uint current = hint[off];
    const uint start = simd_min(lane > t && lane < t + limit && (lane > main || current != id) ? lane : 32u);
    const uint first = hint[min(start - t, limit - 1)];
    // An alternate already starts with this prediction. Continue it only
    // if the entire path is supported. A second fork there would require
    // different KV ancestry and a second pending-path compaction.
    const uint fork = simd_min(lane > main && active && depth == start && id == first ? lane : 32u);
    const bool collision = fork < rows;
    const uint end = simd_min(lane > fork && active && depth < 256 ? lane : rows);
    const bool overlap = lane >= fork && lane < end;
    const uint shared = collision ? end - fork : 0;
    const uint at = start - t;
    const uint old = hint[min(at + lane - min(lane, fork), limit - 1)];
    const bool diverged = simd_any(overlap && old != id);
    const uint needed = at + shared;
    const uint free = rows - main - 1 - shared;
    const uint count = !diverged && start < 32 && needed >= min_overlap && needed < limit
        ? min(min(cap, free), limit - needed) : 0u;

    // The main path and the exact matched branch must both survive.
    // For other branches a child always has lower priority than its parent.
    const uint priority = overlap ? 0 : rank;
    uint preceding = 0;
    for (ushort p = 0; p < 32; ++p) {
        const uint earlier = simd_broadcast(priority, p);
        preceding += p > main && p < rows && earlier < priority;
    }
    const uint keep = rows - (main + 1) - count;
    const bool retain = active && (lane <= main || preceding < keep);
    const bool extend = start > main;
    const uint cut = extend ? main + 1 : collision ? end : rows;
    const uint insert = simd_sum(uint(retain && lane < cut));
    const uint dst = simd_prefix_exclusive_sum(uint(retain)) + (lane >= cut ? count : 0u);
    const uint shifted = hint[min(needed + lane, limit - 1)];
    simdgroup_barrier(mem_flags::mem_device);
    if (retain) {
        ids[dst] = id;
        meta[dst] = depth;
    }
    if (lane < count) {
        ids[insert + lane] = shifted;
        meta[insert + lane] = (start + shared + lane) | ((extend ? 0 : shared + lane) << 8);
    }
    if (!lane) {
        stats[0] = count;
        stats[1] = insert;
        stats[2] = t;
        stats[3] = collision ? 1 : 0;
    }
}

// Inputs come from a disposable proposal context. Only the verifier commits a row.
// meta before this pass has priority in its upper 16 bits and ordinary depth and
// alternate span in its low 16. Preserve all high-priority ancestors of kept nodes.
kernel void glimmer_link(device uint *ids, device uint *meta, device const uint *hint,
                         constant uint &shape, device uint *stats,
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = shape & 255;
    const uint limit = (shape >> 8) & 255;
    const uint cap = (shape >> 16) & 255;
    const uint min_overlap = (shape >> 24) & 15u, aim = shape >> 28;
    const bool active = lane < rows;
    const uint id = active ? ids[lane] : 0;
    const uint node = active ? meta[lane] : 0;
    const uint depth = node & 65535;
    const uint main = simd_max(active && depth == lane ? lane : 0u);
    // Punctuation and indentation often repeat within the main path.
    // Anchor at the occurrence nearest its predicted position.
    // Zero means both drafts have the same confirmed anchor. Never
    // realign it to a later copy of that token in the primary path.
    const uint score = (aim ? lane > 0 : lane == 0) && lane <= main && id == hint[0]
        ? ((abs(int(aim) - int(lane)) << 6) | lane) : 0xffffu;
    const uint t = min(simd_min(score) & 63u, 32u);
    glimmer_attach(ids, meta, hint, rows, limit, cap, min_overlap, t, stats, lane);
}

// For each main-path depth, try its last six IDs in the request's index.
// The small prefix before ids[0] is the accepted output ending in ids[0].
// Only a verified key can contribute, even if two hashes share a slot.
kernel void glimmer_prompt_link(device uint *ids, device uint *meta,
                                device const uint *index, constant uint &shape,
                                device uint *stats, uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = shape & 255, have = (shape >> 8) & 255;
    const uint cap = (shape >> 16) & 255, min_match = shape >> 24;
    const uint length = index[0], mask = index[1];
    device const uint *prompt = index + 18;
    device const uint *slots = prompt + length;
    uint match = 0, next = 0;
    if (lane < rows && (meta[lane] & 65535) == lane && lane + have >= min_match) {
        uint hash = 0;
        for (int i = 5; i >= 0; --i) {
            const uint word = lane >= uint(i) ? ids[lane - i] : index[17 + lane - i];
            hash = (hash ^ word) * 0x01000193u;
        }
        next = slots[(hash ^ (hash >> 16)) & mask];
        const uint bound = min(min(lane + have, 16u), next);
        while (match < bound) {
            const uint word = lane >= match ? ids[lane - match] : index[17 + lane - match];
            if (word != prompt[next - match - 1]) break;
            ++match;
        }
    }
    // Prefer a longer exact suffix, then the earlier attachment.
    const uint score = simd_max(match >= min_match ? match * 32 + (31 - lane) : 0u);
    const uint owner = 31 - (score & 31);
    const uint first = simd_broadcast(next, ushort(owner));
    const uint limit = score ? min(32u, length - first + 1) : 1u;
    device const uint *hint = score ? prompt + (first - 1) : index;
    glimmer_attach(ids, meta, hint, rows, limit, cap, 1, score ? owner : 32u, stats, lane);
}
