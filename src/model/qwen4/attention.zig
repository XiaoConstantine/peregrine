//! Qwen4 full attention (mlx-lm qwen4_exp Attention;
//! kernels in qwen4_attn.metal and qwen4_linear.metal). While the context
//! fits the 2048-token indexer budget every key is read. Past it, the indexer
//! scores each complete block of 4 keys, and attention reads the 512 best
//! blocks, then the query's own partial block, as MLX's decode does. MLX
//! scores the blocks with a NAX GEMM on M5 Ultra. A different summation
//! order can change which blocks are read, even during single-token decode.
//!
//! Like MLX, attention runs single-pass sdpa_vector or, from 1024 keys on
//! GPUs whose architecture name ends in 's' or 'd' (Max, Ultra) and from
//! 4096 keys on the others, sdpa_vector_2pass, whose block count depends on
//! the GPU class. The two round differently. `encode` picks the route first,
//! then refuses, before it writes any cache, when that route's pipelines
//! cannot launch MLX's threadgroups.
//!
//! `encodeRows` runs one mlx-lm call over several prompt tokens (mask
//! "causal"). Dense prefill uses sdpa_vector, unfused q kᵀ, softmax, probs v,
//! or fused causal attention. Past the budget the indexer picks keys for
//! every row, and mlx-lm's fused sparse kernel (qwen4_sparse_attn.metal)
//! reads only those. It refuses the routes that are not ported.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const Inputs = @import("prepared.zig").Inputs;
const gpu = @import("gpu.zig");
const inv = @import("inventory.zig");
const inputs = @import("test_inputs.zig");

const hidden = 2048;
const heads = 16;
const kv_heads = 2;
const head_dim = 256;
pub const index_dim = 128;
/// The last three raw keys can be read by the next group. A complete
/// prefill or speculative round must fit without overwriting them.
pub const index_window = 4096;
pub const index_row: usize = index_dim * @sizeOf(u16);

pub fn blockBytes(capacity: u64) u64 {
    return ((capacity + 3) / 4) * index_row;
}
const index_heads = 4;
pub const index_budget = 2048;
/// The keys sparse attention reads: the picked blocks and the own block.
const sparse_keys = (index_budget / 4 + 1) * 4;
/// A query's row in the selection: sparse_keys padded to the fused sparse
/// kernel's 256-key blocks.
const sparse_stride = 2304;
const eps: f32 = 1e-6;
const log2_theta: f32 = @floatCast(std.math.log2(@as(f64, 1e7)));

/// Full attention KV, short windows for the raw and pooled keys, and
/// exactly one persistent search key for each complete four-token block.
pub const Cache = struct {
    keys: metal.Buffer,
    values: metal.Buffer,
    index_keys: metal.Buffer,
    index_values: metal.Buffer,
    blocks: metal.Buffer,
    capacity: u32,

    fn fits(self: Cache) bool {
        const kv = @as(usize, self.capacity) * kv_heads * head_dim * 2;
        const window = @min(self.capacity, index_window) * index_row;
        return self.keys.length >= kv and self.values.length >= kv and
            self.index_keys.length >= window and self.index_values.length >= window and
            self.blocks.length >= blockBytes(self.capacity);
    }
};

const Native = struct {
    pairs: metal.Pipeline,
    qk: metal.Pipeline,
    wide: metal.Pipeline,
    pv: metal.Pipeline,
    scores: metal.Pipeline,
    prefill_scores: metal.Pipeline,
    rank: metal.Pipeline,
    /// Indexed by query and key alignment to 64 and 32, respectively.
    fused: [4]metal.Pipeline,

    fn init(device: *metal.Device, library: metal.Library) !Native {
        var pairs = try device.createPipeline(library, "verify_sdpa_pairs");
        errdefer pairs.destroy();
        var qk = try device.createPipeline(library, "qwen4_qk_nax");
        errdefer qk.destroy();
        var wide = try device.createPipeline(library, "qwen4_qk_wide");
        errdefer wide.destroy();
        var pv = try device.createPipeline(library, "qwen4_pv_nax");
        errdefer pv.destroy();
        var scores = try device.createPipeline(library, "qwen4_index_scores_nax");
        errdefer scores.destroy();
        var prefill_scores = try device.createPipeline(library, "qwen4_index_scores_prefill_nax");
        errdefer prefill_scores.destroy();
        var rank = try device.createPipeline(library, "qwen4_index_rank");
        errdefer rank.destroy();
        var fused: [4]metal.Pipeline = undefined;
        for (&fused, 0..) |*f, i| {
            errdefer for (fused[0..i]) |*done| done.destroy();
            f.* = try device.createPipelineWithConstants(library, "qwen4_attention_nax", &.{
                .{ .index = 200, .value = i & 2 != 0 }, .{ .index = 201, .value = i & 1 != 0 },
                .{ .index = 300, .value = false },      .{ .index = 301, .value = true },
                .{ .index = 302, .value = false },      .{ .index = 303, .value = false },
            }, &.{.{ .index = 304, .value = 0 }});
        }
        return .{ .pairs = pairs, .qk = qk, .wide = wide, .pv = pv, .scores = scores, .prefill_scores = prefill_scores, .rank = rank, .fused = fused };
    }

    fn deinit(self: *Native) void {
        self.rank.destroy();
        self.pairs.destroy();
        self.qk.destroy();
        self.wide.destroy();
        self.pv.destroy();
        self.scores.destroy();
        self.prefill_scores.destroy();
        for (&self.fused) |*f| f.destroy();
    }
};

pub const Pipelines = struct {
    /// The last character of the GPU architecture name, which picks MLX's
    /// attention route.
    class: u8,
    /// Threads per threadgroup each attention pipeline allows, for dense
    /// and sparse attention.
    limits: Limits,
    sparse_limits: Limits,
    /// Whether the indexer's score and select pipelines launch.
    index_ok: bool,
    native: ?Native,
    rms: metal.Pipeline,
    rope: metal.Pipeline,
    copy: metal.Pipeline,
    pool: metal.Pipeline,
    prepare_decode: metal.Pipeline,
    sdpa: metal.Pipeline,
    sdpa_blocks: metal.Pipeline,
    sdpa_merge: metal.Pipeline,
    sdpa_sparse: metal.Pipeline,
    sdpa_blocks_sparse: metal.Pipeline,
    scores: metal.Pipeline,
    select: metal.Pipeline,
    gate: metal.Pipeline,
    /// Attention over several rows (qwen4_prefill_attn.metal): MLX's steel
    /// GEMMs by M and N (q kᵀ) or M and K (probs v) alignment, its precise
    /// softmax, and the q scale and causal mask before them.
    gemm_nt: [4]metal.Pipeline,
    gemm_nn: [4]metal.Pipeline,
    softmax: metal.Pipeline,
    /// Threads per threadgroup the softmax pipeline allows.
    softmax_limit: usize,
    scale: metal.Pipeline,
    mask: metal.Pipeline,
    /// MLX's fused causal attention (qwen4_prefill_fused_attn.metal) for
    /// 2048 rows at position 0, and whether it launches MLX's 256 threads.
    fused: metal.Pipeline,
    fused_ok: bool,
    /// mlx-lm's fused sparse prefill attention, and whether it launches
    /// its 256 threads.
    sparse: metal.Pipeline,
    sparse_ok: bool,
    family: gpu.Family,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var rms = try device.createPipeline(library, "qwen4_rms_rows_bf16");
        errdefer rms.destroy();
        var rope = try device.createPipeline(library, "qwen4_rope_bf16");
        errdefer rope.destroy();
        var copy = try device.createPipeline(library, "qwen4_copy_rows_bf16");
        errdefer copy.destroy();
        var pool = try device.createPipeline(library, "qwen4_index_pool_bf16");
        errdefer pool.destroy();
        var prepare_decode = try device.createPipeline(library, "qwen4_prepare_decode");
        errdefer prepare_decode.destroy();
        const dense: []const metal.BoolFunctionConstant = &.{.{ .index = 1, .value = false }};
        const indexed: []const metal.BoolFunctionConstant = &.{.{ .index = 1, .value = true }};
        var sdpa = try device.createPipelineWithBoolConstants(library, "qwen4_sdpa_vector_bf16", dense);
        errdefer sdpa.destroy();
        var sdpa_blocks = try device.createPipelineWithBoolConstants(library, "qwen4_sdpa_2pass_1_bf16", dense);
        errdefer sdpa_blocks.destroy();
        var sdpa_sparse = try device.createPipelineWithBoolConstants(library, "qwen4_sdpa_vector_bf16", indexed);
        errdefer sdpa_sparse.destroy();
        var sdpa_blocks_sparse = try device.createPipelineWithBoolConstants(library, "qwen4_sdpa_2pass_1_bf16", indexed);
        errdefer sdpa_blocks_sparse.destroy();
        var scores = try device.createPipeline(library, "qwen4_index_scores");
        errdefer scores.destroy();
        var select = try device.createPipeline(library, "qwen4_index_select");
        errdefer select.destroy();
        var sdpa_merge = try device.createPipeline(library, "qwen4_sdpa_2pass_2_bf16");
        errdefer sdpa_merge.destroy();
        var gate = try device.createPipeline(library, "qwen4_attn_gate_bf16");
        errdefer gate.destroy();
        var gemm_nt: [4]metal.Pipeline = undefined;
        var gemm_nn: [4]metal.Pipeline = undefined;
        for ([_]*[4]metal.Pipeline{ &gemm_nt, &gemm_nn }, [_][*:0]const u8{
            "steel_gemm_fused_nt_bfloat16_bfloat16_bm64_bn64_bk16_wm2_wn2",
            "steel_gemm_fused_nn_bfloat16_bfloat16_bm64_bn64_bk16_wm2_wn2",
        }, 0..) |set, name, j| {
            errdefer if (j == 1) for (&gemm_nt) |*g| g.destroy();
            for (set, 0..) |*g, i| {
                errdefer for (set[0..i]) |*done| done.destroy();
                // has_batch, no C source; then alignment: nt varies M and N
                // (K = 256 aligns), nn varies M and K (N = 256 aligns).
                const a0 = i & 2 != 0;
                const a1 = i & 1 != 0;
                g.* = try device.createPipelineWithBoolConstants(library, name, &.{
                    .{ .index = 10, .value = true }, .{ .index = 100, .value = false },                    .{ .index = 110, .value = false },
                    .{ .index = 200, .value = a0 },  .{ .index = 201, .value = if (j == 0) a1 else true }, .{ .index = 202, .value = if (j == 0) true else a1 },
                });
            }
        }
        errdefer for (&gemm_nt) |*g| g.destroy();
        errdefer for (&gemm_nn) |*g| g.destroy();
        var softmax = try device.createPipeline(library, "block_softmax_precise_bfloat16");
        errdefer softmax.destroy();
        var scale = try device.createPipeline(library, "qwen4_scale_bf16");
        errdefer scale.destroy();
        var mask = try device.createPipeline(library, "qwen4_causal_mask_bf16");
        errdefer mask.destroy();
        // Aligned 2048 queries and keys, causal, no mask, sinks, logsumexp or
        // window.
        var fused = try device.createPipelineWithConstants(library, "steel_attention_bfloat16_bq32_bk16_bd256_bv256_wm4_wn2_maskbfloat16", &.{
            .{ .index = 200, .value = true }, .{ .index = 201, .value = true },  .{ .index = 300, .value = false },
            .{ .index = 301, .value = true }, .{ .index = 302, .value = false }, .{ .index = 303, .value = false },
        }, &.{.{ .index = 304, .value = 0 }});
        errdefer fused.destroy();
        const family = gpu.Family.of(device);
        var sparse = try device.createPipeline(library, if (family.m5Ultra()) "qwen4_sparse_attn_nax_bf16" else "qwen4_sparse_attn_bf16");
        errdefer sparse.destroy();
        var native = if (family.m5Ultra()) try Native.init(device, library) else null;
        errdefer if (native) |*n| n.deinit();
        var fused_ok = fused.maxThreads() >= 256;
        if (native) |n| {
            fused_ok = true;
            for (n.fused) |f| fused_ok = fused_ok and f.maxThreads() >= 256;
        }
        return .{
            .class = family.class,
            .limits = .{ .single = sdpa.maxThreads(), .first = sdpa_blocks.maxThreads(), .merge = sdpa_merge.maxThreads() },
            .sparse_limits = .{ .single = sdpa_sparse.maxThreads(), .first = sdpa_blocks_sparse.maxThreads(), .merge = sdpa_merge.maxThreads() },
            .index_ok = select.maxThreads() >= 1024 and if (native) |n| n.scores.maxThreads() >= 32 and n.prefill_scores.maxThreads() >= 32 else scores.maxThreads() >= 128,
            .native = native,
            .rms = rms,
            .rope = rope,
            .copy = copy,
            .pool = pool,
            .prepare_decode = prepare_decode,
            .sdpa = sdpa,
            .sdpa_blocks = sdpa_blocks,
            .sdpa_merge = sdpa_merge,
            .sdpa_sparse = sdpa_sparse,
            .sdpa_blocks_sparse = sdpa_blocks_sparse,
            .scores = scores,
            .select = select,
            .gate = gate,
            .gemm_nt = gemm_nt,
            .gemm_nn = gemm_nn,
            .softmax = softmax,
            .softmax_limit = softmax.maxThreads(),
            .scale = scale,
            .mask = mask,
            .fused = fused,
            .fused_ok = fused_ok,
            .sparse = sparse,
            .sparse_ok = sparse.maxThreads() >= 256,
            .family = family,
            .linear = try linear.Pipelines.init(device, library),
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.rms.destroy();
        self.rope.destroy();
        self.copy.destroy();
        self.pool.destroy();
        self.prepare_decode.destroy();
        self.sdpa.destroy();
        self.sdpa_blocks.destroy();
        self.sdpa_merge.destroy();
        self.sdpa_sparse.destroy();
        self.sdpa_blocks_sparse.destroy();
        self.scores.destroy();
        self.select.destroy();
        self.gate.destroy();
        for (&self.gemm_nt) |*g| g.destroy();
        for (&self.gemm_nn) |*g| g.destroy();
        self.softmax.destroy();
        self.scale.destroy();
        self.mask.destroy();
        self.fused.destroy();
        if (self.native) |*n| n.deinit();
        self.sparse.destroy();
        self.linear.deinit();
    }
};

pub const Limits = struct { single: usize, first: usize, merge: usize };
const merge_threads = 256;

/// MLX's attention route (scaled_dot_product_attention.cpp) for one query
/// over `keys` keys with GQA 8: 0 for sdpa_vector, else sdpa_vector_2pass's
/// block count; null where MLX's route is not ported, including when the
/// chosen route's pipelines cannot launch their threadgroups.
fn sdpaBlocks(class: u8, limits: Limits, keys: u32) ?u32 {
    const blocks: u32 = switch (class) {
        's' => if (keys < 1024) 0 else if (keys == 1024) 64 else if (keys <= 8192) 128 else return null,
        'd' => if (keys < 1024) 0 else if (keys < 16384) 128 else return null,
        else => if (keys < 4096) 0 else 64,
    };
    const fits = if (blocks == 0) limits.single >= 1024 else limits.first >= 256 and limits.merge >= merge_threads;
    return if (fits) blocks else null;
}

/// sdpaBlocks for the token at `pos`: every key up to the budget, else the
/// sparse selection.
fn route(p: Pipelines, pos: u32) ?u32 {
    if (pos + 1 <= index_budget) return sdpaBlocks(p.class, p.limits, pos + 1);
    if (!p.index_ok or (p.family.nax() and !p.family.m5Ultra())) return null;
    return sdpaBlocks(p.class, p.sparse_limits, sparse_keys);
}

const q_bytes = heads * head_dim * 2;
const kv_bytes = kv_heads * head_dim * 2;

const Merge = struct {
    partials: metal.Buffer,
    sums: metal.Buffer,
    maxs: metal.Buffer,
    count: metal.Buffer,
};

/// Runs SDPA, deferring any two-pass merge, over `n` keys of
/// the caches: key i is row `rows[i]` (~0u: skipped) when `rows` is set,
/// else row i. Both routes apply the output gate after BF16 rounding.
fn attend(ws: *metal.Workspace, p: Pipelines, blocks: u32, q: metal.Buffer, qg: metal.Buffer, cache: Cache, n: u32, rows: ?metal.Buffer, gated: metal.Buffer, stream: usize) !?Merge {
    const common = [_]metal.Buffer{ try ws.valueBuf(i32, @intCast(n)), try ws.u32buf(cache.capacity * head_dim), try ws.f32buf(1.0 / 16.0) };
    const used: usize = @intFromBool(rows != null);
    if (blocks == 0) {
        const args = [_]metal.Buffer{ q, cache.keys, cache.values, gated, try ws.valueBuf(i32, heads / kv_heads) } ++ common ++ [_]metal.Buffer{ qg, rows orelse q };
        const strides = [_]usize{ q_bytes, 0, 0, q_bytes, 0, 0, 0, 0, q_bytes * 2, 0 };
        try gpu.dispatchRow(ws, if (rows == null) p.sdpa else p.sdpa_sparse, stream, args[0 .. 9 + used], strides[0 .. 9 + used], heads * 1024, 1024);
        return null;
    }
    const partials = try ws.scratch(heads * blocks * head_dim * 2);
    const sums = try ws.scratch(heads * blocks * 4);
    const maxs = try ws.scratch(heads * blocks * 4);
    const count = try ws.valueBuf(i32, @intCast(blocks));
    const args = [_]metal.Buffer{ q, cache.keys, cache.values, partials, sums, maxs, count } ++ common ++ [_]metal.Buffer{rows orelse q};
    const strides = [_]usize{ q_bytes, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    try gpu.dispatchRow(ws, if (rows == null) p.sdpa_blocks else p.sdpa_blocks_sparse, stream, args[0 .. 10 + used], strides[0 .. 10 + used], kv_heads * blocks * 256, 256);
    return .{ .partials = partials, .sums = sums, .maxs = maxs, .count = count };
}

/// Row r of `rows`: x + in_offset + r * in_stride normalized into
/// out + out_offset + r * out_stride (offsets and strides in elements).
fn rmsRows(ws: *metal.Workspace, p: Pipelines, x: metal.Buffer, w: metal.Buffer, out: metal.Buffer, width: u32, rows: u32, in_stride: u32, out_stride: u32, out_offset: u32, in_offset: u32) !void {
    try ws.cmd.dispatch1DWithThreadgroup(p.rms, &.{
        x,                        w,                        out,                       try ws.f32buf(eps),
        try ws.u32buf(width),     try ws.u32buf(in_stride), try ws.u32buf(out_stride), try ws.u32buf(out_offset),
        try ws.u32buf(in_offset),
    }, rows * (width / 4), width / 4);
}

/// Ropes `rows` rows of x + base, `stride` apart, at pos + r / per_pos.
fn ropeRows(ws: *metal.Workspace, p: Pipelines, x: metal.Buffer, pos: i32, stride: u32, base: u32, rows: u32, per_pos: u32) !void {
    try ws.cmd.dispatch1D(p.rope, &.{ x, try ws.valueBuf(i32, pos), try ws.u32buf(stride), try ws.u32buf(base), try ws.f32buf(log2_theta), try ws.u32buf(rows), try ws.u32buf(per_pos) }, rows * 32);
}

pub fn copyRows(ws: *metal.Workspace, p: Pipelines, src: metal.Buffer, dst: metal.Buffer, width: u32, rows: u32, src_offset: u32, src_stride: u32, dst_stride: u32, dst_offset: u32) !void {
    try ws.cmd.dispatch1D(p.copy, &.{ src, dst, try ws.u32buf(width), try ws.u32buf(src_offset), try ws.u32buf(src_stride), try ws.u32buf(dst_stride), try ws.u32buf(dst_offset), try ws.u32buf(rows * width) }, rows * width);
}

/// y[2048] = attention(x[2048]) for the token at position `pos`, which the
/// caches hold `pos` tokens before. Writes row `pos` of every cache.
pub fn encode(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, cache: Cache, pos: u32, x: metal.Buffer, y: metal.Buffer) !void {
    return encodeBatch(ws, p, sa, &.{.{ .cache = cache, .pos = pos }}, x, y, null);
}

pub const Stream = struct { cache: Cache, pos: u32 };

/// Share the five dense projections. Every stream still gets the exact
/// attention route (including sparse selection) for its own prefix.
pub fn encodeBatch(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, streams: []const Stream, x: metal.Buffer, y: metal.Buffer, prep: ?*const Inputs) !void {
    return encodeDecode(ws, p, sa, streams, x, y, .batch, &.{}, prep);
}

pub fn encodeChain(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, cache: Cache, pos: u32, count: u32, x: metal.Buffer, y: metal.Buffer, prep: ?*const Inputs) !void {
    if (count < 2 or count > gpu.max_batch or count > cache.capacity -| pos) return error.InvalidBatch;
    var lanes: [gpu.max_batch]Stream = undefined;
    for (lanes[0..count], 0..) |*l, i| l.* = .{ .cache = cache, .pos = pos + @as(u32, @intCast(i)) };
    return encodeDecode(ws, p, sa, lanes[0..count], x, y, .chain, &.{}, prep);
}

/// Project the packed matrix once. The cache preparation kernel must
/// see a complete chain in its y dimension. A pooled index key can depend
/// on other rows of the same launch, which cannot be read back from KV.
pub fn encodeChains(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, streams: []const Stream, lengths: []const u32, x: metal.Buffer, y: metal.Buffer, prep: ?*const Inputs) !void {
    if (streams.len != lengths.len) return error.InvalidBatch;
    var lanes: [gpu.max_batch]Stream = undefined;
    var start: u32 = 0;
    for (streams, lengths) |s, n| {
        if (n == 0 or n > gpu.max_batch - start or n > s.cache.capacity -| s.pos) return error.InvalidBatch;
        for (lanes[start..][0..n], 0..) |*l, j| l.* = .{ .cache = s.cache, .pos = s.pos + @as(u32, @intCast(j)) };
        start += n;
    }
    return encodeDecode(ws, p, sa, lanes[0..start], x, y, .chains, lengths, prep);
}

fn encodeDecode(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, streams: []const Stream, x: metal.Buffer, y: metal.Buffer, comptime mode: enum { batch, chain, chains }, lengths: []const u32, prep: ?*const Inputs) !void {
    const chain = mode == .chain;
    if (sa.q_proj.out_dim != heads * head_dim * 2 or sa.k_proj.out_dim != kv_heads * head_dim or
        sa.index_qk_proj.out_dim != (index_heads + 1) * index_dim or sa.o_proj.in_dim != heads * head_dim)
        return error.InvalidAttention;
    for (streams) |s| {
        const cache = s.cache;
        if (s.pos >= cache.capacity) return error.ContextFull;
        if (route(p, s.pos) == null) return error.AttentionRouteNotPorted;
        if (!cache.fits()) return error.InputBufferTooSmall;
    }
    if (streams.len == 0 or streams.len > gpu.max_batch) return error.InvalidBatch;
    const count: u32 = @intCast(streams.len);
    const qg = try ws.scratch(count * q_bytes * 2);
    const k = try ws.scratch(count * kv_bytes);
    const v = try ws.scratch(count * kv_bytes);
    const iqk = try ws.scratch(count * (index_heads + 1) * index_dim * 2);
    const q = try ws.scratch(count * q_bytes);
    const iq = try ws.scratch(count * index_heads * index_dim * 2);
    const gated = try ws.scratch(count * q_bytes);

    if (prep) |prepared| {
        const packed_x = try prepared.prepareDense(ws, x, count, hidden);
        ws.barrier();
        try prepared.project(ws, sa.q_proj, packed_x, count, qg, false);
        try prepared.project(ws, sa.k_proj, packed_x, count, k, false);
        try prepared.project(ws, sa.v_proj, packed_x, count, v, false);
        try prepared.project(ws, sa.index_qk_proj, packed_x, count, iqk, false);
    } else {
        try linear.encodeBatch(ws, p.linear, sa.q_proj, x, count, qg);
        try linear.encodeBatch(ws, p.linear, sa.k_proj, x, count, k);
        try linear.encodeBatch(ws, p.linear, sa.v_proj, x, count, v);
        // Dense attention needs the index key for future blocks, but
        // none of the four index queries until the first sparse row.
        if (count == 1 and streams[0].pos < index_budget) {
            try linear.encodeFrom(ws, p.linear, sa.index_qk_proj, x, iqk, index_heads * index_dim);
        } else try linear.encodeBatch(ws, p.linear, sa.index_qk_proj, x, count, iqk);
    }
    ws.barrier();
    const Params = extern struct { pos: u32, kv_stride: u32, eps: f32, log2_base: f32 };
    var first_row: u32 = 0;
    var span: usize = 0;
    while (first_row < count) : (span += 1) {
        const i = first_row;
        const rows = switch (mode) {
            .batch => 1,
            .chain => count,
            .chains => lengths[span],
        };
        first_row += rows;
        const s = streams[i];
        const c = s.cache;
        const params = try ws.valueBuf(Params, .{ .pos = s.pos, .kv_stride = c.capacity * head_dim, .eps = eps, .log2_base = log2_theta });
        const groups: u32 = heads + kv_heads + 1 + @as(u32, if (s.pos + rows > index_budget) index_heads else 0);
        const args = [_]metal.Buffer{
            qg, k,      v,        iqk,          sa.q_norm, sa.k_norm, sa.index_k_norm, sa.index_q_norm,
            q,  c.keys, c.values, c.index_keys, c.blocks,  iq,        params,
        };
        if (chain) {
            try gpu.dispatchRows(ws, p.prepare_decode, &args, groups * 64, 64, rows);
        } else try gpu.dispatchAt(ws, p.prepare_decode, &args, &.{
            i * 2 * q_bytes, i * kv_bytes, i * kv_bytes, i * (index_heads + 1) * index_dim * 2, 0, 0,                               0, 0,
            i * q_bytes,     0,            0,            0,                                     0, i * index_heads * index_dim * 2, 0,
        }, groups * 64, 64, rows);
    }
    ws.barrier();
    if (mode == .chains) {
        // A short chain can use the causal vector grid. Mixed routes
        // below use per-row attention after the same preparation barrier.
        var at: u32 = 0;
        for (lengths) |n| {
            at += n;
            if (route(p, streams[at - 1].pos).? != 0) break;
        } else {
            at = 0;
            for (lengths) |n| {
                const s = streams[at];
                try gpu.dispatchRow(ws, p.sdpa, at, &.{
                    q,                                          s.cache.keys,              s.cache.values, gated, try ws.u32buf(heads / kv_heads), try ws.u32buf(s.pos + n),
                    try ws.u32buf(s.cache.capacity * head_dim), try ws.f32buf(1.0 / 16.0), qg,
                }, &.{ q_bytes, 0, 0, q_bytes, 0, 0, 0, 0, q_bytes * 2 }, n * heads * 1024, 1024);
                at += n;
            }
            ws.barrier();
            return projectOutput(ws, p, sa, gated, count, y, prep);
        }
    }
    // The vector kernel already has MLX's causal bound per row. With a
    // shared cache a single grid covers the entire short verification.
    if (chain and route(p, streams[count - 1].pos).? == 0) {
        const c = streams[0].cache;
        try ws.cmd.dispatch1DWithThreadgroup(p.sdpa, &.{
            q,                                    c.keys,                    c.values, gated, try ws.valueBuf(i32, heads / kv_heads), try ws.u32buf(streams[0].pos + count),
            try ws.u32buf(c.capacity * head_dim), try ws.f32buf(1.0 / 16.0), qg,
        }, count * heads * 1024, 1024);
        ws.barrier();
        return projectOutput(ws, p, sa, gated, count, y, prep);
    }
    // Batch both dense passes when the chain stays on one MLX route.
    // Across an algorithm boundary use the individual per-row paths.
    if (chain and count >= 2 and p.native != null and streams[0].pos + count <= index_budget) {
        const first = streams[0];
        const blocks = route(p, first.pos).?;
        if (blocks != 0 and blocks == route(p, streams[count - 1].pos).?) {
            const entries = count * heads * blocks;
            const partials = try ws.scratch(entries * head_dim * 2);
            const sums = try ws.scratch(entries * 4);
            const maxs = try ws.scratch(entries * 4);
            const n = try ws.u32buf(blocks);
            try gpu.dispatchRows(ws, p.native.?.pairs, &.{
                q,                            first.cache.keys,                               first.cache.values,   partials, sums, maxs, n,
                try ws.u32buf(first.pos + 1), try ws.u32buf(first.cache.capacity * head_dim), try ws.u32buf(count),
            }, ((count + 1) / 2) * 64, 64, kv_heads * blocks * 4);
            ws.barrier();
            try gpu.dispatchRows(ws, p.sdpa_merge, &.{ partials, sums, maxs, gated, n, qg }, heads * (head_dim / 4) * 32, merge_threads, count);
            ws.barrier();
            return projectOutput(ws, p, sa, gated, count, y, prep);
        }
    }
    // Different streams have disjoint caches and scratch. Submit each
    // phase across the batch before the one barrier its consumers need.
    var scores: [gpu.max_batch]?metal.Buffer = @splat(null);
    var picked: [gpu.max_batch]?metal.Buffer = @splat(null);
    var sparse = false;
    for (streams, 0..) |s, i| {
        if (s.pos + 1 <= index_budget) continue;
        const n = (s.pos + 1) / 4;
        scores[i] = try ws.scratch(n * 4);
        picked[i] = try ws.scratch(sparse_stride * 4);
        try scoreBlocks(ws, p, iq, s.cache.blocks, scores[i].?, n, @intCast(i), 1);
        sparse = true;
    }
    if (sparse) {
        ws.barrier();
        for (streams, 0..) |s, i| {
            const dst = picked[i] orelse continue;
            const n = (s.pos + 1) / 4;
            // Ranking spends more comparisons to spread one decode row
            // over many cores. Bound that work as the batch or context
            // grows. Prefill still sorts and masks its multi-query rows.
            if (p.native != null and n <= 2048 / count) {
                try rankBlocks(ws, p.native.?.rank, scores[i].?, dst, n, s.pos);
            } else try selectBlocks(ws, p, scores[i].?, dst, n, s.pos, 0, 1);
        }
        ws.barrier();
    }
    var merges: [gpu.max_batch]?Merge = undefined;
    var two_pass = false;
    for (streams, 0..) |s, i| {
        const n = if (picked[i] != null) sparse_keys else s.pos + 1;
        merges[i] = try attend(ws, p, route(p, s.pos).?, q, qg, s.cache, n, picked[i], gated, i);
        two_pass = two_pass or merges[i] != null;
    }
    if (two_pass) {
        ws.barrier();
        for (merges[0..count], 0..) |merge, i| {
            const b = merge orelse continue;
            const threads = heads * (head_dim / 4) * 32; // Four features per SIMD group.
            try gpu.dispatchRow(ws, p.sdpa_merge, i, &.{ b.partials, b.sums, b.maxs, gated, b.count, qg }, &.{ 0, 0, 0, q_bytes, 0, q_bytes * 2 }, threads, merge_threads);
        }
    }
    ws.barrier();
    try projectOutput(ws, p, sa, gated, count, y, prep);
}

fn projectOutput(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, gated: metal.Buffer, count: u32, y: metal.Buffer, prep: ?*const Inputs) !void {
    if (prep) |prepared| {
        const packed_x = try prepared.prepareDense(ws, gated, count, sa.o_proj.in_dim);
        ws.barrier();
        return prepared.project(ws, sa.o_proj, packed_x, count, y, false);
    }
    return linear.encodeBatch(ws, p.linear, sa.o_proj, gated, count, y);
}

/// MLX's causal multi-row routes (scaled_dot_product_attention.cpp). The
/// Ultra splits 256-wide heads across two SIMD groups from 512 queries.
/// Past the budget, mlx-lm scores complete blocks in chunks of 4096 when
/// there are more than 16 queries. A last chunk of one block takes GEMV.
/// Short tails can also take split-K off NAX. Reject any route that would
/// round differently, or whose threadgroup would not fit.
pub const RowsRoute = enum { vector, unfused, fused, sparse };

fn rowsRoute(p: Pipelines, pos: u32, rows: u32) ?RowsRoute {
    const keys = pos + rows;
    if (rows < 2) return null;
    if (keys > index_budget) {
        if (!p.index_ok or (p.family.nax() and !p.family.m5Ultra()) or !p.sparse_ok) return null;
        const n = keys / 4;
        const tail = n % 4096;
        if (rows > 16 and n > 4096 and (tail == 1 or (!p.family.m5Ultra() and rows <= 32 and tail >= 2 and tail <= 128))) return null;
        return .sparse;
    }
    if (rows * (heads / kv_heads) <= 32) {
        return if ((sdpaBlocks(p.class, p.limits, keys) orelse 1) == 0) .vector else null;
    }
    if (rows <= 8 and keys >= 128) return null;
    if (p.family.m5Ultra()) {
        if (rows >= 512) return if (p.fused_ok) .fused else null;
        return if (softmaxGroup(keys) <= p.softmax_limit) .unfused else null;
    }
    if (p.family.nax()) return null;
    // use_fallback: a causal bf16 query of 2048 or more rows with head dim
    // 256 and as many keys; 'd' takes 32-key blocks.
    if (rows >= 2048 and pos == 0) return if (p.class != 'd' and p.fused_ok) .fused else null;
    // GEMM_TPARAM_MACRO: 'g', 'p' and 'd' take other tiles.
    if (p.class == 'g' or p.class == 'p' or p.class == 'd') return null;
    if (p.family.gen >= 15 and rows <= 15) return null;
    if (softmaxGroup(keys) > p.softmax_limit) return null;
    return .unfused;
}

/// softmax.cpp's threadgroup for a row of `keys`: 4 reads per thread, whole
/// SIMD groups.
fn softmaxGroup(keys: u32) u32 {
    return 32 * (((keys + 3) / 4 + 31) / 32);
}

const GemmParams = gpu.GemmParams;

fn scoreBlocks(ws: *metal.Workspace, p: Pipelines, iq: metal.Buffer, keys: metal.Buffer, scores: metal.Buffer, n: u32, input_row: u32, count: u32) !void {
    const tiles = (n + 31) / 32;
    const score_args = [_]metal.IndexedBuffer{
        .{ .index = 0, .buffer = iq, .offset = input_row * index_heads * index_dim * 2 },
        .{ .index = 1, .buffer = keys },
        .{ .index = 2, .buffer = scores },
        .{ .index = 3, .buffer = try ws.u32buf(n) },
    };
    if (p.native) |native| {
        const bindings = score_args ++ [_]metal.IndexedBuffer{.{ .index = 4, .buffer = try ws.u32buf(count) }};
        const wide = count >= 16;
        const queries: u32 = if (wide) 16 else 4;
        const kernel = if (wide) native.prefill_scores else native.scores;
        try ws.cmd.dispatchThreadgroups3D(kernel, &bindings, .{ .x = tiles, .y = (count + queries - 1) / queries }, .{ .x = 32 });
    } else {
        try ws.cmd.dispatchThreadgroups3D(p.scores, &score_args, .{ .x = count * tiles }, .{ .x = 128 });
    }
}

fn rankBlocks(ws: *metal.Workspace, rank: metal.Pipeline, scores: metal.Buffer, picked: metal.Buffer, n: u32, pos: u32) !void {
    std.debug.assert(n >= index_budget / 4 and n == (pos + 1) / 4);
    try ws.cmd.dispatch1DWithThreadgroup(rank, &.{ scores, picked, try ws.u32buf(n), try ws.u32buf(pos) }, n * 32, 32);
}

fn selectBlocks(ws: *metal.Workspace, p: Pipelines, scores: metal.Buffer, picked: metal.Buffer, n: u32, pos: u32, first: u32, count: u32) !void {
    try ws.cmd.dispatchThreadgroups3D(p.select, &.{
        .{ .index = 0, .buffer = scores },
        .{ .index = 1, .buffer = picked, .offset = first * sparse_stride * 4 },
        .{ .index = 2, .buffer = try ws.u32buf(n) },
        .{ .index = 3, .buffer = try ws.u32buf(pos) },
    }, .{ .x = count }, .{ .x = 1024 });
}

// The untiled matrix reaches 2 GiB at 1M. Tile by query, keeping all
// blocks for each query so selection (including the tie break) is exact.
fn scoreBytes(rows: u32, blocks: u32) usize {
    return @min(@as(usize, rows) * blocks * @sizeOf(f32), 64 << 20);
}

fn pickBlocks(ws: *metal.Workspace, p: Pipelines, iq: metal.Buffer, keys: metal.Buffer, scores: metal.Buffer, picked: metal.Buffer, n: u32, pos: u32, rows: u32) !void {
    // Each query is independent. Reuse the score matrix after selection.
    const batch: u32 = @intCast(scores.length / (n * @sizeOf(f32)));
    if (batch == 0) return error.OutputBufferTooSmall;
    var first: u32 = 0;
    while (first < rows) : (first += batch) {
        const count = @min(rows - first, batch);
        try scoreBlocks(ws, p, iq, keys, scores, n, first, count);
        ws.barrier();
        try selectBlocks(ws, p, scores, picked, n, pos + first, first, count);
        ws.barrier();
    }
}

fn nativeGemm(ws: *metal.Workspace, native: Native, comptime qk: bool, a: metal.Buffer, b: metal.Buffer, d: metal.Buffer, rows: u32, keys: u32, kv_stride: u32) !void {
    const bindings = [_]metal.IndexedBuffer{
        .{ .index = 0, .buffer = a },
        .{ .index = 1, .buffer = b },
        .{ .index = 2, .buffer = d },
        .{ .index = 3, .buffer = try ws.u32buf(rows) },
        .{ .index = 4, .buffer = try ws.u32buf(keys) },
        .{ .index = 5, .buffer = try ws.u32buf(kv_stride) },
    };
    const wide = qk and rows < 16;
    const pipeline = if (wide) native.wide else if (qk) native.qk else native.pv;
    const cols = if (qk) keys else head_dim;
    try ws.cmd.dispatchThreadgroups3D(pipeline, &bindings, .{
        .x = if (wide) cols else (cols + 31) / 32,
        .y = if (wide) rows else (rows + 31) / 32,
        .z = heads,
    }, .{ .x = 32, .y = 1, .z = 1 });
}

/// MLX's steel AttnParams (steel/attn/params.h).
const AttnParams = extern struct {
    b: i32 = 1,
    h: i32 = heads,
    d: i32 = head_dim,
    ql: i32,
    kl: i32,
    gqa_factor: i32 = heads / kv_heads,
    scale: f32 = 1.0 / 16.0,
    nq: i32,
    nk: i32,
    nq_aligned: i32,
    nk_aligned: i32,
    ql_rem: i32,
    kl_rem: i32,
    ql_off: i32,
    q_strides: [3]i64,
    k_strides: [3]i64,
    v_strides: [3]i64,
    o_strides: [3]i64,
};

/// MLX's steel GEMM over the 16 query heads as batch [2 KV heads, 8]: A at
/// a + kv * a_strides[0] + g * a_strides[1]; B the KV head's cache rows,
/// shared by its 8 query heads; D at d + head * d_stride.
fn gemm(ws: *metal.Workspace, pipeline: metal.Pipeline, a: metal.Buffer, b: metal.Buffer, d: metal.Buffer, params: GemmParams, a_strides: [2]i64, b_stride: i64) !void {
    const bindings = [_]metal.IndexedBuffer{
        .{ .index = 0, .buffer = a },
        .{ .index = 1, .buffer = b },
        .{ .index = 3, .buffer = d },
        .{ .index = 4, .buffer = try ws.valueBuf(GemmParams, params) },
        .{ .index = 6, .buffer = try ws.valueBuf([2]i32, .{ kv_heads, heads / kv_heads }) },
        .{ .index = 7, .buffer = try ws.valueBuf([4]i64, .{ a_strides[0], a_strides[1], b_stride, 0 }) },
    };
    try ws.cmd.dispatchThreadgroups3D(pipeline, &bindings, .{
        .x = @intCast(params.tiles_n),
        .y = @intCast(params.tiles_m),
        .z = heads,
    }, .{ .x = 32, .y = 2, .z = 2 });
}

/// y[rows, 2048] = attention(x[rows, 2048]) for the tokens at positions
/// pos.., which the caches hold `pos` tokens before, as one mlx-lm call
/// over `rows` tokens does. Writes those rows of every cache.
/// Refuses, as encodeRows does, `rows` rows after `pos` cached tokens whose
/// routes are not ported.
pub fn checkRows(p: Pipelines, sa: *const weights.SparseAttention, pos: u32, rows: u32) !void {
    if (rows == 1) {
        if (route(p, pos) == null) return error.AttentionRouteNotPorted;
        return;
    }
    if (rowsRoute(p, pos, rows) == null) return error.AttentionRouteNotPorted;
    for ([_]weights.Q4{ sa.q_proj, sa.k_proj, sa.v_proj, sa.index_qk_proj, sa.o_proj }) |q| try linear.checkRows(p.linear, q, rows);
}

/// Pooled keys are only live until this group's completed blocks have
/// been packed. Keep a wrapping group contiguous for RMSNorm and RoPE.
fn pooledStart(pos: u32, rows: u32) u32 {
    const start = pos % index_window;
    return if (start + rows > index_window) 0 else start;
}

fn finishBlocks(ws: *metal.Workspace, p: Pipelines, cache: Cache, pos: u32, rows: u32) !void {
    const start = pooledStart(pos, rows);
    try ropeRows(ws, p, cache.index_values, @as(i32, @intCast(pos)) - 3, index_dim, start * index_dim, rows, 1);
    const first = pos / 4;
    const count = (pos + rows) / 4 - first;
    if (count == 0) return;
    ws.barrier();
    try copyRows(ws, p, cache.index_values, cache.blocks, index_dim, count, (start + 3 - pos % 4) * index_dim, 4 * index_dim, index_dim, first * index_dim);
}

/// The final prefill layer also needs the completed block keys.
pub fn encodeCacheRows(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, cache: Cache, pos: u32, rows: u32, x: metal.Buffer) !void {
    return encodeSegments(ws, p, sa, &.{.{ .cache = cache, .pos = pos }}, &.{}, rows, x, null);
}

pub fn encodeRows(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, cache: Cache, pos: u32, rows: u32, x: metal.Buffer, y: metal.Buffer) !void {
    if (rows == 1) return encode(ws, p, sa, cache, pos, x, y);
    return encodeSegments(ws, p, sa, &.{.{ .cache = cache, .pos = pos }}, &.{}, rows, x, y);
}

const Projections = struct {
    qg: ?metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    iqk: metal.Buffer,
};

/// Merge only projections that agree on the original MLX kernel and
/// split-K count. Each segment attends separately in the original order.
/// In particular a suffix sees the keys written by its own prefix.
pub fn encodeSegments(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, streams: []const Stream, parts: []const linear.Segment, rows: u32, x: metal.Buffer, y: ?metal.Buffer) !void {
    if (streams.len != @max(1, parts.len)) return error.InvalidBatch;
    if (sa.q_proj.out_dim != heads * head_dim * 2 or sa.k_proj.out_dim != kv_heads * head_dim or
        sa.index_qk_proj.out_dim != (index_heads + 1) * index_dim or sa.o_proj.in_dim != heads * head_dim)
        return error.InvalidAttention;
    const qg = if (y != null) try ws.scratch(rows * heads * head_dim * 4) else null;
    const projections: Projections = .{
        .qg = qg,
        .k = try ws.scratch(rows * kv_heads * head_dim * 2),
        .v = try ws.scratch(rows * kv_heads * head_dim * 2),
        .iqk = try ws.scratch(rows * (index_heads + 1) * index_dim * 2),
    };
    if (qg) |q| try linear.encodeSegments(ws, p.linear, sa.q_proj, x, rows, q, parts);
    try linear.encodeSegments(ws, p.linear, sa.k_proj, x, rows, projections.k, parts);
    try linear.encodeSegments(ws, p.linear, sa.v_proj, x, rows, projections.v, parts);
    try linear.encodeSegments(ws, p.linear, sa.index_qk_proj, x, rows, projections.iqk, parts);
    ws.barrier();
    const combined = if (streams.len > 1 and y != null) try ws.scratch(rows * heads * head_dim * 2) else null;
    var gated: metal.Buffer = undefined;
    var start: u32 = 0;
    for (streams, 0..) |stream, j| {
        const part: linear.Segment = if (parts.len == 0) .whole(rows) else parts[j];
        if (y != null) {
            gated = try attendSegment(ws, p, sa, stream.cache, stream.pos, part, projections, start, combined);
        } else {
            try prepareRows(ws, p, sa, stream.cache, stream.pos, part.rows, projections, start, null);
            ws.barrier();
            try finishBlocks(ws, p, stream.cache, stream.pos, part.rows);
            ws.barrier();
        }
        start += part.rows;
    }
    if (y) |out| try linear.encodeSegments(ws, p.linear, sa.o_proj, gated, rows, out, parts);
}

/// Prepare one stream's rotated keys and optional queries. Offsets into
/// the projections are relative to the group, offsets into KV are local.
fn prepareRows(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, cache: Cache, pos: u32, rows: u32, proj: Projections, offset: u32, queries: ?metal.Buffer) !void {
    if (pos + rows > cache.capacity) return error.ContextFull;
    if (!cache.fits() or rows > index_window - 3) return error.InputBufferTooSmall;

    const kv_stride = cache.capacity * head_dim;
    const k = proj.k;
    const v = proj.v;
    const iqk = proj.iqk;
    const pooled = try ws.scratch(rows * index_dim * 2);
    const kv_base = offset * kv_heads * head_dim;
    const index_base = offset * (index_heads + 1) * index_dim;
    if (queries) |b| try rmsRows(ws, p, proj.qg.?, sa.q_norm, b, head_dim, rows * heads, 2 * head_dim, head_dim, 0, offset * heads * 2 * head_dim);
    for (0..kv_heads) |h| {
        // KV head h of each row into the cache rows pos.. of head h.
        const g: u32 = @intCast(h);
        try rmsRows(ws, p, k, sa.k_norm, cache.keys, head_dim, rows, kv_heads * head_dim, head_dim, g * kv_stride + pos * head_dim, kv_base + g * head_dim);
        try copyRows(ws, p, v, cache.values, head_dim, rows, kv_base + g * head_dim, kv_heads * head_dim, head_dim, g * kv_stride + pos * head_dim);
    }
    const start = pos % index_window;
    const n = @min(rows, index_window - start);
    const stride = (index_heads + 1) * index_dim;
    try copyRows(ws, p, iqk, cache.index_keys, index_dim, n, index_base + index_heads * index_dim, stride, index_dim, start * index_dim);
    if (n < rows) try copyRows(ws, p, iqk, cache.index_keys, index_dim, rows - n, index_base + n * stride + index_heads * index_dim, stride, index_dim, 0);
    ws.barrier();
    if (queries) |b| try ropeRows(ws, p, b, @intCast(pos), head_dim, 0, rows * heads, heads);
    for (0..kv_heads) |g| try ropeRows(ws, p, cache.keys, @intCast(pos), head_dim, @as(u32, @intCast(g)) * kv_stride + pos * head_dim, rows, 1);
    try ws.cmd.dispatch1D(p.pool, &.{ cache.index_keys, pooled, try ws.valueBuf(i32, @intCast(pos)), try ws.u32buf(rows) }, rows * index_dim);
    ws.barrier();
    // Block keys: the window ending at each row, roped at its first token.
    try rmsRows(ws, p, pooled, sa.index_k_norm, cache.index_values, index_dim, rows, index_dim, index_dim, pooledStart(pos, rows) * index_dim, 0);
}

fn attendSegment(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, cache: Cache, pos: u32, part: linear.Segment, proj: Projections, start: u32, combined: ?metal.Buffer) !metal.Buffer {
    const rows = part.rows;
    const kind = rowsRoute(p, pos, rows) orelse return error.AttentionRouteNotPorted;
    // Keep the complete softmax and V reduction widths when building a
    // reusable header. The uncomputed future rows are zero and masked.
    const keys = @max(pos + rows, part.original);
    if (keys > cache.capacity) return error.ContextFull;
    if (keys > pos + rows and kind != .unfused) return error.InvalidBatch;
    const kv_stride = cache.capacity * head_dim;
    const width = heads * head_dim;
    const qg = proj.qg.?;
    const q = try ws.scratch(rows * width * 2);
    try prepareRows(ws, p, sa, cache, pos, rows, proj, start, q);
    const iqk = proj.iqk;
    const attn = try ws.scratch(rows * width * 2);
    const gated = combined orelse if (kind == .vector) attn else q;
    switch (kind) {
        .sparse => {
            // MLX's indexer for every row, as decode's: the query normed
            // and roped at its position, block scores, top blocks (the
            // ones not complete before the row last), then attention over
            // the picked keys alone.
            const n_blocks = keys / 4;
            const iq = try ws.scratch(rows * index_heads * index_dim * 2);
            // The largest reusable MoE buffer holds 64 MiB for a full chunk.
            // Cap scores there so later chunks do not each retain a larger
            // matrix as the number of cached key blocks grows.
            const scores = try ws.scratch(scoreBytes(rows, n_blocks));
            const picked = try ws.scratch(rows * sparse_stride * 4);
            for (0..index_heads) |h| {
                const off: u32 = @intCast(h * index_dim);
                try rmsRows(ws, p, iqk, sa.index_q_norm, iq, index_dim, rows, (index_heads + 1) * index_dim, index_heads * index_dim, off, start * (index_heads + 1) * index_dim + off);
            }
            ws.barrier();
            try ropeRows(ws, p, iq, @intCast(pos), index_dim, 0, rows * index_heads, index_heads);
            try finishBlocks(ws, p, cache, pos, rows);
            ws.barrier();
            try pickBlocks(ws, p, iq, cache.blocks, scores, picked, n_blocks, pos, rows);
            const bindings = [_]metal.IndexedBuffer{
                .{ .index = 0, .buffer = q },
                .{ .index = 1, .buffer = cache.keys },
                .{ .index = 2, .buffer = cache.values },
                .{ .index = 3, .buffer = picked },
                .{ .index = 4, .buffer = try ws.f32buf(1.0 / 16.0) },
                .{ .index = 5, .buffer = try ws.u32buf(cache.capacity) },
                .{ .index = 6, .buffer = attn },
            };
            try ws.cmd.dispatchThreadgroups3D(p.sparse, &bindings, .{ .x = 1, .y = rows * (heads / 8), .z = 1 }, .{ .x = 256, .y = 1, .z = 1 });
        },
        .fused => {
            const bq: u32 = if (p.native != null) 64 else 32;
            const bk: u32 = if (p.native != null) 32 else 16;
            const aligned: usize = 2 * @as(usize, @intFromBool(rows % bq == 0)) + @intFromBool(keys % bk == 0);
            const pipeline = if (p.native) |n| n.fused[aligned] else p.fused;
            const kv: [3]i64 = .{ kv_heads * kv_stride, kv_stride, head_dim };
            const params: AttnParams = .{
                .ql = @intCast(rows),
                .kl = @intCast(keys),
                .nq = @intCast((rows + bq - 1) / bq),
                .nk = @intCast((keys + bk - 1) / bk),
                .nq_aligned = @intCast(rows / bq),
                .nk_aligned = @intCast(keys / bk),
                .ql_rem = @intCast(rows % bq),
                .kl_rem = @intCast(keys % bk),
                .ql_off = @intCast(keys - rows),
                .q_strides = .{ rows * width, head_dim, width },
                .k_strides = kv,
                .v_strides = kv,
                .o_strides = .{ rows * width, head_dim, width },
            };
            const bindings = [_]metal.IndexedBuffer{
                .{ .index = 0, .buffer = q },
                .{ .index = 1, .buffer = cache.keys },
                .{ .index = 2, .buffer = cache.values },
                .{ .index = 3, .buffer = attn },
                .{ .index = 4, .buffer = try ws.valueBuf(AttnParams, params) },
            };
            try ws.cmd.dispatchThreadgroups3D(pipeline, &bindings, .{ .x = @intCast(params.nq), .y = heads, .z = 1 }, .{ .x = 32, .y = 4, .z = 2 });
        },
        .vector => try gpu.dispatchRow(ws, p.sdpa, start, &.{
            q,                                      cache.keys,                           cache.values,             gated,
            try ws.valueBuf(i32, heads / kv_heads), try ws.valueBuf(i32, @intCast(keys)), try ws.u32buf(kv_stride), try ws.f32buf(1.0 / 16.0),
            qg,
        }, &.{ 0, 0, 0, width * 2, 0, 0, 0, 0, width * 4 }, rows * heads * 1024, 1024),
        .unfused => {
            // scores [16, rows, keys] = (q / 16) kᵀ; causal mask; softmax
            // over keys; attn [rows, 16, 256] = probs v.
            // `attn` holds q / 16 until probs v overwrites it.
            const qs = attn;
            const scores = try ws.scratch(heads * rows * keys * 2);
            try ws.cmd.dispatch1DWithThreadgroup(p.scale, &.{ q, qs, try ws.f32buf(1.0 / 16.0), try ws.u32buf(rows * width) }, rows * width, 256);
            ws.barrier();
            const tiles_m: i32 = @intCast((rows + 63) / 64);
            const m_aligned: usize = @intFromBool(rows % 64 == 0);
            if (p.native) |n| {
                try nativeGemm(ws, n, true, qs, cache.keys, scores, rows, keys, kv_stride);
            } else try gemm(ws, p.gemm_nt[m_aligned * 2 + @intFromBool(keys % 64 == 0)], qs, cache.keys, scores, .{
                .m = @intCast(rows),
                .n = @intCast(keys),
                .k = head_dim,
                .lda = width,
                .ldb = head_dim,
                .ldd = @intCast(keys),
                .tiles_n = @intCast((keys + 63) / 64),
                .tiles_m = tiles_m,
                .batch_stride_d = rows * keys,
                .k_iterations = head_dim / 16,
            }, .{ (heads / kv_heads) * head_dim, head_dim }, kv_stride);
            ws.barrier();
            try ws.cmd.dispatch1DWithThreadgroup(p.mask, &.{ scores, try ws.u32buf(keys), try ws.u32buf(rows), try ws.u32buf(heads * rows * keys), try ws.u32buf(pos) }, heads * rows * keys, 256);
            ws.barrier();
            const group = softmaxGroup(keys);
            try ws.cmd.dispatch1DWithThreadgroup(p.softmax, &.{ scores, scores, try ws.valueBuf(i32, @intCast(keys)) }, heads * rows * group, group);
            ws.barrier();
            if (p.native) |n| {
                try nativeGemm(ws, n, false, scores, cache.values, attn, rows, keys, kv_stride);
            } else try gemm(ws, p.gemm_nn[m_aligned * 2 + @intFromBool(keys % 16 == 0)], scores, cache.values, attn, .{
                .m = @intCast(rows),
                .n = head_dim,
                .k = @intCast(keys),
                .lda = @intCast(keys),
                .ldb = head_dim,
                .ldd = width,
                .tiles_n = head_dim / 64,
                .tiles_m = tiles_m,
                .batch_stride_d = head_dim,
                .k_iterations = @intCast(keys / 16),
            }, .{ (heads / kv_heads) * rows * keys, rows * keys }, kv_stride);
        },
    }
    // Vector SDPA includes its gate, but the index-key rotation still
    // depends on the normalization at the end of prepareRows.
    ws.barrier();
    if (kind != .vector) {
        try gpu.dispatchRow(ws, p.gate, start, &.{ attn, qg, gated, try ws.u32buf(rows * width) }, &.{ 0, width * 4, width * 2, 0 }, rows * width, 256);
    }
    if (kind != .sparse) try finishBlocks(ws, p, cache, pos, rows);
    ws.barrier();
    return gated;
}

test "decode attention takes MLX's route for each GPU class" {
    // Each row: architecture class, keys, and MLX's route: 0 for
    // sdpa_vector, else sdpa_vector_2pass's block count.
    const full: Limits = .{ .single = 1024, .first = 1024, .merge = 1024 };
    const cases = .{
        .{ 's', 1024, 1023, 0 },  .{ 's', 1024, 1024, 64 },  .{ 's', 1024, 1025, 128 },  .{ 's', 1024, 8192, 128 },
        .{ 'd', 1024, 1023, 0 },  .{ 'd', 1024, 1024, 128 }, .{ 'd', 1024, 16383, 128 }, .{ 'p', 1024, 4095, 0 },
        .{ 'p', 1024, 4096, 64 }, .{ '7', 1024, 2048, 0 },   .{ 0, 1024, 4095, 0 },
    };
    inline for (cases) |c| try std.testing.expectEqual(@as(?u32, c[3]), sdpaBlocks(c[0], full, c[2]));
    try std.testing.expectEqual(@as(?u32, null), sdpaBlocks('s', full, 8193));
    // Only the chosen route's pipelines must launch.
    const limited = .{
        .{ Limits{ .single = 1023, .first = 1024, .merge = 1024 }, 1023, null },             .{ Limits{ .single = 1023, .first = 1024, .merge = 1024 }, 1024, 64 },
        .{ Limits{ .single = 1024, .first = 255, .merge = 1024 }, 1024, null },              .{ Limits{ .single = 1024, .first = 255, .merge = 1024 }, 1023, 0 },
        .{ Limits{ .single = 1024, .first = 256, .merge = merge_threads - 1 }, 1024, null }, .{ Limits{ .single = 1024, .first = 256, .merge = 512 }, 1023, 0 },
        .{ Limits{ .single = 1024, .first = 256, .merge = merge_threads }, 1024, 64 },
    };
    inline for (limited) |c| try std.testing.expectEqual(@as(?u32, c[2]), sdpaBlocks('s', c[0], c[1]));
}

test "the indexer picks blocks as MLX sums and orders their scores" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var p = try Pipelines.init(&device, library);
    defer p.deinit();
    if (!p.index_ok) return error.SkipZigTest;
    // Other NAX families still refuse the indexer's unverified route.
    // Launchable limits, so only the NAX check can refuse.
    var nax = p;
    nax.family = gpu.Family.parse("applegpu_g17s");
    nax.limits = .{ .single = 1024, .first = 256, .merge = 1024 };
    nax.sparse_limits = nax.limits;
    try std.testing.expectEqual(@as(?u32, null), route(nax, index_budget));
    try std.testing.expect(route(nax, index_budget - 1) != null);

    // In the first batch head h's query is e_h, so its dot with a block key
    // is the key's dim h.
    // Blocks 0..510 score 2; 511 scores 1; 512 has dims 1, 2^-24, 2^-24,
    // which MLX's head sum (1 + 2^-24) + 2^-24 rounds to 1, a tie that 511
    // wins; any other order gives 512 the higher score. The rest score 0.
    // Padding after the packed table is NaN. A strided read would hit it.
    const n = 520;
    // Three queries fit the score buffer. The two remaining queries start
    // at a new key block and ignore head 0, making block 512 rank first.
    const queries = 5;
    const batch = 3;
    const pos = 2077;
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    const iq = try bufs.alloc(queries * index_heads * index_dim * 2);
    @memset(iq.slice(u16), 0);
    for (0..queries) |r| {
        const query = iq.slice(u16)[r * index_heads * index_dim ..];
        for (0..index_heads) |h| query[h * index_dim + h] = 0x3f80;
        if (r >= batch) query[0] = 0;
    }
    const keys = try bufs.alloc(n * 4 * index_dim * 2);
    @memset(keys.slice(u16)[0 .. n * 4 * index_dim], 0x7fc0);
    for (0..n) |b| {
        const row = keys.slice(u16)[b * index_dim ..][0..index_dim];
        @memset(row, 0);
        if (b < 511) row[0] = 0x4000 else if (b == 511) row[0] = 0x3f80 else if (b == 512) {
            row[0] = 0x3f80;
            row[1] = 0x3380; // 2^-24
            row[2] = 0x3380;
        }
    }
    const scores = try bufs.alloc(batch * n * 4);
    const rows = try bufs.alloc(queries * sparse_stride * 4);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
    try pickBlocks(&ws, p, iq, keys, scores, rows, n, pos, queries);
    try ws.commitAndWait();

    for (0..queries) |r| {
        var expected: [sparse_keys]u32 = undefined;
        for (expected[0..index_budget], 0..) |*id, i| {
            // The first batch picks blocks 0..511. The second picks block
            // 512 followed by blocks 0..510 in increasing order.
            id.* = @intCast(if (r < batch) i else if (i < 4) index_budget + i else i - 4);
        }
        const last = pos + r;
        const own = (last + 1) / 4 * 4;
        for (expected[index_budget..], 0..) |*id, j| id.* = if (own + j <= last) @intCast(own + j) else ~@as(u32, 0);
        try std.testing.expectEqualSlices(u32, &expected, rows.slice(u32)[r * sparse_stride ..][0..sparse_keys]);
    }
}

test "prefill index scores match the four-query tile on partial rows and columns" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    if (!gpu.Family.of(&device).m5Ultra()) return error.SkipZigTest;
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var p = try Pipelines.init(&device, library);
    defer p.deinit();
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 92 };
    const first = 3;
    const q = try bufs.bf16(&rng, (first + 33) * index_heads * index_dim, 125, 4, null);
    const keys = try bufs.bf16(&rng, 16385 * index_dim, 125, 4, null);
    // Identical keys straddling two tiles must still tie exactly.
    @memcpy(keys.slice(u16)[32 * index_dim ..][0..index_dim], keys.slice(u16)[31 * index_dim ..][0..index_dim]);
    const ref = try bufs.alloc(33 * 16385 * 4);
    const actual = try bufs.alloc(33 * 16385 * 4);
    for ([_][2]u32{ .{ 16, 512 }, .{ 17, 513 }, .{ 31, 1023 }, .{ 32, 2048 }, .{ 33, 16385 } }) |shape| {
        const rows, const blocks = shape;
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try scoreBlocks(&ws, p, q, keys, actual, blocks, first, rows);
        try ws.cmd.dispatchThreadgroups3D(p.native.?.scores, &.{
            .{ .index = 0, .buffer = q, .offset = first * index_heads * index_dim * 2 },
            .{ .index = 1, .buffer = keys },
            .{ .index = 2, .buffer = ref },
            .{ .index = 3, .buffer = try ws.u32buf(blocks) },
            .{ .index = 4, .buffer = try ws.u32buf(rows) },
        }, .{ .x = (blocks + 31) / 32, .y = (rows + 3) / 4 }, .{ .x = 32 });
        try ws.commitAndWait();
        const scores = actual.slice(u32)[0 .. rows * blocks];
        try std.testing.expectEqualSlices(u32, ref.slice(u32)[0 .. rows * blocks], scores);
        for (0..rows) |i| try std.testing.expectEqual(scores[i * blocks + 31], scores[i * blocks + 32]);
    }
}

test "sparse top-k preserves increasing block order across radix and tie boundaries" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var select = try device.createPipeline(library, "qwen4_index_select");
    defer select.destroy();
    var rank = try device.createPipeline(library, "qwen4_index_rank");
    defer rank.destroy();
    if (select.maxThreads() < 1024) return error.SkipZigTest;
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    const order = struct {
        fn better(scores: []const f32, a: u32, b: u32) bool {
            return scores[a] > scores[b] or (scores[a] == scores[b] and a < b);
        }
    }.better;
    for ([_]u32{ 513, 514, 1023, 1024, 1025, 2048, 2049, 4097, 8192, 65537, inv.max_context_tokens / 4 }) |n| {
        // An all-zero cutoff, ties across SIMD groups, a unique cutoff
        // and an overflowing set of candidates for the long selector.
        const queries = 4;
        const pos = n * 4 - queries;
        var scores = try device.createSharedBuffer(queries * n * 4);
        defer scores.destroy();
        var picked = try device.createSharedBuffer(queries * sparse_stride * 4);
        defer picked.destroy();
        for (0..n) |i| {
            scores.slice(f32)[i] = 0;
            scores.slice(f32)[n + i] = @floatFromInt((i * 71) % 13);
            scores.slice(f32)[2 * n + i] = @floatFromInt((i * 53) % n);
            // Concentrate the best blocks in 128 of the 1024 stripes.
            const lane = (i + 1024 - (i / 1024 * 391) % 1024) % 1024;
            scores.slice(f32)[3 * n + i] = if (lane < 128) 2 else 1;
        }
        // The last block is still incomplete for the second query.
        scores.slice(f32)[2 * n - 1] = 9999;
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try ws.cmd.dispatch1DWithThreadgroup(select, &.{ scores, picked, try ws.u32buf(n), try ws.u32buf(pos) }, queries * 1024, 1024);
        try ws.commitAndWait();
        for (0..queries) |r| {
            const complete = (pos + r + 1) / 4;
            const indices = try std.testing.allocator.alloc(u32, complete);
            defer std.testing.allocator.free(indices);
            for (indices, 0..) |*idx, i| idx.* = @intCast(i);
            std.mem.sort(u32, indices, scores.slice(f32)[r * n ..][0..n], order);
            const result = picked.slice(u32)[r * sparse_stride ..][0..sparse_stride];
            if (complete <= 2048) {
                // A decode scores just the complete blocks of this query.
                // Check ties (including signed zeros), padding and the
                // current partial block against the multi-query selector.
                var one = try device.createSharedBuffer(complete * 4);
                defer one.destroy();
                @memcpy(one.slice(f32), scores.slice(f32)[r * n ..][0..complete]);
                if (r == 0) one.slice(f32)[0] = -0.0;
                var ranked = try device.createSharedBuffer(sparse_stride * 4);
                defer ranked.destroy();
                var single = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
                try rankBlocks(&single, rank, one, ranked, @intCast(complete), @intCast(pos + r));
                try single.commitAndWait();
                try std.testing.expectEqualSlices(u32, result, ranked.slice(u32));
            }
            for (0..index_budget) |j| {
                try std.testing.expectEqual(indices[j / 4] * 4 + j % 4, result[j]);
            }
            for (index_budget..sparse_stride) |j| {
                const token = complete * 4 + j - index_budget;
                const expected: u32 = if (token <= pos + r) @intCast(token) else ~@as(u32, 0);
                try std.testing.expectEqual(expected, result[j]);
            }
        }
    }
}

test "full attention decode matches mlx-lm bit for bit over three tokens" {
    // Natively on air64_v27: sdpa_vector at 2046-2048 keys. Row 2047
    // completes the last block key at 2048 keys.
    try expectGolden('7', 2045, 2048, @embedFile("testdata/attention-mlx.bin"));
}

test "decode attention matches mlx-lm's two-pass route on Max and Ultra GPUs" {
    // 1023, 1024 and 1025 keys: sdpa_vector, then 64 blocks on 's' (128 on
    // 'd'), then 128 blocks.
    try expectGolden('s', 1022, 2048, @embedFile("testdata/attention-mlx-s.bin"));
    try expectGolden('d', 1022, 2048, @embedFile("testdata/attention-mlx-d.bin"));
}

test "sparse attention decode matches mlx-lm past the indexer budget" {
    // 2080-2082 keys, so 520 complete blocks of which 512 are read. Scores
    // of 0 (every head's dot negative) tie at the cutoff, so tie order
    // counts. The own block holds 0, 1, then 2 keys. sdpa_vector natively;
    // 128 blocks of sdpa_vector_2pass on 's' (as on 'd').
    try expectGolden('7', 2079, 2084, @embedFile("testdata/attention-mlx-sparse.bin"));
    try expectGolden('s', 2079, 2084, @embedFile("testdata/attention-mlx-sparse-s.bin"));
}

test "attention over several rows takes MLX's route" {
    const full: Limits = .{ .single = 1024, .first = 1024, .merge = 1024 };
    const v27: Pipelines = blk: {
        var p: Pipelines = undefined;
        p.class = '7';
        p.limits = full;
        p.softmax_limit = 1024;
        p.fused_ok = true;
        p.index_ok = true;
        p.sparse_ok = true;
        p.family = gpu.Family.parse("air64_v27");
        break :blk p;
    };
    // Each row: cached tokens, rows, and MLX's route.
    const cases = .{
        .{ 0, 2, .vector },    .{ 0, 4, .vector },    .{ 1020, 4, .vector },    .{ 0, 5, .unfused },  .{ 119, 8, .unfused },
        .{ 120, 8, null },     .{ 0, 9, .unfused },   .{ 0, 2047, .unfused },   .{ 0, 2048, .fused }, .{ 1, 2048, .sparse },
        .{ 2046, 2, .vector }, .{ 2047, 2, .sparse }, .{ 2048, 2048, .sparse },
    };
    inline for (cases) |c| try std.testing.expectEqual(@as(?RowsRoute, c[2]), rowsRoute(v27, c[0], c[1]));
    // Past 4096 blocks, more than 16 rows score in chunks. The last chunk's
    // block count: 1 takes gemv, 2-128 split-K up to 32 rows; 0 and 129 the
    // GEMM ported. 16 rows score all blocks at once.
    const chunked = .{
        .{ 16367, 17, .sparse }, .{ 16371, 17, null }, .{ 16375, 17, null },    .{ 16879, 17, null },  .{ 16883, 17, .sparse },
        .{ 16860, 32, null },    .{ 16355, 33, null }, .{ 16359, 33, .sparse }, .{ 16260, 128, null }, .{ 16264, 128, .sparse },
        .{ 16388, 16, .sparse },
    };
    inline for (chunked) |c| try std.testing.expectEqual(@as(?RowsRoute, c[2]), rowsRoute(v27, c[0], c[1]));
    var p = v27;
    // Max and Ultra take sdpa_vector_2pass from 1024 keys.
    p.class = 's';
    p.family = gpu.Family.parse("applegpu_g14s");
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 1020, 4));
    try std.testing.expectEqual(@as(?RowsRoute, .unfused), rowsRoute(p, 0, 9));
    // gemv_wide takes q kᵀ below 16 rows from generation 15.
    p.family = gpu.Family.parse("applegpu_g15s");
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 0, 15));
    try std.testing.expectEqual(@as(?RowsRoute, .unfused), rowsRoute(p, 0, 16));
    // Other GEMM tiles on 'g', 'p' and 'd'; NAX GEMMs.
    p.class = 'g';
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 0, 16));
    try std.testing.expectEqual(@as(?RowsRoute, .vector), rowsRoute(p, 0, 4));
    // The fused kernel's tiles change only on 'd'.
    try std.testing.expectEqual(@as(?RowsRoute, .fused), rowsRoute(p, 0, 2048));
    p.class = 'd';
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 0, 2048));
    // Past the budget every class takes the sparse kernel.
    try std.testing.expectEqual(@as(?RowsRoute, .sparse), rowsRoute(p, 2047, 2));
    p.sparse_ok = false;
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 2047, 2));
    p.sparse_ok = true;
    p.class = 's';
    p.family = gpu.Family.parse("applegpu_g17s");
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 0, 16));
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 2047, 2));
    p.class = 'd';
    p.family = gpu.Family.parse("applegpu_g17d");
    try std.testing.expectEqual(@as(?RowsRoute, .vector), rowsRoute(p, 0, 4));
    try std.testing.expectEqual(@as(?RowsRoute, .unfused), rowsRoute(p, 0, 5));
    try std.testing.expectEqual(@as(?RowsRoute, .unfused), rowsRoute(p, 0, 511));
    try std.testing.expectEqual(@as(?RowsRoute, .fused), rowsRoute(p, 0, 512));
    try std.testing.expectEqual(@as(?RowsRoute, .fused), rowsRoute(p, 0, 2048));
    try std.testing.expectEqual(@as(?RowsRoute, .sparse), rowsRoute(p, 2048, 2048));
    try std.testing.expectEqual(@as(?RowsRoute, .sparse), rowsRoute(p, 16384, 17));
    // Any final chunk at a server prefill boundary must be supported. A
    // one-token tail goes through decode, as does the last prompt token.
    p.sparse_limits = full;
    var pos: u32 = 0;
    while (pos < inv.max_context_tokens) : (pos += 2048) {
        try std.testing.expect(route(p, pos) != null);
        var rows: u32 = 2;
        while (rows <= 2048) : (rows += 1) {
            try std.testing.expect(rowsRoute(p, pos, rows) != null);
            try std.testing.expect(route(p, pos + rows - 1) != null);
        }
    }
    p.fused_ok = false;
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 0, 512));
    p.class = 's';
    p.family = gpu.Family.parse("air64_v27");
    p.limits.single = 1023;
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 0, 4));
    // The softmax threadgroup for 1025 keys is 288 threads.
    p.softmax_limit = 256;
    try std.testing.expectEqual(@as(?RowsRoute, .unfused), rowsRoute(p, 1008, 16));
    try std.testing.expectEqual(@as(?RowsRoute, null), rowsRoute(p, 1009, 16));
}

test "attention over several rows matches mlx-lm bit for bit" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    // Native digests from MLX 0.32.5 on applegpu_g17d and air64_v27.
    const f = gpu.Family.of(&device);
    if (!f.m5Ultra() and (f.gen != 2 or f.class != '7')) return error.SkipZigTest;
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var p = try Pipelines.init(&device, library);
    defer p.deinit();
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();

    // The draw order and digests match testdata/attention_rows_golden.py.
    const cases = if (f.m5Ultra()) [_]struct { u32, u32, u32, *const [64]u8 }{
        .{ 0, 2, 256, "15028d739f77bcaac07e369f14d6418c900f34e82f151adf712d8eefe7a770cb" },
        .{ 0, 4, 256, "7c97a939334a4d65db5fa0e3fe0f0cd94f473b76b1756116e89a78f3899b326a" },
        .{ 0, 5, 256, "6d09b5bfa36a49f5821630f7f9a1de011003ada12c4fa3e45a7743d9879e7985" },
        .{ 0, 14, 256, "b74bc525be94b379c0f5c9920828156004e534c0f407c87847ebda664e9754b7" },
        .{ 0, 20, 256, "c873c78ca44127ecc2b70c5228543524012d2c9423e3b1647a532984f6f3aace" },
        .{ 0, 64, 256, "b927b79453cb7b94b00e678d848be89502fe93a5db2c724d09ee1664d8fa7f8a" },
        .{ 0, 65, 256, "a6e6b2b46a0c8ceac1638924f93d07a60606e9d10a39fbee99aff16f44376434" },
        .{ 0, 128, 256, "378afd7c59fc6c6e0964a3a5282016c546be87659e4c1d390783e9c319977cca" },
        .{ 50, 3, 256, "59ba7beee4a335045065c36f4a246f54c6e44ae0753dc75c2b78df13ee3009ba" },
        .{ 100, 20, 256, "52358e69a959bb2f28cbe7afa986fb41e2cfdd7012a89685676d9af80a85812e" },
        .{ 120, 9, 256, "a1966155e6bacd3bcddf5a278d617340fca02279262cb240ebbaea5829aa98e4" },
        .{ 0, 2047, 256, "c2c2cf6853938c122f48f95f45a716a619f39eedca88056208de1214ec910a5c" },
        .{ 0, 2048, 256, "f4e1bbf5f0a96cc42ced0dca1f5a531131884a805adb4b4d8d00832f50ff2b1e" },
        .{ 2047, 2, 2304, "57449f4074250752b4633f4a381e29fa871b5c8494eec3bdce8b54e643195d40" },
        .{ 2040, 20, 2304, "57e02820c58c6e5f3685a226f8da99713bda6121927956efff1eed5b17a61411" },
        .{ 3000, 64, 3328, "ccd97d251bc29fea7a7067148a1d4db2f67a65518ce5d75993cd2a030db0970e" },
        .{ 2048, 2048, 4096, "da842f91dab49525bf5d50d0da564ad9c2cd05ba8efe978eb3ba1b83ef2f744e" },
        .{ 4093, 16, 4352, "9f2e65b2a46b3fc03280062665fa98acc82cdd4d0c54d1f270d3e22965328f57" },
        .{ 4095, 2048, 6144, "b3339187f517b5ba00728db1c4aa3e94529edee3f253294a91a489241aa898fc" },
    } else [_]struct { u32, u32, u32, *const [64]u8 }{
        .{ 0, 2, 256, "341b5e243dbefb4e9b4971530a7ae2fdd21450c74e531d8e862c28594531cabe" },
        .{ 0, 4, 256, "75e7b20583a7fc29f02a0c163541461273268d4760d82ce8c1b486ddb7f117f5" },
        .{ 0, 5, 256, "a4615dfb3c29c614c248dbb6d622dba2d3a3db644cf75357454e8093a93685cb" },
        .{ 0, 14, 256, "ef55625022310db24fabe2572d321076f3300aac944c24362c968a4731b9983b" },
        .{ 0, 20, 256, "117559b7164c3bdee89f3d714d2704eba0b7f27d1db932e418f21bd00af91764" },
        .{ 0, 64, 256, "56260671e036bd236764f35644844dbde62bf168a3b435ef3e7c9cc9dca671c1" },
        .{ 0, 65, 256, "56d442abfb43f8843567814558b4a20c75b0c5bd2f9100cfbdf1a76466632c68" },
        .{ 0, 128, 256, "1ecc1c90463be150c88e33053922dce7b402ea12d1b4f4cfe983afc6e159b0ff" },
        .{ 50, 3, 256, "b649df671f768eecdb33f780bb8ebafc7136d4690cd4e2e8fd26d609c46db944" },
        .{ 100, 20, 256, "9f10604ba8931aeabe39be52dc024c8b3c3923941832e38dee92f2bce970cb28" },
        .{ 120, 9, 256, "84daba932396aba7efa16d930a1cb7d0c2673260f53344f2d56770ec0536067a" },
        .{ 0, 2047, 256, "ab2e57258ca5376081c58911f8923eb924c8bb21f938f5b2660502f476b19614" },
        .{ 0, 2048, 256, "f8289162eadf0fb9e0467997a2e1e7dd099cc907705962537f72f01d4ff5c706" },
        .{ 2047, 2, 2304, "d09f3e5dfefc043dd6b0d978ddb19fd9cb064b534eeb5ff91db1d1f36efc631c" },
        .{ 2040, 20, 2304, "aa867fb48a2c3453d8c7a50578382cc4d577d0977b4c3f4fa6f05140fcf7efa2" },
        .{ 3000, 64, 3328, "5d838a4a37e466077a17fbca818e2ef26b941b4a6c36791b5598dc625e0cf5ee" },
        .{ 2048, 2048, 4096, "09ab9e231bc25cc0a7c2bedb3dc6285831432ca884f4f6f4d458ac09396a057e" },
        .{ 4093, 16, 4352, "f0efd8d39ebb7ef77e7232add33688aedfab00df693f34aa93f9a5c8532beb58" },
        .{ 4095, 2048, 6144, "e70d52a975dc6b9f0bdf340683ffe9d5d32e6b619e0e79181af9d5befa8cae7d" },
    };
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x515341 };
    const sa = try drawLayer(&bufs, &rng);
    const y = try bufs.alloc(2048 * hidden * 2);
    for (cases) |c| {
        const prefix, const rows, const capacity, const want = c;
        const fresh = @max(capacity, rows);
        var case_bufs: inputs.Buffers = .{ .device = &device };
        defer case_bufs.deinit();
        const x = try case_bufs.bf16(&rng, rows * hidden, 125, 4, null);
        const cache: Cache = if (prefix > 0) .{
            .keys = try case_bufs.bf16(&rng, kv_heads * capacity * head_dim, 125, 4, null),
            .values = try case_bufs.bf16(&rng, kv_heads * capacity * head_dim, 125, 4, null),
            .index_keys = try case_bufs.bf16(&rng, capacity * index_dim, 105, 40, null),
            .index_values = try case_bufs.bf16(&rng, capacity * index_dim, 125, 4, null),
            .blocks = try case_bufs.alloc(blockBytes(capacity)),
            .capacity = capacity,
        } else .{
            .keys = try case_bufs.alloc(kv_heads * fresh * head_dim * 2),
            .values = try case_bufs.alloc(kv_heads * fresh * head_dim * 2),
            .index_keys = try case_bufs.alloc(fresh * index_dim * 2),
            .index_values = try case_bufs.alloc(fresh * index_dim * 2),
            .blocks = try case_bufs.alloc(blockBytes(fresh)),
            .capacity = fresh,
        };
        try checkBlockTable(cache, 0, prefix, true);
        // Start both routes from the same prefix and independent buffers.
        var last = cache;
        inline for (.{ "keys", "values", "index_keys", "index_values", "blocks" }) |field| {
            const src = @field(cache, field);
            @field(last, field) = try case_bufs.alloc(src.length);
            @memcpy(@field(last, field).slice(u8), src.slice(u8));
        }
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeRows(&ws, p, &sa, cache, prefix, rows, x, y);
        try ws.commitAndWait();
        var cache_ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeCacheRows(&cache_ws, p, &sa, last, prefix, rows, x);
        try cache_ws.commitAndWait();
        try checkBlockTable(cache, prefix, rows, false);
        inline for (.{ "keys", "values", "index_keys", "index_values", "blocks" }) |field| {
            try std.testing.expectEqualSlices(u8, @field(cache, field).slice(u8), @field(last, field).slice(u8));
        }

        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(y.slice(u8)[0 .. rows * hidden * 2]);
        for ([_]metal.Buffer{ cache.keys, cache.values }) |b| {
            for (0..kv_heads) |kv| h.update(b.slice(u8)[(kv * cache.capacity + prefix) * head_dim * 2 ..][0 .. rows * head_dim * 2]);
        }
        // MLX returns logical row order. Only the raw keys split across
        // the ring end. A wrapping group pools contiguously from zero.
        const start = prefix % index_window;
        const n = @min(rows, index_window - start);
        h.update(cache.index_keys.slice(u8)[start * index_row ..][0 .. n * index_row]);
        h.update(cache.index_keys.slice(u8)[0 .. (rows - n) * index_row]);
        h.update(cache.index_values.slice(u8)[pooledStart(prefix, rows) * index_row ..][0 .. rows * index_row]);
        const digest = std.fmt.bytesToHex(h.finalResult(), .lower);
        std.testing.expectEqualStrings(want, &digest) catch |err| {
            std.debug.print("{d} rows after {d} differ from mlx-lm\n", .{ rows, prefix });
            return err;
        };
    }
}

/// Decodes three tokens at `prefix`.. as a GPU of `class` would and compares
/// them with `golden` (see testdata/attention_golden.py).
fn expectGolden(class: u8, prefix: u32, capacity: u32, golden: []const u8) !void {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var p = try Pipelines.init(&device, library);
    defer p.deinit();
    p.class = class;

    // The draw order matches testdata/attention_golden.py.
    const steps = 3;
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x515341 };
    const xs = try bufs.bf16(&rng, steps * hidden, 125, 4, null);
    const sa = try drawLayer(&bufs, &rng);
    const cache: Cache = .{
        .keys = try bufs.bf16(&rng, kv_heads * capacity * head_dim, 125, 4, null),
        .values = try bufs.bf16(&rng, kv_heads * capacity * head_dim, 125, 4, null),
        // Raw keys over 40 binades: the f32 sum of a block's 4 rounds, so
        // its order counts.
        .index_keys = try bufs.bf16(&rng, capacity * index_dim, 105, 40, null),
        .index_values = try bufs.bf16(&rng, capacity * index_dim, 125, 4, null),
        .blocks = try bufs.alloc(blockBytes(capacity)),
        .capacity = capacity,
    };
    @memset(cache.blocks.slice(u8), 0xa5);
    try checkBlockTable(cache, 0, prefix, true);
    // Column 100 of the three raw keys before the prefix cancels in f32:
    // only MLX's summation order keeps the 1 in the first pooled block.
    for ([_]u16{ 0x5380, 0xd380, 0x3f80 }, prefix - 3..) |v, t| cache.index_keys.slice(u16)[t * index_dim + 100] = v; // 2^40, -2^40, 1
    const x = try bufs.alloc(hidden * 2);
    const y = try bufs.alloc(hidden * 2);

    // y bf16 [3, 2048]; then the rows the three tokens wrote: keys and values
    // [2 heads, 3, 256], indexer raw keys and block keys [3, 128].
    const kv_rows = kv_heads * steps * head_dim * 2;
    const idx_rows = steps * index_dim * 2;
    try std.testing.expectEqual(steps * hidden * 2 + 2 * kv_rows + 2 * idx_rows, golden.len);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    // MLX takes a route that is not ported when the chosen route's pipelines
    // cannot launch; encode refuses before it writes anything.
    var limited = p;
    limited.limits = .{ .single = 1023, .first = 255, .merge = merge_threads - 1 };
    limited.sparse_limits = limited.limits;
    {
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        defer ws.abort();
        try std.testing.expectError(error.AttentionRouteNotPorted, encode(&ws, limited, &sa, cache, prefix, x, y));
    }
    for (0..steps) |t| if (route(p, prefix + @as(u32, @intCast(t))) == null) return error.SkipZigTest;
    for (0..steps) |t| {
        @memcpy(x.slice(u16)[0..hidden], xs.slice(u16)[t * hidden ..][0..hidden]);
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encode(&ws, p, &sa, cache, prefix + @as(u32, @intCast(t)), x, y);
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u8, golden[t * hidden * 2 ..][0 .. hidden * 2], std.mem.sliceAsBytes(y.slice(u16)[0..hidden]));
        // MLX includes every sliding window in the fixture. Decode
        // publishes only completed blocks, directly into the search table.
        const pos = prefix + t;
        const block = cache.blocks.slice(u8)[pos / 4 * index_row ..][0..index_row];
        if (pos % 4 == 3) {
            const pooled = golden[golden.len - idx_rows ..];
            try std.testing.expectEqualSlices(u8, pooled[t * index_row ..][0..index_row], block);
        } else try std.testing.expectEqualSlices(u8, &([_]u8{0xa5} ** index_row), block);
    }
    var g: []const u8 = golden[steps * hidden * 2 ..];
    for ([_]metal.Buffer{ cache.keys, cache.values }) |b| {
        for (0..kv_heads) |h| {
            const rows = b.slice(u16)[(h * capacity + prefix) * head_dim ..][0 .. steps * head_dim];
            try std.testing.expectEqualSlices(u8, g[0 .. steps * head_dim * 2], std.mem.sliceAsBytes(rows));
            g = g[steps * head_dim * 2 ..];
        }
    }
    try std.testing.expectEqualSlices(u8, g[0..idx_rows], cache.index_keys.slice(u8)[prefix * index_row ..][0..idx_rows]);
}

// Small independent MLX fixtures include every pooled window. Pack their
// prompt on the host and check each appended key against the original row.
fn checkBlockTable(cache: Cache, pos: usize, rows: usize, comptime seed: bool) !void {
    const start = pooledStart(@intCast(pos), @intCast(rows));
    for (pos / 4..(pos + rows) / 4) |b| {
        const block = cache.blocks.slice(u8)[b * index_row ..][0..index_row];
        const window = cache.index_values.slice(u8)[(start + 4 * b + 3 - pos) * index_row ..][0..index_row];
        if (seed) @memcpy(block, window) else try std.testing.expectEqualSlices(u8, window, block);
    }
}

/// The layer attention_golden.py and attention_rows_golden.py draw.
fn drawLayer(bufs: *inputs.Buffers, rng: *inputs.Stream) !weights.SparseAttention {
    var sa: weights.SparseAttention = undefined;
    sa.q_proj = try bufs.q4(rng, 1, heads * head_dim * 2, hidden);
    sa.k_proj = try bufs.q4(rng, 1, kv_heads * head_dim, hidden);
    sa.v_proj = try bufs.q4(rng, 1, kv_heads * head_dim, hidden);
    sa.o_proj = try bufs.q4(rng, 1, hidden, heads * head_dim);
    sa.index_qk_proj = try bufs.q4(rng, 1, (index_heads + 1) * index_dim, hidden);
    sa.q_norm = try bufs.bf16(rng, head_dim, 126, 2, false);
    sa.k_norm = try bufs.bf16(rng, head_dim, 126, 2, false);
    sa.index_q_norm = try bufs.bf16(rng, index_dim, 126, 2, false);
    sa.index_k_norm = try bufs.bf16(rng, index_dim, 126, 2, false);
    // Query head 0, KV head 0 and the indexer key take q4 scales and biases
    // scaled by 2^-12: their mean squares come near eps, so eps counts.
    for ([_]struct { q: weights.Q4, first: u32, rows: u32 }{
        .{ .q = sa.q_proj, .first = 0, .rows = head_dim },
        .{ .q = sa.k_proj, .first = 0, .rows = head_dim },
        .{ .q = sa.index_qk_proj, .first = index_heads * index_dim, .rows = index_dim },
    }) |s| {
        const groups = hidden / 64;
        for ([_]metal.Buffer{ s.q.scales, s.q.biases }) |b| {
            for (b.slice(u16)[s.first * groups ..][0 .. s.rows * groups]) |*v| v.* -= 12 << 7;
        }
    }
    return sa;
}
