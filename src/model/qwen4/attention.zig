//! Qwen4 full attention for one decode token (mlx-lm qwen4_exp Attention;
//! kernels in qwen4_attn.metal and qwen4_linear.metal). While the context
//! fits the 2048-token indexer budget every key is read. Past it, the indexer
//! scores each complete block of 4 keys, and attention reads the 512 best
//! blocks, then the query's own partial block, as MLX's decode does. MLX
//! scores the blocks with a NAX (TF32) GEMM on NAX GPUs (generation 17 and
//! up, 18 for 'p'), which rounds differently and picks other blocks; that
//! route is not ported, so sparse decode refuses there.
//!
//! Like MLX, attention runs single-pass sdpa_vector or, from 1024 keys on
//! GPUs whose architecture name ends in 's' or 'd' (Max, Ultra) and from
//! 4096 keys on the others, sdpa_vector_2pass, whose block count depends on
//! the GPU class. The two round differently. `encode` picks the route first,
//! then refuses, before it writes any cache, when that route's pipelines
//! cannot launch MLX's threadgroups.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const inputs = @import("test_inputs.zig");

const hidden = 2048;
const heads = 16;
const kv_heads = 2;
const head_dim = 256;
pub const index_dim = 128;
const index_heads = 4;
pub const index_budget = 2048;
/// The keys sparse attention reads: the picked blocks and the own block.
const sparse_keys = (index_budget / 4 + 1) * 4;
const eps: f32 = 1e-6;
const log2_theta: f32 = @floatCast(std.math.log2(@as(f64, 1e7)));

/// One layer's caches: keys and values BF16 [2, capacity, 256], the indexer's
/// raw keys and block keys BF16 [capacity, 128]. Row t holds position t.
pub const Cache = struct {
    keys: metal.Buffer,
    values: metal.Buffer,
    index_keys: metal.Buffer,
    index_values: metal.Buffer,
    capacity: u32,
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
    /// Whether MLX would score the blocks with its NAX GEMM.
    nax: bool,
    rms: metal.Pipeline,
    rope: metal.Pipeline,
    copy: metal.Pipeline,
    pool: metal.Pipeline,
    sdpa: metal.Pipeline,
    sdpa_blocks: metal.Pipeline,
    sdpa_merge: metal.Pipeline,
    sdpa_sparse: metal.Pipeline,
    sdpa_blocks_sparse: metal.Pipeline,
    scores: metal.Pipeline,
    select: metal.Pipeline,
    gate: metal.Pipeline,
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
        var arch_buf: [64]u8 = undefined;
        const arch = device.architecture(&arch_buf);
        return .{
            .class = if (arch.len > 0) arch[arch.len - 1] else 0,
            .limits = .{ .single = sdpa.maxThreads(), .first = sdpa_blocks.maxThreads(), .merge = sdpa_merge.maxThreads() },
            .sparse_limits = .{ .single = sdpa_sparse.maxThreads(), .first = sdpa_blocks_sparse.maxThreads(), .merge = sdpa_merge.maxThreads() },
            .index_ok = scores.maxThreads() >= 128 and select.maxThreads() >= 1024,
            .nax = usesNax(arch),
            .rms = rms,
            .rope = rope,
            .copy = copy,
            .pool = pool,
            .sdpa = sdpa,
            .sdpa_blocks = sdpa_blocks,
            .sdpa_merge = sdpa_merge,
            .sdpa_sparse = sdpa_sparse,
            .sdpa_blocks_sparse = sdpa_blocks_sparse,
            .scores = scores,
            .select = select,
            .gate = gate,
            .linear = try linear.Pipelines.init(device, library),
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.rms.destroy();
        self.rope.destroy();
        self.copy.destroy();
        self.pool.destroy();
        self.sdpa.destroy();
        self.sdpa_blocks.destroy();
        self.sdpa_merge.destroy();
        self.sdpa_sparse.destroy();
        self.sdpa_blocks_sparse.destroy();
        self.scores.destroy();
        self.select.destroy();
        self.gate.destroy();
        self.linear.deinit();
    }
};

pub const Limits = struct { single: usize, first: usize, merge: usize };

/// MLX's attention route (scaled_dot_product_attention.cpp) for one query
/// over `keys` keys with GQA 8: 0 for sdpa_vector, else sdpa_vector_2pass's
/// block count; null where MLX's route is not ported, including when the
/// chosen route's pipelines cannot launch its 1024-thread (single, merge)
/// or 256-thread (first pass) threadgroups.
fn sdpaBlocks(class: u8, limits: Limits, keys: u32) ?u32 {
    const blocks: u32 = switch (class) {
        's' => if (keys < 1024) 0 else if (keys == 1024) 64 else if (keys <= 8192) 128 else return null,
        'd' => if (keys < 1024) 0 else if (keys < 16384) 128 else return null,
        else => if (keys < 4096) 0 else 64,
    };
    const fits = if (blocks == 0) limits.single >= 1024 else limits.first >= 256 and limits.merge >= 1024;
    return if (fits) blocks else null;
}

/// MLX's is_nax_available by architecture name: generation (the two digits
/// before the class letter) 17 and up, 18 for 'p'. MLX also needs macOS
/// 26.2 and a NAX build; refusing without checking those only costs reach.
fn usesNax(arch: []const u8) bool {
    if (arch.len < 3) return false;
    const digit = struct {
        fn f(c: u8) u32 {
            return if (c >= '0' and c <= '9') c - '0' else 0;
        }
    }.f;
    const gen = digit(arch[arch.len - 3]) * 10 + digit(arch[arch.len - 2]);
    return gen >= @as(u32, if (arch[arch.len - 1] == 'p') 18 else 17);
}

/// sdpaBlocks for the token at `pos`: every key up to the budget, else the
/// sparse selection.
fn route(p: Pipelines, pos: u32) ?u32 {
    if (pos + 1 <= index_budget) return sdpaBlocks(p.class, p.limits, pos + 1);
    if (!p.index_ok or p.nax) return null;
    return sdpaBlocks(p.class, p.sparse_limits, sparse_keys);
}

/// Encodes sdpa_vector, or sdpa_vector_2pass's first pass, over `n` keys of
/// the caches: key i is row `rows[i]` (~0u: skipped) when `rows` is set,
/// else row i. Returns the first pass's partials, for the merge.
fn attend(ws: *metal.Workspace, p: Pipelines, blocks: u32, q: metal.Buffer, cache: Cache, n: u32, rows: ?metal.Buffer, attn: metal.Buffer) ![3]metal.Buffer {
    const common = [_]metal.Buffer{ try ws.valueBuf(i32, @intCast(n)), try ws.u32buf(cache.capacity * head_dim), try ws.f32buf(1.0 / 16.0), rows orelse q };
    const used = if (rows == null) common.len - 1 else common.len;
    var partials: [3]metal.Buffer = undefined; // BF16 outputs, f32 sums and maxes per head and block
    if (blocks == 0) {
        const args = [_]metal.Buffer{ q, cache.keys, cache.values, attn, try ws.valueBuf(i32, heads / kv_heads) } ++ common;
        try ws.cmd.dispatch1DWithThreadgroup(if (rows == null) p.sdpa else p.sdpa_sparse, args[0 .. 5 + used], heads * 1024, 1024);
    } else {
        partials = .{ try ws.scratch(heads * blocks * head_dim * 2), try ws.scratch(heads * blocks * 4), try ws.scratch(heads * blocks * 4) };
        const args = [_]metal.Buffer{ q, cache.keys, cache.values, partials[0], partials[1], partials[2], try ws.valueBuf(i32, @intCast(blocks)) } ++ common;
        try ws.cmd.dispatch1DWithThreadgroup(if (rows == null) p.sdpa_blocks else p.sdpa_blocks_sparse, args[0 .. 7 + used], kv_heads * blocks * 256, 256);
    }
    return partials;
}

fn rmsRows(ws: *metal.Workspace, p: Pipelines, x: metal.Buffer, w: metal.Buffer, out: metal.Buffer, width: u32, rows: u32, in_stride: u32, out_stride: u32, out_offset: u32) !void {
    try ws.cmd.dispatch1DWithThreadgroup(p.rms, &.{
        x,                    w,                        out,                       try ws.f32buf(eps),
        try ws.u32buf(width), try ws.u32buf(in_stride), try ws.u32buf(out_stride), try ws.u32buf(out_offset),
    }, rows * (width / 4), width / 4);
}

fn ropeRows(ws: *metal.Workspace, p: Pipelines, x: metal.Buffer, pos: i32, stride: u32, base: u32, rows: u32) !void {
    try ws.cmd.dispatch1D(p.rope, &.{ x, try ws.valueBuf(i32, pos), try ws.u32buf(stride), try ws.u32buf(base), try ws.f32buf(log2_theta), try ws.u32buf(rows) }, rows * 32);
}

fn copyRows(ws: *metal.Workspace, p: Pipelines, src: metal.Buffer, dst: metal.Buffer, width: u32, rows: u32, src_offset: u32, dst_stride: u32, dst_offset: u32) !void {
    try ws.cmd.dispatch1D(p.copy, &.{ src, dst, try ws.u32buf(width), try ws.u32buf(src_offset), try ws.u32buf(dst_stride), try ws.u32buf(dst_offset), try ws.u32buf(rows * width) }, rows * width);
}

/// y[2048] = attention(x[2048]) for the token at position `pos`, which the
/// caches hold `pos` tokens before. Writes row `pos` of every cache.
pub fn encode(ws: *metal.Workspace, p: Pipelines, sa: *const weights.SparseAttention, cache: Cache, pos: u32, x: metal.Buffer, y: metal.Buffer) !void {
    if (sa.q_proj.out_dim != heads * head_dim * 2 or sa.k_proj.out_dim != kv_heads * head_dim or
        sa.index_qk_proj.out_dim != (index_heads + 1) * index_dim or sa.o_proj.in_dim != heads * head_dim)
        return error.InvalidAttention;
    if (pos >= cache.capacity) return error.ContextFull;
    const blocks = route(p, pos) orelse return error.AttentionRouteNotPorted;
    const sparse = pos + 1 > index_budget;
    if (cache.keys.length < kv_heads * cache.capacity * head_dim * 2 or cache.values.length < kv_heads * cache.capacity * head_dim * 2 or
        cache.index_keys.length < cache.capacity * index_dim * 2 or cache.index_values.length < cache.capacity * index_dim * 2)
        return error.InputBufferTooSmall;

    const kv_stride = cache.capacity * head_dim;
    const qg = try ws.scratch(heads * head_dim * 2 * 2);
    const k = try ws.scratch(kv_heads * head_dim * 2);
    const v = try ws.scratch(kv_heads * head_dim * 2);
    const iqk = try ws.scratch((index_heads + 1) * index_dim * 2);
    const q = try ws.scratch(heads * head_dim * 2);
    const pooled = try ws.scratch(index_dim * 2);
    const attn = try ws.scratch(heads * head_dim * 2);
    const gated = try ws.scratch(heads * head_dim * 2);

    try linear.encode(ws, p.linear, sa.q_proj, x, qg);
    try linear.encode(ws, p.linear, sa.k_proj, x, k);
    try linear.encode(ws, p.linear, sa.v_proj, x, v);
    try linear.encode(ws, p.linear, sa.index_qk_proj, x, iqk);
    ws.barrier();
    try rmsRows(ws, p, qg, sa.q_norm, q, head_dim, heads, 2 * head_dim, head_dim, 0);
    try rmsRows(ws, p, k, sa.k_norm, cache.keys, head_dim, kv_heads, head_dim, kv_stride, pos * head_dim);
    try copyRows(ws, p, v, cache.values, head_dim, kv_heads, 0, kv_stride, pos * head_dim);
    try copyRows(ws, p, iqk, cache.index_keys, index_dim, 1, index_heads * index_dim, 0, pos * index_dim);
    ws.barrier();
    try ropeRows(ws, p, q, @intCast(pos), head_dim, 0, heads);
    try ropeRows(ws, p, cache.keys, @intCast(pos), kv_stride, pos * head_dim, kv_heads);
    try ws.cmd.dispatch1D(p.pool, &.{ cache.index_keys, pooled, try ws.valueBuf(i32, @intCast(pos)) }, index_dim);
    ws.barrier();
    var partials: [3]metal.Buffer = undefined;
    if (sparse) {
        // The block key of the window ending at `pos`, roped at its first
        // token, and the indexer query: the scores read both.
        const iq = try ws.scratch(index_heads * index_dim * 2);
        try rmsRows(ws, p, pooled, sa.index_k_norm, cache.index_values, index_dim, 1, index_dim, 0, pos * index_dim);
        try rmsRows(ws, p, iqk, sa.index_q_norm, iq, index_dim, index_heads, index_dim, index_dim, 0);
        ws.barrier();
        try ropeRows(ws, p, cache.index_values, @as(i32, @intCast(pos)) - 3, 0, pos * index_dim, 1);
        try ropeRows(ws, p, iq, @intCast(pos), index_dim, 0, index_heads);
        ws.barrier();
        const n_blocks = (pos + 1) / 4;
        const scores = try ws.scratch(n_blocks * 4);
        const rows = try ws.scratch(sparse_keys * 4);
        try ws.cmd.dispatch1DWithThreadgroup(p.scores, &.{ iq, cache.index_values, scores, try ws.u32buf(n_blocks) }, (n_blocks + 31) / 32 * 128, 128);
        ws.barrier();
        try ws.cmd.dispatch1DWithThreadgroup(p.select, &.{ scores, rows, try ws.u32buf(n_blocks), try ws.u32buf(pos) }, 1024, 1024);
        ws.barrier();
        partials = try attend(ws, p, blocks, q, cache, sparse_keys, rows, attn);
        ws.barrier();
    } else {
        partials = try attend(ws, p, blocks, q, cache, pos + 1, null, attn);
        // The block key of the window ending at `pos`, roped at its first token.
        try rmsRows(ws, p, pooled, sa.index_k_norm, cache.index_values, index_dim, 1, index_dim, 0, pos * index_dim);
        ws.barrier();
    }
    if (blocks != 0) {
        try ws.cmd.dispatch1DWithThreadgroup(p.sdpa_merge, &.{ partials[0], partials[1], partials[2], attn, try ws.valueBuf(i32, @intCast(blocks)) }, heads * 1024, 1024);
        ws.barrier();
    }
    try ws.cmd.dispatch1D(p.gate, &.{ attn, qg, gated }, heads * head_dim);
    if (!sparse) try ropeRows(ws, p, cache.index_values, @as(i32, @intCast(pos)) - 3, 0, pos * index_dim, 1);
    ws.barrier();
    try linear.encode(ws, p.linear, sa.o_proj, gated, y);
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
        .{ Limits{ .single = 1023, .first = 1024, .merge = 1024 }, 1023, null }, .{ Limits{ .single = 1023, .first = 1024, .merge = 1024 }, 1024, 64 },
        .{ Limits{ .single = 1024, .first = 255, .merge = 1024 }, 1024, null },  .{ Limits{ .single = 1024, .first = 255, .merge = 1024 }, 1023, 0 },
        .{ Limits{ .single = 1024, .first = 256, .merge = 1023 }, 1024, null },  .{ Limits{ .single = 1024, .first = 256, .merge = 512 }, 1023, 0 },
        .{ Limits{ .single = 1024, .first = 256, .merge = 1024 }, 1024, 64 },
    };
    inline for (limited) |c| try std.testing.expectEqual(@as(?u32, c[2]), sdpaBlocks('s', c[0], c[1]));
}

test "sparse decode refuses GPUs where MLX scores blocks with NAX" {
    const cases = .{
        .{ "applegpu_g17s", true },  .{ "applegpu_g17p", false }, .{ "applegpu_g18p", true },
        .{ "applegpu_g16s", false }, .{ "applegpu_g15d", false }, .{ "air64_v27", false },
        .{ "", false },
    };
    inline for (cases) |c| try std.testing.expectEqual(c[1], usesNax(c[0]));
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
    // Past the budget, a NAX GPU's route is refused; the dense one is not.
    // Launchable limits, so only the NAX check can refuse.
    var nax = p;
    nax.nax = true;
    nax.limits = .{ .single = 1024, .first = 256, .merge = 1024 };
    nax.sparse_limits = nax.limits;
    try std.testing.expectEqual(@as(?u32, null), route(nax, index_budget));
    try std.testing.expect(route(nax, index_budget - 1) != null);

    // Head h's query is e_h, so its dot with a block key is the key's dim h.
    // Blocks 0..510 score 2; 511 scores 1; 512 has dims 1, 2^-24, 2^-24,
    // which MLX's head sum (1 + 2^-24) + 2^-24 rounds to 1, a tie that 511
    // wins; any other order gives 512 the higher score. The rest score 0.
    // Other rows of the cache are NaN, which the scores must not read.
    const n = 520;
    const pos = 2081; // the own block holds rows 2080 and 2081
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    const iq = try bufs.alloc(index_heads * index_dim * 2);
    @memset(iq.slice(u16)[0 .. index_heads * index_dim], 0);
    for (0..index_heads) |h| iq.slice(u16)[h * index_dim + h] = 0x3f80;
    const keys = try bufs.alloc(n * 4 * index_dim * 2);
    @memset(keys.slice(u16)[0 .. n * 4 * index_dim], 0x7fc0);
    for (0..n) |b| {
        const row = keys.slice(u16)[(4 * b + 3) * index_dim ..][0..index_dim];
        @memset(row, 0);
        if (b < 511) row[0] = 0x4000 else if (b == 511) row[0] = 0x3f80 else if (b == 512) {
            row[0] = 0x3f80;
            row[1] = 0x3380; // 2^-24
            row[2] = 0x3380;
        }
    }
    const scores = try bufs.alloc(n * 4);
    const rows = try bufs.alloc(sparse_keys * 4);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
    try ws.cmd.dispatch1DWithThreadgroup(p.scores, &.{ iq, keys, scores, try ws.u32buf(n) }, (n + 31) / 32 * 128, 128);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.select, &.{ scores, rows, try ws.u32buf(n), try ws.u32buf(pos) }, 1024, 1024);
    try ws.commitAndWait();

    // Blocks 0..511 best first, ties in block order, then the own block.
    var expected: [sparse_keys]u32 = undefined;
    for (expected[0 .. sparse_keys - 4], 0..) |*r, i| r.* = @intCast(i);
    expected[sparse_keys - 4 ..].* = .{ 2080, 2081, ~@as(u32, 0), ~@as(u32, 0) };
    try std.testing.expectEqualSlices(u32, &expected, rows.slice(u32)[0..sparse_keys]);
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
    var sa: weights.SparseAttention = undefined;
    sa.q_proj = try bufs.q4(&rng, 1, heads * head_dim * 2, hidden);
    sa.k_proj = try bufs.q4(&rng, 1, kv_heads * head_dim, hidden);
    sa.v_proj = try bufs.q4(&rng, 1, kv_heads * head_dim, hidden);
    sa.o_proj = try bufs.q4(&rng, 1, hidden, heads * head_dim);
    sa.index_qk_proj = try bufs.q4(&rng, 1, (index_heads + 1) * index_dim, hidden);
    sa.q_norm = try bufs.bf16(&rng, head_dim, 126, 2, false);
    sa.k_norm = try bufs.bf16(&rng, head_dim, 126, 2, false);
    sa.index_q_norm = try bufs.bf16(&rng, index_dim, 126, 2, false);
    sa.index_k_norm = try bufs.bf16(&rng, index_dim, 126, 2, false);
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
    const cache: Cache = .{
        .keys = try bufs.bf16(&rng, kv_heads * capacity * head_dim, 125, 4, null),
        .values = try bufs.bf16(&rng, kv_heads * capacity * head_dim, 125, 4, null),
        // Raw keys over 40 binades: the f32 sum of a block's 4 rounds, so
        // its order counts.
        .index_keys = try bufs.bf16(&rng, capacity * index_dim, 105, 40, null),
        .index_values = try bufs.bf16(&rng, capacity * index_dim, 125, 4, null),
        .capacity = capacity,
    };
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
    limited.limits = .{ .single = 1023, .first = 255, .merge = 1023 };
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
    }
    var g: []const u8 = golden[steps * hidden * 2 ..];
    for ([_]metal.Buffer{ cache.keys, cache.values }) |b| {
        for (0..kv_heads) |h| {
            const rows = b.slice(u16)[(h * capacity + prefix) * head_dim ..][0 .. steps * head_dim];
            try std.testing.expectEqualSlices(u8, g[0 .. steps * head_dim * 2], std.mem.sliceAsBytes(rows));
            g = g[steps * head_dim * 2 ..];
        }
    }
    for ([_]metal.Buffer{ cache.index_keys, cache.index_values }) |b| {
        try std.testing.expectEqualSlices(u8, g[0..idx_rows], std.mem.sliceAsBytes(b.slice(u16)[prefix * index_dim ..][0 .. steps * index_dim]));
        g = g[idx_rows..];
    }
}
