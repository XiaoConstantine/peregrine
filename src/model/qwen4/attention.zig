//! Qwen4 full attention for one decode token (mlx-lm qwen4_exp Attention;
//! kernels in qwen4_attn.metal and qwen4_linear.metal), while the context fits
//! the indexer budget and every key is read. The indexer cache is updated on
//! every token, so the sparse path can take over past the budget.
//!
//! This mirrors MLX's single-pass sdpa_vector. MLX switches to
//! sdpa_vector_2pass, which rounds differently and is not ported, from 1024
//! keys on GPUs whose architecture name ends in 's' or 'd' (Max, Ultra),
//! from 4096 keys with GQA on the others, and always when the pipeline
//! allows fewer than 1024 threads. `encode` refuses those routes before it
//! writes any cache. MLX checks its own pipeline's thread limit, not ours,
//! so the route is verified against MLX only on the golden's device.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const inputs = @import("test_inputs.zig");

const hidden = 2048;
const heads = 16;
const kv_heads = 2;
const head_dim = 256;
const index_dim = 128;
const index_heads = 4;
pub const index_budget = 2048;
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
    /// The most keys MLX reads with sdpa_vector on this device.
    single_pass_keys: u32,
    rms: metal.Pipeline,
    rope: metal.Pipeline,
    copy: metal.Pipeline,
    pool: metal.Pipeline,
    sdpa: metal.Pipeline,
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
        var sdpa = try device.createPipeline(library, "qwen4_sdpa_vector_bf16");
        errdefer sdpa.destroy();
        var gate = try device.createPipeline(library, "qwen4_attn_gate_bf16");
        errdefer gate.destroy();
        var arch_buf: [64]u8 = undefined;
        const single_pass_keys = singlePassKeys(device.architecture(&arch_buf), sdpa.maxThreads());
        return .{ .single_pass_keys = single_pass_keys, .rms = rms, .rope = rope, .copy = copy, .pool = pool, .sdpa = sdpa, .gate = gate, .linear = try linear.Pipelines.init(device, library) };
    }

    /// MLX's scaled_dot_product_attention.cpp route for one GQA query.
    fn singlePassKeys(arch: []const u8, sdpa_threads: usize) u32 {
        if (sdpa_threads < 1024) return 0;
        const class = if (arch.len > 0) arch[arch.len - 1] else 0;
        return if (class == 's' or class == 'd') 1023 else 4095;
    }

    pub fn deinit(self: *Pipelines) void {
        self.rms.destroy();
        self.rope.destroy();
        self.copy.destroy();
        self.pool.destroy();
        self.sdpa.destroy();
        self.gate.destroy();
        self.linear.deinit();
    }
};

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
    // Past the budget the indexer picks key blocks; that path is not ported.
    if (pos + 1 > index_budget) return error.SparseAttentionNotImplemented;
    if (pos + 1 > p.single_pass_keys) return error.AttentionRouteNotPorted;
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
    try ws.cmd.dispatch1DWithThreadgroup(p.sdpa, &.{
        q,                                      cache.keys,                              cache.values,             attn,
        try ws.valueBuf(i32, heads / kv_heads), try ws.valueBuf(i32, @intCast(pos + 1)), try ws.u32buf(kv_stride), try ws.f32buf(1.0 / 16.0),
    }, heads * 1024, 1024);
    // The block key of the window ending at `pos`, roped at its first token.
    try rmsRows(ws, p, pooled, sa.index_k_norm, cache.index_values, index_dim, 1, index_dim, 0, pos * index_dim);
    ws.barrier();
    try ws.cmd.dispatch1D(p.gate, &.{ attn, qg, gated }, heads * head_dim);
    try ropeRows(ws, p, cache.index_values, @as(i32, @intCast(pos)) - 3, 0, pos * index_dim, 1);
    ws.barrier();
    try linear.encode(ws, p.linear, sa.o_proj, gated, y);
}

test "decode attention refuses the keys MLX reads with sdpa_vector_2pass" {
    // Each row: architecture, pipeline threads, the most keys sdpa_vector
    // reads, the fewest sdpa_vector_2pass reads.
    const cases = .{
        .{ "applegpu_g15s", 1024, 1023, 1024 },
        .{ "applegpu_g15d", 1024, 1023, 1024 },
        .{ "applegpu_g15p", 1024, 4095, 4096 },
        .{ "air64_v27", 1024, 4095, 4096 },
        .{ "", 1024, 4095, 4096 },
        .{ "applegpu_g15p", 1023, 0, 1 },
    };
    inline for (cases) |c| {
        const keys = Pipelines.singlePassKeys(c[0], c[1]);
        try std.testing.expect(c[2] <= keys and keys < c[3]);
    }
}

test "full attention decode matches mlx-lm bit for bit over three tokens" {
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

    // The draw order matches testdata/attention_golden.py.
    const steps = 3;
    // Large positions, so RoPE angles and the softmax span ~2045 keys; the
    // last step writes row 2047, completing the last block key at 2048 keys.
    const prefix = 2045;
    const capacity = 2048;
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
    const golden = @embedFile("testdata/attention-mlx.bin");
    const kv_rows = kv_heads * steps * head_dim * 2;
    const idx_rows = steps * index_dim * 2;
    try std.testing.expectEqual(steps * hidden * 2 + 2 * kv_rows + 2 * idx_rows, golden.len);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    // encode applies the cap to the keys it reads, pos + 1 (aborted unsent).
    for ([_]u32{ 1022, 1023 }) |pos| {
        if (p.single_pass_keys == 0) break; // This SDPA pipeline cannot launch.
        var capped = p;
        capped.single_pass_keys = 1023;
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        defer ws.abort();
        const r = encode(&ws, capped, &sa, cache, pos, x, y);
        if (pos == 1022) try r else try std.testing.expectError(error.AttentionRouteNotPorted, r);
    }
    // The golden comes from sdpa_vector; on a GPU where MLX reads ~2048 keys
    // with the two-pass kernel, encode must refuse instead.
    if (p.single_pass_keys < prefix + steps) {
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        defer ws.abort();
        try std.testing.expectError(error.AttentionRouteNotPorted, encode(&ws, p, &sa, cache, prefix, x, y));
        return error.SkipZigTest;
    }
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
