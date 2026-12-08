//! Qwen4 PLE for one decode token (mlx-lm qwen4_exp PLELayer and
//! NGramEmbedding; kernels in qwen4_ple.metal). The token and the two before
//! it hash to one row of each of 16 n-gram tables: heads 0-7 by the bigram,
//! 8-15 by the trigram. The tables (11.5 GB) stay in the mmap'd checkpoint:
//! the CPU copies the 16 rows into the command buffer, and the GPU does the
//! rest and adds the result to the hyper state.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const safetensors = @import("../safetensors.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const inv = @import("inventory.zig");
const inputs = @import("test_inputs.zig");

const hidden = inv.hidden;
const width = inv.hc_dim;
const heads = inv.ngram_heads;
const eps: f32 = 1e-6;
/// config `eos_token_id[0]`: history before the first token, and what
/// tokens older than an EOS read as.
pub const eos: u32 = 248044;
/// The conv keeps the last 9 normed inputs (3 taps back, dilation 3).
pub const conv_state_bytes = 9 * width * 2;
/// A q4 row of 128: 16 words, 2 BF16 scales, 2 BF16 biases.
const row_bytes = 72;
pub const Staged = [heads * row_bytes]u8;

/// One n-gram table, [rows, 128] q4 group 64.
pub const Table = struct { weight: []const u8, scales: []const u8, biases: []const u8 };

/// Per-sequence PLE state.
pub const State = struct {
    conv: metal.Buffer, // BF16 [9, 8192], zeros at the start
    history: [2]u32 = .{ eos, eos }, // the two tokens before the next one
};

const gamma: u64 = 0x9E3779B97F4A7C15;

fn splitmix(v: u64) u64 {
    var z = v +% gamma;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// _ngram_multipliers(vocab_size, 3, seed 1234 + 10007 * 0): odd, small
/// enough that token * multiplier fits in int64.
const multipliers = blk: {
    const half: u64 = ((1 << 63) - 1) / inv.vocab / 2;
    var m: [3]u64 = undefined;
    for (&m, 0..) |*x, i| x.* = 2 * (splitmix(1234 +% gamma *% (i + 1)) % half) + 1;
    break :blk m;
};

/// The table rows token `id` reads, after the state's history; advances it.
/// A caller that aborts the step must restore the history or drop the
/// sequence.
pub fn nextRows(state: *State, id: u32) [heads]u64 {
    // Tokens older than an EOS read as EOS.
    const t1 = state.history[1];
    const t2 = if (t1 == eos) eos else state.history[0];
    state.history = .{ t1, id };
    var mixed = @as(u64, id) * multipliers[0];
    var rows: [heads]u64 = undefined;
    for ([_]u32{ t1, t2 }, 0..) |t, s| {
        mixed ^= @as(u64, t) * multipliers[s + 1];
        for (0..heads / 2) |j| {
            const h = s * heads / 2 + j;
            rows[h] = mixed % inv.ngram_table_rows[h];
        }
    }
    return rows;
}

pub fn gather(from: *const [heads]Table, rows: [heads]u64) !Staged {
    var staged: Staged = undefined;
    for (from, rows, 0..) |t, r, h| {
        const out = staged[h * row_bytes ..][0..row_bytes];
        if ((r + 1) * 64 > t.weight.len or (r + 1) * 4 > t.scales.len or (r + 1) * 4 > t.biases.len) return error.InvalidTable;
        @memcpy(out[0..64], t.weight[r * 64 ..][0..64]);
        @memcpy(out[64..68], t.scales[r * 4 ..][0..4]);
        @memcpy(out[68..72], t.biases[r * 4 ..][0..4]);
    }
    return staged;
}

/// The checkpoint's tables, served from the mapping. Call after
/// inventory.validate.
pub fn tables(repo: *const safetensors.Repository) ![heads]Table {
    var out: [heads]Table = undefined;
    var name: [128]u8 = undefined;
    for (&out, 0..) |*t, h| {
        const p = "model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}.";
        const rows = inv.ngram_table_rows[h];
        t.* = .{
            .weight = try repo.mappedBytes(repo.get(try std.fmt.bufPrint(&name, p ++ "weight", .{ inv.ple_layer, h })) orelse return error.MissingTensor),
            .scales = try repo.mappedBytes(repo.get(try std.fmt.bufPrint(&name, p ++ "scales", .{ inv.ple_layer, h })) orelse return error.MissingTensor),
            .biases = try repo.mappedBytes(repo.get(try std.fmt.bufPrint(&name, p ++ "biases", .{ inv.ple_layer, h })) orelse return error.MissingTensor),
        };
        if (t.weight.len != rows * 64 or t.scales.len != rows * 4 or t.biases.len != rows * 4) return error.InvalidTable;
    }
    return out;
}

pub const Pipelines = struct {
    embed: metal.Pipeline,
    norm: metal.Pipeline,
    gate: metal.Pipeline,
    conv: metal.Pipeline,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var embed = try device.createPipeline(library, "qwen4_ple_embed_bf16");
        errdefer embed.destroy();
        var norm = try device.createPipeline(library, "qwen4_hc_norm_bf16");
        errdefer norm.destroy();
        var gate = try device.createPipeline(library, "qwen4_ple_gate_bf16");
        errdefer gate.destroy();
        var conv = try device.createPipeline(library, "qwen4_ple_conv_bf16");
        errdefer conv.destroy();
        return .{ .embed = embed, .norm = norm, .gate = gate, .conv = conv, .linear = try linear.Pipelines.init(device, library) };
    }

    pub fn deinit(self: *Pipelines) void {
        self.embed.destroy();
        self.norm.destroy();
        self.gate.destroy();
        self.conv.destroy();
        self.linear.deinit();
    }
};

/// Per-stream RMSNorm over the 4 streams of `x`, then * weight.
fn rmsNorm(ws: *metal.Workspace, p: Pipelines, x: metal.Buffer, w: metal.Buffer, out: metal.Buffer) !void {
    try ws.cmd.dispatch1DWithThreadgroup(p.norm, &.{ x, w, out, try ws.f32buf(eps) }, 4 * 512, 512);
}

/// hyper += PLE(hyper) for the token whose table rows are `staged`; updates
/// the conv state.
pub fn encode(ws: *metal.Workspace, p: Pipelines, ple: *const weights.Ple, state: *const State, staged: *const Staged, hyper: metal.Buffer) !void {
    if (ple.key_proj.out_dim != width or ple.key_proj.in_dim != hidden or ple.value_proj.out_dim != hidden or ple.value_proj.in_dim != hidden)
        return error.InvalidPle;
    if (state.conv.length < conv_state_bytes or hyper.length < width * 2) return error.InputBufferTooSmall;

    const emb = try ws.scratch(hidden * 2);
    const key = try ws.scratch(width * 2);
    const value = try ws.scratch(hidden * 2);
    const nkey = try ws.scratch(width * 2);
    const query = try ws.scratch(width * 2);
    const gated = try ws.scratch(width * 2);
    const normed = try ws.scratch(width * 2);

    try ws.cmd.dispatch1D(p.embed, &.{ try ws.valueBuf(Staged, staged.*), emb }, heads * 64);
    try rmsNorm(ws, p, hyper, ple.norm_query, query);
    ws.barrier();
    try linear.encode(ws, p.linear, ple.key_proj, emb, key);
    try linear.encode(ws, p.linear, ple.value_proj, emb, value);
    ws.barrier();
    try rmsNorm(ws, p, key, ple.norm_key, nkey);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.gate, &.{ nkey, query, value, gated }, 4 * 512, 512);
    ws.barrier();
    try rmsNorm(ws, p, gated, ple.norm_conv, normed);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.conv, &.{ normed, state.conv, ple.conv_weight, gated, hyper }, width * 32, 128);
}

test "the PLE gate sums its dot product as MLX does" {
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

    // The draw order matches testdata/ple_gate_golden.py. In each stream,
    // element 2047 - i of the key is -key[i] and of the query query[i] for
    // the first `mirrored` i, so those products cancel exactly and the dot
    // is the rest plus the rounding the BF16 summation order leaves.
    const trials = 64;
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x47415445 };
    const key = try bufs.alloc(width * 2);
    const query = try bufs.alloc(width * 2);
    const value = try bufs.alloc(hidden * 2);
    @memset(value.slice(u16)[0..hidden], 0x3f80);
    const gated = try bufs.alloc(width * 2);
    const golden = @embedFile("testdata/ple-gate-mlx.bin");
    try std.testing.expectEqual(trials * 4 * 2, golden.len);
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    for (0..trials) |t| {
        rng.bf16(key.slice(u16)[0..width], 125, 4, null);
        rng.bf16(query.slice(u16)[0..width], 125, 4, null);
        const mirrored: usize = if (t % 2 == 0) 1024 else 896;
        for (0..4) |s| {
            const k = key.slice(u16)[s * hidden ..][0..hidden];
            const q = query.slice(u16)[s * hidden ..][0..hidden];
            for (0..mirrored) |i| {
                k[hidden - 1 - i] = k[i] ^ 0x8000;
                q[hidden - 1 - i] = q[i];
            }
        }
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try ws.cmd.dispatch1DWithThreadgroup(p.gate, &.{ key, query, value, gated }, 4 * 512, 512);
        try ws.commitAndWait();
        // value is 1, so stream s holds sigmoid(gate_s) throughout.
        for (0..4) |s| try std.testing.expectEqual(std.mem.readInt(u16, golden[(t * 4 + s) * 2 ..][0..2], .little), gated.slice(u16)[s * hidden]);
    }
}

test "PLE decode matches mlx-lm bit for bit over three tokens" {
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

    // The draw order matches testdata/ple_golden.py.
    const steps = 3;
    const table_rows = 64; // the test tables; row r of a real table is r % 64
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x504C45 };
    const xs = try bufs.bf16(&rng, steps * width, 125, 4, null);
    const ple: weights.Ple = .{
        .key_proj = try bufs.q4(&rng, 1, width, hidden),
        .value_proj = try bufs.q4(&rng, 1, hidden, hidden),
        .norm_key = try bufs.bf16(&rng, width, 126, 2, false),
        .norm_query = try bufs.bf16(&rng, width, 126, 2, false),
        .norm_conv = try bufs.bf16(&rng, width, 126, 2, false),
        .conv_weight = try bufs.bf16(&rng, width * 4, 123, 4, null),
    };
    var words: [heads][table_rows * 16]u32 = undefined;
    var scales: [heads][table_rows * 2]u16 = undefined;
    var biases: [heads][table_rows * 2]u16 = undefined;
    var test_tables: [heads]Table = undefined;
    for (&test_tables, 0..) |*t, h| {
        rng.words(&words[h]);
        rng.bf16(&scales[h], 120, 1, false);
        rng.bf16(&biases[h], 123, 1, true);
        t.* = .{ .weight = std.mem.sliceAsBytes(&words[h]), .scales = std.mem.sliceAsBytes(&scales[h]), .biases = std.mem.sliceAsBytes(&biases[h]) };
    }
    var state: State = .{ .conv = try bufs.bf16(&rng, 9 * width, 125, 4, null), .history = .{ 1000, eos - 1 } };
    // The first token's conv taps 0-2 in channels 0 and 1 read 2^30, -2^30
    // and 1 in two orders, with weights 1: f32 sums keep the 1 only in some
    // orders, so MLX's (its GEMM's MMA) counts.
    for ([_][3]u16{ .{ 0x4e80, 0xce80, 0x3f80 }, .{ 0x4e80, 0x3f80, 0xce80 } }, 0..) |taps, c| {
        for (taps, 0..) |v, k| {
            state.conv.slice(u16)[3 * k * width + c] = v;
            ple.conv_weight.slice(u16)[c * 4 + k] = 0x3f80;
        }
    }
    const hyper = try bufs.alloc(width * 2);

    // Per token: its 16 table rows (u32), then the hyper state after the
    // PLE (BF16 [8192]); then the conv state (BF16 [9, 8192]).
    const golden = @embedFile("testdata/ple-mlx.bin");
    const step_bytes = heads * 4 + width * 2;
    try std.testing.expectEqual(steps * step_bytes + conv_state_bytes, golden.len);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    // The largest token, EOS, then one whose trigram reads past the EOS.
    for ([_]u32{ inv.vocab - 1, eos, 5 }, 0..) |id, t| {
        const g = golden[t * step_bytes ..][0..step_bytes];
        var rows = nextRows(&state, id);
        for (rows, 0..) |r, h| try std.testing.expectEqual(std.mem.readInt(u32, g[h * 4 ..][0..4], .little), r);
        for (&rows) |*r| r.* %= table_rows;
        const staged = try gather(&test_tables, rows);
        @memcpy(hyper.slice(u16)[0..width], xs.slice(u16)[t * width ..][0..width]);
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encode(&ws, p, &ple, &state, &staged, hyper);
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u8, g[heads * 4 ..], std.mem.sliceAsBytes(hyper.slice(u16)[0..width]));
    }
    try std.testing.expectEqualSlices(u8, golden[steps * step_bytes ..], std.mem.sliceAsBytes(state.conv.slice(u16)[0 .. 9 * width]));
}
