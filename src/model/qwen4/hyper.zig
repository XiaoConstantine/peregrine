//! Qwen4 hyper connections (mlx-lm qwen4_exp GatedResidual and _inject,
//! kernels in qwen4_hyper.metal). Each token's hyper state is 4 streams of
//! 2048 BF16 values: `encodeMix` turns it into a block input, and
//! `encodeInject` adds the block output back to every stream. Over several
//! rows MLX computes each row as for one, except the two projections.

const Inputs = @import("prepared.zig").Inputs;
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const gpu = @import("gpu.zig");
const inputs = @import("test_inputs.zig");

pub const streams = 4;
pub const hidden = 2048;
pub const width = streams * hidden;
const rank = 256;
const eps: f32 = 1e-6;
const norm_threads = 512;

pub const Pipelines = struct {
    norm: metal.Pipeline,
    inject_norm: metal.Pipeline,
    gate: metal.Pipeline,
    mix: metal.Pipeline,
    inject: metal.Pipeline,
    down: [3]metal.Pipeline,
    up: [4]metal.Pipeline,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var norm = try device.createPipelineWithBoolConstants(library, "qwen4_hc_norm_bf16", &.{.{ .index = 4, .value = false }});
        errdefer norm.destroy();
        var inject_norm = try device.createPipelineWithBoolConstants(library, "qwen4_hc_norm_bf16", &.{.{ .index = 4, .value = true }});
        errdefer inject_norm.destroy();
        var gate = try device.createPipeline(library, "qwen4_hc_gate_bf16");
        errdefer gate.destroy();
        var mix = try device.createPipeline(library, "qwen4_hc_mix_bf16");
        errdefer mix.destroy();
        var inject = try device.createPipeline(library, "qwen4_hc_inject_bf16");
        errdefer inject.destroy();
        var down: [3]metal.Pipeline = undefined;
        inline for (&down, 0..) |*pipe, i| {
            errdefer for (down[0..i]) |*d| d.destroy();
            pipe.* = try device.createPipeline(library, std.fmt.comptimePrint("qwen4_hc_down_gate_{d}", .{1 << i}));
        }
        errdefer for (&down) |*d| d.destroy();
        var up: [4]metal.Pipeline = undefined;
        inline for (&up, 0..) |*pipe, i| {
            errdefer for (up[0..i]) |*d| d.destroy();
            pipe.* = try device.createPipeline(library, std.fmt.comptimePrint("qwen4_hc_up_mix_{d}", .{i + 1}));
        }
        errdefer for (&up) |*d| d.destroy();
        return .{ .down = down, .up = up, .norm = norm, .inject_norm = inject_norm, .gate = gate, .mix = mix, .inject = inject, .linear = try linear.Pipelines.init(device, library) };
    }

    pub fn deinit(self: *Pipelines) void {
        self.norm.destroy();
        self.inject_norm.destroy();
        self.gate.destroy();
        self.mix.destroy();
        self.inject.destroy();
        for (&self.down) |*d| d.destroy();
        for (&self.up) |*d| d.destroy();
        self.linear.deinit();
    }
};

/// mixed[rows, 2048] = the block inputs; inject[rows, 4] = the per-stream
/// write-back scales. The final mixer has no inject rows: pass null for it.
/// Refuses, as encodeMix does, `rows` rows whose routes are not ported.
pub fn checkRows(p: Pipelines, hc: *const weights.HyperConnection, rows: u32) !void {
    try linear.checkRows(p.linear, hc.down, rows);
    try linear.checkRows(p.linear, hc.up, rows);
}

pub const Residual = struct { y: metal.Buffer, inject: metal.Buffer };

/// If the previous block produced a residual, apply it in the first read
/// of each hyper stream. The gate may reuse its scales after the barrier.
pub fn encodeMix(
    ws: *metal.Workspace,
    p: Pipelines,
    hc: *const weights.HyperConnection,
    rows: u32,
    hyper: metal.Buffer,
    mixed: metal.Buffer,
    inject: ?metal.Buffer,
    previous: ?Residual,
) !void {
    return encode(ws, p, hc, rows, hyper, mixed, inject, previous, .sequence);
}

/// Independent sequences follow the one-token mixer's QMV reductions.
pub fn encodeBatch(ws: *metal.Workspace, p: Pipelines, hc: *const weights.HyperConnection, rows: u32, hyper: metal.Buffer, mixed: metal.Buffer, inject: ?metal.Buffer, previous: ?Residual) !void {
    return encode(ws, p, hc, rows, hyper, mixed, inject, previous, .{ .batch = null });
}

pub const Mode = union(enum) { sequence, packed_rows: []const linear.Segment, batch: ?*const Inputs };

pub fn encode(
    ws: *metal.Workspace,
    p: Pipelines,
    hc: *const weights.HyperConnection,
    rows: u32,
    hyper: metal.Buffer,
    mixed: metal.Buffer,
    inject: ?metal.Buffer,
    previous: ?Residual,
    mode: Mode,
) !void {
    if (mode == .batch and rows > gpu.max_batch) return error.InvalidBatch;
    const decode = mode == .batch or rows == 1;
    const inject_rows: u32 = if (inject != null) streams else 0;
    if (hc.down.out_dim != rank + inject_rows or rows == 0) return error.InvalidHyperConnection;
    if (hyper.length < rows * width * 2) return error.InputBufferTooSmall;
    if (mixed.length < rows * hidden * 2) return error.OutputBufferTooSmall;
    if (inject) |b| if (b.length < rows * streams * 2) return error.OutputBufferTooSmall;

    const normed = try ws.scratch(rows * width * 2);
    const bindings = [_]metal.Buffer{ hyper, hc.norm, normed, try ws.f32buf(eps) };
    if (previous) |r| {
        if (r.y.length < rows * hidden * 2 or r.inject.length < rows * streams * 2) return error.InputBufferTooSmall;
        try ws.cmd.dispatch1DWithThreadgroup(p.inject_norm, &(bindings ++ [_]metal.Buffer{ r.y, r.inject }), rows * streams * norm_threads, norm_threads);
    } else try ws.cmd.dispatch1DWithThreadgroup(p.norm, &bindings, rows * streams * norm_threads, norm_threads);
    ws.barrier();
    const d = hc.down;
    const u = hc.up;
    if (decode and p.linear.family.m5Ultra() and d.in_dim == width and
        u.in_dim == rank and u.out_dim == width and d.experts == 1 and u.experts == 1)
    {
        const act = try ws.scratch(rows * rank * 2);
        if (mode == .batch and mode.batch != null and rows >= 64) {
            // Share each 8192-wide input across the 256 or 260 outputs.
            const prep = mode.batch.?;
            const down = try ws.scratch(rows * d.out_dim * 2);
            const packed_x = try prep.prepareDense(ws, normed, rows, width);
            ws.barrier();
            try prep.project(ws, d, packed_x, rows, down, false);
            ws.barrier();
            try applyGate(ws, p, d.out_dim, down, act, inject, rows);
        } else {
            // Share the input across more outputs once there are enough
            // tokens to occupy the GPU. Both 256 and 260 divide by four.
            const shift: u2 = if (rows == 1) 0 else if (rows <= 4) 1 else 2;
            try gpu.dispatchRows(ws, p.down[shift], &.{ d.weight, d.scales, d.biases, normed, act, inject orelse act }, (d.out_dim >> shift) * 512, 512, rows);
        }
        ws.barrier();
        // Mix at most four tokens so all gates fit in one SIMD group.
        const tile = if (rows >= 4) @min(4, (rows + 1) / 2) else 1;
        const groups = (rows + tile - 1) / tile;
        const count = try ws.u32buf(rows);
        // Four SIMD groups per threadgroup, two features per group.
        return gpu.dispatchRows(ws, p.up[tile - 1], &.{ u.weight, u.scales, u.biases, act, normed, mixed, count }, (hidden / 2) * 32, 128, groups);
    }
    const down = try ws.scratch(rows * hc.down.out_dim * 2);
    const act = try ws.scratch(rows * rank * 2);
    const up = try ws.scratch(rows * width * 2);
    const lengths: []const linear.Segment = if (mode == .packed_rows) mode.packed_rows else &.{};
    try linear.encodeSegments(ws, p.linear, hc.down, normed, rows, down, lengths);
    ws.barrier();
    try applyGate(ws, p, d.out_dim, down, act, inject, rows);
    ws.barrier();
    try linear.encodeSegments(ws, p.linear, hc.up, act, rows, up, lengths);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.mix, &.{ up, normed, mixed, try ws.u32buf(rows * hidden) }, rows * hidden, 256);
}

fn applyGate(ws: *metal.Workspace, p: Pipelines, cols: u32, down: metal.Buffer, act: metal.Buffer, inject: ?metal.Buffer, rows: u32) !void {
    // Without inject rows no gate thread writes buffer 2.
    try ws.cmd.dispatch1DWithThreadgroup(p.gate, &.{ down, act, inject orelse act, try ws.u32buf(cols), try ws.u32buf(rows * cols) }, rows * cols, 256);
}

/// hyper[r, s, :] += inject[r, s] * y[r, :].
pub fn encodeInject(ws: *metal.Workspace, p: Pipelines, rows: u32, hyper: metal.Buffer, y: metal.Buffer, inject: metal.Buffer) !void {
    if (hyper.length < rows * width * 2 or y.length < rows * hidden * 2 or inject.length < rows * streams * 2) return error.InputBufferTooSmall;
    const vectors = rows * (width / 4);
    try ws.cmd.dispatch1DWithThreadgroup(p.inject, &.{ hyper, y, inject, try ws.u32buf(vectors) }, vectors, 256);
}

test "hyper-connection mix and inject match mlx-lm bit for bit" {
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

    // The draw order matches testdata/hyper_golden.py.
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x5157454E34 };
    const hyper = try bufs.bf16(&rng, width, 125, 4, null);
    // Stream 1 scaled by 2^-10: its mean square is near eps, so eps counts.
    for (hyper.slice(u16)[hidden..][0..hidden]) |*v| v.* -= 10 << 7;
    const norm = try bufs.bf16(&rng, width, 126, 2, false);
    const down = try bufs.q4(&rng, 1, rank + streams, width);
    const up = try bufs.q4(&rng, 1, width, rank);
    const hc: weights.HyperConnection = .{ .norm = norm, .down = down, .up = up };
    const y = try bufs.bf16(&rng, hidden, 125, 4, null);
    const mixed = try bufs.alloc(hidden * 2);
    const inject = try bufs.alloc(streams * 2);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    // The decode path's concurrent encoder, so a missing barrier shows up.
    var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
    try encodeMix(&ws, p, &hc, 1, hyper, mixed, inject, null);
    ws.barrier();
    try encodeInject(&ws, p, 1, hyper, y, inject);
    try ws.commitAndWait();

    // mixed [2048], inject [4], hyper after the inject [8192].
    const golden = @embedFile("testdata/hyper-mlx.bin");
    try std.testing.expectEqual(2 * (hidden + streams + width), golden.len);
    try std.testing.expectEqualSlices(u8, golden[0 .. 2 * hidden], std.mem.sliceAsBytes(mixed.slice(u16)[0..hidden]));
    try std.testing.expectEqualSlices(u8, golden[2 * hidden ..][0 .. 2 * streams], std.mem.sliceAsBytes(inject.slice(u16)[0..streams]));
    try std.testing.expectEqualSlices(u8, golden[2 * (hidden + streams) ..], std.mem.sliceAsBytes(hyper.slice(u16)[0..width]));

    if (!p.linear.family.m5Ultra()) return;
    // Reusing each packed row must leave both the stream gates and every
    // rounded product in the mix identical to isolated decode.
    const batch = try bufs.bf16(&rng, gpu.max_batch * width, 125, 4, null);
    const mixes = try bufs.alloc(gpu.max_batch * hidden * 2);
    const gates = try bufs.alloc(gpu.max_batch * streams * 2);
    var want_mix: [gpu.max_batch * hidden]u16 = undefined;
    var want_gate: [gpu.max_batch * streams]u16 = undefined;
    for (0..gpu.max_batch) |i| {
        @memcpy(hyper.slice(u16), batch.slice(u16)[i * width ..][0..width]);
        var serial = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeMix(&serial, p, &hc, 1, hyper, mixed, inject, null);
        try serial.commitAndWait();
        @memcpy(want_mix[i * hidden ..][0..hidden], mixed.slice(u16));
        @memcpy(want_gate[i * streams ..][0..streams], inject.slice(u16));
    }
    var prepared = try Inputs.init(&device, library, &queue);
    defer prepared.deinit();
    for (2..gpu.max_batch + 1) |n| {
        @memset(mixes.slice(u16), 0x7fff);
        @memset(gates.slice(u16), 0x7fff);
        var parallel = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encode(&parallel, p, &hc, @intCast(n), batch, mixes, gates, null, .{ .batch = &prepared });
        try parallel.commitAndWait();
        try std.testing.expectEqualSlices(u16, want_mix[0 .. n * hidden], mixes.slice(u16)[0 .. n * hidden]);
        try std.testing.expectEqualSlices(u16, want_gate[0 .. n * streams], gates.slice(u16)[0 .. n * streams]);
    }
}

test "hyper-connection mix and inject over several rows match mlx-lm bit for bit" {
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

    // The draw order and digests match testdata/hyper_rows_golden.py.
    const cases = if (f.m5Ultra()) [_]struct { u32, *const [64]u8 }{
        .{ 2, "db7722b5f70d0a0c6fc5d2b83488e3ea9babb348ca1e006da6a52451fed7800b" },
        .{ 9, "00d30a509368bfb1ec11926be4cb9735f3ea43cb3cb16a6d3ddad83ebf91c972" },
        .{ 10, "a005d3514018003288796d347bf0fcf4c4ea5818af862fd79913d02a8398df39" },
        .{ 13, "21e3bda842b6a064fbcd818f3d224c00470e5d98d26ab56b4caa2e5a490867b4" },
        .{ 19, "9c9485d05021b6c3255568af42d7f6018c4ed2647e928e5f259ebb174aa61349" },
        .{ 64, "018874a305498543d2183647661dd203c1066a617b2f46b5be5bcb1981ae6d52" },
        .{ 128, "8c8480605937cab08e063db85bc7d0373109a3e69c8c199e65dea950be372df1" },
    } else [_]struct { u32, *const [64]u8 }{
        .{ 2, "db7722b5f70d0a0c6fc5d2b83488e3ea9babb348ca1e006da6a52451fed7800b" },
        .{ 9, "48959679019e2ac25cb7abb4af78465395a151ca3a78c878660e375950b19228" },
        .{ 10, "9b2e3aa4bf88409436dbf63d08d18349dad1cb82e1c3c2f507af9faec2c958f6" },
        .{ 13, "21e3bda842b6a064fbcd818f3d224c00470e5d98d26ab56b4caa2e5a490867b4" },
        .{ 19, "d452ccce994764929b981764cf8f93861bd36abd041ad11327b4fab32034b1fa" },
        .{ 64, "13eda64ca59205aedadb1529eccf1e4fe87f7535ffef88dc1098266404def2d5" },
        .{ 128, "3a4fa2ff13915ad6d3c82c49a63108437c49f1109369698952b61310f2c56944" },
    };
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x48595045 };
    const norm = try bufs.bf16(&rng, width, 126, 2, false);
    const down = try bufs.q4(&rng, 1, rank + streams, width);
    const up = try bufs.q4(&rng, 1, width, rank);
    const hc: weights.HyperConnection = .{ .norm = norm, .down = down, .up = up };
    for (cases) |c| {
        const rows, const want = c;
        var case_bufs: inputs.Buffers = .{ .device = &device };
        defer case_bufs.deinit();
        const hyper = try case_bufs.bf16(&rng, rows * width, 125, 4, null);
        const y = try case_bufs.bf16(&rng, rows * hidden, 125, 4, null);
        const mixed = try case_bufs.alloc(rows * hidden * 2);
        const inject = try case_bufs.alloc(rows * streams * 2);
        const original = try case_bufs.alloc(rows * width * 2);
        @memcpy(original.slice(u8), hyper.slice(u8));
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeMix(&ws, p, &hc, rows, hyper, mixed, inject, null);
        ws.barrier();
        try encodeInject(&ws, p, rows, hyper, y, inject);
        try ws.commitAndWait();

        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(mixed.slice(u8)[0 .. rows * hidden * 2]);
        h.update(inject.slice(u8)[0 .. rows * streams * 2]);
        h.update(hyper.slice(u8)[0 .. rows * width * 2]);
        const digest = std.fmt.bytesToHex(h.finalResult(), .lower);
        std.testing.expectEqualStrings(want, &digest) catch |err| {
            std.debug.print("{d} rows differ from mlx-lm\n", .{rows});
            return err;
        };

        // The next mix can apply the residual while reading the original
        // streams. Check both the new state and the next gate's scales.
        const fused_mixed = try case_bufs.alloc(rows * hidden * 2);
        const fused_inject = try case_bufs.alloc(rows * streams * 2);
        @memcpy(fused_inject.slice(u8), inject.slice(u8));
        var next = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeMix(&next, p, &hc, rows, hyper, mixed, inject, null);
        try encodeMix(&next, p, &hc, rows, original, fused_mixed, fused_inject, .{ .y = y, .inject = fused_inject });
        try next.commitAndWait();
        try std.testing.expectEqualSlices(u8, hyper.slice(u8), original.slice(u8));
        try std.testing.expectEqualSlices(u8, mixed.slice(u8), fused_mixed.slice(u8));
        try std.testing.expectEqualSlices(u8, inject.slice(u8), fused_inject.slice(u8));
    }
}
