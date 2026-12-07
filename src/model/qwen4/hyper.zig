//! Qwen4 hyper connections for one decode token (mlx-lm qwen4_exp
//! GatedResidual and _inject, kernels in qwen4_hyper.metal). The hyper state
//! is 4 streams of 2048 BF16 values: `encodeMix` turns it into a block input,
//! and `encodeInject` adds the block output back to every stream.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const inputs = @import("test_inputs.zig");

pub const streams = 4;
pub const hidden = 2048;
pub const width = streams * hidden;
const rank = 256;
const eps: f32 = 1e-6;
const norm_threads = 512;

pub const Pipelines = struct {
    norm: metal.Pipeline,
    gate: metal.Pipeline,
    mix: metal.Pipeline,
    inject: metal.Pipeline,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var norm = try device.createPipeline(library, "qwen4_hc_norm_bf16");
        errdefer norm.destroy();
        var gate = try device.createPipeline(library, "qwen4_hc_gate_bf16");
        errdefer gate.destroy();
        var mix = try device.createPipeline(library, "qwen4_hc_mix_bf16");
        errdefer mix.destroy();
        var inject = try device.createPipeline(library, "qwen4_hc_inject_bf16");
        errdefer inject.destroy();
        return .{ .norm = norm, .gate = gate, .mix = mix, .inject = inject, .linear = try linear.Pipelines.init(device, library) };
    }

    pub fn deinit(self: *Pipelines) void {
        self.norm.destroy();
        self.gate.destroy();
        self.mix.destroy();
        self.inject.destroy();
        self.linear.deinit();
    }
};

/// mixed[2048] = the block input; inject[4] = the per-stream write-back
/// scales. The final mixer has no inject rows: pass null for it.
pub fn encodeMix(
    ws: *metal.Workspace,
    p: Pipelines,
    hc: *const weights.HyperConnection,
    hyper: metal.Buffer,
    mixed: metal.Buffer,
    inject: ?metal.Buffer,
) !void {
    const inject_rows: u32 = if (inject != null) streams else 0;
    if (hc.down.out_dim != rank + inject_rows) return error.InvalidHyperConnection;
    if (hyper.length < width * 2) return error.InputBufferTooSmall;
    if (mixed.length < hidden * 2) return error.OutputBufferTooSmall;
    if (inject) |b| if (b.length < streams * 2) return error.OutputBufferTooSmall;

    const normed = try ws.scratch(width * 2);
    const down = try ws.scratch(hc.down.out_dim * 2);
    const act = try ws.scratch(rank * 2);
    const up = try ws.scratch(width * 2);
    try ws.cmd.dispatch1DWithThreadgroup(p.norm, &.{ hyper, hc.norm, normed, try ws.f32buf(eps) }, streams * norm_threads, norm_threads);
    ws.barrier();
    try linear.encode(ws, p.linear, hc.down, normed, down);
    ws.barrier();
    // Without inject rows no gate thread writes buffer 2; `act` fills the slot.
    try ws.cmd.dispatch1D(p.gate, &.{ down, act, inject orelse act }, hc.down.out_dim);
    ws.barrier();
    try linear.encode(ws, p.linear, hc.up, act, up);
    ws.barrier();
    try ws.cmd.dispatch1D(p.mix, &.{ up, normed, mixed }, hidden);
}

/// hyper[s, :] += inject[s] * y.
pub fn encodeInject(ws: *metal.Workspace, p: Pipelines, hyper: metal.Buffer, y: metal.Buffer, inject: metal.Buffer) !void {
    if (hyper.length < width * 2 or y.length < hidden * 2 or inject.length < streams * 2) return error.InputBufferTooSmall;
    try ws.cmd.dispatch1D(p.inject, &.{ hyper, y, inject }, width);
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
    try encodeMix(&ws, p, &hc, hyper, mixed, inject);
    ws.barrier();
    try encodeInject(&ws, p, hyper, y, inject);
    try ws.commitAndWait();

    // mixed [2048], inject [4], hyper after the inject [8192].
    const golden = @embedFile("testdata/hyper-mlx.bin");
    try std.testing.expectEqual(2 * (hidden + streams + width), golden.len);
    try std.testing.expectEqualSlices(u8, golden[0 .. 2 * hidden], std.mem.sliceAsBytes(mixed.slice(u16)[0..hidden]));
    try std.testing.expectEqualSlices(u8, golden[2 * hidden ..][0 .. 2 * streams], std.mem.sliceAsBytes(inject.slice(u16)[0..streams]));
    try std.testing.expectEqualSlices(u8, golden[2 * (hidden + streams) ..], std.mem.sliceAsBytes(hyper.slice(u16)[0..width]));
}
