//! Qwen4 Gated DeltaNet (linear attention) for one decode token (mlx-lm
//! qwen4_exp GatedDeltaNet; kernels in qwen4_gdn.metal and
//! qwen4_linear.metal). Each layer keeps two states across tokens: the last
//! three conv inputs (BF16 [3, 8192]) and the recurrent state (f32
//! [32, 128, 128]); `encode` reads and updates both in place.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const inputs = @import("test_inputs.zig");

const hidden = 2048;
const head_dim = 128;
const k_heads = 16;
const v_heads = 32;
const conv_dim = 2 * k_heads * head_dim + v_heads * head_dim;
const value_dim = v_heads * head_dim;
const eps: f32 = 1e-6;
/// normalize_qk's rms_norm eps: 1e-6 * (128^-0.5)^2, rounded to f32.
const qk_eps: f32 = @floatCast(1e-6 * (1.0 / @sqrt(128.0)) * (1.0 / @sqrt(128.0)));

pub const conv_state_bytes = 3 * conv_dim * 2;
pub const recurrent_state_bytes = v_heads * head_dim * head_dim * 4;

pub const Pipelines = struct {
    conv: metal.Pipeline,
    gates: metal.Pipeline,
    qk_norm: metal.Pipeline,
    recurrence: metal.Pipeline,
    norm: metal.Pipeline,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var conv = try device.createPipeline(library, "qwen4_gdn_conv_bf16");
        errdefer conv.destroy();
        var gates = try device.createPipeline(library, "qwen4_gdn_gates");
        errdefer gates.destroy();
        var qk_norm = try device.createPipeline(library, "qwen4_gdn_qk_norm_bf16");
        errdefer qk_norm.destroy();
        var recurrence = try device.createPipeline(library, "qwen4_gdn_recurrence_bf16");
        errdefer recurrence.destroy();
        var norm = try device.createPipeline(library, "qwen4_gdn_norm_bf16");
        errdefer norm.destroy();
        return .{ .conv = conv, .gates = gates, .qk_norm = qk_norm, .recurrence = recurrence, .norm = norm, .linear = try linear.Pipelines.init(device, library) };
    }

    pub fn deinit(self: *Pipelines) void {
        self.conv.destroy();
        self.gates.destroy();
        self.qk_norm.destroy();
        self.recurrence.destroy();
        self.norm.destroy();
        self.linear.deinit();
    }
};

/// y[2048] = gdn(x[2048]), BF16; `x` and `y` must not alias.
pub fn encode(
    ws: *metal.Workspace,
    p: Pipelines,
    la: *const weights.LinearAttention,
    conv_state: metal.Buffer,
    recurrent_state: metal.Buffer,
    x: metal.Buffer,
    y: metal.Buffer,
) !void {
    // The kernels hard-code these shapes.
    if (la.in_qkv.out_dim != conv_dim or la.in_z.out_dim != value_dim or la.in_a.out_dim != v_heads or
        la.in_b.out_dim != v_heads or la.out_proj.in_dim != value_dim or la.out_proj.out_dim != hidden)
        return error.InvalidLinearAttention;
    if (conv_state.length < conv_state_bytes or recurrent_state.length < recurrent_state_bytes) return error.InputBufferTooSmall;

    const qkv = try ws.scratch(conv_dim * 2);
    const z = try ws.scratch(value_dim * 2);
    const a = try ws.scratch(v_heads * 2);
    const b = try ws.scratch(v_heads * 2);
    const conv = try ws.scratch(conv_dim * 2);
    const g = try ws.scratch(v_heads * 4);
    const beta = try ws.scratch(v_heads * 2);
    const core = try ws.scratch(value_dim * 2);
    const normed = try ws.scratch(value_dim * 2);

    try linear.encode(ws, p.linear, la.in_qkv, x, qkv);
    try linear.encode(ws, p.linear, la.in_z, x, z);
    try linear.encode(ws, p.linear, la.in_a, x, a);
    try linear.encode(ws, p.linear, la.in_b, x, b);
    ws.barrier();
    try ws.cmd.dispatch1D(p.conv, &.{ qkv, conv_state, la.conv_weight, conv }, conv_dim);
    try ws.cmd.dispatch1D(p.gates, &.{ a, b, la.a_log_f32, la.dt_bias, g, beta, try ws.u32buf(v_heads) }, v_heads);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.qk_norm, &.{ conv, try ws.f32buf(qk_eps) }, 2 * k_heads * 32, 32);
    ws.barrier();
    // One SIMD group per 8 value rows; the kernel assumes 64-thread groups.
    try ws.cmd.dispatch1DWithThreadgroup(p.recurrence, &.{ conv, g, beta, recurrent_state, core }, v_heads * head_dim / 8 * 32, 64);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.norm, &.{ core, z, la.norm, normed, try ws.f32buf(eps) }, v_heads * 32, 32);
    ws.barrier();
    try linear.encode(ws, p.linear, la.out_proj, normed, y);
}

test "gated deltanet decode matches mlx-lm bit for bit over three tokens" {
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

    // The draw order matches testdata/gdn_golden.py.
    const steps = 3;
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x47444E };
    const xs = try bufs.bf16(&rng, steps * hidden, 125, 4, null);
    var la: weights.LinearAttention = undefined;
    la.in_qkv = try bufs.q4(&rng, 1, conv_dim, hidden);
    la.in_z = try bufs.q4(&rng, 1, value_dim, hidden);
    la.in_b = try bufs.q4(&rng, 1, v_heads, hidden);
    la.in_a = try bufs.q4(&rng, 1, v_heads, hidden);
    la.out_proj = try bufs.q4(&rng, 1, hidden, value_dim);
    la.conv_weight = try bufs.bf16(&rng, conv_dim * 4, 123, 4, null);
    // q, k and v head 0 take conv weights scaled by 2^-12: their mean squares
    // come near the norms' eps, so eps counts.
    for ([_]usize{ 0, k_heads * head_dim, 2 * k_heads * head_dim }) |c| {
        for (la.conv_weight.slice(u16)[c * 4 ..][0 .. head_dim * 4]) |*v| v.* -= 12 << 7;
    }
    const a_log = try bufs.bf16(&rng, v_heads, 123, 3, true);
    la.a_log_f32 = try bufs.alloc(v_heads * 4);
    for (a_log.slice(u16)[0..v_heads], la.a_log_f32.slice(u32)[0..v_heads]) |h, *f| f.* = @as(u32, h) << 16;
    la.dt_bias = try bufs.bf16(&rng, v_heads, 125, 3, null);
    la.norm = try bufs.bf16(&rng, head_dim, 126, 2, false);
    const conv_state = try bufs.bf16(&rng, 3 * conv_dim, 125, 4, null);
    const state_bf16 = try bufs.bf16(&rng, v_heads * head_dim * head_dim, 120, 4, null);
    const state = try bufs.alloc(recurrent_state_bytes);
    for (state_bf16.slice(u16)[0 .. v_heads * head_dim * head_dim], state.slice(u32)[0 .. v_heads * head_dim * head_dim]) |h, *f| f.* = @as(u32, h) << 16;
    const x = try bufs.alloc(hidden * 2);
    const y = try bufs.alloc(steps * hidden * 2);
    const y_step = try bufs.alloc(hidden * 2);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    for (0..steps) |t| {
        @memcpy(x.slice(u16)[0..hidden], xs.slice(u16)[t * hidden ..][0..hidden]);
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encode(&ws, p, &la, conv_state, state, x, y_step);
        try ws.commitAndWait();
        @memcpy(y.slice(u16)[t * hidden ..][0..hidden], y_step.slice(u16)[0..hidden]);
    }

    // y bf16 [3, 2048]; later tokens read the states the earlier ones wrote.
    // Then the f32 state rows 0-7 of head 0 and 120-127 of head 31, which a
    // reordered sum changes long before it shows in a BF16 output.
    const golden = @embedFile("testdata/gdn-mlx.bin");
    const rows_bytes = 8 * head_dim * 4;
    try std.testing.expectEqual(steps * hidden * 2 + 2 * rows_bytes, golden.len);
    for (0..steps) |t| {
        try std.testing.expectEqualSlices(u8, golden[t * hidden * 2 ..][0 .. hidden * 2], std.mem.sliceAsBytes(y.slice(u16)[t * hidden ..][0..hidden]));
    }
    const state_bytes = std.mem.sliceAsBytes(state.slice(f32)[0 .. v_heads * head_dim * head_dim]);
    const g_state = golden[steps * hidden * 2 ..];
    try std.testing.expectEqualSlices(u8, g_state[0..rows_bytes], state_bytes[0..rows_bytes]);
    try std.testing.expectEqualSlices(u8, g_state[rows_bytes..], state_bytes[state_bytes.len - rows_bytes ..]);
}
