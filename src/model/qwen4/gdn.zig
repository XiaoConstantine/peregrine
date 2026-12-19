//! Qwen4 Gated DeltaNet (linear attention; mlx-lm qwen4_exp GatedDeltaNet;
//! kernels in qwen4_gdn.metal and qwen4_linear.metal). Each layer keeps two
//! states across tokens: the last three conv inputs (BF16 [3, 8192]) and the
//! recurrent state (f32 [32, 128, 128]); `encodeRows` reads and updates both
//! in place. Over several rows MLX computes each row of the conv, gates,
//! norms and recurrence as for one, so only the projections change route.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const gpu = @import("gpu.zig");
const inputs = @import("test_inputs.zig");
const Inputs = @import("prepared.zig").Inputs;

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

// For each of the three pending steps, keep all FP32 deltas and
// scales and one BF16 key per key head. See Qwen4GdnUpdate in Metal.
pub const update_bytes = 3 * ((value_dim + v_heads) * 4 + k_heads * head_dim * 2);

pub const Updates = struct {
    buffer: metal.Buffer,
    phase: u2 = 0,
};

pub const State = struct { conv: metal.Buffer, recurrent: metal.Buffer };

pub const Pipelines = struct {
    conv: metal.Pipeline,
    gates: metal.Pipeline,
    qk_norm: metal.Pipeline,
    conv_norm: metal.Pipeline,
    project_gates: metal.Pipeline,
    recurrence: metal.Pipeline,
    recurrence_norm: metal.Pipeline,
    recurrence_norm_next: metal.Pipeline,
    recurrence_norm_shared: metal.Pipeline,
    update: [4]metal.Pipeline,
    norm: metal.Pipeline,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var conv = try device.createPipeline(library, "qwen4_gdn_conv_bf16");
        errdefer conv.destroy();
        var gates = try device.createPipeline(library, "qwen4_gdn_gates");
        errdefer gates.destroy();
        var qk_norm = try device.createPipeline(library, "qwen4_gdn_qk_norm_bf16");
        errdefer qk_norm.destroy();
        var conv_norm = try device.createPipeline(library, "qwen4_gdn_conv_norm");
        errdefer conv_norm.destroy();
        var project_gates = try device.createPipeline(library, "qwen4_gdn_project_gates");
        errdefer project_gates.destroy();
        const name = if (gpu.Family.of(device).m5Ultra()) "qwen4_gdn_recurrence_8_bf16" else "qwen4_gdn_recurrence_bf16";
        var recurrence = try device.createPipelineWithBoolConstants(library, name, &.{
            .{ .index = 4, .value = false }, .{ .index = 5, .value = false }, .{ .index = 7, .value = false },
        });
        errdefer recurrence.destroy();
        var recurrence_norm = try device.createPipelineWithBoolConstants(library, "qwen4_gdn_recurrence_8_bf16", &.{
            .{ .index = 4, .value = true }, .{ .index = 5, .value = false }, .{ .index = 7, .value = false },
        });
        errdefer recurrence_norm.destroy();
        var recurrence_norm_next = try device.createPipelineWithBoolConstants(library, "qwen4_gdn_recurrence_8_bf16", &.{
            .{ .index = 4, .value = true }, .{ .index = 5, .value = true }, .{ .index = 7, .value = true },
        });
        errdefer recurrence_norm_next.destroy();
        var recurrence_norm_shared = try device.createPipelineWithBoolConstants(library, "qwen4_gdn_recurrence_8_bf16", &.{
            .{ .index = 4, .value = true }, .{ .index = 5, .value = true }, .{ .index = 7, .value = false },
        });
        errdefer recurrence_norm_shared.destroy();
        var update: [4]metal.Pipeline = undefined;
        inline for (&update, 0..) |*pipe, i| {
            errdefer for (update[0..i]) |*done| done.destroy();
            pipe.* = try device.createPipelineWithBoolConstants(library, std.fmt.comptimePrint("qwen4_gdn_update_{d}", .{i + 1}), &.{
                .{ .index = 4, .value = true }, .{ .index = 5, .value = true }, .{ .index = 7, .value = true },
            });
        }
        errdefer for (&update) |*pipe| pipe.destroy();
        var norm = try device.createPipeline(library, "qwen4_gdn_norm_bf16");
        errdefer norm.destroy();
        return .{
            .conv = conv,
            .gates = gates,
            .qk_norm = qk_norm,
            .conv_norm = conv_norm,
            .project_gates = project_gates,
            .recurrence = recurrence,
            .recurrence_norm = recurrence_norm,
            .recurrence_norm_next = recurrence_norm_next,
            .recurrence_norm_shared = recurrence_norm_shared,
            .update = update,
            .norm = norm,
            .linear = try linear.Pipelines.init(device, library),
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.conv.destroy();
        self.gates.destroy();
        self.qk_norm.destroy();
        self.conv_norm.destroy();
        self.project_gates.destroy();
        self.recurrence.destroy();
        self.recurrence_norm.destroy();
        self.recurrence_norm_next.destroy();
        self.recurrence_norm_shared.destroy();
        for (&self.update) |*pipe| pipe.destroy();
        self.norm.destroy();
        self.linear.deinit();
    }
};

/// y[2048] = gdn(x[2048]), BF16; `x` and `y` must not alias.
pub fn encode(ws: *metal.Workspace, p: Pipelines, la: *const weights.LinearAttention, conv_state: metal.Buffer, recurrent_state: metal.Buffer, x: metal.Buffer, y: metal.Buffer) !void {
    return encodeRows(ws, p, la, conv_state, recurrent_state, 1, x, y);
}

/// Refuses, as encodeRows does, `rows` rows whose routes are not ported.
pub fn checkRows(p: Pipelines, la: *const weights.LinearAttention, rows: u32) !void {
    for ([_]weights.Q4{ la.in_qkv, la.in_z, la.in_a, la.in_b, la.out_proj }) |q| try linear.checkRows(p.linear, q, rows);
}

/// y[rows, 2048] = gdn(x[rows, 2048]) as one mlx-lm call over `rows` tokens.
pub fn encodeRows(
    ws: *metal.Workspace,
    p: Pipelines,
    la: *const weights.LinearAttention,
    conv_state: metal.Buffer,
    recurrent_state: metal.Buffer,
    rows: u32,
    x: metal.Buffer,
    y: metal.Buffer,
) !void {
    return encodeInto(ws, p, la, .{ .conv = conv_state, .recurrent = recurrent_state }, null, rows, x, y);
}

/// A queued decode can preserve the input state by writing the next one
/// separately. The other schedules update the input state in place.
pub fn encodeInto(ws: *metal.Workspace, p: Pipelines, la: *const weights.LinearAttention, state: State, next: ?State, rows: u32, x: metal.Buffer, y: metal.Buffer) !void {
    const conv_state = state.conv;
    const recurrent_state = state.recurrent;
    // The kernels hard-code these shapes.
    if (la.in_qkv.out_dim != conv_dim or la.in_z.out_dim != value_dim or la.in_a.out_dim != v_heads or
        la.in_b.out_dim != v_heads or la.out_proj.in_dim != value_dim or la.out_proj.out_dim != hidden)
        return error.InvalidLinearAttention;
    if (rows == 0) return error.InvalidLinearAttention;
    if (conv_state.length < conv_state_bytes or recurrent_state.length < recurrent_state_bytes) return error.InputBufferTooSmall;

    if (p.linear.family.m5Ultra() and rows == 1 and la.in_a.in_dim == hidden and la.in_b.in_dim == hidden) {
        return encodeBatch(ws, p, la, &.{.{ .src = state, .dst = next }}, x, y, null);
    }
    if (next != null) return error.InvalidLinearAttention;

    return encodeSegments(ws, p, la, &.{state}, &.{rows}, &.{}, rows, x, y);
}

/// Share projections and normalizations, but keep each convolution window
/// and recurrent scan inside one prompt, with its own state and time origin.
pub fn encodeSegments(ws: *metal.Workspace, p: Pipelines, la: *const weights.LinearAttention, states: []const State, lengths: []const u32, splits: []const linear.Segment, rows: u32, x: metal.Buffer, y: metal.Buffer) !void {
    if (states.len != lengths.len or states.len == 0) return error.InvalidBatch;
    const qkv = try ws.scratch(rows * conv_dim * 2);
    const z = try ws.scratch(rows * value_dim * 2);
    const conv = try ws.scratch(rows * conv_dim * 2);
    const g = try ws.scratch(rows * v_heads * 4);
    const beta = try ws.scratch(rows * v_heads * 2);

    // The output gate is first consumed by the final RMSNorm. On the Ultra
    // a large NAX product can run alongside the scalar FP32 recurrence.
    const ultra = p.linear.family.m5Ultra();
    const overlap_z = ultra and rows >= 128;
    try linear.encodeSegments(ws, p.linear, la.in_qkv, x, rows, qkv, splits);
    if (!overlap_z) try linear.encodeSegments(ws, p.linear, la.in_z, x, rows, z, splits);
    const a = try ws.scratch(rows * v_heads * 2);
    const b = try ws.scratch(rows * v_heads * 2);
    try linear.encodeSegments(ws, p.linear, la.in_a, x, rows, a, splits);
    try linear.encodeSegments(ws, p.linear, la.in_b, x, rows, b, splits);
    ws.barrier();
    var start: u32 = 0;
    for (states, lengths) |st, n| {
        try gpu.dispatchRow(ws, p.conv, start, &.{ qkv, st.conv, la.conv_weight, conv, try ws.u32buf(n) }, &.{ conv_dim * 2, 0, 0, conv_dim * 2, 0 }, conv_dim * ((n + 15) / 16), 128);
        start += n;
    }
    try ws.cmd.dispatch1D(p.gates, &.{ a, b, la.a_log_f32, la.dt_bias, g, beta, try ws.u32buf(rows * v_heads) }, rows * v_heads);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.qk_norm, &.{ conv, try ws.f32buf(qk_eps) }, rows * 2 * k_heads * 32, 32);
    ws.barrier();
    // Convolution finished reading qkv before the barrier. Both of its
    // buffers are wide enough for the smaller value projection.
    const core = qkv;
    const lanes: u32 = if (ultra) 8 else 4;
    start = 0;
    for (states, lengths) |st, n| {
        try gpu.dispatchRow(ws, p.recurrence, start, &.{ conv, g, beta, st.recurrent, core, try ws.u32buf(n) }, &.{ conv_dim * 2, v_heads * 4, v_heads * 2, 0, value_dim * 2, 0 }, v_heads * head_dim * lanes, if (ultra) 256 else 64);
        start += n;
    }
    if (overlap_z) try linear.encodeSegments(ws, p.linear, la.in_z, x, rows, z, splits);
    ws.barrier();
    const normed = conv; // Recurrence was the last reader.
    try ws.cmd.dispatch1DWithThreadgroup(p.norm, &.{ core, z, la.norm, normed, try ws.f32buf(eps) }, rows * v_heads * 32, 32);
    ws.barrier();
    try linear.encodeSegments(ws, p.linear, la.out_proj, normed, rows, y, splits);
}

pub const Stream = struct {
    src: State,
    dst: ?State,
    updates: ?Updates = null,
    layer: usize = 0,
};

/// Batch the projections, then address each stream's two independent
/// states. Neither convolution nor recurrence advances across streams.
pub fn encodeBatch(ws: *metal.Workspace, p: Pipelines, la: *const weights.LinearAttention, streams: []const Stream, x: metal.Buffer, y: metal.Buffer, prep: ?*const Inputs) !void {
    if (streams.len == 0 or streams.len > gpu.max_batch) return error.InvalidBatch;
    const rows: u32 = @intCast(streams.len);
    const qkv = try ws.scratch(rows * conv_dim * 2);
    const z = try ws.scratch(rows * value_dim * 2);
    const g = try ws.scratch(rows * v_heads * 4);
    const beta = try ws.scratch(rows * v_heads * 2);
    const normed = try ws.scratch(rows * value_dim * 2);

    const a = la.in_a;
    const b = la.in_b;
    try gpu.dispatchRows(ws, p.project_gates, &.{
        a.weight, a.scales,     a.biases,   b.weight, b.scales, b.biases,
        x,        la.a_log_f32, la.dt_bias, g,        beta,
    }, v_heads * 32, 32, rows);
    const inplace = rows == 1 and streams[0].dst == null;
    if (prep) |pr| {
        const packed_x = try pr.prepareDense(ws, x, rows, hidden);
        ws.barrier();
        try pr.project(ws, la.in_qkv, packed_x, rows, qkv, false);
        try pr.project(ws, la.in_z, packed_x, rows, z, false);
    } else {
        try linear.encodeBatch(ws, p.linear, la.in_qkv, x, rows, qkv);
        // An in-place update materializes convolved QKV. Overlap Z
        // with convolution and Q/K normalization on that path.
        if (inplace) ws.barrier();
        try linear.encodeBatch(ws, p.linear, la.in_z, x, rows, z);
    }
    const conv = if (inplace) try ws.scratch(conv_dim * 2) else qkv;
    if (inplace) {
        try ws.cmd.dispatch1DWithThreadgroup(p.conv_norm, &.{ qkv, streams[0].src.conv, la.conv_weight, conv, try ws.f32buf(qk_eps) }, conv_dim / 4, 32);
    }
    ws.barrier();
    // One 1024-thread group per value head for the fused RMSNormGated.
    const threads = 8 * head_dim;
    for (streams, 0..) |stream, i| {
        const args = [_]metal.Buffer{ conv, g, beta, stream.src.recurrent, normed, try ws.u32buf(1), z, la.norm, try ws.f32buf(eps) };
        if (inplace) {
            try ws.cmd.dispatch1DWithThreadgroup(p.recurrence_norm, &args, v_heads * threads, threads);
        } else {
            const dst = stream.dst orelse return error.InvalidLinearAttention;
            if (dst.conv.length < conv_state_bytes or dst.recurrent.length < recurrent_state_bytes) return error.OutputBufferTooSmall;
            // Never bind a shared matrix twice. The in-place variant has
            // separate convolution histories but no second state argument.
            const shared = stream.src.recurrent.handle == dst.recurrent.handle;
            const buffers = args ++ [_]metal.Buffer{ stream.src.conv, la.conv_weight, dst.conv, try ws.f32buf(qk_eps), dst.recurrent };
            const strides = [_]usize{ conv_dim * 2, v_heads * 4, v_heads * 2, 0, value_dim * 2, 0, value_dim * 2, 0, 0, 0, 0, 0, 0, 0 };
            if (stream.updates) |u| {
                if (!shared or stream.layer >= u.buffer.length / update_bytes) return error.InvalidLinearAttention;
                // Only the compact update log has a per-layer offset. All
                // other arguments use the same stream strides as above.
                var indexed: [buffers.len]metal.IndexedBuffer = undefined;
                for (buffers, strides, 0..) |buffer, stride, j| indexed[j] = .{ .index = j, .buffer = buffer, .offset = i * stride };
                indexed[13] = .{ .index = 13, .buffer = u.buffer, .offset = stream.layer * update_bytes };
                try ws.cmd.dispatchThreadgroups3D(p.update[u.phase], &indexed, .{ .x = v_heads }, .{ .x = threads });
                continue;
            }
            const n = buffers.len - @as(usize, @intFromBool(shared));
            const pipeline = if (shared) p.recurrence_norm_shared else p.recurrence_norm_next;
            try gpu.dispatchRow(ws, pipeline, i, buffers[0..n], strides[0..n], v_heads * threads, threads);
        }
    }
    ws.barrier();
    if (prep) |pr| {
        const packed_out = try pr.prepareDense(ws, normed, rows, value_dim);
        ws.barrier();
        return pr.project(ws, la.out_proj, packed_out, rows, y, false);
    }
    try linear.encodeBatch(ws, p.linear, la.out_proj, normed, rows, y);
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
    const la = try drawLayer(&bufs, &rng);
    const conv_state = try bufs.bf16(&rng, 3 * conv_dim, 125, 4, null);
    const state_bf16 = try bufs.bf16(&rng, v_heads * head_dim * head_dim, 120, 4, null);
    const state = try bufs.alloc(recurrent_state_bytes);
    for (state_bf16.slice(u16)[0 .. v_heads * head_dim * head_dim], state.slice(u32)[0 .. v_heads * head_dim * head_dim]) |h, *f| f.* = @as(u32, h) << 16;
    const x = try bufs.alloc(hidden * 2);
    const y = try bufs.alloc(steps * hidden * 2);
    const y_step = try bufs.alloc(hidden * 2);
    const queued_y = try bufs.alloc(hidden * 2);
    const queued: State = .{ .conv = try bufs.alloc(conv_state_bytes), .recurrent = try bufs.alloc(recurrent_state_bytes) };

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    for (0..steps) |t| {
        @memcpy(x.slice(u16)[0..hidden], xs.slice(u16)[t * hidden ..][0..hidden]);
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        if (p.linear.family.m5Ultra()) {
            // Read the same state both ways. Q/K head pairs may only
            // publish one history, and the input must remain unchanged.
            const src: State = .{ .conv = conv_state, .recurrent = state };
            try encodeInto(&ws, p, &la, src, queued, 1, x, queued_y);
            try ws.commitAndWait();
            ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        }
        try encode(&ws, p, &la, conv_state, state, x, y_step);
        try ws.commitAndWait();
        if (p.linear.family.m5Ultra()) {
            try std.testing.expectEqualSlices(u16, y_step.slice(u16), queued_y.slice(u16));
            try std.testing.expectEqualSlices(u16, conv_state.slice(u16), queued.conv.slice(u16));
            try std.testing.expectEqualSlices(u32, state.slice(u32), queued.recurrent.slice(u32));
        }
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

test "deferred GDN updates reproduce every output and the full FP32 matrix at each writeback" {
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
    var rng: inputs.Stream = .{ .s = 0x47444e34 };
    const la = try drawLayer(&bufs, &rng);
    const x = try bufs.alloc(hidden * 2);
    const want = try bufs.alloc(hidden * 2);
    const got = try bufs.alloc(hidden * 2);
    const conv = try bufs.bf16(&rng, 3 * conv_dim, 125, 4, null);
    const original = try bufs.alloc(recurrent_state_bytes);
    const base = try bufs.alloc(recurrent_state_bytes);
    const history = [2]metal.Buffer{ try bufs.alloc(conv_state_bytes), try bufs.alloc(conv_state_bytes) };
    @memcpy(history[0].slice(u8), conv.slice(u8));
    for (original.slice(u32)) |*word| word.* = @as(u32, @truncate(rng.next() & 0x807fffff)) | (120 << 23);
    @memcpy(base.slice(u8), original.slice(u8));
    // Write the middle layer only. Poison both neighbours and unused
    // records so the first step of a new cycle cannot reuse stale terms.
    const records = try bufs.alloc(3 * update_bytes);
    @memset(records.slice(u8), 0xff);
    var committed: [32]u8 = undefined;
    const Hash = std.crypto.hash.sha2.Sha256;
    for (0..8) |step| {
        rng.bf16(x.slice(u16), 125, 4, null);
        const phase: u2 = @truncate(step);
        if (phase == 0) Hash.hash(base.slice(u8), &committed, .{});
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        {
            errdefer ws.abort();
            try encode(&ws, p, &la, conv, original, x, want);
            const stream = Stream{
                .src = .{ .conv = history[step % 2], .recurrent = base },
                .dst = .{ .conv = history[1 - step % 2], .recurrent = base },
                .updates = .{ .buffer = records, .phase = phase },
                .layer = 1,
            };
            try encodeBatch(&ws, p, &la, &.{stream}, x, got, null);
        }
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u16, want.slice(u16), got.slice(u16));
        try std.testing.expectEqualSlices(u16, conv.slice(u16), history[1 - step % 2].slice(u16));
        if (phase == 3) {
            try std.testing.expectEqualSlices(u32, original.slice(u32), base.slice(u32));
        } else {
            var actual: [32]u8 = undefined;
            Hash.hash(base.slice(u8), &actual, .{});
            try std.testing.expectEqual(committed, actual);
        }
    }
    const bytes = records.slice(u8);
    try std.testing.expect(std.mem.allEqual(u8, bytes[0..update_bytes], 0xff));
    try std.testing.expect(std.mem.allEqual(u8, bytes[2 * update_bytes ..], 0xff));
}

test "gated deltanet over several rows matches mlx-lm bit for bit" {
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

    // The draw order and digests match testdata/gdn_rows_golden.py.
    const cases = if (f.m5Ultra()) [_]struct { u32, *const [64]u8 }{
        .{ 2, "a304155a7b654a8889c45e576c5f9744cf72750fc86690d711ffa70342f3eab4" },
        .{ 3, "52da75b66eac305c68b75d1f0e58cdcb6555dc78610f51b7637b36c1a7171e5e" },
        .{ 9, "4ec3b702bee3cbddcc77cfbbbd262e08a515071642abba777883e8c7540296dd" },
        .{ 13, "a32d6b8be7fb9cdd9eab4c89480898c8445749837260744317b8d450da1aaeea" },
        .{ 17, "ef044e02ad5d47080df0135f2b91469b8ba915ca2cd8bbb5e2ddb393361a2655" },
        .{ 18, "8f0e3749b15cd06426ed545279b971e97f628938131c59ef826e4298d88399d4" },
        .{ 19, "1bfc972eeca029aeb7c3cf0b2544a2f68ccae3376e39a6118bdc0e151540a1dd" },
        .{ 64, "ce3861dc5c9260365246781631c0197b3605036d7bf7b5c3d80b05f0d85cd479" },
        .{ 128, "6cd8cefbaa4a091fc1eab09253e9a0abfed9bc210e3f9afc7e0f36cc20d80f18" },
    } else [_]struct { u32, *const [64]u8 }{
        .{ 2, "c470965bf388a81eadf83b511ee79aacc2b72952d4e342b9278c778fa2e1bc71" },
        .{ 3, "bda98117e7ac4b8b0502bb6d2593bc1c7c072d54edf70d26cb11494766f5d525" },
        .{ 9, "3bdbeb7a4d7de41e32aad35b5a3cb06ed5a0527a72468438b93ed00f947c5268" },
        .{ 13, "c030ac47f03610ecbce5604484b8d99fd4473a51795d32b3cdc6dc6c7b8911f0" },
        .{ 17, "2a3d905c1d98e08a3b4d94c2aa613f1f309527bae789592bde865db74ac0ff90" },
        .{ 18, "e30ade46954e0c1aa6598226c658a531b83530cc94ec0ad07416453a95827a02" },
        .{ 19, "51a5eab68c96363b05ada1ba256e4a979847e11beace27991ffe7988b0cd3880" },
        .{ 64, "a1d3a999de28a440a06b18b4244be5a4b3cff5548107ecf46902b5bd31074e84" },
        .{ 128, "dc442d22ef9b65cfd75e3f8ee3960389936dda0215757f6845a9ec6581fdf480" },
    };
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x47444E };
    const la = try drawLayer(&bufs, &rng);
    const n_state = v_heads * head_dim * head_dim;
    for (cases) |c| {
        const rows, const want = c;
        var case_bufs: inputs.Buffers = .{ .device = &device };
        defer case_bufs.deinit();
        const x = try case_bufs.bf16(&rng, rows * hidden, 125, 4, null);
        const conv_state = try case_bufs.bf16(&rng, 3 * conv_dim, 125, 4, null);
        const state_bf16 = try case_bufs.bf16(&rng, n_state, 120, 4, null);
        const state = try case_bufs.alloc(recurrent_state_bytes);
        for (state_bf16.slice(u16)[0..n_state], state.slice(u32)[0..n_state]) |h, *v| v.* = @as(u32, h) << 16;
        const y = try case_bufs.alloc(rows * hidden * 2);
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeRows(&ws, p, &la, conv_state, state, rows, x, y);
        try ws.commitAndWait();

        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(y.slice(u8)[0 .. rows * hidden * 2]);
        h.update(conv_state.slice(u8)[0..conv_state_bytes]);
        h.update(state.slice(u8)[0..recurrent_state_bytes]);
        const digest = std.fmt.bytesToHex(h.finalResult(), .lower);
        std.testing.expectEqualStrings(want, &digest) catch |err| {
            std.debug.print("{d} rows differ from mlx-lm\n", .{rows});
            return err;
        };
    }
}

/// The layer gdn_golden.py and gdn_rows_golden.py draw.
fn drawLayer(bufs: *inputs.Buffers, rng: *inputs.Stream) !weights.LinearAttention {
    var la: weights.LinearAttention = undefined;
    la.in_qkv = try bufs.q4(rng, 1, conv_dim, hidden);
    la.in_z = try bufs.q4(rng, 1, value_dim, hidden);
    la.in_b = try bufs.q4(rng, 1, v_heads, hidden);
    la.in_a = try bufs.q4(rng, 1, v_heads, hidden);
    la.out_proj = try bufs.q4(rng, 1, hidden, value_dim);
    la.conv_weight = try bufs.bf16(rng, conv_dim * 4, 123, 4, null);
    // q, k and v head 0 take conv weights scaled by 2^-12: their mean squares
    // come near the norms' eps, so eps counts.
    for ([_]usize{ 0, k_heads * head_dim, 2 * k_heads * head_dim }) |c| {
        for (la.conv_weight.slice(u16)[c * 4 ..][0 .. head_dim * 4]) |*v| v.* -= 12 << 7;
    }
    const a_log = try bufs.bf16(rng, v_heads, 123, 3, true);
    la.a_log_f32 = try bufs.alloc(v_heads * 4);
    for (a_log.slice(u16)[0..v_heads], la.a_log_f32.slice(u32)[0..v_heads]) |h, *f| f.* = @as(u32, h) << 16;
    la.dt_bias = try bufs.bf16(rng, v_heads, 125, 3, null);
    la.norm = try bufs.bf16(rng, head_dim, 126, 2, false);
    return la;
}
