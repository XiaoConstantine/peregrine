//! Qwen4 sparse MoE for one decode token (mlx-lm qwen4_exp SparseMoeBlock;
//! kernels in qwen4_moe.metal and qwen4_linear.metal). The router picks the
//! top 8 experts in f32; their SwiGLU outputs are summed in f32 with softmax
//! weights, and the gated shared expert is added in BF16.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const inputs = @import("test_inputs.zig");

pub const top_k = 8;
const hidden = 2048;

pub const Pipelines = struct {
    router: metal.Pipeline,
    topk: metal.Pipeline,
    swiglu: metal.Pipeline,
    combine: metal.Pipeline,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var router = try device.createPipeline(library, "qwen4_router_f32");
        errdefer router.destroy();
        var topk = try device.createPipeline(library, "qwen4_moe_topk_f32");
        errdefer topk.destroy();
        var swiglu = try device.createPipeline(library, "qwen4_swiglu_bf16");
        errdefer swiglu.destroy();
        var combine = try device.createPipeline(library, "qwen4_moe_combine_bf16");
        errdefer combine.destroy();
        return .{ .router = router, .topk = topk, .swiglu = swiglu, .combine = combine, .linear = try linear.Pipelines.init(device, library) };
    }

    pub fn deinit(self: *Pipelines) void {
        self.router.destroy();
        self.topk.destroy();
        self.swiglu.destroy();
        self.combine.destroy();
        self.linear.deinit();
    }
};

/// y[2048] = moe(x[2048]), BF16. `x` and `y` must not alias.
pub fn encode(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, y: metal.Buffer) !void {
    const experts = moe.gate_proj.experts;
    const inter = moe.gate_proj.out_dim;
    const shared_inter = moe.shared_gate_proj.out_dim;
    // The router kernel is MLX's gemv configuration for 128 < experts < 4096
    // (from 2048 < 16 * experts MLX keeps all SIMD groups on whole rows), and
    // the top-k kernel tracks at most 32 experts per lane.
    if (moe.gate_proj.in_dim != hidden or experts <= hidden / 16 or experts > 1024 or experts % 4 != 0) return error.InvalidMoe;
    if (x.length < hidden * 2) return error.InputBufferTooSmall;
    if (y.length < hidden * 2) return error.OutputBufferTooSmall;

    const logits = try ws.scratch(experts * 4);
    const ids = try ws.scratch(top_k * 4);
    const probs = try ws.scratch(top_k * 4);
    const gate = try ws.scratch(top_k * inter * 2);
    const up = try ws.scratch(top_k * inter * 2);
    const act = try ws.scratch(top_k * inter * 2);
    const routed = try ws.scratch(top_k * hidden * 2);
    const sh_gate = try ws.scratch(shared_inter * 2);
    const sh_up = try ws.scratch(shared_inter * 2);
    const sh_act = try ws.scratch(shared_inter * 2);
    const shared = try ws.scratch(hidden * 2);
    const sh_scale = try ws.scratch(2);

    const router_groups = std.math.divCeil(usize, experts, 16) catch unreachable;
    try ws.cmd.dispatch1DWithThreadgroup(p.router, &.{ moe.router, x, logits, try ws.u32buf(hidden), try ws.u32buf(experts) }, router_groups * 128, 128);
    try linear.encode(ws, p.linear, moe.shared_gate_proj, x, sh_gate);
    try linear.encode(ws, p.linear, moe.shared_up_proj, x, sh_up);
    try linear.encode(ws, p.linear, moe.shared_expert_gate, x, sh_scale);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.topk, &.{ logits, ids, probs, try ws.u32buf(experts) }, 32, 32);
    try ws.cmd.dispatch1D(p.swiglu, &.{ sh_gate, sh_up, sh_act, try ws.u32buf(shared_inter) }, shared_inter);
    ws.barrier();
    try linear.encodeExperts(ws, p.linear, moe.gate_proj, ids, top_k, x, 0, gate);
    try linear.encodeExperts(ws, p.linear, moe.up_proj, ids, top_k, x, 0, up);
    try linear.encode(ws, p.linear, moe.shared_down_proj, sh_act, shared);
    ws.barrier();
    try ws.cmd.dispatch1D(p.swiglu, &.{ gate, up, act, try ws.u32buf(top_k * inter) }, top_k * inter);
    ws.barrier();
    try linear.encodeExperts(ws, p.linear, moe.down_proj, ids, top_k, act, inter, routed);
    ws.barrier();
    try ws.cmd.dispatch1D(p.combine, &.{ routed, probs, shared, sh_scale, y, try ws.u32buf(hidden) }, hidden);
}

test "sparse MoE matches mlx-lm bit for bit" {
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

    // The real 256 experts: MLX's router gemv changes shape below 129. The
    // draw order matches testdata/moe_golden.py.
    const experts = 256;
    const inter = 512;
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x4D6F45 };
    const x = try bufs.bf16(&rng, hidden, 125, 4, null);
    var moe: weights.Moe = undefined;
    moe.router = try bufs.bf16(&rng, experts * hidden, 118, 4, null);
    // Row 3 copies row 239, this seed's top expert: an exact tie, which MLX's
    // stable sort breaks toward the smaller id.
    const rows = moe.router.slice(u16);
    @memcpy(rows[3 * hidden ..][0..hidden], rows[239 * hidden ..][0..hidden]);
    moe.shared_gate_proj = try bufs.q4(&rng, 1, inter, hidden);
    moe.shared_up_proj = try bufs.q4(&rng, 1, inter, hidden);
    moe.shared_down_proj = try bufs.q4(&rng, 1, hidden, inter);
    moe.shared_expert_gate = try bufs.q4(&rng, 1, 1, hidden);
    moe.gate_proj = try bufs.q4(&rng, experts, inter, hidden);
    moe.up_proj = try bufs.q4(&rng, experts, inter, hidden);
    moe.down_proj = try bufs.q4(&rng, experts, hidden, inter);
    const y = try bufs.alloc(hidden * 2);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
    try encode(&ws, p, &moe, x, y);
    try ws.commitAndWait();

    // Routing alone into shared buffers, so a wrong expert or weight shows up
    // as such before the output comparison.
    const logits = try bufs.alloc(experts * 4);
    const ids = try bufs.alloc(top_k * 4);
    const probs = try bufs.alloc(top_k * 4);
    ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
    try ws.cmd.dispatch1DWithThreadgroup(p.router, &.{ moe.router, x, logits, try ws.u32buf(hidden), try ws.u32buf(experts) }, experts / 16 * 128, 128);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.topk, &.{ logits, ids, probs, try ws.u32buf(experts) }, 32, 32);
    try ws.commitAndWait();

    // ids u32 [8], weights f32 [8], y bf16 [2048].
    const golden = @embedFile("testdata/moe-mlx.bin");
    try std.testing.expectEqual(top_k * 4 * 2 + hidden * 2, golden.len);
    try std.testing.expectEqualSlices(u8, golden[0 .. top_k * 4], std.mem.sliceAsBytes(ids.slice(u32)[0..top_k]));
    try std.testing.expectEqualSlices(u8, golden[top_k * 4 ..][0 .. top_k * 4], std.mem.sliceAsBytes(probs.slice(f32)[0..top_k]));
    try std.testing.expectEqualSlices(u8, golden[top_k * 8 ..], std.mem.sliceAsBytes(y.slice(u16)[0..hidden]));

    // Summation order: MLX adds the eight f32 terms first to last. At d = 0,
    // 1/8 - 1/8 + 2^-29 keeps 2^-29 (BF16 0x3100); any order that adds the
    // tiny term before the cancellation loses it.
    const routed = try bufs.alloc(top_k * hidden * 2);
    @memset(routed.slice(u16)[0 .. top_k * hidden], 0);
    for ([_]u16{ 0x3f80, 0xbf80, 0x3280 }, 0..) |v, i| routed.slice(u16)[i * hidden] = v; // 1, -1, 2^-26
    @memset(probs.slice(f32)[0..top_k], 0.125);
    const shared = try bufs.alloc(hidden * 2);
    @memset(shared.slice(u16)[0..hidden], 0);
    const shared_gate = try bufs.alloc(2);
    shared_gate.slice(u16)[0] = 0;
    ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
    try ws.cmd.dispatch1D(p.combine, &.{ routed, probs, shared, shared_gate, y, try ws.u32buf(hidden) }, hidden);
    try ws.commitAndWait();
    try std.testing.expectEqual(@as(u16, 0x3100), y.slice(u16)[0]);
}
