//! Qwen4 q4 projections for one decode token. They take MLX's kernel for each
//! shape (qwen4_linear.metal), so outputs match mlx-lm bit for bit.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const Q4 = @import("weights.zig").Q4;

const threads_per_threadgroup = 64;
const rows_per_threadgroup = 8;

pub const Pipelines = struct {
    fast: metal.Pipeline,
    gather: metal.Pipeline,
    slow: metal.Pipeline,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var fast = try device.createPipelineWithBoolConstants(library, "qwen4_qmv_fast_bf16", &.{.{ .index = 0, .value = false }});
        errdefer fast.destroy();
        var gather = try device.createPipelineWithBoolConstants(library, "qwen4_qmv_fast_bf16", &.{.{ .index = 0, .value = true }});
        errdefer gather.destroy();
        return .{ .fast = fast, .gather = gather, .slow = try device.createPipeline(library, "qwen4_qmv_bf16") };
    }

    pub fn deinit(self: *Pipelines) void {
        self.fast.destroy();
        self.gather.destroy();
        self.slow.destroy();
    }
};

/// y[out_dim] = q · x[in_dim], BF16 in and out. MLX takes qmv_fast when
/// in_dim % 512 == 0 (any out_dim). The qmv kernel covers only in_dim % 256
/// == 0 with out_dim % 8 == 0 (the K=256 W_up). Other shapes are
/// unsupported here; MLX uses qmv_quad for in_dim 64 and 128.
pub fn encode(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, y: metal.Buffer) !void {
    const fast = q.in_dim % 512 == 0;
    const slow = q.in_dim % 256 == 0 and q.out_dim % rows_per_threadgroup == 0;
    if (q.experts != 1 or q.out_dim == 0 or !(fast or slow)) return error.UnsupportedQuantization;
    if (x.length < @as(usize, q.in_dim) * 2) return error.InputBufferTooSmall;
    if (y.length < @as(usize, q.out_dim) * 2) return error.OutputBufferTooSmall;
    return dispatch(ws, if (fast) p.fast else p.slow, q, &.{}, x, y, 1);
}

/// MLX's gather_qmv_fast for one token: slot i projects x + i * x_stride (in
/// elements; 0 shares one input) with expert experts[i] into
/// y[i * out_dim ..]. `experts` holds `count` u32 expert ids.
pub fn encodeExperts(ws: *metal.Workspace, p: Pipelines, q: Q4, experts: metal.Buffer, count: u32, x: metal.Buffer, x_stride: u32, y: metal.Buffer) !void {
    if (q.in_dim % 512 != 0 or q.out_dim % rows_per_threadgroup != 0 or count == 0) return error.UnsupportedQuantization;
    if (experts.length < @as(usize, count) * 4) return error.InputBufferTooSmall;
    if (x.length < (@as(usize, count - 1) * x_stride + q.in_dim) * 2) return error.InputBufferTooSmall;
    if (y.length < @as(usize, count) * q.out_dim * 2) return error.OutputBufferTooSmall;
    return dispatch(ws, p.gather, q, &.{ experts, try ws.u32buf(x_stride) }, x, y, count);
}

fn dispatch(ws: *metal.Workspace, pipeline: metal.Pipeline, q: Q4, extra: []const metal.Buffer, x: metal.Buffer, y: metal.Buffer, slots: u32) !void {
    var buffers: [9]metal.Buffer = undefined;
    const base = [_]metal.Buffer{ q.weight, q.scales, q.biases, x, y, try ws.u32buf(q.in_dim), try ws.u32buf(q.out_dim) };
    @memcpy(buffers[0..base.len], &base);
    @memcpy(buffers[base.len..][0..extra.len], extra);
    const groups = std.math.divCeil(usize, q.out_dim, rows_per_threadgroup) catch unreachable;
    try ws.cmd.dispatch1DWithThreadgroup(
        pipeline,
        buffers[0 .. base.len + extra.len],
        groups * slots * threads_per_threadgroup,
        threads_per_threadgroup,
    );
}
