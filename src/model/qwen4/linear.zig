//! Qwen4 q4 projections for one decode token. They take MLX's kernel for each
//! shape (qwen4_linear.metal), so outputs match mlx-lm bit for bit.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const Q4 = @import("weights.zig").Q4;

const threads_per_threadgroup = 64;
const rows_per_threadgroup = 8;

pub const Pipelines = struct {
    fast: metal.Pipeline,
    slow: metal.Pipeline,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var fast = try device.createPipeline(library, "qwen4_qmv_fast_bf16");
        errdefer fast.destroy();
        return .{ .fast = fast, .slow = try device.createPipeline(library, "qwen4_qmv_bf16") };
    }

    pub fn deinit(self: *Pipelines) void {
        self.fast.destroy();
        self.slow.destroy();
    }
};

/// y[out_dim] = q · x[in_dim], BF16 in and out. MLX takes qmv_fast when
/// in_dim % 512 == 0 (any out_dim). The qmv kernel covers only in_dim % 256
/// == 0 with out_dim % 8 == 0 (the K=256 W_up); other shapes take kernels,
/// such as qmv_quad for in_dim 64 and 128, that are not ported.
pub fn encode(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, y: metal.Buffer) !void {
    const fast = q.in_dim % 512 == 0;
    const slow = q.in_dim % 256 == 0 and q.out_dim % rows_per_threadgroup == 0;
    if (q.experts != 1 or q.out_dim == 0 or !(fast or slow)) return error.UnsupportedQuantization;
    if (x.length < @as(usize, q.in_dim) * 2) return error.InputBufferTooSmall;
    if (y.length < @as(usize, q.out_dim) * 2) return error.OutputBufferTooSmall;
    const groups = std.math.divCeil(usize, q.out_dim, rows_per_threadgroup) catch unreachable;
    try ws.cmd.dispatch1DWithThreadgroup(
        if (fast) p.fast else p.slow,
        &.{ q.weight, q.scales, q.biases, x, y, try ws.u32buf(q.in_dim), try ws.u32buf(q.out_dim) },
        groups * threads_per_threadgroup,
        threads_per_threadgroup,
    );
}
