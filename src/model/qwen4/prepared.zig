//! Q4 inputs reused across many output rows during exact verification.
//! A block holds 512 scaled BF16 values and 32 FP32 bias sums.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const Q4 = @import("weights.zig").Q4;
const Pipe = metal.Pipeline;
const Buffer = metal.Buffer;
const Workspace = metal.Workspace;

pub const Inputs = struct {
    pack: Pipe,
    norm: Pipe,
    dense: [3]Pipe,
    head: [5]Pipe,
    routed: Pipe,

    pub fn init(d: *metal.Device, lib: metal.Library) !Inputs {
        var pack = try d.createPipeline(lib, "qwen4_prepare");
        errdefer pack.destroy();
        var norm = try d.createPipeline(lib, "qwen4_prepare_gdn");
        errdefer norm.destroy();
        var dense: [3]Pipe = undefined;
        inline for (&dense, 0..) |*p, i| {
            errdefer for (dense[0..i]) |*done| done.destroy();
            p.* = try d.createPipeline(lib, std.fmt.comptimePrint("qwen4_prepared_{d}", .{2 + i}));
        }
        errdefer for (&dense) |*done| done.destroy();
        var head: [5]Pipe = undefined;
        inline for (&head, 0..) |*p, i| {
            errdefer for (head[0..i]) |*done| done.destroy();
            p.* = try d.createPipeline(lib, std.fmt.comptimePrint("qwen4_packed_head_{d}", .{4 + i}));
        }
        errdefer for (&head) |*done| done.destroy();
        return .{ .pack = pack, .norm = norm, .dense = dense, .head = head, .routed = try d.createPipeline(lib, "verify_routed_pair") };
    }
    pub fn deinit(self: *Inputs) void {
        self.pack.destroy();
        self.norm.destroy();
        for (&self.dense) |*p| p.destroy();
        for (&self.head) |*p| p.destroy();
        self.routed.destroy();
    }

    pub fn bytes(values: u32) u32 {
        std.debug.assert(values % 512 == 0);
        return (values / 512) * (512 * 2 + 32 * 4);
    }

    // Independent work can run alongside this dispatch. Insert the
    // barrier at the caller before using the result in a projection.
    pub fn prepare(self: *const Inputs, ws: *Workspace, x: Buffer, values: u32) !Buffer {
        const packed_x = try ws.scratch(bytes(values));
        try ws.cmd.dispatch1DWithThreadgroup(self.pack, &.{ x, packed_x }, values / 16, 64);
        return packed_x;
    }

    pub fn project(self: *const Inputs, ws: *Workspace, q: Q4, x: Buffer, count: u32, y: Buffer, vocab: bool) !void {
        if (q.experts != 1 or count < 2 or count > 32 or q.in_dim % 512 != 0 or q.out_dim % 4 != 0 or
            @as(u64, q.in_dim) * q.out_dim > std.math.maxInt(u32)) return error.UnsupportedQuantization;
        if (x.length < bytes(count * q.in_dim)) return error.InputBufferTooSmall;
        if (y.length < count * q.out_dim * 2) return error.OutputBufferTooSmall;
        const args = [_]Buffer{ q.weight, q.scales, q.biases, x, y, try ws.u32buf(q.in_dim), try ws.u32buf(q.out_dim), try ws.u32buf(count) };
        const wide = vocab and count >= 4;
        const cap: u32 = if (wide) 8 else 4;
        const groups = (count + cap - 1) / cap;
        const tile = (count + groups - 1) / groups;
        const features: u32 = if (wide) 4 else 2;
        const pipeline = if (wide) self.head[tile - 4] else self.dense[tile - 2];
        const threads: u32 = if (wide) 32 else 64;
        return @import("gpu.zig").dispatchRows(ws, pipeline, &args, q.out_dim / features * 32, threads, groups);
    }
};
