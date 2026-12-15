//! Q4 inputs reused across many output rows during exact verification.
//! A block holds 512 scaled BF16 values and 32 FP32 bias sums.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const Q4 = @import("weights.zig").Q4;
const Wide = @import("wide.zig").Wide;
const Pipe = metal.Pipeline;
const Buffer = metal.Buffer;
const Workspace = metal.Workspace;

pub const Inputs = struct {
    pack: Pipe,
    norm: Pipe,
    dense: [3]Pipe,
    head: [5]Pipe,
    routed: Pipe,
    cooperative: ?Wide,

    pub fn init(d: *metal.Device, lib: metal.Library, queue: *metal.Queue) !Inputs {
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
        const routed = try d.createPipeline(lib, "verify_routed_pair");
        const cooperative = Wide.init(d, lib, queue, pack, dense[2]) catch |err| fallback: {
            std.log.warn("Qwen4 using vector verification for long proposals ({s})", .{@errorName(err)});
            break :fallback null;
        };
        return .{ .pack = pack, .norm = norm, .dense = dense, .head = head, .routed = routed, .cooperative = cooperative };
    }
    pub fn deinit(self: *Inputs) void {
        if (self.cooperative) |*v| v.deinit();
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

    // Use the cooperative 32-token tile only for long proposals.
    // Smaller ones keep their independent 2-8 row vector reductions.
    pub fn wide(self: *const Inputs, count: u32) bool {
        return count >= 16 and self.cooperative != null;
    }

    pub fn prepareDense(self: *const Inputs, ws: *Workspace, x: Buffer, count: u32, width: u32) !Buffer {
        if (count < 2 or count > 32 or width % 512 != 0 or width == 0) return error.UnsupportedQuantization;
        if (x.length < @as(usize, count) * width * 2) return error.InputBufferTooSmall;
        if (!self.wide(count)) return self.prepare(ws, x, count * width);
        const dst = try ws.scratch(Wide.bytes(width));
        try ws.cmd.dispatch1DWithThreadgroup(self.cooperative.?.pack, &.{ x, dst, try ws.u32buf(width), try ws.u32buf(count) }, width / 16 * 32, 32);
        return dst;
    }

    pub fn project(self: *const Inputs, ws: *Workspace, q: Q4, x: Buffer, count: u32, y: Buffer, vocab: bool) !void {
        if (q.experts != 1 or count < 2 or count > 32 or q.in_dim % 512 != 0 or q.out_dim % 4 != 0 or
            @as(u64, q.in_dim) * q.out_dim > std.math.maxInt(u32)) return error.UnsupportedQuantization;
        if (x.length < (if (self.wide(count)) Wide.bytes(q.in_dim) else bytes(count * q.in_dim))) return error.InputBufferTooSmall;
        if (y.length < count * q.out_dim * 2) return error.OutputBufferTooSmall;
        const args = [_]Buffer{ q.weight, q.scales, q.biases, x, y, try ws.u32buf(q.in_dim), try ws.u32buf(q.out_dim), try ws.u32buf(count) };
        if (self.wide(count)) {
            if (q.out_dim % 16 != 0) return error.UnsupportedQuantization;
            return ws.cmd.dispatch1DWithThreadgroup(self.cooperative.?.project, &args, q.out_dim / 16 * 1024, 1024);
        }
        const head_tile = vocab and count >= 4;
        const cap: u32 = if (head_tile) 8 else 4;
        const groups = (count + cap - 1) / cap;
        const tile = (count + groups - 1) / groups;
        const features: u32 = if (head_tile) 4 else 2;
        const pipeline = if (head_tile) self.head[tile - 4] else self.dense[tile - 2];
        const threads: u32 = if (head_tile) 32 else 64;
        return @import("gpu.zig").dispatchRows(ws, pipeline, &args, q.out_dim / features * 32, threads, groups);
    }
};
