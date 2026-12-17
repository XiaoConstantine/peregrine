//! Q4 inputs reused across many output rows during exact verification.
//! A block holds 512 scaled BF16 values and 32 FP32 bias sums.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const Q4 = @import("weights.zig").Q4;
const gpu = @import("gpu.zig");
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

    // Use cooperative 32-row tiles for long proposals and wide batches.
    // Smaller ones keep their independent 2-8 row vector reductions.
    pub fn wide(self: *const Inputs, count: u32) bool {
        return count >= 16 and self.cooperative != null;
    }

    fn tiles(count: u32) u32 {
        return (count + 31) / 32;
    }

    pub fn prepareDense(self: *const Inputs, ws: *Workspace, x: Buffer, count: u32, width: u32) !Buffer {
        if (count < 2 or count > gpu.max_batch or width % 512 != 0 or width == 0) return error.UnsupportedQuantization;
        if (x.length < @as(usize, count) * width * 2) return error.InputBufferTooSmall;
        if (!self.wide(count)) return self.prepare(ws, x, count * width);
        const dst = try ws.scratch(Wide.bytes(width) * tiles(count));
        try gpu.dispatchRows(ws, self.cooperative.?.pack, &.{ x, dst, try ws.u32buf(width), try ws.u32buf(count) }, width / 16 * 32, 32, tiles(count));
        return dst;
    }

    pub fn project(self: *const Inputs, ws: *Workspace, q: Q4, x: Buffer, count: u32, y: Buffer, vocab: bool) !void {
        const tiled = self.wide(count);
        if (q.experts != 1 or count < 2 or count > gpu.max_batch or q.in_dim % 512 != 0 or q.out_dim % 4 != 0 or
            @as(u64, q.in_dim) * q.out_dim > std.math.maxInt(u32)) return error.UnsupportedQuantization;
        if (x.length < (if (tiled) Wide.bytes(q.in_dim) * tiles(count) else bytes(count * q.in_dim))) return error.InputBufferTooSmall;
        if (y.length < count * q.out_dim * 2) return error.OutputBufferTooSmall;
        const args = [_]Buffer{ q.weight, q.scales, q.biases, x, y, try ws.u32buf(q.in_dim), try ws.u32buf(q.out_dim), try ws.u32buf(count) };
        if (tiled) {
            if (q.out_dim < 16) return error.UnsupportedQuantization;
            return gpu.dispatchRows(ws, self.cooperative.?.project, &args, ((q.out_dim + 15) / 16) * 1024, 1024, tiles(count));
        }
        const head_tile = vocab and count >= 4;
        const cap: u32 = if (head_tile) 8 else 4;
        const groups = (count + cap - 1) / cap;
        const tile = (count + groups - 1) / groups;
        const features: u32 = if (head_tile) 4 else 2;
        const pipeline = if (head_tile) self.head[tile - 4] else self.dense[tile - 2];
        const threads: u32 = if (head_tile) 32 else 64;
        return gpu.dispatchRows(ws, pipeline, &args, q.out_dim / features * 32, threads, groups);
    }
};

test "multiple cooperative tiles and their partial tails match the vector projection" {
    const inputs = @import("test_inputs.zig");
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
    var tiled = try Inputs.init(&device, library, &queue);
    defer tiled.deinit();
    try std.testing.expect(tiled.wide(32));
    var vector = tiled;
    vector.cooperative = null;

    const k = 2048;
    const n = 260; // Hyper rank plus the four injection gates.
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x54494c45 };
    const x = try bufs.bf16(&rng, gpu.max_batch * k, 123, 6, null);
    // Vary the repair mask across both tokens and tiles.
    for (0..gpu.max_batch) |i| x.slice(u16)[i * k + (i * 53) % k] = 0x2380;
    const weights = try bufs.q4(&rng, 1, n, k);
    const actual = try bufs.alloc((gpu.max_batch + 1) * n * 2);
    const expected = try bufs.alloc(gpu.max_batch * n * 2);
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    for ([_]u32{ 16, 31, 32, 33, 63, 64, 65, 95, 97, 127, 128 }) |count| {
        @memset(actual.slice(u16), 0x7fc0);
        var ws = try Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        const a = try tiled.prepareDense(&ws, x, count, k);
        const b = try vector.prepareDense(&ws, x, count, k);
        ws.barrier();
        try tiled.project(&ws, weights, a, count, actual, false);
        try vector.project(&ws, weights, b, count, expected, false);
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u16, expected.slice(u16)[0 .. count * n], actual.slice(u16)[0 .. count * n]);
        try std.testing.expect(std.mem.allEqual(u16, actual.slice(u16)[count * n ..], 0x7fc0));
    }
}
