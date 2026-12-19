//! The GPU as MLX's Metal backend sees it (device.cpp): the generation is the
//! two digits before the last character of the architecture name, and that
//! character is the class ('g' base and Pro, 's' Max, 'd' Ultra, 'p' phone).
//! MLX picks kernels by both, so every Qwen4 route that MLX varies by GPU
//! reads them from here.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");

/// Maximum number of independent decode streams in a single command.
pub const max_batch = 128;

pub const Family = struct {
    gen: u32,
    class: u8,

    /// MLX's parse; non-digits count as 0 ("air64_v27" is generation 2,
    /// class '7').
    pub fn parse(arch: []const u8) Family {
        if (arch.len < 3) return .{ .gen = 0, .class = if (arch.len > 0) arch[arch.len - 1] else 0 };
        const digit = struct {
            fn f(c: u8) u32 {
                return if (c >= '0' and c <= '9') c - '0' else 0;
            }
        }.f;
        return .{ .gen = digit(arch[arch.len - 3]) * 10 + digit(arch[arch.len - 2]), .class = arch[arch.len - 1] };
    }

    /// The device's family. A nonempty MLX_METAL_GPU_ARCH overrides the
    /// name, for MLX and here alike, so both take another family's routes in
    /// tests; MLX ignores an empty one.
    pub fn of(device: *const metal.Device) Family {
        var buf: [64]u8 = undefined;
        const override = if (std.c.getenv("MLX_METAL_GPU_ARCH")) |v| std.mem.span(v) else null;
        return parse(name(override, device.architecture(&buf)));
    }

    fn name(override: ?[]const u8, hardware: []const u8) []const u8 {
        return if (override) |o| if (o.len > 0) o else hardware else hardware;
    }

    /// MLX's hardware threshold for Neural Accelerators.
    pub fn nax(self: Family) bool {
        return self.gen >= @as(u32, if (self.class == 'p') 18 else 17);
    }

    /// The Ultra-specific dispatch rules and golden tests target this GPU.
    /// Other NAX families have different tile and split-K thresholds.
    pub fn m5Ultra(self: Family) bool {
        return self.gen == 17 and self.class == 'd';
    }

    /// The server and the pre-download check must agree on which families
    /// can prefill a chat prompt, including an MLX_METAL_GPU_ARCH override.
    pub fn prefill(self: Family) enum { m5_ultra, metal, unsupported } {
        if (self.m5Ultra()) return .m5_ultra;
        if (self.nax()) return .unsupported;
        return .metal;
    }
};

/// MLX's steel GEMMParams (steel/gemm/params.h) for the steel_gemm_fused
/// kernels.
pub const GemmParams = extern struct {
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    tiles_n: i32,
    tiles_m: i32,
    batch_stride_a: i64 = 0,
    batch_stride_b: i64 = 0,
    batch_stride_d: i64,
    swizzle_log: i32 = 0,
    k_iterations: i32,
    batch_ndim: i32 = 2,
};

test "families parse and NAX as MLX reads them" {
    const cases = .{
        .{ "applegpu_g17d", 17, 'd', true },
        .{ "applegpu_g17s", 17, 's', true },
        .{ "applegpu_g17p", 17, 'p', false },
        .{ "applegpu_g18p", 18, 'p', true },
        .{ "applegpu_g16s", 16, 's', false },
        .{ "applegpu_g15d", 15, 'd', false },
        .{ "air64_v27", 2, '7', false },
        .{ "", 0, 0, false },
    };
    // An empty override falls back to the hardware name, as unset does.
    try std.testing.expectEqualStrings("air64_v27", Family.name("", "air64_v27"));
    try std.testing.expectEqualStrings("air64_v27", Family.name(null, "air64_v27"));
    try std.testing.expectEqualStrings("applegpu_g15s", Family.name("applegpu_g15s", "air64_v27"));
    inline for (cases) |c| {
        const f = Family.parse(c[0]);
        try std.testing.expectEqual(@as(u32, c[1]), f.gen);
        try std.testing.expectEqual(@as(u8, c[2]), f.class);
        try std.testing.expectEqual(c[3], f.nax());
        try std.testing.expectEqual(std.mem.eql(u8, c[0], "applegpu_g17d"), f.m5Ultra());
        try std.testing.expectEqual(c[3] and !f.m5Ultra(), f.prefill() == .unsupported);
    }
}

/// Repeat an independent one-token grid along the y axis. The shader
/// indexes packed activations by y and shares weights across all rows.
pub fn dispatchRows(ws: *metal.Workspace, pipeline: metal.Pipeline, buffers: []const metal.Buffer, threads: usize, group: usize, count: u32) !void {
    std.debug.assert(threads % group == 0);
    if (count == 1) return ws.cmd.dispatch1DWithThreadgroup(pipeline, buffers, threads, group);
    var args: [16]metal.IndexedBuffer = undefined;
    if (buffers.len > args.len) return error.TooManyBuffers;
    for (buffers, 0..) |b, i| args[i] = .{ .index = i, .buffer = b };
    try ws.cmd.dispatchThreadgroups3D(pipeline, args[0..buffers.len], .{ .x = threads / group, .y = count }, .{ .x = group });
}

/// A contiguous group of causal rows in a larger matrix. Offsets are
/// byte offsets, including those of windows from the preceding round.
pub fn dispatchAt(ws: *metal.Workspace, pipeline: metal.Pipeline, buffers: []const metal.Buffer, offsets: []const usize, threads: usize, group: usize, rows: u32) !void {
    std.debug.assert(buffers.len == offsets.len and threads % group == 0 and rows > 0);
    var args: [16]metal.IndexedBuffer = undefined;
    if (buffers.len > args.len) return error.TooManyBuffers;
    for (buffers, offsets, 0..) |b, offset, i| {
        if (offset >= b.length) return error.InputBufferTooSmall;
        args[i] = .{ .index = i, .buffer = b, .offset = offset };
    }
    try ws.cmd.dispatchThreadgroups3D(pipeline, args[0..buffers.len], .{ .x = threads / group, .y = rows }, .{ .x = group });
}

/// Bind one stream's row of a packed activation matrix. Parameters and
/// private per-sequence caches have zero byte stride.
pub fn dispatchRow(ws: *metal.Workspace, pipeline: metal.Pipeline, row: usize, buffers: []const metal.Buffer, strides: []const usize, threads: usize, group: usize) !void {
    std.debug.assert(buffers.len == strides.len and threads % group == 0);
    if (row == 0) return ws.cmd.dispatch1DWithThreadgroup(pipeline, buffers, threads, group);
    var args: [16]metal.IndexedBuffer = undefined;
    if (buffers.len > args.len) return error.TooManyBuffers;
    for (buffers, strides, 0..) |b, stride, i| {
        if (stride * (row + 1) > b.length) return error.InputBufferTooSmall;
        args[i] = .{ .index = i, .buffer = b, .offset = row * stride };
    }
    try ws.cmd.dispatchThreadgroups3D(pipeline, args[0..buffers.len], .{ .x = threads / group, .y = 1, .z = 1 }, .{ .x = group, .y = 1, .z = 1 });
}
