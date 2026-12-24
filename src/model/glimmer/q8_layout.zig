//! Lossless arrangement of 8-bit, group-64 affine layers for the M5.
//! A SIMD group consumes 32 output channels and 128 inputs at once.
//! Give each of its eight uint4 loads a contiguous 512-byte range.
//! The final 256 bytes hold the two BF16 scale/bias pairs per channel.
//! The device has one copy. The original file is never rewritten.
const std = @import("std");
const st = @import("../safetensors.zig");

const rows = 32;
const cols = 128;
const tile = rows * cols * 17 / 16;
const batch = 512;

fn arrange(dst: []u8, data: []const u8, scales: []const u8, biases: []const u8, k: usize) void {
    std.debug.assert(data.len == rows * k and dst.len == data.len * 17 / 16);
    std.debug.assert(scales.len == k and biases.len == k);
    for (0..k / cols) |block| {
        const packed_tile = dst[block * tile ..][0..tile];
        for (0..rows) |i| {
            const raw = data[i * k + block * cols ..][0..cols];
            const lane = (i / 8) * 1024 + (i % 8) * 64;
            inline for (0..4) |group| {
                inline for (0..2) |half| {
                    const to = lane + group * 16 + half * 512;
                    const from = group * 32 + half * 16;
                    @memcpy(packed_tile[to..][0..16], raw[from..][0..16]);
                }
            }
            inline for (0..2) |g| {
                const from = i * (k / 32) + block * 4 + g * 2;
                const to = rows * cols + i * 8 + g * 4;
                @memcpy(packed_tile[to..][0..2], scales[from..][0..2]);
                @memcpy(packed_tile[to + 2 ..][0..2], biases[from..][0..2]);
            }
        }
    }
}

fn read(repo: *const st.Repository, info: st.TensorInfo, skip: usize, dst: []u8) !void {
    var part = info;
    part.begin = try std.math.add(u64, info.begin, skip);
    part.end = try std.math.add(u64, part.begin, dst.len);
    if (part.end > info.end) return error.InvalidTensorBuffer;
    try repo.readInto(part, dst);
}

const Matrix = struct {
    repo: *const st.Repository,
    weights: st.TensorInfo,
    scales: st.TensorInfo,
    biases: st.TensorInfo,
    k: usize,

    // Workers use positional I/O. Neither file cursors nor temporary
    // storage are shared, even when all three tensors are on one shard.
    fn pack(m: Matrix, start: usize, scratch: []u8, dst: []u8) anyerror!void {
        const k = m.k;
        const pitch = k / 16 * 17;
        const n = dst.len / pitch;
        const step = scratch.len / pitch;
        var at: usize = 0;
        while (at < n) : (at += step) {
            const count = @min(step, n - at);
            const bytes = count * k;
            const offset = (start + at) * k;
            const data = scratch[0..bytes];
            const scales = scratch[bytes..][0 .. bytes / 32];
            const biases = scratch[bytes + scales.len ..][0 .. bytes / 32];
            try read(m.repo, m.weights, offset, data);
            try read(m.repo, m.scales, offset / 32, scales);
            try read(m.repo, m.biases, offset / 32, biases);
            for (0..count / rows) |i| {
                const row = i * rows;
                arrange(dst[(at + row) * pitch ..][0 .. rows * pitch], data[row * k ..][0 .. rows * k], scales[i * k ..][0..k], biases[i * k ..][0..k], k);
            }
        }
    }
};

/// Use at most 512 rows of staging in total (10.36 MiB at K=19,968).
/// Only full 32-row tiles are distributed. One worker suffices for KV.
pub fn load(a: std.mem.Allocator, repo: *const st.Repository, w: st.TensorInfo, s: st.TensorInfo, b: st.TensorInfo, k: usize, n: usize, dst: []u8) !void {
    const pitch = k / 16 * 17;
    if (k == 0 or n == 0 or k % cols != 0 or n % rows != 0 or dst.len != n * pitch) return error.InvalidTiledShape;
    const scratch = try a.alloc(u8, @min(batch, n) * pitch);
    defer a.free(scratch);
    const matrix = Matrix{ .repo = repo, .weights = w, .scales = s, .biases = b, .k = k };
    if (n <= batch) return matrix.pack(0, scratch, dst);

    const workers: usize = if (dst.len >= 64 << 20) 8 else 4;
    const piece = scratch.len / workers;
    const tiles = n / rows;
    var pending: [8]std.Io.Future(anyerror!void) = undefined;
    for (pending[0..workers], 0..) |*future, i| {
        const first = i * tiles / workers * rows;
        const end = (i + 1) * tiles / workers * rows;
        future.* = repo.io.async(Matrix.pack, .{ matrix, first, scratch[i * piece ..][0..piece], dst[first * pitch .. end * pitch] });
    }
    // A failed stripe must not release the output or staging memory
    // while the other reads are still in progress.
    errdefer for (pending[0..workers]) |*future| {
        future.cancel(repo.io) catch {};
    };
    for (pending[0..workers]) |*future| try future.await(repo.io);
}

test "Q8 layout preserves every byte of each lane and both BF16 fields" {
    const k = 512;
    var prng = std.Random.DefaultPrng.init(0x7176);
    var data: [rows * k]u8 = undefined;
    var scales: [k]u8 = undefined;
    var biases: [k]u8 = undefined;
    var out: [34 * k]u8 = undefined;
    prng.random().bytes(&data);
    prng.random().bytes(&scales);
    prng.random().bytes(&biases);
    arrange(&out, &data, &scales, &biases, k);
    for (0..rows) |r| {
        for (0..k) |col| {
            const base = col / 128 * 4352;
            const lane = (r & 7) * 4 + ((col / 32) & 3);
            const off = base + (r >> 3) * 1024 + ((col / 16) & 1) * 512 + lane * 16 + col % 16;
            try std.testing.expectEqual(data[r * k + col], out[off]);
            if (col % 64 == 0) {
                const pair = base + 4096 + 4 * (2 * r + ((col / 64) & 1));
                const i = (r * k + col) / 32;
                try std.testing.expectEqualSlices(u8, scales[i..][0..2], out[pair..][0..2]);
                try std.testing.expectEqualSlices(u8, biases[i..][0..2], out[pair + 2 ..][0..2]);
            }
        }
    }
}

test "tiled Glimmer Q8 projects each BF16 row exactly like ordinary weights" {
    const m = @import("../../runtime/metal.zig");
    const gpu = @import("kernels.zig");
    const Linear = @import("weights.zig").Linear;
    var device = m.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    if (!@import("../qwen4/gpu.zig").Family.of(&device).nax()) return error.SkipZigTest;
    var queue = try device.createQueue();
    defer queue.destroy();
    var lib = try device.loadDefaultLibrary();
    defer lib.destroy();
    var kernels = try gpu.Kernels.init(std.testing.allocator, &device, lib, .q8, false, .nax);
    defer kernels.deinit();
    try kernels.enableTiles(&device, lib);
    try kernels.enableWide(&device, lib);
    const k = 1536;
    const n = 1024;
    const height = 617;
    var w = try device.createSharedBuffer(k * n);
    defer w.destroy();
    var s = try device.createSharedBuffer(k * n / 32);
    defer s.destroy();
    var b = try device.createSharedBuffer(k * n / 32);
    defer b.destroy();
    var data = try device.createSharedBuffer(k * n / 16 * 17);
    defer data.destroy();
    var x = try device.createSharedBuffer(height * k * 2);
    defer x.destroy();
    var a1 = try device.createSharedBuffer(height * n * 2);
    defer a1.destroy();
    var a2 = try device.createSharedBuffer(height * n * 2);
    defer a2.destroy();
    var prng = std.Random.DefaultPrng.init(287);
    prng.random().bytes(w.slice(u8));
    for ([_]m.Buffer{ s, b, x }, [_]u16{ 0x3a80, 0xbe00, 0x3e00 }) |v, exp| {
        prng.random().bytes(v.slice(u8));
        for (v.slice(u16)) |*val| val.* = exp | (val.* & 0x807f);
    }
    for (0..n / rows) |i| {
        arrange(data.slice(u8)[i * k * 34 ..][0 .. k * 34], w.slice(u8)[i * k * rows ..][0 .. k * rows], s.slice(u8)[i * k ..][0..k], b.slice(u8)[i * k ..][0..k], k);
    }
    const normal = Linear{ .weight = w, .scales = s, .biases = b, .k = k, .n = n, .bits = .q8 };
    const tiled = Linear{ .weight = data, .scales = data, .biases = data, .k = k, .n = n, .bits = .q8, .tiled = true };
    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    for ([_]gpu.Path{ .prefill, .verify, .draft }) |path| {
        for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 63, 129, 273, height }) |count| {
            if (path == .verify and count > 16) continue;
            @memset(a1.slice(u16), 0x7abc);
            @memset(a2.slice(u16), 0x7abc);
            var ws = try m.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
            {
                errdefer ws.abort();
                var lhs = normal;
                var rhs = tiled;
                // At this width two stacked 256-wide target projections
                // use the vector path through eleven rows. An assistant
                // output of the same size switches to MMA at six.
                if (count <= 11) {
                    lhs.n = 512;
                    rhs.n = 512;
                }
                try kernels.linear(&ws, lhs, x, count, a1, path);
                try kernels.linear(&ws, rhs, x, count, a2, path);
            }
            try ws.commitAndWait();
            if (std.mem.findDiff(u16, a1.slice(u16), a2.slice(u16))) |i| {
                std.debug.print("{s} at {d} rows, index {d}, expected {x} got {x}\n", .{ @tagName(path), count, i, a1.slice(u16)[i], a2.slice(u16)[i] });
                return error.TiledOutputMismatch;
            }
        }
    }
    // Each wide projection must produce the two ordinary target
    // tiles byte for byte, including a partially populated last tile.
    var rearranged = try device.createSharedBuffer(32 * k * 2);
    defer rearranged.destroy();
    for (x.slice(u16)[0 .. 32 * k], 0..) |v, i| rearranged.slice(u16)[wideOffset(i / k, i % k)] = v;
    const answer = try std.testing.allocator.alloc(u16, 32 * n);
    defer std.testing.allocator.free(answer);
    // A 512-wide KV uses twice as many threadgroups per output.
    for ([_]usize{ 512, n }) |width| {
        var lhs = normal;
        var rhs = tiled;
        lhs.n = width;
        rhs.n = width;
        for (17..33) |count| {
            for ([_]usize{ 0, 16 }) |start| {
                const length: usize = @min(count - start, 16);
                var ws = try m.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
                try kernels.linearAt(&ws, lhs, x, start, length, a1, .verify);
                try ws.commitAndWait();
                @memcpy(answer[start * width ..][0 .. length * width], a1.slice(u16)[0 .. length * width]);
            }
            // The assistant does not interleave its activation rows.
            // Exercise both layouts directly at this reduced test width.
            for ([_]Linear{ lhs, rhs }) |l| {
                @memset(a2.slice(u16), 0x7abc);
                var ws = try m.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
                const pipeline = if (l.tiled) kernels.wide.?.draft_tiled else kernels.wide.?.draft;
                try gpu.dispatch(&ws, pipeline, &.{ l.weight, l.scales, l.biases, x, a2, try gpu.val(&ws, k), try gpu.val(&ws, width), try gpu.val(&ws, count) }, &.{}, .{ width / 32, 1, 1 }, .{ 32, 8, 1 });
                try ws.commitAndWait();
                try std.testing.expectEqualSlices(u16, answer[0 .. count * width], a2.slice(u16)[0 .. count * width]);
                try std.testing.expect(std.mem.allEqual(u16, a2.slice(u16)[count * width ..], 0x7abc));
            }
            for ([_]Linear{ lhs, rhs }) |l| {
                @memset(a2.slice(u16), 0x7abc);
                var ws = try m.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
                try kernels.linear(&ws, l, rearranged, count, a2, .verify);
                try ws.commitAndWait();
                try std.testing.expectEqualSlices(u16, answer[0 .. count * width], a2.slice(u16)[0 .. count * width]);
                try std.testing.expect(std.mem.allEqual(u16, a2.slice(u16)[count * width ..], 0x7abc));
            }
        }
    }

    // Both compact dispatches share the original tiled allocation. Include
    // partial panels on each side of 16 and check for excess stores.
    try kernels.enableCompact(&device, lib);
    var lhs = normal;
    var rhs = tiled;
    lhs.n = 512;
    rhs.n = 512;
    for (9..33) |count| {
        for (0..2) |half| {
            const start = half * 16;
            if (start >= count) break;
            const length = @min(count - start, 16);
            var ws = try m.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
            try kernels.linearAt(&ws, lhs, x, start, length, a1, .verify);
            try ws.commitAndWait();
            @memcpy(answer[start * lhs.n ..][0 .. length * lhs.n], a1.slice(u16)[0 .. length * lhs.n]);
        }
        @memset(a2.slice(u16), 0x7abc);
        var ws = try m.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try kernels.linear(&ws, rhs, if (count > 16) rearranged else x, count, a2, .verify);
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u16, answer[0 .. count * lhs.n], a2.slice(u16)[0 .. count * lhs.n]);
        try std.testing.expect(std.mem.allEqual(u16, a2.slice(u16)[count * lhs.n ..], 0x7abc));
    }
}

fn wideOffset(row: usize, col: usize) usize {
    return (col / 128) * 4096 + (col / 8 % 4) * 1024 + (row / 8) * 256 +
        (row % 8) * 32 + (col / 32 % 4) * 8 + (col % 8);
}

test "tiled upload crosses a 512-row staging boundary and rejects a short last group" {
    const io = std.testing.io;
    const k = 128;
    const n = batch + rows;
    const len = n * k;
    const header =
        \\{"b":{"dtype":"BF16","shape":[544,2],"data_offsets":[0,2176]},"w":{"dtype":"U32","shape":[544,32],"data_offsets":[2176,71808]},"s":{"dtype":"BF16","shape":[544,2],"data_offsets":[71808,73984]}}
    ;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var file: [8 + header.len + len / 16 * 17]u8 = undefined;
    std.mem.writeInt(u64, file[0..8], header.len, .little);
    @memcpy(file[8..][0..header.len], header);
    const raw = file[8 + header.len ..];
    var rng = std.Random.DefaultPrng.init(628);
    rng.random().bytes(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &file });
    var buf: [4096]u8 = undefined;
    var repo = try st.Repository.openSingle(std.testing.allocator, io, buf[0..try tmp.dir.realPath(io, &buf)]);
    defer repo.deinit();
    const w = repo.get("w").?;
    var scale = repo.get("s").?;
    const b = repo.get("b").?;
    var output: [len / 16 * 17]u8 = undefined;
    try load(std.testing.allocator, &repo, w, scale, b, k, n, &output);
    var expected: [tile]u8 = undefined;
    for (0..n / rows) |i| {
        const mat = len / 32 + i * rows * k;
        const off = i * k;
        arrange(&expected, raw[mat..][0 .. rows * k], raw[len / 32 + len + off ..][0..k], raw[off..][0..k], k);
        try std.testing.expectEqualSlices(u8, &expected, output[i * tile ..][0..tile]);
    }
    // The fast path and the first worker must see identical file offsets.
    var one: [rows * k / 16 * 17]u8 = undefined;
    try load(std.testing.allocator, &repo, w, scale, b, k, rows, &one);
    try std.testing.expectEqualSlices(u8, &one, output[0..one.len]);
    // Fail early in a parallel read, then in the final tile.
    var short = w;
    short.end = short.begin + k;
    try std.testing.expectError(error.InvalidTensorBuffer, load(std.testing.allocator, &repo, short, scale, b, k, n, &output));
    scale.end -= 2;
    try std.testing.expectError(error.InvalidTensorBuffer, load(std.testing.allocator, &repo, w, scale, b, k, n, &output));
}

test "wide activation producers only permute BF16 words and leave missing streams alone" {
    const m = @import("../../runtime/metal.zig");
    const gpu = @import("kernels.zig");
    const c = @import("config.zig");
    var device = m.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    if (!@import("../qwen4/gpu.zig").Family.of(&device).nax()) return error.SkipZigTest;
    var queue = try device.createQueue();
    defer queue.destroy();
    var lib = try device.loadDefaultLibrary();
    defer lib.destroy();
    var kernels = try gpu.Kernels.init(std.testing.allocator, &device, lib, .q8, false, .nax);
    defer kernels.deinit();
    try kernels.enableTiles(&device, lib);
    try kernels.enableWide(&device, lib);

    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    const height = 25;
    const size = c.wide_rows * c.mlp * 2;
    var gu = try device.createSharedBuffer(2 * size);
    defer gu.destroy();
    var branch = try device.createSharedBuffer(size);
    defer branch.destroy();
    var w = try device.createSharedBuffer(c.dim * 2);
    defer w.destroy();
    var x = try device.createSharedBuffer(size);
    defer x.destroy();
    var copy = try device.createSharedBuffer(size);
    defer copy.destroy();
    var ref = try device.createSharedBuffer(size);
    defer ref.destroy();
    var output = try device.createSharedBuffer(size);
    defer output.destroy();

    var prng = std.Random.DefaultPrng.init(687);
    for ([_]m.Buffer{ gu, branch, w, x }) |v| {
        prng.random().bytes(v.slice(u8));
        for (v.slice(u16)) |*val| val.* = 0x3e00 | (val.* & 0x81ff);
    }
    const Kind = enum { norm, next, last, gate, act };
    for (std.enums.values(Kind)) |kind| {
        const width: usize = switch (kind) {
            .act => c.mlp,
            .gate => c.q,
            else => c.dim,
        };
        @memset(output.slice(u16), 0x7abc);
        @memcpy(copy.slice(u8), x.slice(u8));
        var ws = try m.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        switch (kind) {
            .norm => {
                try kernels.norm(&ws, x, w, ref, 1, height);
                try kernels.norm(&ws, x, w, output, 3, height);
            },
            .next, .last => {
                const final: u32 = @intFromBool(kind == .last);
                try ws.cmd.dispatch1DWithThreadgroup(kernels.get(.residual), &.{ x, branch, w, w, ref, try ws.u32buf(final) }, height * 1024, 1024);
                try ws.cmd.dispatch1DWithThreadgroup(kernels.get(.residual), &.{ copy, branch, w, w, output, try ws.u32buf(final + 3) }, height * 1024, 1024);
            },
            .gate => {
                @memcpy(ref.slice(u8), x.slice(u8));
                try ws.cmd.dispatch1D(kernels.get(.gate), &.{ ref, gu }, height * width);
                try ws.cmd.dispatch1D(kernels.wide.?.gate, &.{ x, gu, output }, height * width);
            },
            .act => {
                try ws.cmd.dispatch1D(kernels.get(.swiglu), &.{ gu, ref }, height * width);
                try ws.cmd.dispatch1D(kernels.wide.?.swiglu, &.{ gu, output }, height * width);
            },
        }
        try ws.commitAndWait();
        try std.testing.expect(std.mem.eql(u16, x.slice(u16), copy.slice(u16)));
        for (0..c.wide_rows) |row| {
            for (0..width) |j| {
                const expected = if (row >= height) 0x7abc else ref.slice(u16)[row * width + j];
                try std.testing.expectEqual(expected, output.slice(u16)[wideOffset(row, j)]);
            }
        }
    }
}
