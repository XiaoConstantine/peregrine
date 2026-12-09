//! Qwen4 q4 projections. One decode token takes MLX's kernel for each shape
//! (qwen4_linear.metal); several rows take the kernel MLX's dispatch picks for
//! the row count and GPU family (qwen4_prefill.metal, MLX's own sources), so
//! outputs match mlx-lm bit for bit.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const Q4 = @import("weights.zig").Q4;
const gpu = @import("gpu.zig");
const inputs = @import("test_inputs.zig");

const threads_per_threadgroup = 64;
const rows_per_threadgroup = 8;

/// MLX's kernels for several rows, by their MLX names.
const row_kernels = [_][:0]const u8{
    "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
    "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_1_r_4",
    "affine_qmv_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
    "affine_qmv_mma_bfloat16_t_gs_64_b_4_wk_4_bn_32_tm_1",
    "affine_qmv_mma_bfloat16_t_gs_64_b_4_wk_4_bn_16_tm_1",
    "affine_qmv_mma_bfloat16_t_gs_64_b_4_wk_4_bn_16_tm_2",
    "affine_qmm_t_bfloat16_t_gs_64_b_4_hgs_0_alN_0_batch_0_bm_32_bn_32",
    "affine_qmm_t_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32",
    "affine_qmm_t_splitk_bfloat16_t_gs_64_b_4_hgs_0_alN_0_batch_0_bm_32_bn_32",
    "affine_qmm_t_splitk_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32",
    "steel_gemm_splitk_accum_bfloat16_float32",
};
const K = enum { qmv_fast, qmv_fast_pr, qmv, mma_32_1, mma_16_1, mma_16_2, qmm, qmm_aligned, splitk, splitk_aligned, splitk_accum };

pub const Pipelines = struct {
    fast: metal.Pipeline,
    gather: metal.Pipeline,
    slow: metal.Pipeline,
    rows: [row_kernels.len]metal.Pipeline,
    family: gpu.Family,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var fast = try device.createPipelineWithBoolConstants(library, "qwen4_qmv_fast_bf16", &.{.{ .index = 0, .value = false }});
        errdefer fast.destroy();
        var gather = try device.createPipelineWithBoolConstants(library, "qwen4_qmv_fast_bf16", &.{.{ .index = 0, .value = true }});
        errdefer gather.destroy();
        var slow = try device.createPipeline(library, "qwen4_qmv_bf16");
        errdefer slow.destroy();
        var rows: [row_kernels.len]metal.Pipeline = undefined;
        for (&rows, row_kernels, 0..) |*r, name, i| {
            errdefer for (rows[0..i]) |*done| done.destroy();
            r.* = try device.createPipeline(library, name);
        }
        return .{ .fast = fast, .gather = gather, .slow = slow, .rows = rows, .family = gpu.Family.of(device) };
    }

    pub fn deinit(self: *Pipelines) void {
        self.fast.destroy();
        self.gather.destroy();
        self.slow.destroy();
        for (&self.rows) |*r| r.destroy();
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

/// MLX's gather_qmv_fast: slot i projects x + (i / x_group) * x_stride (in
/// elements) with expert experts[i] into y[i * out_dim ..]. `experts` holds
/// `count` u32 expert ids; `x_group` consecutive slots share one input.
pub fn encodeExperts(ws: *metal.Workspace, p: Pipelines, q: Q4, experts: metal.Buffer, count: u32, x: metal.Buffer, x_stride: u32, x_group: u32, y: metal.Buffer) !void {
    if (q.in_dim % 512 != 0 or q.out_dim % rows_per_threadgroup != 0 or count == 0 or x_group == 0) return error.UnsupportedQuantization;
    if (experts.length < @as(usize, count) * 4) return error.InputBufferTooSmall;
    if (x.length < (@as(usize, (count - 1) / x_group) * x_stride + q.in_dim) * 2) return error.InputBufferTooSmall;
    if (y.length < @as(usize, count) * q.out_dim * 2) return error.OutputBufferTooSmall;
    return dispatch(ws, p.gather, q, &.{ experts, try ws.u32buf(x_stride), try ws.u32buf(x_group) }, x, y, count);
}

fn dispatch(ws: *metal.Workspace, pipeline: metal.Pipeline, q: Q4, extra: []const metal.Buffer, x: metal.Buffer, y: metal.Buffer, slots: u32) !void {
    var buffers: [10]metal.Buffer = undefined;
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

/// MLX's get_qmv_batch_limit: from this many rows a projection is a matrix
/// product.
fn vectorLimit(f: gpu.Family, k: u32, n: u32) u32 {
    const small = k <= 2048 and n <= 2048;
    const mid = k <= 4096 and n <= 4096;
    if (f.gen >= 17 and f.class != 'd') return if (small) 33 else if (mid) 25 else 13;
    if (f.gen >= 15 and f.class != 'd') return if (small) 13 else if (mid) 15 else 13;
    if (f.gen >= 13) {
        if (f.class == 'd') return if (small) 32 else if (mid) 18 else 12;
        return if (small) 14 else if (mid) 10 else if (f.gen == 13 and f.class == 's') 7 else 6;
    }
    if (f.class == 'd') return if (small) 32 else if (mid) 18 else 12;
    return if (small) 18 else if (mid) 12 else 10;
}

/// MLX's use_qmv_mma for affine weights without NAX.
fn useQmvMma(f: gpu.Family, m: u32, n: u32, k: u32) bool {
    const ultra = f.class == 'd';
    const min_rows: u32 = if (ultra or f.gen >= 15) 4 else 3;
    if (m < min_rows or k % 128 != 0) return false;
    if (ultra and f.gen >= 15) return n >= 4096 and k >= 4096 and n % 16 == 0;
    const nk_log2: u6 = if (f.gen >= 15) 20 else 21;
    return n >= 512 and k >= 512 and @as(u64, n) * k >= @as(u64, 1) << nk_log2 and n % 16 == 0;
}

const Route = union(enum) {
    qmv,
    mma: struct { bn: u32, tm: u32 },
    /// The K split; 1 is the plain qmm.
    qmm: u32,
    /// MLX takes a kernel not ported here (NAX, qmv_wide, qmv_quad).
    unported,
};

/// MLX's dispatch_qmm_t for a non-batched product of `m` rows.
fn route(f: gpu.Family, m: u32, n: u32, k: u32) Route {
    if (f.nax()) return .unported;
    if (m <= 16 and useQmvMma(f, m, n, k)) {
        const tm: u32 = if (m > 8) 2 else 1;
        return .{ .mma = .{ .bn = if (f.gen < 15 and tm == 1 and n % 32 == 0) 32 else 16, .tm = tm } };
    }
    if (m >= vectorLimit(f, k, n)) {
        // qmm_splitk: about 512 threadgroups, whole 64-wide groups per part.
        const tiles = std.math.divCeil(u32, n, 32) catch unreachable;
        var split = @max(1, 512 / (tiles * (std.math.divCeil(u32, m, 32) catch unreachable)));
        split = @min(split, k / 64);
        while (split > 1 and k % (split * 64) != 0) split -= 1;
        return .{ .qmm = @max(split, 1) };
    }
    if (k == 64 or k == 128 or (m >= 2 and f.gen >= 15)) return .unported;
    return .qmv;
}

/// Refuses, as encodeRows does, a projection of `rows` rows whose MLX route
/// is not ported, without encoding anything.
pub fn checkRows(p: Pipelines, q: Q4, rows: u32) !void {
    if (rows > 1 and route(p.family, rows, q.out_dim, q.in_dim) == .unported) return error.ProjectionRouteNotPorted;
}

/// y[rows, out_dim] = x[rows, in_dim] · qᵀ, BF16, with the kernel MLX picks
/// for `rows` rows on this GPU family; error.ProjectionRouteNotPorted where
/// that kernel is not ported. `x` and `y` must not alias.
pub fn encodeRows(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, rows: u32, y: metal.Buffer) !void {
    if (q.experts != 1 or q.out_dim == 0 or q.in_dim % 64 != 0 or rows == 0) return error.UnsupportedQuantization;
    if (x.length < @as(usize, rows) * q.in_dim * 2) return error.InputBufferTooSmall;
    if (y.length < @as(usize, rows) * q.out_dim * 2) return error.OutputBufferTooSmall;
    if (rows == 1) return encode(ws, p, q, x, y);
    const k = q.in_dim;
    const n = q.out_dim;
    const dims = [_]metal.Buffer{ try ws.valueBuf(i32, @intCast(k)), try ws.valueBuf(i32, @intCast(n)), try ws.valueBuf(i32, @intCast(rows)) };
    const div = struct {
        fn f(a: u32, b: u32) u32 {
            return std.math.divCeil(u32, a, b) catch unreachable;
        }
    }.f;
    switch (route(p.family, rows, n, k)) {
        .unported => return error.ProjectionRouteNotPorted,
        .qmv => {
            const fast = k % 512 == 0;
            const kernel: K = if (!fast) .qmv else if (n % 8 != 0) .qmv_fast_pr else .qmv_fast;
            try dispatch3(ws, p.rows[@intFromEnum(kernel)], &.{ q.weight, q.scales, q.biases, x, y, dims[0], dims[1] }, .{ rows, div(n, 8), 1 }, .{ 32, 2, 1 });
        },
        .mma => |c| {
            const kernel: K = if (c.bn == 32) .mma_32_1 else if (c.tm == 1) .mma_16_1 else .mma_16_2;
            try dispatch3(ws, p.rows[@intFromEnum(kernel)], &.{ q.weight, q.scales, q.biases, x, y, dims[0], dims[1], dims[2] }, .{ n / c.bn, 1, 1 }, .{ 32, 4, 1 });
        },
        .qmm => |split| {
            const aligned = n % 32 == 0;
            const grid = [3]usize{ div(n, 32), div(rows, 32), split };
            if (split == 1) {
                const kernel: K = if (aligned) .qmm_aligned else .qmm;
                return dispatch3(ws, p.rows[@intFromEnum(kernel)], &.{ q.weight, q.scales, q.biases, x, y, dims[0], dims[1], dims[2] }, grid, .{ 32, 2, 2 });
            }
            // f32 partial sums, summed in part order and rounded once.
            const stride = rows * n;
            const parts = try ws.scratch(@as(usize, split) * stride * 4);
            const kernel: K = if (aligned) .splitk_aligned else .splitk;
            try dispatch3(ws, p.rows[@intFromEnum(kernel)], &.{
                q.weight, q.scales, q.biases, x, parts, dims[0], dims[1], dims[2], try ws.valueBuf(i32, @intCast(k / split)), try ws.valueBuf(i32, @intCast(stride)),
            }, grid, .{ 32, 2, 2 });
            ws.barrier();
            // A 1-D grid over the rows x n outputs: gid.x is the flat index.
            try ws.cmd.dispatch1D(p.rows[@intFromEnum(K.splitk_accum)], &.{ parts, y, try ws.valueBuf(i32, @intCast(split)), try ws.valueBuf(i32, @intCast(stride)), dims[1] }, stride);
        },
    }
}

fn dispatch3(ws: *metal.Workspace, pipeline: metal.Pipeline, buffers: []const metal.Buffer, grid: [3]usize, group: [3]usize) !void {
    var indexed: [10]metal.IndexedBuffer = undefined;
    for (buffers, 0..) |b, i| indexed[i] = .{ .index = i, .buffer = b };
    try ws.cmd.dispatchThreadgroups3D(pipeline, indexed[0..buffers.len], .{ .x = grid[0], .y = grid[1], .z = grid[2] }, .{ .x = group[0], .y = group[1], .z = group[2] });
}

test "projection routes follow MLX's dispatch on each GPU family" {
    const v27 = gpu.Family.parse("air64_v27");
    const Case = struct { m: u32, n: u32, k: u32, want: Route };
    const cases = [_]Case{
        .{ .m = 2, .n = 8192, .k = 2048, .want = .qmv },
        .{ .m = 3, .n = 8192, .k = 2048, .want = .{ .mma = .{ .bn = 32, .tm = 1 } } },
        .{ .m = 9, .n = 8192, .k = 2048, .want = .{ .mma = .{ .bn = 16, .tm = 2 } } },
        // 256 column tiles: a 2-way K split reaches 512 threadgroups.
        .{ .m = 17, .n = 8192, .k = 2048, .want = .{ .qmm = 2 } },
        .{ .m = 17, .n = 32, .k = 2048, .want = .qmv },
        .{ .m = 18, .n = 32, .k = 2048, .want = .{ .qmm = 32 } },
        .{ .m = 9, .n = 260, .k = 8192, .want = .qmv },
        .{ .m = 10, .n = 260, .k = 8192, .want = .{ .qmm = 32 } },
        // N * K = 2^20 is below the 2^21 qmv_mma needs before gen 15.
        .{ .m = 5, .n = 512, .k = 2048, .want = .qmv },
    };
    for (cases) |c| try std.testing.expectEqual(c.want, route(v27, c.m, c.n, c.k));
    // Gen 15+ takes qmv_wide below the limit, and NAX GPUs their own kernels.
    try std.testing.expectEqual(Route.unported, route(gpu.Family.parse("applegpu_g16s"), 2, 512, 2048));
    try std.testing.expectEqual(Route.unported, route(gpu.Family.parse("applegpu_g17s"), 40, 8192, 2048));
}

test "multi-row projections match mlx-lm bit for bit at every route boundary" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    // The digests come from mlx 0.32.5 on a generation-2 GPU (air64_v27):
    // other families take other routes.
    const f = gpu.Family.of(&device);
    if (f.gen != 2 or f.class != '7') return error.SkipZigTest;
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var p = try Pipelines.init(&device, library);
    defer p.deinit();
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();

    // The draw order and digests match testdata/linear_rows_golden.py. Row
    // counts sit on both sides of each switch between qmv, qmv_mma (32- and
    // 16-wide tiles), split-K qmm (with a second row tile at 33) and the
    // short-K qmv.
    const Case = struct { u32, u32, u32, *const [64]u8 };
    const cases = [_]Case{
        .{ 8192, 2048, 2, "362dc5c272fee7df22b3dd8fd4d140ab4b3766a0d06e0c8edc76857e79531c71" },
        .{ 8192, 2048, 3, "64e907eb53ca48def8899443aaf9ddac5995ba0f0660e1c6d0327e29572bf56d" },
        .{ 8192, 2048, 8, "f09cbd52459781f904c560107218bdacfa3189ee3164a20d8d0155ba44420a07" },
        .{ 8192, 2048, 9, "2fad6d3f6a1cf4c4ea3b9195cfa8a23afbe493920b5294d97e758c61fe70c413" },
        .{ 8192, 2048, 16, "e62369b0f029842f3464c516015d0d90454b60b434cbbf97c03afdf4fc27cc23" },
        .{ 8192, 2048, 17, "b0f089ef5c61e4c07d75cb68b55c9a306e2ed25ca250391312db7a1449235ffd" },
        .{ 8192, 2048, 40, "0ebaeee0fcf264eddbc439cd2fccc43545f8d1bbf6cd952df1536a33770d9f20" },
        .{ 32, 2048, 17, "b810ce7c1d8ce52916d21005839c8ea5ca886998916f5a54c86835d965f27043" },
        .{ 32, 2048, 18, "a4c705977bf1ebbe9292c1e9000b2d420d8c19b4bf829cb6aaeace85b98e286e" },
        .{ 260, 8192, 9, "065185c90dfc9fc97b1fddc9d2bb90a2e95fe847f61c7a46f9d0ce0d1af0270a" },
        .{ 260, 8192, 10, "b9a9c69bd78a15de0871dc8faafde8706246b07fee7653dad30ce48d86931c71" },
        .{ 260, 8192, 33, "8b612d04aaf6ddf41ce8c2e2e7b9de0c08bcc20e760c2128d97c4109895eb4d0" },
        .{ 8192, 256, 9, "1aec257827a9b1fc4fca57574ffb55f155ba213fac2821c7ffc0910df7c95ba2" },
        .{ 8192, 256, 10, "f6c5c5573569d755c4a51db53c998449072f089bea124fcbb40a6c285329f3a0" },
    };
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x524F5753 };
    // One shape under two family names, as MLX_METAL_GPU_ARCH sets them:
    // g13s takes qmv for 6 rows, g14g split-K qmm, and the digests differ.
    const families = [_]struct { []const u8, *const [64]u8 }{
        .{ "applegpu_g13s", "b37caa2cdbfaea7e1176523025a8456c682b938a965aed171ced35a4bdfe7707" },
        .{ "applegpu_g14g", "46c4809aa015f5a48d04a97cf270ec5b28edef5084fa5de208aa028b8f120546" },
    };
    {
        var family_rng: inputs.Stream = .{ .s = 0x46414D };
        const q = try bufs.q4(&family_rng, 1, 260, 8192);
        const x = try bufs.bf16(&family_rng, 6 * 8192, 125, 4, null);
        const y = try bufs.alloc(6 * 260 * 2);
        for (families) |c| {
            var fp = p;
            fp.family = gpu.Family.parse(c[0]);
            var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
            try encodeRows(&ws, fp, q, x, 6, y);
            try ws.commitAndWait();
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(y.slice(u8)[0 .. 6 * 260 * 2], &digest, .{});
            std.testing.expectEqualStrings(c[1], &std.fmt.bytesToHex(digest, .lower)) catch |err| {
                std.debug.print("family {s} differs from mlx-lm\n", .{c[0]});
                return err;
            };
        }
    }
    var i: usize = 0;
    while (i < cases.len) {
        const n = cases[i][0];
        const k = cases[i][1];
        var max_rows: u32 = 0;
        var j = i;
        while (j < cases.len and cases[j][0] == n and cases[j][1] == k) : (j += 1) max_rows = @max(max_rows, cases[j][2]);
        const q = try bufs.q4(&rng, 1, n, k);
        const x = try bufs.bf16(&rng, @as(usize, max_rows) * k, 125, 4, null);
        const y = try bufs.alloc(@as(usize, max_rows) * n * 2);
        for (cases[i..j]) |c| {
            var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
            try encodeRows(&ws, p, q, x, c[2], y);
            try ws.commitAndWait();
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(y.slice(u8)[0 .. @as(usize, c[2]) * n * 2], &digest, .{});
            std.testing.expectEqualStrings(c[3], &std.fmt.bytesToHex(digest, .lower)) catch |err| {
                std.debug.print("n {d} k {d} rows {d} differs from mlx-lm\n", .{ n, k, c[2] });
                return err;
            };
        }
        i = j;
    }
}
