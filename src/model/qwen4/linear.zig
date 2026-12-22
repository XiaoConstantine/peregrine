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

const Native = struct {
    aligned: metal.Pipeline,
    labels: metal.Pipeline,
    batch: [3]metal.Pipeline,
    wide: [7]metal.Pipeline, // 2..8 vectors per threadgroup
    qmv: metal.Pipeline,
    qmm: metal.Pipeline,
    split: metal.Pipeline,
    tail32: metal.Pipeline,
    tail64: metal.Pipeline,
    gates: metal.Pipeline,

    fn init(device: *metal.Device, library: metal.Library) !Native {
        var aligned = try device.createPipeline(library, "qwen4_qmv_aligned");
        errdefer aligned.destroy();
        var labels = try device.createPipeline(library, "qwen4_qmv_labels");
        errdefer labels.destroy();
        var batch: [3]metal.Pipeline = undefined;
        inline for ([_]u32{ 2, 3, 4 }, 0..) |b, i| {
            errdefer for (batch[0..i]) |*done| done.destroy();
            batch[i] = try device.createPipeline(library, std.fmt.comptimePrint("qwen4_qmv_batch_{d}", .{b}));
        }
        errdefer for (&batch) |*b| b.destroy();
        var wide: [7]metal.Pipeline = undefined;
        inline for (0..wide.len) |i| {
            errdefer for (wide[0..i]) |*w| w.destroy();
            wide[i] = try device.createPipeline(library, std.fmt.comptimePrint("qwen4_qmv_wide_{d}", .{i + 2}));
        }
        errdefer for (&wide) |*w| w.destroy();
        var qmv = try device.createPipeline(library, "qwen4_qmv_nax");
        errdefer qmv.destroy();
        var qmm = try device.createPipeline(library, "qwen4_qmm_nax");
        errdefer qmm.destroy();
        var split = try device.createPipeline(library, "qwen4_qmm_nax_splitk");
        errdefer split.destroy();
        var tail32 = try device.createPipeline(library, "qwen4_qmm_nax_tail32");
        errdefer tail32.destroy();
        var gates = try device.createPipeline(library, "qwen4_gate_splitk");
        errdefer gates.destroy();
        return .{
            .aligned = aligned,
            .labels = labels,
            .batch = batch,
            .wide = wide,
            .qmv = qmv,
            .qmm = qmm,
            .split = split,
            .tail32 = tail32,
            .gates = gates,
            .tail64 = try device.createPipeline(library, "qwen4_qmm_nax_tail64"),
        };
    }

    fn deinit(self: *Native) void {
        self.aligned.destroy();
        self.labels.destroy();
        for (&self.batch) |*b| b.destroy();
        for (&self.wide) |*w| w.destroy();
        self.qmv.destroy();
        self.qmm.destroy();
        self.split.destroy();
        self.tail32.destroy();
        self.tail64.destroy();
        self.gates.destroy();
    }
};

pub const Pipelines = struct {
    fast: metal.Pipeline,
    gather: metal.Pipeline,
    slow: metal.Pipeline,
    rows: [row_kernels.len]metal.Pipeline,
    family: gpu.Family,
    native: ?Native,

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
        errdefer for (&rows) |*r| r.destroy();
        const family = gpu.Family.of(device);
        return .{
            .fast = fast,
            .gather = gather,
            .slow = slow,
            .rows = rows,
            .family = family,
            .native = if (family.m5Ultra()) try Native.init(device, library) else null,
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.fast.destroy();
        self.gather.destroy();
        self.slow.destroy();
        for (&self.rows) |*r| r.destroy();
        if (self.native) |*native| native.deinit();
    }
};

/// y[out_dim] = q · x[in_dim], BF16 in and out. MLX takes qmv_fast when
/// in_dim % 512 == 0 (any out_dim). The qmv kernel covers only in_dim % 256
/// == 0 with out_dim % 8 == 0 (the K=256 W_up). Other shapes are
/// unsupported here; MLX uses qmv_quad for in_dim 64 and 128.
pub fn encode(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, y: metal.Buffer) !void {
    return encodeFrom(ws, p, q, x, y, 0);
}

/// Select vocabulary rows without changing the single-token reduction.
pub fn encodeLabels(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, row: usize, ids: []const u32, y: metal.Buffer) !void {
    const native = p.native orelse return error.UnsupportedDevice;
    if (q.experts != 1 or q.in_dim % 512 != 0 or @as(u64, q.out_dim) * q.in_dim > std.math.maxInt(u32)) return error.UnsupportedQuantization;
    if (x.length < (row + 1) * q.in_dim * 2) return error.InputBufferTooSmall;
    if (ids.len == 0 or y.length < ids.len * 2) return error.OutputBufferTooSmall;
    for (ids) |id| if (id >= q.out_dim) return error.InvalidToken;
    const labels = try ws.constant(ids.len * 4);
    @memcpy(labels.slice(u32)[0..ids.len], ids);
    try dispatchProduct(ws, native.labels, &.{ q.weight, q.scales, q.biases, x, y, try ws.u32buf(q.in_dim), labels }, .{ ids.len, 1, 1 }, .{ 32, 1, 1 }, row * q.in_dim * 2, 0);
}

/// Only y[first..] is needed. The aligned kernel can skip whole pairs
/// of output rows. Other kernels still compute the entire projection.
pub fn encodeFrom(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, y: metal.Buffer, comptime first: u32) !void {
    const fast = q.in_dim % 512 == 0;
    const slow = q.in_dim % 256 == 0 and q.out_dim % rows_per_threadgroup == 0;
    if (q.experts != 1 or q.out_dim <= first or !(fast or slow)) return error.UnsupportedQuantization;
    if (x.length < @as(usize, q.in_dim) * 2) return error.InputBufferTooSmall;
    if (y.length < @as(usize, q.out_dim) * 2) return error.OutputBufferTooSmall;
    // The pair kernel uses a 32-bit element offset and has no partial
    // output rows. Avoid clamping and slot arithmetic on dense projections.
    if (fast and q.out_dim % 2 == 0 and @as(u64, q.in_dim) * q.out_dim <= std.math.maxInt(u32)) {
        if (p.native) |native| {
            if (first != 0 and first % 2 == 0) {
                // Two Q4 weights per byte and one BF16 scale and bias per 64 weights.
                const skip = first * q.in_dim;
                return ws.cmd.dispatchThreadgroups3D(native.aligned, &.{
                    .{ .index = 0, .buffer = q.weight, .offset = skip / 2 },
                    .{ .index = 1, .buffer = q.scales, .offset = skip / 32 },
                    .{ .index = 2, .buffer = q.biases, .offset = skip / 32 },
                    .{ .index = 3, .buffer = x },
                    .{ .index = 4, .buffer = y, .offset = first * 2 },
                    .{ .index = 5, .buffer = try ws.u32buf(q.in_dim) },
                }, .{ .x = (q.out_dim - first) / 2 }, .{ .x = 32 });
            }
            return ws.cmd.dispatch1DWithThreadgroup(native.aligned, &.{ q.weight, q.scales, q.biases, x, y, try ws.u32buf(q.in_dim) }, q.out_dim / 2 * 32, 32);
        }
    }
    return dispatch(ws, if (fast) p.fast else p.slow, q, &.{}, x, y, 1);
}

/// One decode row from each independent stream. Unlike encodeRows, the
/// summation order never depends on how many other streams are active.
pub fn encodeBatch(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, count: u32, y: metal.Buffer) !void {
    if (count == 1) return encode(ws, p, q, x, y);
    if (count == 0 or count > gpu.max_batch or q.experts != 1 or q.out_dim == 0 or q.in_dim % 512 != 0 or
        @as(u64, q.in_dim) * q.out_dim > std.math.maxInt(u32)) return error.UnsupportedQuantization;
    if (x.length < @as(usize, count) * q.in_dim * 2) return error.InputBufferTooSmall;
    if (y.length < @as(usize, count) * q.out_dim * 2) return error.OutputBufferTooSmall;
    const native = p.native orelse return error.UnsupportedDevice;
    // Limit live accumulators to four rows, even at the widest batch.
    const groups: u32 = (count + 3) / 4;
    const width = (count + groups - 1) / groups;
    const args = [_]metal.Buffer{ q.weight, q.scales, q.biases, x, y, try ws.u32buf(q.in_dim), try ws.u32buf(q.out_dim), try ws.u32buf(count) };
    const threads = groups * 32;
    try ws.cmd.dispatch1DWithThreadgroup(native.batch[width - 2], &args, ((q.out_dim + 1) / 2) * threads, threads);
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
    wide: u32,
    qmv_nax,
    qmm_nax: u32,
    /// The K split; 1 is the plain qmm.
    qmm: u32,
    /// MLX takes a kernel not ported on this family.
    unported,
};

/// MLX v0.32.5 use_qmm_nax_splitk and qmm_nax_k_partitions. On the
/// 64-core Ultra the threadgroup budget always reaches its cap of 256.
fn naxSplit(m: u32, n: u32, k: u32) ?u32 {
    if (n % 64 != 0 or k % 128 != 0) return null;
    const tiles = (n / 64) * ((m + 63) / 64);
    if (tiles > 128) return null;
    var split: u32 = 1;
    while (split < 4 and tiles * split * 2 <= 256 and
        k % (split * 128) == 0 and k / (split * 2) >= 256) split *= 2;
    return split;
}

/// MLX's dispatch_qmm_t for a non-batched product of `m` rows.
fn route(f: gpu.Family, m: u32, n: u32, k: u32) Route {
    const limit = vectorLimit(f, k, n);
    if (f.m5Ultra()) {
        if (m >= 4 and m <= 16 and k >= 1024 and k % 128 == 0 and n >= 512 and n % 32 == 0) return .qmv_nax;
        if (m >= limit or (m >= 8 and m * n >= 16384)) {
            if (naxSplit(m, n, k)) |split| return .{ .qmm_nax = split };
        }
        if (m < limit) {
            if (k == 64 or k == 128) return .unported;
            const tiles = (m + 7) / 8;
            return .{ .wide = (m + tiles - 1) / tiles };
        }
    } else if (f.nax()) {
        return .unported;
    } else if (m <= 16 and useQmvMma(f, m, n, k)) {
        const tm: u32 = if (m > 8) 2 else 1;
        return .{ .mma = .{ .bn = if (f.gen < 15 and tm == 1 and n % 32 == 0) 32 else 16, .tm = tm } };
    }
    if (m >= limit) {
        // qmm_splitk: about 512 threadgroups, whole 64-wide groups per part.
        const tiles = std.math.divCeil(u32, n, 32) catch unreachable;
        var split = @max(1, 512 / (tiles * (std.math.divCeil(u32, m, 32) catch unreachable)));
        split = @min(split, k / 64);
        while (split > 1 and k % (split * 64) != 0) split -= 1;
        // A small unaligned output can still take the SIMD split-K kernel.
        // Without a split MLX returns to its regular NAX matrix product.
        if (split <= 1 and f.m5Ultra()) return .{ .qmm_nax = 1 };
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
        .wide => |nv| try dispatch3(ws, p.native.?.wide[nv - 2], &.{ q.weight, q.scales, q.biases, x, y, dims[0], dims[1], dims[2] }, .{ div(rows, nv), div(n, 8), 1 }, .{ 32, 2, 1 }),
        .qmv_nax => try dispatch3(ws, p.native.?.qmv, &.{ q.weight, q.scales, q.biases, x, y, dims[0], dims[1], dims[2] }, .{ n / 32, 1, 1 }, .{ 32, 8, 1 }),
        inline .qmm, .qmm_nax => |split, tag| return product(ws, p, q, x, 0, rows, y, dims, split, tag == .qmm_nax),
    }
}

/// A physical span of rows with the reduction schedule of its complete
/// MLX call. A reused causal prefix can bisect a projection. Both pieces
/// must keep the original kernel and split-K count.
pub const Segment = struct {
    rows: u32,
    original: u32,

    // A resumed large projection stays a matrix product down to two
    // physical rows. One row uses a different decode path.
    pub fn validRows(self: Segment) bool {
        return self.rows >= 17 or (self.original > 1024 and self.rows >= 2);
    }

    pub fn whole(rows: u32) Segment {
        return .{ .rows = rows, .original = rows };
    }
};

/// Each independent prompt must use its own MLX split-K reduction. Merge
/// adjacent spans only when both the kernel and partition count agree.
pub fn encodeSegments(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, rows: u32, y: metal.Buffer, lengths: []const Segment) !void {
    if (lengths.len == 0) return encodeRows(ws, p, q, x, rows, y);
    const k = q.in_dim;
    const n = q.out_dim;
    if (q.experts != 1 or k % 64 != 0 or n == 0) return error.UnsupportedQuantization;
    if (x.length < @as(usize, rows) * k * 2) return error.InputBufferTooSmall;
    if (y.length < @as(usize, rows) * n * 2) return error.OutputBufferTooSmall;
    var remaining = rows;
    for (lengths) |part| {
        if (!part.validRows() or part.rows > remaining or part.original < part.rows) return error.InvalidBatch;
        remaining -= part.rows;
    }
    if (remaining != 0) return error.InvalidBatch;
    var start: u32 = 0;
    var rest = lengths;
    while (rest.len != 0) {
        const r = route(p.family, rest[0].original, n, k);
        var count: u32 = 0;
        while (rest.len != 0 and std.meta.eql(r, route(p.family, rest[0].original, n, k))) {
            count += rest[0].rows;
            rest = rest[1..];
        }
        const dims = [3]metal.Buffer{ try ws.u32buf(k), try ws.u32buf(n), try ws.u32buf(count) };
        switch (r) {
            .wide => |nv| try dispatchProduct(ws, p.native.?.wide[nv - 2], &.{ q.weight, q.scales, q.biases, x, y, dims[0], dims[1], dims[2] }, .{ (count + nv - 1) / nv, (n + 7) / 8, 1 }, .{ 32, 2, 1 }, start * k * 2, start * n * 2),
            inline .qmm, .qmm_nax => |split, tag| try product(ws, p, q, x, start, count, y, dims, split, tag == .qmm_nax),
            else => return error.ProjectionRouteNotPorted,
        }
        start += count;
    }
}

fn product(ws: *metal.Workspace, p: Pipelines, q: Q4, x: metal.Buffer, start: u32, rows: u32, y: metal.Buffer, dims: [3]metal.Buffer, split: u32, comptime native: bool) !void {
    const k = q.in_dim;
    const n = q.out_dim;
    // Use the exact MLX partition count, including on a reused prompt
    // segment. A larger 32-channel product benefits from the full tile.
    if (!native and split > 1 and k == 2048 and (n == 1 or (n == 32 and split >= 16))) {
        if (p.native) |np| {
            if (np.gates.maxThreads() >= split * 32) {
                const tiles = [3]usize{ (n + 7) / 8, (rows + 7) / 8, 1 };
                const args = [_]metal.Buffer{ q.weight, q.scales, q.biases, x, y, dims[1], dims[2] };
                return dispatchProduct(ws, np.gates, &args, tiles, .{ 32 * split, 1, 1 }, start * k * 2, start * n * 2);
            }
        }
    }
    const bn: u32 = if (native) 64 else 32;
    const aligned = n % bn == 0;
    const bm: u32 = if (native and n >= 64) 64 else 32;
    const grid = [3]usize{ (n + bn - 1) / bn, (rows + bm - 1) / bm, split };
    const group: [3]usize = if (bm == 64) .{ 128, 1, 1 } else .{ 32, 2, 2 };
    const kernel: K = if (split == 1) (if (aligned) .qmm_aligned else .qmm) else (if (aligned) .splitk_aligned else .splitk);
    const pipeline = if (native) blk: {
        const np = p.native.?;
        if (!aligned) break :blk if (bm == 32) np.tail32 else np.tail64;
        break :blk if (split > 1) np.split else np.qmm;
    } else p.rows[@intFromEnum(kernel)];
    if (split == 1) return dispatchProduct(ws, pipeline, &.{ q.weight, q.scales, q.biases, x, y, dims[0], dims[1], dims[2] }, grid, group, start * k * 2, start * n * 2);
    // f32 partial sums, summed in part order and rounded once.
    const stride = rows * n;
    const parts = try ws.scratch(@as(usize, split) * stride * 4);
    try dispatchProduct(ws, pipeline, &.{
        q.weight, q.scales, q.biases, x, parts, dims[0], dims[1], dims[2], try ws.valueBuf(i32, @intCast(k / split)), try ws.valueBuf(i32, @intCast(stride)),
    }, grid, group, start * k * 2, 0);
    ws.barrier();
    // A 1-D grid over the rows x n outputs: gid.x is the flat index.
    try ws.cmd.dispatch1DWithBindings(p.rows[@intFromEnum(K.splitk_accum)], &.{
        .{ .buffer = parts },                                 .{ .buffer = y, .offset = start * n * 2 },
        .{ .buffer = try ws.valueBuf(i32, @intCast(split)) }, .{ .buffer = try ws.valueBuf(i32, @intCast(stride)) },
        .{ .buffer = dims[1] },
    }, stride);
}

fn dispatchProduct(ws: *metal.Workspace, pipeline: metal.Pipeline, buffers: []const metal.Buffer, grid: [3]usize, group: [3]usize, input: usize, output: usize) !void {
    var indexed: [10]metal.IndexedBuffer = undefined;
    for (buffers, 0..) |b, i| indexed[i] = .{ .index = i, .buffer = b };
    indexed[3].offset = input;
    indexed[4].offset = output;
    try ws.cmd.dispatchThreadgroups3D(pipeline, indexed[0..buffers.len], .{ .x = grid[0], .y = grid[1], .z = grid[2] }, .{ .x = group[0], .y = group[1], .z = group[2] });
}

fn dispatch3(ws: *metal.Workspace, pipeline: metal.Pipeline, buffers: []const metal.Buffer, grid: [3]usize, group: [3]usize) !void {
    return dispatchProduct(ws, pipeline, buffers, grid, group, 0, 0);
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
    const ultra = gpu.Family.parse("applegpu_g17d");
    const native_cases = [_]Case{
        .{ .m = 2, .n = 8192, .k = 2048, .want = .{ .wide = 2 } },
        .{ .m = 4, .n = 512, .k = 2048, .want = .qmv_nax },
        .{ .m = 16, .n = 8192, .k = 2048, .want = .qmv_nax },
        .{ .m = 17, .n = 8192, .k = 2048, .want = .{ .qmm_nax = 2 } },
        .{ .m = 17, .n = 2048, .k = 2048, .want = .{ .qmm_nax = 4 } },
        .{ .m = 31, .n = 32, .k = 2048, .want = .{ .wide = 8 } },
        .{ .m = 32, .n = 32, .k = 2048, .want = .{ .qmm = 32 } },
        .{ .m = 512, .n = 260, .k = 8192, .want = .{ .qmm = 2 } },
        .{ .m = 2048, .n = 260, .k = 8192, .want = .{ .qmm_nax = 1 } },
        .{ .m = 2048, .n = 8192, .k = 256, .want = .{ .qmm_nax = 1 } },
    };
    for (native_cases) |c| try std.testing.expectEqual(c.want, route(ultra, c.m, c.n, c.k));
}

test "the second half of a native prefill chunk has one reduction per Qwen4 projection" {
    const ultra = gpu.Family.parse("applegpu_g17d");
    // (output, input) for HC, GDN, sparse attention, PLE and shared MoE.
    for ([_][2]u32{
        .{ 260, 8192 },  .{ 8192, 256 },  .{ 8192, 2048 }, .{ 4096, 2048 },
        .{ 32, 2048 },   .{ 2048, 4096 }, .{ 512, 2048 },  .{ 640, 2048 },
        .{ 2048, 2048 }, .{ 2048, 512 },  .{ 1, 2048 },
    }) |nk| {
        const full = route(ultra, 2048, nk[0], nk[1]);
        for (1025..2048) |m| try std.testing.expectEqual(full, route(ultra, @intCast(m), nk[0], nk[1]));
    }
    try std.testing.expect(!std.meta.eql(route(ultra, 1024, 32, 2048), route(ultra, 2048, 32, 2048)));
}

test "multi-row projections match mlx-lm bit for bit at every route boundary" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    // MLX 0.32.5 on applegpu_g17d and air64_v27 uses different kernels.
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

    // Independent streams use the single-token reduction for every
    // batch width. Include the one-row shared expert gate and a partial
    // output pair. Check all BF16 words against isolated dispatches.
    if (f.m5Ultra()) {
        var buffers: inputs.Buffers = .{ .device = &device };
        defer buffers.deinit();
        var batch_rng: inputs.Stream = .{ .s = 0xB47C };
        for ([_]u32{ 1, 127, 2048 }, [_]u32{ 2048, 512, 4096 }) |n, k| {
            const q = try buffers.q4(&batch_rng, 1, n, k);
            const x = try buffers.bf16(&batch_rng, gpu.max_batch * k, 125, 4, null);
            const y = try buffers.alloc(gpu.max_batch * n * 2);
            const one = try buffers.alloc(k * 2);
            const out = try buffers.alloc(n * 2);
            const expected = try buffers.alloc(gpu.max_batch * n * 2);
            for (0..gpu.max_batch) |row| {
                @memcpy(one.slice(u16), x.slice(u16)[row * k ..][0..k]);
                var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
                try encode(&ws, p, q, one, out);
                try ws.commitAndWait();
                @memcpy(expected.slice(u16)[row * n ..][0..n], out.slice(u16));
            }
            for (2..gpu.max_batch + 1) |count| {
                // Catch omitted stores on a partially overlapping tile and
                // accidental writes into a stream outside this batch.
                for (y.slice(u16), expected.slice(u16)) |*dst, v| dst.* = ~v;
                var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
                try encodeBatch(&ws, p, q, x, @intCast(count), y);
                try ws.commitAndWait();
                try std.testing.expectEqualSlices(u16, expected.slice(u16)[0 .. count * n], y.slice(u16)[0 .. count * n]);
                for (y.slice(u16)[count * n ..], expected.slice(u16)[count * n ..]) |got, v| try std.testing.expectEqual(~v, got);
            }
        }
    }
    // Compare the small gate kernel to MLX's original split and merge.
    // A shortened segment still needs the partitions of its full prompt.
    if (f.m5Ultra()) {
        var reference = p;
        reference.native = null;
        const spans = [_]Segment{
            Segment.whole(33),  .{ .rows = 96, .original = 129 },
            Segment.whole(512), .{ .rows = 71, .original = 513 },
            Segment.whole(205), .{ .rows = 17, .original = 2048 },
        };
        const rows = 33 + 96 + 512 + 71 + 205 + 17;
        var gate_rng: inputs.Stream = .{ .s = 0x60A7 };
        for ([_]u32{ 1, 32 }) |n| {
            var buffers: inputs.Buffers = .{ .device = &device };
            defer buffers.deinit();
            const q = try buffers.q4(&gate_rng, 1, n, 2048);
            const x = try buffers.bf16(&gate_rng, rows * 2048, 125, 4, null);
            const expected = try buffers.alloc(rows * n * 2);
            const got = try buffers.alloc((rows + 8) * n * 2);
            @memset(got.slice(u16), 0xf00d);
            var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
            try encodeSegments(&ws, reference, q, x, rows, expected, &spans);
            try encodeSegments(&ws, p, q, x, rows, got, &spans);
            try ws.commitAndWait();
            try std.testing.expectEqualSlices(u16, expected.slice(u16), got.slice(u16)[0 .. rows * n]);
            for (got.slice(u16)[rows * n ..]) |word| try std.testing.expectEqual(@as(u16, 0xf00d), word);
        }
    }

    // The draw order and digests match testdata/linear_rows_golden.py. Row
    // counts sit on both sides of each switch between qmv, qmv_mma (32- and
    // 16-wide tiles), split-K qmm (with a second row tile at 33) and the
    // short-K qmv.
    const Case = struct { u32, u32, u32, *const [64]u8 };
    const cases = if (f.m5Ultra()) [_]Case{
        .{ 8192, 2048, 2, "5ce1cf644d40ebfe6a9cd55491393e976cb2e8c4ba0f9198eae669f9d106448e" },
        .{ 8192, 2048, 3, "922a6838ee356937e3752a0256b55db3dd4bf23107dcf7670cf026b54dd942e1" },
        .{ 8192, 2048, 8, "220efd7cb1e62e5d534381b3007e4f24a2ba7dd3f418123ffe7af948bad49740" },
        .{ 8192, 2048, 9, "128f7de5f19213165a368fbdf465ac7303bed90270a9b7bed6bbb96461961f48" },
        .{ 8192, 2048, 16, "b68f1c5772bf1beeacc67606fce2b55bbd3d6a35e02e58a51a0cf1faea950dd6" },
        .{ 8192, 2048, 17, "f38fd771497debafe0fc15b16a9e199ddc13e84743a65b95266df40e6ec3af02" },
        .{ 8192, 2048, 40, "d4bf1e7c3f3a61a217c879ac5a902dd940f96e4e3e78ae822f47ccab0e83354f" },
        .{ 32, 2048, 17, "4df92b8a31cfa528fe0679dd07b5d2bc22791abdd14954005d85216c9b95c70e" },
        .{ 32, 2048, 18, "89c4490975bf1e5877595d39e460867d3584e8ca403cbccc53b04e6db29ede6f" },
        .{ 260, 8192, 9, "065185c90dfc9fc97b1fddc9d2bb90a2e95fe847f61c7a46f9d0ce0d1af0270a" },
        .{ 260, 8192, 10, "10d41029cd3033fd2b78f0bd00daec16768b3ace6b578fece3c320b1b3919bfa" },
        .{ 260, 8192, 33, "8b612d04aaf6ddf41ce8c2e2e7b9de0c08bcc20e760c2128d97c4109895eb4d0" },
        .{ 8192, 256, 9, "39387b225ec2d6b50e88890bfeb61d30da526a6ea057f60edc38b029bd7dbe37" },
        .{ 8192, 256, 10, "ce5aa885da4ef01d2793a7979d644dcbb8866d50e0924ae64b08ad08bda22e66" },
    } else [_]Case{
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
