//! Qwen4 sparse MoE for one decode token (mlx-lm qwen4_exp SparseMoeBlock;
//! kernels in qwen4_moe.metal and qwen4_linear.metal). The router picks the
//! top 8 experts in f32; their SwiGLU outputs are summed in f32 with softmax
//! weights, and the gated shared expert is added in BF16.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const gpu = @import("gpu.zig");
const inputs = @import("test_inputs.zig");

pub const top_k = 8;
const hidden = 2048;

pub const Pipelines = struct {
    router: metal.Pipeline,
    topk: metal.Pipeline,
    swiglu: metal.Pipeline,
    combine: metal.Pipeline,
    widen: metal.Pipeline,
    /// From 128 rows: the slot sort, the sorted input rows, MLX's
    /// gather_qmm_rhs, and the combine reading sorted slots.
    sort: metal.Pipeline,
    gather_rows: metal.Pipeline,
    experts_rhs: metal.Pipeline,
    combine_sorted: metal.Pipeline,
    /// MLX's split-K router GEMM: row tile 16 or 32, then M and N aligned
    /// to the tile or not; and its f32 accumulate.
    router_rows: [4]metal.Pipeline,
    router_accum: metal.Pipeline,
    /// MLX's regular steel GEMM for the router past split-K, M aligned to
    /// the 64-row tile or not.
    router_gemm: [2]metal.Pipeline,
    family: gpu.Family,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var router = try device.createPipeline(library, "qwen4_router_f32");
        errdefer router.destroy();
        var topk = try device.createPipeline(library, "qwen4_moe_topk_f32");
        errdefer topk.destroy();
        var swiglu = try device.createPipeline(library, "qwen4_swiglu_bf16");
        errdefer swiglu.destroy();
        var combine = try device.createPipelineWithBoolConstants(library, "qwen4_moe_combine_bf16", &.{.{ .index = 2, .value = false }});
        errdefer combine.destroy();
        var widen = try device.createPipeline(library, "bf16_to_f32");
        errdefer widen.destroy();
        var sort = try device.createPipeline(library, "qwen4_moe_sort");
        errdefer sort.destroy();
        var gather_rows = try device.createPipeline(library, "qwen4_moe_gather_rows_bf16");
        errdefer gather_rows.destroy();
        // Qwen4's expert shapes are 32-aligned in N and K (checked when encoding).
        var experts_rhs = try device.createPipelineWithBoolConstants(library, "affine_gather_qmm_rhs_bfloat16_t_gs_64_b_4_hgs_0_t_1", &.{
            .{ .index = 201, .value = true },
            .{ .index = 202, .value = true },
        });
        errdefer experts_rhs.destroy();
        var combine_sorted = try device.createPipelineWithBoolConstants(library, "qwen4_moe_combine_bf16", &.{.{ .index = 2, .value = true }});
        errdefer combine_sorted.destroy();
        const names = [_][:0]const u8{
            "steel_gemm_splitk_nt_float32_float32_bm16_bn32_bk16_wm2_wn2_MN_taligned_K_taligned",
            "steel_gemm_splitk_nt_float32_float32_bm16_bn32_bk16_wm2_wn2_MN_naligned_K_taligned",
            "steel_gemm_splitk_nt_float32_float32_bm32_bn32_bk16_wm2_wn2_MN_taligned_K_taligned",
            "steel_gemm_splitk_nt_float32_float32_bm32_bn32_bk16_wm2_wn2_MN_naligned_K_taligned",
        };
        var router_rows: [4]metal.Pipeline = undefined;
        for (&router_rows, names, 0..) |*r, name, i| {
            errdefer for (router_rows[0..i]) |*done| done.destroy();
            r.* = try device.createPipeline(library, name);
        }
        errdefer for (&router_rows) |*r| r.destroy();
        var router_accum = try device.createPipeline(library, "steel_gemm_splitk_accum_float32_float32");
        errdefer router_accum.destroy();
        var router_gemm: [2]metal.Pipeline = undefined;
        for (&router_gemm, 0..) |*g, i| {
            errdefer if (i == 1) router_gemm[0].destroy();
            // No batch or C source; N = 256 and K = 2048 align to the tiles.
            g.* = try device.createPipelineWithBoolConstants(library, "steel_gemm_fused_nt_float32_float32_bm64_bn64_bk16_wm2_wn2", &.{
                .{ .index = 10, .value = false },   .{ .index = 100, .value = false }, .{ .index = 110, .value = false },
                .{ .index = 200, .value = i == 1 }, .{ .index = 201, .value = true },  .{ .index = 202, .value = true },
            });
        }
        errdefer for (&router_gemm) |*g| g.destroy();
        return .{
            .router = router,
            .topk = topk,
            .swiglu = swiglu,
            .combine = combine,
            .widen = widen,
            .sort = sort,
            .gather_rows = gather_rows,
            .experts_rhs = experts_rhs,
            .combine_sorted = combine_sorted,
            .router_rows = router_rows,
            .router_accum = router_accum,
            .router_gemm = router_gemm,
            .family = gpu.Family.of(device),
            .linear = try linear.Pipelines.init(device, library),
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.router.destroy();
        self.topk.destroy();
        self.swiglu.destroy();
        self.combine.destroy();
        self.widen.destroy();
        self.sort.destroy();
        self.gather_rows.destroy();
        self.experts_rhs.destroy();
        self.combine_sorted.destroy();
        for (&self.router_rows) |*r| r.destroy();
        self.router_accum.destroy();
        for (&self.router_gemm) |*g| g.destroy();
        self.linear.deinit();
    }
};

/// y[2048] = moe(x[2048]), BF16. `x` and `y` must not alias.
pub fn encode(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, y: metal.Buffer) !void {
    return encodeRows(ws, p, moe, x, 1, y);
}

/// Refuses, as encodeRows does, `rows` rows whose routes are not ported.
pub fn checkRows(p: Pipelines, moe: *const weights.Moe, rows: u32) !void {
    if (rows > 1 and routerRoute(p.family, rows, moe.gate_proj.experts) == .unported) return error.RouterRouteNotPorted;
    if (rows * top_k / moe.gate_proj.experts >= 4 and (moe.gate_proj.out_dim % 32 != 0 or p.family.nax())) return error.ExpertRouteNotPorted;
    for ([_]weights.Q4{ moe.shared_gate_proj, moe.shared_up_proj, moe.shared_expert_gate, moe.shared_down_proj }) |q| try linear.checkRows(p.linear, q, rows);
}

/// y[rows, 2048] = moe(x[rows, 2048]) as one mlx-lm call over `rows` tokens.
/// The router and the shared expert's projections change route with the row
/// count, and so do the experts. mlx-lm's SwitchGLU sorts the slots by
/// expert from 8 rows (64 slots), which leaves each slot's gather_qmv result
/// unchanged; from 128 rows (MLX's B / E >= 4) MLX runs the sorted slots
/// through gather_qmm_rhs instead.
pub fn encodeRows(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, rows: u32, y: metal.Buffer) !void {
    const experts = moe.gate_proj.experts;
    const inter = moe.gate_proj.out_dim;
    const shared_inter = moe.shared_gate_proj.out_dim;
    // The router kernel is MLX's gemv configuration for 128 < experts < 4096
    // (from 2048 < 16 * experts MLX keeps all SIMD groups on whole rows), and
    // the top-k kernel tracks at most 32 experts per lane.
    if (moe.gate_proj.in_dim != hidden or experts <= hidden / 16 or experts > 1024 or experts % 4 != 0 or rows == 0) return error.InvalidMoe;
    const slots = rows * top_k;
    const rhs = slots / experts >= 4;
    // gather_qmm_rhs is instantiated for 32-aligned N and K; NAX GPUs take
    // gather_qmm_rhs_nax.
    if (rhs and (inter % 32 != 0 or p.family.nax())) return error.ExpertRouteNotPorted;
    if (x.length < rows * hidden * 2) return error.InputBufferTooSmall;
    if (y.length < rows * hidden * 2) return error.OutputBufferTooSmall;

    const logits = try ws.scratch(rows * experts * 4);
    const ids = try ws.scratch(slots * 4);
    const probs = try ws.scratch(slots * 4);
    const gate = try ws.scratch(slots * inter * 2);
    const up = try ws.scratch(slots * inter * 2);
    const act = try ws.scratch(slots * inter * 2);
    const routed = try ws.scratch(slots * hidden * 2);
    const sh_gate = try ws.scratch(rows * shared_inter * 2);
    const sh_up = try ws.scratch(rows * shared_inter * 2);
    const sh_act = try ws.scratch(rows * shared_inter * 2);
    const shared = try ws.scratch(rows * hidden * 2);
    const sh_scale = try ws.scratch(rows * 2);

    if (rows == 1) {
        const router_groups = std.math.divCeil(usize, experts, 16) catch unreachable;
        try ws.cmd.dispatch1DWithThreadgroup(p.router, &.{ moe.router, x, logits, try ws.u32buf(hidden), try ws.u32buf(experts) }, router_groups * 128, 128);
    } else {
        try encodeRouterRows(ws, p, moe, x, rows, logits);
    }
    try linear.encodeRows(ws, p.linear, moe.shared_gate_proj, x, rows, sh_gate);
    try linear.encodeRows(ws, p.linear, moe.shared_up_proj, x, rows, sh_up);
    try linear.encodeRows(ws, p.linear, moe.shared_expert_gate, x, rows, sh_scale);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.topk, &.{ logits, ids, probs, try ws.u32buf(experts) }, rows * 32, 32);
    try ws.cmd.dispatch1D(p.swiglu, &.{ sh_gate, sh_up, sh_act, try ws.u32buf(rows * shared_inter) }, rows * shared_inter);
    ws.barrier();
    try linear.encodeRows(ws, p.linear, moe.shared_down_proj, sh_act, rows, shared);
    if (!rhs) {
        try linear.encodeExperts(ws, p.linear, moe.gate_proj, ids, slots, x, hidden, top_k, gate);
        try linear.encodeExperts(ws, p.linear, moe.up_proj, ids, slots, x, hidden, top_k, up);
        ws.barrier();
        try ws.cmd.dispatch1D(p.swiglu, &.{ gate, up, act, try ws.u32buf(slots * inter) }, slots * inter);
        ws.barrier();
        try linear.encodeExperts(ws, p.linear, moe.down_proj, ids, slots, act, inter, 1, routed);
        ws.barrier();
        return ws.cmd.dispatch1D(p.combine, &.{ routed, probs, shared, sh_scale, y, try ws.u32buf(hidden), try ws.u32buf(rows * hidden) }, rows * hidden);
    }

    const order = try ws.scratch(slots * 4);
    const inv = try ws.scratch(slots * 4);
    const offsets = try ws.scratch(experts * 4);
    const xs = try ws.scratch(slots * hidden * 2);
    try ws.cmd.dispatch1DWithThreadgroup(p.sort, &.{ ids, order, inv, offsets, try ws.u32buf(slots) }, experts, experts);
    ws.barrier();
    try ws.cmd.dispatch1D(p.gather_rows, &.{ x, order, xs, try ws.u32buf(hidden), try ws.u32buf(slots * hidden) }, slots * hidden);
    ws.barrier();
    try encodeExpertsSorted(ws, p, moe.gate_proj, offsets, slots, xs, gate);
    try encodeExpertsSorted(ws, p, moe.up_proj, offsets, slots, xs, up);
    ws.barrier();
    try ws.cmd.dispatch1D(p.swiglu, &.{ gate, up, act, try ws.u32buf(slots * inter) }, slots * inter);
    ws.barrier();
    try encodeExpertsSorted(ws, p, moe.down_proj, offsets, slots, act, routed);
    ws.barrier();
    const bindings = [_]metal.Buffer{ routed, probs, shared, sh_scale, y, try ws.u32buf(hidden), try ws.u32buf(rows * hidden), inv };
    try ws.cmd.dispatch1D(p.combine_sorted, &bindings, rows * hidden);
}

/// MLX's gather_qmm_rhs: y[s] = q[expert of s] · x[s] for `slots` rows of x
/// sorted by expert, where expert e owns rows offsets[e] up to offsets[e+1].
fn encodeExpertsSorted(ws: *metal.Workspace, p: Pipelines, q: weights.Q4, offsets: metal.Buffer, slots: u32, x: metal.Buffer, y: metal.Buffer) !void {
    const n = q.out_dim;
    const bindings = [_]metal.IndexedBuffer{
        .{ .index = 0, .buffer = x },
        .{ .index = 1, .buffer = q.weight },
        .{ .index = 2, .buffer = q.scales },
        .{ .index = 3, .buffer = q.biases },
        .{ .index = 4, .buffer = offsets },
        .{ .index = 5, .buffer = y },
        .{ .index = 6, .buffer = try ws.valueBuf(i32, @intCast(slots)) },
        .{ .index = 7, .buffer = try ws.valueBuf(i32, @intCast(n)) },
        .{ .index = 8, .buffer = try ws.valueBuf(i32, @intCast(q.in_dim)) },
        .{ .index = 9, .buffer = try ws.valueBuf(i32, @intCast(q.experts)) },
    };
    // bm 16, bn 32, wm 1, wn 2: a tile row per 16 sorted slots, plus one per
    // expert boundary at most.
    const tiles = @min(slots, (std.math.divCeil(u32, slots, 16) catch unreachable) + q.experts - 1);
    try ws.cmd.dispatchThreadgroups3D(p.experts_rhs, &bindings, .{ .x = std.math.divCeil(u32, n, 32) catch unreachable, .y = tiles, .z = 1 }, .{ .x = 32, .y = 2, .z = 1 });
}

/// MLX's GEMMSpiltKParams.
const SplitKParams = extern struct {
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldc: i32,
    tiles_n: i32,
    tiles_m: i32,
    partitions: i32,
    partition_stride: i32,
    partition_size: i32,
    swizzle_log: i32,
    k_iterations: i32,
};

/// MLX's next_power_of_2 (0 stays 0).
fn nextPow2(n: u32) u32 {
    return if (n <= 1) n else std.math.ceilPowerOfTwoAssert(u32, n);
}

const RouterRoute = union(enum) {
    /// The split-K GEMM's part count.
    splitk: u32,
    /// The regular GEMM with medium-device tiles.
    gemm,
    /// NAX, or the 'g', 'p' and 'd' tiles of GEMM_TPARAM_MACRO.
    unported,
};

/// MLX's steel_matmul_axpby for the router at `rows` rows (2 or more).
fn routerRoute(f: gpu.Family, rows: u32, experts: u32) RouterRoute {
    if (f.nax()) return .unported;
    const threshold: u32 = if (f.class == 's' or f.class == 'd') 2048 else 1024;
    const tiles16 = (std.math.divCeil(u32, rows, 16) catch unreachable) * (std.math.divCeil(u32, experts, 16) catch unreachable);
    if (tiles16 <= threshold and hidden >= @max(rows, experts)) {
        const tiles32 = (std.math.divCeil(u32, rows, 32) catch unreachable) * (std.math.divCeil(u32, experts, 32) catch unreachable);
        return .{ .splitk = @min(@max(2, nextPow2(hidden / 16 / tiles32)), 32) };
    }
    if (f.class == 'g' or f.class == 'p' or f.class == 'd') return .unported;
    return .gemm;
}

/// logits[rows, experts] = f32(x[rows, 2048]) · f32(router)ᵀ, as mlx-lm's
/// `gate(x.astype(float32))` computes it for `rows` rows at once.
pub fn encodeRouterRows(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, rows: u32, logits: metal.Buffer) !void {
    const experts = moe.gate_proj.experts;
    // MLX's tiles divide 256 experts evenly; other counts are not ported.
    if (rows < 2 or experts != 256) return error.InvalidMoe;
    if (x.length < @as(usize, rows) * hidden * 2) return error.InputBufferTooSmall;
    if (logits.length < @as(usize, rows) * experts * 4) return error.OutputBufferTooSmall;
    const route = routerRoute(p.family, rows, experts);
    if (route == .unported) return error.RouterRouteNotPorted;

    const xf = try ws.scratch(@as(usize, rows) * hidden * 4);
    const wf = try ws.scratch(@as(usize, experts) * hidden * 4);
    try ws.cmd.dispatch1D(p.widen, &.{ x, xf, try ws.u32buf(rows * hidden) }, rows * hidden);
    try ws.cmd.dispatch1D(p.widen, &.{ moe.router, wf, try ws.u32buf(experts * hidden) }, experts * hidden);
    ws.barrier();
    const split = switch (route) {
        .splitk => |n| n,
        .gemm => {
            const gemm_params: gpu.GemmParams = .{
                .m = @intCast(rows),
                .n = @intCast(experts),
                .k = hidden,
                .lda = hidden,
                .ldb = hidden,
                .ldd = @intCast(experts),
                .tiles_n = @intCast(experts / 64),
                .tiles_m = @intCast(std.math.divCeil(u32, rows, 64) catch unreachable),
                .batch_stride_d = @as(i64, rows) * experts,
                .k_iterations = hidden / 16,
                .batch_ndim = 1,
            };
            const bindings = [_]metal.IndexedBuffer{
                .{ .index = 0, .buffer = xf },
                .{ .index = 1, .buffer = wf },
                .{ .index = 3, .buffer = logits },
                .{ .index = 4, .buffer = try ws.valueBuf(gpu.GemmParams, gemm_params) },
            };
            return ws.cmd.dispatchThreadgroups3D(p.router_gemm[@intFromBool(rows % 64 == 0)], &bindings, .{
                .x = @intCast(gemm_params.tiles_n),
                .y = @intCast(gemm_params.tiles_m),
                .z = 1,
            }, .{ .x = 32, .y = 2, .z = 2 });
        },
        .unported => unreachable,
    };
    const bm: u32 = if (rows < 40) 16 else 32;
    const aligned = rows % bm == 0 and experts % 32 == 0;
    const k_iterations = hidden / 16 / split;
    const tiles_m = std.math.divCeil(u32, rows, bm) catch unreachable;
    const stride = rows * experts;
    const params: SplitKParams = .{
        .m = @intCast(rows),
        .n = @intCast(experts),
        .k = hidden,
        .lda = hidden,
        .ldb = hidden,
        .ldc = @intCast(experts),
        .tiles_n = @intCast(experts / 32),
        .tiles_m = @intCast(tiles_m),
        .partitions = @intCast(split),
        .partition_stride = @intCast(stride),
        .partition_size = @intCast(k_iterations * 16),
        .swizzle_log = 0,
        .k_iterations = @intCast(k_iterations),
    };
    const parts = try ws.scratch(@as(usize, split) * stride * 4);
    const pipeline = p.router_rows[@as(usize, if (bm == 32) 2 else 0) + @intFromBool(!aligned)];
    const bindings = [_]metal.IndexedBuffer{
        .{ .index = 0, .buffer = xf },
        .{ .index = 1, .buffer = wf },
        .{ .index = 2, .buffer = parts },
        .{ .index = 3, .buffer = try ws.valueBuf(SplitKParams, params) },
    };
    try ws.cmd.dispatchThreadgroups3D(pipeline, &bindings, .{ .x = experts / 32, .y = tiles_m, .z = split }, .{ .x = 32, .y = 2, .z = 2 });
    ws.barrier();
    // A 1-D grid over the outputs; the sum runs over parts in order.
    try ws.cmd.dispatch1D(p.router_accum, &.{ parts, logits, try ws.valueBuf(i32, @intCast(split)), try ws.valueBuf(i32, @intCast(stride)), try ws.valueBuf(i32, @intCast(experts)) }, stride);
}

test "router routes follow MLX" {
    const v27 = gpu.Family.parse("air64_v27");
    try std.testing.expectEqual(RouterRoute{ .splitk = 16 }, routerRoute(v27, 2, 256));
    try std.testing.expectEqual(RouterRoute{ .splitk = 16 }, routerRoute(v27, 32, 256));
    try std.testing.expectEqual(RouterRoute{ .splitk = 8 }, routerRoute(v27, 33, 256));
    // 128 / (32 * 8) is 0: MLX's floor of 2 partitions.
    try std.testing.expectEqual(RouterRoute{ .splitk = 2 }, routerRoute(v27, 1024, 256));
    try std.testing.expectEqual(RouterRoute.gemm, routerRoute(v27, 1025, 256));
    // Max and Ultra keep split-K to 2048 rows; past it Ultra takes its own tiles.
    try std.testing.expectEqual(RouterRoute{ .splitk = 2 }, routerRoute(gpu.Family.parse("applegpu_g15s"), 2048, 256));
    try std.testing.expectEqual(RouterRoute.gemm, routerRoute(gpu.Family.parse("applegpu_g15s"), 2049, 256));
    try std.testing.expectEqual(RouterRoute.unported, routerRoute(gpu.Family.parse("applegpu_g15d"), 2049, 256));
    try std.testing.expectEqual(RouterRoute.unported, routerRoute(gpu.Family.parse("applegpu_g16g"), 1025, 256));
    try std.testing.expectEqual(RouterRoute.unported, routerRoute(gpu.Family.parse("applegpu_g17s"), 2, 256));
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
    try ws.cmd.dispatch1D(p.combine, &.{ routed, probs, shared, shared_gate, y, try ws.u32buf(hidden), try ws.u32buf(hidden) }, hidden);
    try ws.commitAndWait();
    try std.testing.expectEqual(@as(u16, 0x3100), y.slice(u16)[0]);
}

test "multi-row router matches mlx-lm bit for bit" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    // The digests come from mlx 0.32.5 on a generation-2 GPU (air64_v27).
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

    // The draw order and digests match testdata/router_rows_golden.py: 16-row
    // tiles to 39 rows, 32-row tiles from 40, aligned and not, and the split
    // count halving past 32, 96 and 160 rows; then the regular GEMM past 1024
    // rows, its 64-row tiles aligned or not.
    const experts = 256;
    const cases = [_]struct { u32, *const [64]u8 }{
        .{ 2, "9d28af9ac976fb463b75cdfd4c6cf00bed090c2af41520201610037d0f86009b" },
        .{ 16, "a7d4ebed60883616e981d290882f822f73df3766193e3cfa4a699d2bf37b0a4d" },
        .{ 17, "6cabe04d31e97eab4e0b19b12f40e79a5835dbca6a4f536be0f273ad503c1892" },
        .{ 32, "7615c2587bbdd0d9f15620507da89f0b8ce5640810e63887b69cc4136628914a" },
        .{ 33, "f854ad5c8c9620a9c02bd9219eac6d8dd37ac0f4b9d1b21c1a660f5f2a386a20" },
        .{ 40, "03edf078c7c802c4f253960f2fd85e15f24ff973ca9bd25c1df26f7be0e91916" },
        .{ 64, "c7827996322b7c80453c632d6ac0301601ab52c69cbcb569674b4aae63320174" },
        .{ 97, "671730fa2a3eccd468cf3579d287370285a61d80f297ad546ae55c16137c4e24" },
        .{ 161, "b69fae6b66c20178ea91470e5eb825b7e03cb57d4a0789892e7bc71c6ed58a22" },
        .{ 1024, "60464761e9a86e5b88426c26104e8be12ce195231d31b72b6523c64684fe4baa" },
        .{ 1025, "5f42ef6f7d39666a889905129ba2f116342e610ac7acf11b3799117964c03363" },
        .{ 1088, "d6b8db8e592e0c372006f4e2ddea49fd13c66c726e64372d920bcb6be80da552" },
        .{ 2048, "3f91d6c91edfefb9530b234159a12532835eb669f2c38113d121b2a715e7d9e4" },
    };
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x524F5554 };
    var moe: weights.Moe = undefined;
    moe.router = try bufs.bf16(&rng, experts * hidden, 118, 4, null);
    moe.gate_proj.experts = experts;
    const x = try bufs.bf16(&rng, 2048 * hidden, 125, 4, null);
    const logits = try bufs.alloc(2048 * experts * 4);
    for (cases) |c| {
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeRouterRows(&ws, p, &moe, x, c[0], logits);
        try ws.commitAndWait();
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(logits.slice(u8)[0 .. @as(usize, c[0]) * experts * 4], &digest, .{});
        std.testing.expectEqualStrings(c[1], &std.fmt.bytesToHex(digest, .lower)) catch |err| {
            std.debug.print("router rows {d} differs from mlx-lm\n", .{c[0]});
            return err;
        };
    }
}

test "sparse MoE over several rows matches mlx-lm bit for bit" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    // The digests come from mlx 0.32.5 on a generation-2 GPU (air64_v27).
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

    // The draw order and digests match testdata/moe_rows_golden.py.
    const cases = [_]struct { u32, *const [64]u8 }{
        .{ 2, "4ab382214ed942d8e3f14c8d595dacf65c25180d0d3628577577bb0a575079e1" },
        .{ 3, "32f1c99f11ccd81e2af2e8bd3f0f2ff7c7b022b85f84fb91180e1b13f3a7b505" },
        .{ 8, "961c3d65217fdcd6b761d7c48b85bf9b8c7b23f1be1c777c33db69a7b6fd9d70" },
        .{ 13, "5d64f89e0e9a69365aa42d503e14094edfa184f79992fe6e61b082e91ac289ce" },
        .{ 19, "66867a0d9f13af93556f6d432fb4012133960ed2d9b58c582cc17b0ed11de1d1" },
        .{ 40, "846b30e9ab67557b79c4faa2f02240dbdeecb5a4f9b052ce2f93d50daff7d45f" },
        .{ 127, "d83f4a2ad7c2c4bc724d15eaceeef5f7a3607b9f34e4e7cda09740c647674abe" },
        .{ 128, "ce620c6ba1333a37abbe8230f49193c2135a6e14c792aa4a461d9fce2e905d5c" },
        .{ 129, "a2fde5190e340a58a5fa145c85d92b722b866be65b933092583210950b7a7a2e" },
        .{ 520, "64853dcbd2fa5d4acd0c59782cb08ce0aaddbf6f5029a2f372137eacb959ce43" },
    };
    const experts = 256;
    const inter = 512;
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x4D4F4552 };
    var moe: weights.Moe = undefined;
    moe.router = try bufs.bf16(&rng, experts * hidden, 118, 4, null);
    moe.shared_gate_proj = try bufs.q4(&rng, 1, inter, hidden);
    moe.shared_up_proj = try bufs.q4(&rng, 1, inter, hidden);
    moe.shared_down_proj = try bufs.q4(&rng, 1, hidden, inter);
    moe.shared_expert_gate = try bufs.q4(&rng, 1, 1, hidden);
    moe.gate_proj = try bufs.q4(&rng, experts, inter, hidden);
    moe.up_proj = try bufs.q4(&rng, experts, inter, hidden);
    moe.down_proj = try bufs.q4(&rng, experts, hidden, inter);
    const y = try bufs.alloc(520 * hidden * 2);
    for (cases) |c| {
        const rows, const want = c;
        var case_bufs: inputs.Buffers = .{ .device = &device };
        defer case_bufs.deinit();
        const x = try case_bufs.bf16(&rng, rows * hidden, 125, 4, null);
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeRows(&ws, p, &moe, x, rows, y);
        try ws.commitAndWait();
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(y.slice(u8)[0 .. rows * hidden * 2], &digest, .{});
        std.testing.expectEqualStrings(want, &std.fmt.bytesToHex(digest, .lower)) catch |err| {
            std.debug.print("{d} rows differ from mlx-lm\n", .{rows});
            return err;
        };
    }
}
