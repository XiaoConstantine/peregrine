//! Qwen4 sparse MoE for one decode token (mlx-lm qwen4_exp SparseMoeBlock;
//! kernels in qwen4_moe.metal and qwen4_linear.metal). The router picks the
//! top 8 experts in f32; their SwiGLU outputs are summed in f32 with softmax
//! weights, and the gated shared expert is added in BF16.

const std = @import("std");
const Inputs = @import("prepared.zig").Inputs;
const metal = @import("../../runtime/metal.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const gpu = @import("gpu.zig");
const inputs = @import("test_inputs.zig");

pub const top_k = 8;
const hidden = 2048;

const Native = struct {
    router: metal.Pipeline,
    full_router: metal.Pipeline,
    experts: metal.Pipeline,
    gather: metal.Pipeline,
    small_experts: metal.Pipeline,
    small_gather: metal.Pipeline,
    grouped_qmv: metal.Pipeline,
    route_gate: metal.Pipeline,
    shared_pair: metal.Pipeline,
    routed_pair: metal.Pipeline,
    down_2: metal.Pipeline,
    down_4: metal.Pipeline,

    fn init(device: *metal.Device, library: metal.Library) !Native {
        var router = try device.createPipeline(library, "qwen4_router_nax");
        errdefer router.destroy();
        var full_router = try device.createPipeline(library, "qwen4_router_full_nax");
        errdefer full_router.destroy();
        var experts = try device.createPipelineWithBoolConstants(library, "qwen4_experts_nax", &.{.{ .index = 203, .value = false }});
        errdefer experts.destroy();
        var gather = try device.createPipelineWithBoolConstants(library, "qwen4_experts_nax", &.{.{ .index = 203, .value = true }});
        errdefer gather.destroy();
        var small_experts = try device.createPipelineWithBoolConstants(library, "qwen4_experts_small_nax", &.{.{ .index = 203, .value = false }});
        errdefer small_experts.destroy();
        var small_gather = try device.createPipelineWithBoolConstants(library, "qwen4_experts_small_nax", &.{.{ .index = 203, .value = true }});
        errdefer small_gather.destroy();
        if (experts.maxThreads() < 128 or gather.maxThreads() < 128 or
            small_experts.maxThreads() < 64 or small_gather.maxThreads() < 128)
            return error.ExpertRouteNotPorted;
        var grouped_qmv = try device.createPipeline(library, "qwen4_grouped_qmv");
        errdefer grouped_qmv.destroy();
        var route_gate = try device.createPipeline(library, "qwen4_moe_route_gate");
        errdefer route_gate.destroy();
        var shared_pair = try device.createPipelineWithBoolConstants(library, "qwen4_moe_pair", &.{.{ .index = 3, .value = false }});
        errdefer shared_pair.destroy();
        var routed_pair = try device.createPipelineWithBoolConstants(library, "qwen4_moe_pair", &.{.{ .index = 3, .value = true }});
        errdefer routed_pair.destroy();
        var down_2 = try device.createPipeline(library, "qwen4_moe_down_2");
        errdefer down_2.destroy();
        return .{
            .router = router,
            .full_router = full_router,
            .experts = experts,
            .gather = gather,
            .small_gather = small_gather,
            .small_experts = small_experts,
            .grouped_qmv = grouped_qmv,
            .route_gate = route_gate,
            .shared_pair = shared_pair,
            .routed_pair = routed_pair,
            .down_2 = down_2,
            .down_4 = try device.createPipeline(library, "qwen4_moe_down_4"),
        };
    }

    fn deinit(self: *Native) void {
        self.router.destroy();
        self.full_router.destroy();
        self.experts.destroy();
        self.gather.destroy();
        self.small_gather.destroy();
        self.small_experts.destroy();
        self.grouped_qmv.destroy();
        self.route_gate.destroy();
        self.shared_pair.destroy();
        self.routed_pair.destroy();
        self.down_4.destroy();
        self.down_2.destroy();
    }
};

pub const Pipelines = struct {
    router: metal.Pipeline,
    topk: metal.Pipeline,
    swiglu: metal.Pipeline,
    combine: metal.Pipeline,
    widen: metal.Pipeline,
    /// The slot sort, sorted input rows, MLX's gather_qmm_rhs, and the
    /// combine reading sorted slots.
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
    native: ?Native,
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
        const family = gpu.Family.of(device);
        var native = if (family.m5Ultra()) try Native.init(device, library) else null;
        errdefer if (native) |*n| n.deinit();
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
            .native = native,
            .family = family,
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
        if (self.native) |*n| n.deinit();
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
    if (rows * top_k / moe.gate_proj.experts >= 4) try checkExpertShape(p, moe.gate_proj.out_dim);
    for ([_]weights.Q4{ moe.shared_gate_proj, moe.shared_up_proj, moe.shared_expert_gate, moe.shared_down_proj }) |q| try linear.checkRows(p.linear, q, rows);
}

fn checkExpertShape(p: Pipelines, inter: u32) !void {
    if (p.family.nax()) {
        if (p.native == null or inter % 64 != 0) return error.ExpertRouteNotPorted;
    } else if (inter % 32 != 0) return error.ExpertRouteNotPorted;
}

/// y[rows, 2048] = moe(x[rows, 2048]) as one mlx-lm call over `rows` tokens.
/// The router and the shared expert's projections change route with the row
/// count, and so do the experts. mlx-lm's SwitchGLU sorts the slots by
/// expert from 8 rows (64 slots), which leaves each slot's gather_qmv result
/// unchanged; from 128 rows (MLX's B / E >= 4) MLX runs the sorted slots
/// through gather_qmm_rhs instead.
pub fn encodeRows(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, rows: u32, y: metal.Buffer) !void {
    return encodeSegments(ws, p, moe, x, rows, y, &.{}, null);
}

pub const PreparedExperts = struct {
    groups: *const Groups,
    prepared: *const Inputs,

    /// Both wide decode and short prefills use the same vector reductions.
    /// Each slot returns to its original position before the ordered mix.
    fn project(self: PreparedExperts, ws: *metal.Workspace, moe: *const weights.Moe, plan: metal.Buffer, slots: u32, scaled: metal.Buffer, act: metal.Buffer, routed: metal.Buffer) !void {
        const g = moe.gate_proj;
        const u = moe.up_proj;
        const d = moe.down_proj;
        const jobs = compactJobs(slots);
        if (g.in_dim != hidden or g.out_dim != 512 or u.in_dim != hidden or u.out_dim != 512 or d.in_dim != 512 or d.out_dim != hidden or g.experts != 256) return error.InvalidMoe;
        try gpu.dispatchRows(ws, self.groups.pair, &.{ g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, scaled, act, plan }, 512 * 32, 256, jobs);
        ws.barrier();
        const packed_act = try self.prepared.prepare(ws, act, slots * 512);
        ws.barrier();
        try gpu.dispatchRows(ws, self.groups.prepared_down.?, &.{ d.weight, d.scales, d.biases, plan, packed_act, routed }, hidden / 4 * 32, 256, jobs);
        ws.barrier();
    }
};

pub fn encodeSegments(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, rows: u32, y: metal.Buffer, lengths: []const linear.Segment, kernels: ?PreparedExperts) !void {
    const experts = moe.gate_proj.experts;
    const inter = moe.gate_proj.out_dim;
    const shared_inter = moe.shared_gate_proj.out_dim;
    // The router kernel is MLX's gemv configuration for 128 < experts < 4096
    // (from 2048 < 16 * experts MLX keeps all SIMD groups on whole rows), and
    // the top-k kernel tracks at most 32 experts per lane.
    if (moe.gate_proj.in_dim != hidden or experts <= hidden / 16 or experts > 1024 or experts % 4 != 0 or rows == 0) return error.InvalidMoe;
    const slots = rows * top_k;
    // Select the expert reduction before packing. Vector reductions have
    // 12-bit slots. The sorted matrix route accepts a larger batch.
    const first = if (lengths.len == 0) rows else lengths[0].original;
    const rhs = first * top_k / experts >= 4;
    if (lengths.len != 0 and (kernels == null or rows >= 1024 or (!rhs and slots > 4096))) return error.InvalidBatch;
    for (lengths) |part| if (!part.validRows() or (part.original * top_k / experts >= 4) != rhs) return error.InvalidBatch;
    if (rhs) try checkExpertShape(p, inter);
    if (x.length < rows * hidden * 2) return error.InputBufferTooSmall;
    if (y.length < rows * hidden * 2) return error.OutputBufferTooSmall;

    if (rows == 1 and inter == 512 and shared_inter == 512 and experts == 256 and
        moe.shared_gate_proj.in_dim == hidden and moe.shared_up_proj.in_dim == hidden and
        moe.shared_up_proj.out_dim == inter and moe.up_proj.in_dim == hidden and moe.up_proj.out_dim == inter and
        moe.down_proj.in_dim == inter and moe.down_proj.out_dim == hidden)
    {
        if (p.native != null) return encodeBatch(ws, p, moe, x, 1, y);
    }
    const logits = try ws.scratch(rows * experts * 4);
    const ids = try ws.scratch(slots * 4);
    const probs = try ws.scratch(slots * 4);

    const act = try ws.scratch(slots * inter * 2);
    const routed = try ws.scratch(slots * hidden * 2);
    const sh_gate = try ws.scratch(rows * shared_inter * 2);
    const sh_up = try ws.scratch(rows * shared_inter * 2);
    const sh_act = try ws.scratch(rows * shared_inter * 2);
    const shared = try ws.scratch(rows * hidden * 2);
    const sh_scale = try ws.scratch(rows * 2);

    if (rows == 1) {
        try ws.cmd.dispatch1DWithThreadgroup(p.router, &.{ moe.router, x, logits }, experts * 32, 64);
    } else {
        // A single resumed segment follows the full prompt's reduction.
        // Packed short prompts all use the same split as before.
        try encodeRouter(ws, p, moe, x, rows, if (lengths.len == 1) first else rows, logits);
    }
    try linear.encodeSegments(ws, p.linear, moe.shared_gate_proj, x, rows, sh_gate, lengths);
    try linear.encodeSegments(ws, p.linear, moe.shared_up_proj, x, rows, sh_up, lengths);
    try linear.encodeSegments(ws, p.linear, moe.shared_expert_gate, x, rows, sh_scale, lengths);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.topk, &.{ logits, ids, probs, try ws.u32buf(experts) }, rows * 32, 32);
    try ws.cmd.dispatch1DWithThreadgroup(p.swiglu, &.{ sh_gate, sh_up, sh_act, try ws.u32buf(rows * shared_inter) }, rows * shared_inter, 256);
    ws.barrier();
    try linear.encodeSegments(ws, p.linear, moe.shared_down_proj, sh_act, rows, shared, lengths);
    // Keep MLX's multi-row router and shared projections. Short prompts
    // still use vector reductions for the routed experts, so they can
    // share the exact decoder's fused gate/up pair and prepared down pass.
    if (!rhs and rows >= 32 and rows <= 512 and kernels != null) {
        const plan = try ws.scratch(compactJobs(slots) * 8);
        try kernels.?.groups.planSlots(ws, ids, slots, plan);
        const scaled = try kernels.?.prepared.prepare(ws, x, rows * hidden);
        ws.barrier();
        try kernels.?.project(ws, moe, plan, slots, scaled, act, routed);
        return ws.cmd.dispatch1DWithThreadgroup(p.combine, &.{ routed, probs, shared, sh_scale, y, try ws.u32buf(hidden), try ws.u32buf(rows * hidden) }, rows * hidden, 128);
    }
    // Grouping QMV slots keeps a repeated expert's weights hot. For QMM
    // the sorted groups are required, including on the fallback route.
    const sorted = rhs or (p.native != null and rows >= 8 and inter % 512 == 0);
    var xs = x;
    var groups = ids;
    var inv: ?metal.Buffer = null;
    var tokens: ?metal.Buffer = null;
    if (sorted) {
        const order = try ws.scratch(slots * 4);
        inv = try ws.scratch(slots * 4);
        const tile_rows: u32 = if (p.native == null) 0 else if (rhs) expertRows(slots, experts) else 3;
        groups = try ws.scratch(if (tile_rows == 0) experts * 4 else (1 + expertTiles(slots, experts, tile_rows)) * 16);
        try ws.cmd.dispatch1DWithThreadgroup(p.sort, &.{ ids, order, inv.?, groups, try ws.u32buf(slots), try ws.u32buf(tile_rows) }, experts, experts);
        ws.barrier();
        if (rhs and p.native != null) {
            // Native QMM reads the token row directly, avoiding eight copies.
            tokens = order;
        } else {
            xs = try ws.scratch(slots * hidden * 2);
            const vectors = hidden / 4;
            try ws.cmd.dispatch1DWithThreadgroup(p.gather_rows, &.{ x, order, xs, try ws.u32buf(vectors), try ws.u32buf(slots * vectors) }, slots * vectors, 256);
            ws.barrier();
        }
    }
    if (tokens) |order| {
        try encodeExpertsSorted(ws, p, rhs, moe.gate_proj, groups, slots, xs, act, .{ .order = order, .up = moe.up_proj });
    } else {
        const gate = try ws.scratch(slots * inter * 2);
        const up = try ws.scratch(slots * inter * 2);
        if (sorted) {
            try encodeExpertsSorted(ws, p, rhs, moe.gate_proj, groups, slots, xs, gate, null);
            try encodeExpertsSorted(ws, p, rhs, moe.up_proj, groups, slots, xs, up, null);
        } else {
            try linear.encodeExperts(ws, p.linear, moe.gate_proj, groups, slots, xs, hidden, top_k, gate);
            try linear.encodeExperts(ws, p.linear, moe.up_proj, groups, slots, xs, hidden, top_k, up);
        }
        ws.barrier();
        try ws.cmd.dispatch1DWithThreadgroup(p.swiglu, &.{ gate, up, act, try ws.u32buf(slots * inter) }, slots * inter, 256);
    }
    ws.barrier();
    if (sorted) {
        try encodeExpertsSorted(ws, p, rhs, moe.down_proj, groups, slots, act, routed, null);
    } else {
        try linear.encodeExperts(ws, p.linear, moe.down_proj, groups, slots, act, inter, 1, routed);
    }
    ws.barrier();
    const bindings = [_]metal.Buffer{ routed, probs, shared, sh_scale, y, try ws.u32buf(hidden), try ws.u32buf(rows * hidden) };
    if (inv) |indices| {
        try ws.cmd.dispatch1DWithThreadgroup(p.combine_sorted, &(bindings ++ [_]metal.Buffer{indices}), rows * hidden, 256);
    } else try ws.cmd.dispatch1DWithThreadgroup(p.combine, &bindings, rows * hidden, 256);
}

pub fn encodeBatch(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, count: u32, y: metal.Buffer) !void {
    return encodeVerify(ws, p, moe, x, count, y, null, null);
}

pub const Groups = struct {
    audit_plan: ?metal.Buffer = null,
    router: metal.Pipeline,
    route: metal.Pipeline,
    wide: metal.Pipeline,
    compact: ?metal.Pipeline = null,
    prefill_compact: ?metal.Pipeline = null,
    prepared_down: ?metal.Pipeline = null,
    pair: metal.Pipeline,
    down: [3]metal.Pipeline,
    tile: u32 = 4,
    pair_size: u32 = 64,
    down_size: u32 = 64,
    features: u32 = 4,
    // Adaptive verification groups only the first projection pair
    // on short drafts. Long drafts use both grouped projections.
    adaptive: bool = false,

    pub fn tileFor(self: *const Groups, count: usize) u32 {
        return if (self.adaptive and count >= 16) 4 else self.tile;
    }

    pub fn init(device: *metal.Device, lib: metal.Library) !Groups {
        var router = try device.createPipeline(lib, "verify_router");
        errdefer router.destroy();
        var route = try device.createPipeline(lib, "verify_route");
        errdefer route.destroy();
        var wide = try device.createPipeline(lib, "verify_route_wide");
        errdefer wide.destroy();
        if (route.maxThreads() < 512 or wide.maxThreads() < 1024) return error.UnsupportedVerifier;
        var pair = try device.createPipeline(lib, "verify_pair");
        errdefer pair.destroy();
        var down: [3]metal.Pipeline = undefined;
        inline for (&down, 0..) |*d, i| {
            errdefer for (down[0..i]) |*v| v.destroy();
            d.* = try device.createPipeline(lib, std.fmt.comptimePrint("verify_down_{d}", .{2 << i}));
        }
        return .{ .router = router, .route = route, .wide = wide, .pair = pair, .down = down };
    }

    // A batch or adaptive verifier above 32 rows needs more than
    // 256 routed slots. Both use the compact planner and prepared down path.
    pub fn initBatch(device: *metal.Device, lib: metal.Library) !Groups {
        var groups = try init(device, lib);
        errdefer groups.deinit();
        groups.adaptive = true;
        groups.tile = 3;
        groups.prepared_down = try device.createPipeline(lib, "batch_down_prepared");
        groups.compact = try device.createPipeline(lib, "batch_compact");
        groups.prefill_compact = try device.createPipeline(lib, "prefill_compact");
        if (groups.compact.?.maxThreads() < 1024 or groups.prefill_compact.?.maxThreads() < 1024) return error.UnsupportedVerifier;
        return groups;
    }

    fn planSlots(self: *const Groups, ws: *metal.Workspace, ids: metal.Buffer, slots: u32, plan: metal.Buffer) !void {
        if (slots > 4096) return error.BadExpertPlan;
        const compact = if (slots > 1024) self.prefill_compact else self.compact;
        const n = compactThreads(slots);
        try ws.cmd.dispatch1DWithThreadgroup(compact orelse return error.BadExpertPlan, &.{ ids, plan, try ws.u32buf(slots), try ws.u32buf(compactJobs(slots)) }, n, n);
    }

    pub fn deinit(self: *Groups) void {
        self.router.destroy();
        self.route.destroy();
        self.wide.destroy();
        if (self.compact) |*c| c.destroy();
        if (self.prefill_compact) |*c| c.destroy();
        if (self.prepared_down) |*d| d.destroy();
        self.pair.destroy();
        for (&self.down) |*d| d.destroy();
    }
};

fn compactJobs(slots: u32) u32 {
    return (slots + 3 * 256) / 4;
}

fn compactThreads(slots: u32) u32 {
    return if (slots <= 512) 512 else 1024;
}

pub fn encodeVerify(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, count: u32, y: metal.Buffer, group: ?*const Groups, prepared: ?*const Inputs) !void {
    const native = p.native orelse return error.UnsupportedDevice;
    const experts = 256;
    const inter = 512;
    const gate = moe.shared_expert_gate;
    if (gate.in_dim != hidden or gate.out_dim != 1 or gate.experts != 1) return error.InvalidMoe;
    const logits = try ws.scratch(count * experts * 4);
    const ids = try ws.scratch(count * top_k * 4);
    const probs = try ws.scratch(count * top_k * 4);
    const sh_act = try ws.scratch(count * inter * 2);
    const sh_scale = try ws.scratch(count * 2);
    const shared = try ws.scratch(count * hidden * 2);
    const act = try ws.scratch(count * top_k * inter * 2);

    const sg = moe.shared_gate_proj;
    const su = moe.shared_up_proj;
    const g = moe.gate_proj;
    const u = moe.up_proj;
    const d = moe.down_proj;
    if (group != null and count >= 8 and count % 4 == 0) {
        try gpu.dispatchRows(ws, group.?.router, &.{ moe.router, x, logits }, experts * 32, 256, count / 4);
    } else try gpu.dispatchRows(ws, p.router, &.{ moe.router, x, logits }, experts * 32, 64, count);
    // Once a compact plan is required the packed down projection
    // recovers its extra launch even on a partial second tile.
    const many = count > 32 and group != null and prepared != null;
    const tile_shared = many and prepared.?.wide(count);
    const scaled = if (prepared) |prep| try prep.prepare(ws, x, count * hidden) else x;
    const shared_pair = [_]metal.Buffer{ sg.weight, sg.scales, sg.biases, su.weight, su.scales, su.biases, x, sh_act };
    if (tile_shared) {
        const prep = prepared.?;
        const packed_x = try prep.prepareDense(ws, x, count, hidden);
        const gate_out = try ws.scratch(count * inter * 2);
        const up_out = try ws.scratch(count * inter * 2);
        ws.barrier();
        try prep.project(ws, sg, packed_x, count, gate_out, false);
        try prep.project(ws, su, packed_x, count, up_out, false);
        ws.barrier();
        try ws.cmd.dispatch1DWithThreadgroup(p.swiglu, &.{ gate_out, up_out, sh_act, try ws.u32buf(count * inter) }, count * inter, 256);
    } else if (many) try gpu.dispatchRows(ws, native.shared_pair, &shared_pair, inter * 32, 64, count);
    ws.barrier();

    const slots = count * top_k;
    const compact = count > 32;
    // Each expert leaves at most three empty places in its last job.
    const jobs = if (compact) compactJobs(slots) else slots;
    const plan = if (group) |grp| grouped: {
        if (prepared == null or count < 2 or count > gpu.max_batch or grp.tile > 4 or grp.tile < 1) return error.BadExpertPlan;
        const buf = grp.audit_plan orelse try ws.scratch(jobs * 8);
        if (buf.length < jobs * 8) return error.BadExpertPlan;
        if (compact) {
            try ws.cmd.dispatch1DWithThreadgroup(native.route_gate, &.{
                logits, ids, probs, gate.weight, gate.scales, gate.biases, x, sh_scale,
            }, count * 64, 64);
            ws.barrier();
            try grp.planSlots(ws, ids, slots, buf);
        } else {
            const threads = count * if (count > 8) @as(u32, 32) else 64;
            try ws.cmd.dispatch1DWithThreadgroup(if (count > 8) grp.wide else grp.route, &.{
                logits, ids, probs, gate.weight, gate.scales, gate.biases, x, sh_scale, buf, try ws.u32buf(grp.tileFor(count)), try ws.u32buf(count),
            }, threads, threads);
        }
        break :grouped buf;
    } else direct: {
        try ws.cmd.dispatch1DWithThreadgroup(native.route_gate, &.{
            logits, ids, probs, gate.weight, gate.scales, gate.biases, x, sh_scale,
        }, count * 64, 64);
        break :direct ids;
    };

    if (many) {
        if (tile_shared) {
            const prep = prepared.?;
            const packed_act = try prep.prepareDense(ws, sh_act, count, inter);
            ws.barrier();
            try prep.project(ws, moe.shared_down_proj, packed_act, count, shared, false);
        } else try linear.encodeBatch(ws, p.linear, moe.shared_down_proj, sh_act, count, shared);
        ws.barrier();
        const routed = try ws.scratch(slots * hidden * 2);
        const kernels: PreparedExperts = .{ .groups = group.?, .prepared = prepared.? };
        try kernels.project(ws, moe, plan, slots, scaled, act, routed);
        return ws.cmd.dispatch1DWithThreadgroup(p.combine, &.{ routed, probs, shared, sh_scale, y, try ws.u32buf(hidden), try ws.u32buf(count * hidden) }, count * hidden, 128);
    }

    // On short batches keep routing on the critical path. Overlap the
    // shared SwiGLU with expert selection, then its down projection with
    // the routed SwiGLU. Neither pair needs a separate barrier.
    try gpu.dispatchRows(ws, native.shared_pair, &shared_pair, inter * 32, 64, count);
    ws.barrier();
    if (group) |grp| {
        const pair_threads = if (count > 16) @as(u32, 128) else grp.pair_size;
        try gpu.dispatchRows(ws, grp.pair, &.{ g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, scaled, act, plan }, inter * 32, pair_threads, jobs);
    } else {
        try gpu.dispatchRows(ws, if (prepared) |prep| prep.routed else native.routed_pair, &.{ g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, scaled, act, ids }, top_k * inter * 32, 64, count);
    }
    try linear.encodeBatch(ws, p.linear, moe.shared_down_proj, sh_act, count, shared);
    ws.barrier();
    if (group) |grp| {
        // Many rows revisit enough experts to pay for the extra
        // write of grouped down projections before the ordered mix.
        const wide = grp.adaptive and count >= 16;
        if (!grp.adaptive or wide) {
            const routed = try ws.scratch(slots * hidden * 2);
            const pipeline = grp.down[@ctz(grp.features) - 1];
            try gpu.dispatchRows(ws, pipeline, &.{ d.weight, d.scales, d.biases, plan, act, routed }, hidden / grp.features * 32, if (wide) 128 else grp.down_size, jobs);
            ws.barrier();
            return ws.cmd.dispatch1DWithThreadgroup(p.combine, &.{ routed, probs, shared, sh_scale, y, try ws.u32buf(hidden), try ws.u32buf(count * hidden) }, count * hidden, 128);
        }
    }
    // Two output features per SIMD group give small batches more parallelism.
    const small = count <= 2;
    const features: u32 = if (small) 2 else 4;
    try gpu.dispatchRows(ws, if (small) native.down_2 else native.down_4, &.{
        d.weight, d.scales, d.biases, ids, act, probs, shared, sh_scale, y,
    }, hidden / features * 32, 64, count);
}

// In the sparse end of the native QMM range a single SIMD group can
// handle a tile. Sort and dispatch must use the same descriptor height.
fn expertRows(slots: u32, experts: u32) u32 {
    return if (slots <= experts * 16) 16 else 64;
}

// Rounding each expert up can add at most one tile per boundary.
fn expertTiles(slots: u32, experts: u32, tile_rows: u32) u32 {
    return @min(slots, (slots + tile_rows - 1) / tile_rows + experts - 1);
}

/// Native expert kernels take tile descriptors. The MLX gather kernel
/// takes the starting offset of each expert.
fn encodeExpertsSorted(ws: *metal.Workspace, p: Pipelines, use_matrix: bool, q: weights.Q4, groups: metal.Buffer, slots: u32, x: metal.Buffer, y: metal.Buffer, pair: ?struct { order: metal.Buffer, up: weights.Q4 }) !void {
    const n = q.out_dim;
    const bindings = [_]metal.IndexedBuffer{
        .{ .index = 0, .buffer = x },
        .{ .index = 1, .buffer = q.weight },
        .{ .index = 2, .buffer = q.scales },
        .{ .index = 3, .buffer = q.biases },
        .{ .index = 4, .buffer = groups },
        .{ .index = 5, .buffer = y },
        .{ .index = 7, .buffer = try ws.valueBuf(i32, @intCast(n)) },
        .{ .index = 8, .buffer = try ws.valueBuf(i32, @intCast(q.in_dim)) },
    };
    if (p.native) |native| {
        // Physical rows may be only the uncached tail of a matrix
        // projection. Use the same tile layout as the sort above.
        if (!use_matrix) {
            return ws.cmd.dispatchThreadgroups3D(native.grouped_qmv, &bindings, .{ .x = n / 16, .y = expertTiles(slots, q.experts, 3), .z = 1 }, .{ .x = 64, .y = 1, .z = 1 });
        }
        const height = expertRows(slots, q.experts);
        const tiles = expertTiles(slots, q.experts, height);
        if (pair) |v| {
            const gathered = bindings ++ [_]metal.IndexedBuffer{
                .{ .index = 10, .buffer = v.order },
                .{ .index = 11, .buffer = v.up.weight },
                .{ .index = 12, .buffer = v.up.scales },
                .{ .index = 13, .buffer = v.up.biases },
            };
            if (height == 16) return ws.cmd.dispatchThreadgroups3D(native.small_gather, &gathered, .{ .x = n / 64, .y = tiles }, .{ .x = 128 });
            return ws.cmd.dispatchThreadgroups3D(native.gather, &gathered, .{ .x = n / 32, .y = tiles, .z = 1 }, .{ .x = 128, .y = 1, .z = 1 });
        }
        if (height == 16) return ws.cmd.dispatchThreadgroups3D(native.small_experts, &bindings, .{ .x = n / 64, .y = tiles }, .{ .x = 64 });
        return ws.cmd.dispatchThreadgroups3D(native.experts, &bindings, .{ .x = n / 64, .y = tiles, .z = 1 }, .{ .x = 128, .y = 1, .z = 1 });
    }
    // A tile row per 16 sorted slots, plus one per expert boundary at most.
    const rhs = bindings ++ [_]metal.IndexedBuffer{
        .{ .index = 6, .buffer = try ws.valueBuf(i32, @intCast(slots)) },
        .{ .index = 9, .buffer = try ws.valueBuf(i32, @intCast(q.experts)) },
    };
    try ws.cmd.dispatchThreadgroups3D(p.experts_rhs, &rhs, .{ .x = std.math.divCeil(u32, n, 32) catch unreachable, .y = expertTiles(slots, q.experts, 16), .z = 1 }, .{ .x = 32, .y = 2, .z = 1 });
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
    nax,
    /// Other NAX families or the 'g', 'p' and 'd' tiles of GEMM_TPARAM_MACRO.
    unported,
};

/// MLX's steel_matmul_axpby for the router at `rows` rows (2 or more).
fn routerRoute(f: gpu.Family, rows: u32, experts: u32) RouterRoute {
    if (f.m5Ultra() and experts == 256) return .nax;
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
    return encodeRouter(ws, p, moe, x, rows, rows, logits);
}

fn encodeRouter(ws: *metal.Workspace, p: Pipelines, moe: *const weights.Moe, x: metal.Buffer, rows: u32, original: u32, logits: metal.Buffer) !void {
    const experts = moe.gate_proj.experts;
    // MLX's tiles divide 256 experts evenly; other counts are not ported.
    if (rows < 2 or experts != 256) return error.InvalidMoe;
    if (x.length < @as(usize, rows) * hidden * 2) return error.InputBufferTooSmall;
    if (logits.length < @as(usize, rows) * experts * 4) return error.OutputBufferTooSmall;
    const route = routerRoute(p.family, rows, experts);
    if (route == .unported) return error.RouterRouteNotPorted;
    if (route == .nax) {
        const bindings = [_]metal.IndexedBuffer{
            .{ .index = 0, .buffer = x },
            .{ .index = 1, .buffer = moe.router },
            .{ .index = 2, .buffer = logits },
            .{ .index = 3, .buffer = try ws.u32buf(rows) },
        };
        const kernel = if (original >= 1024 and rows < 1024) p.native.?.full_router else p.native.?.router;
        return ws.cmd.dispatchThreadgroups3D(kernel, &bindings, .{ .x = experts / 32, .y = (rows + 31) / 32, .z = 1 }, .{ .x = 32, .y = 1, .z = 1 });
    }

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
        .nax, .unported => unreachable,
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

test "wide expert plan covers every slot once, including partial tiles" {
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
    var compact = try device.createPipeline(library, "batch_compact");
    defer compact.destroy();
    try std.testing.expect(compact.maxThreads() >= 1024);
    var prefill = try device.createPipeline(library, "prefill_compact");
    defer prefill.destroy();
    try std.testing.expect(prefill.maxThreads() >= 1024);

    const max_slots = 512 * top_k;
    comptime std.debug.assert(max_slots <= 4096);
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    const ids = try bufs.alloc(max_slots * 4);
    const plan = try bufs.alloc((compactJobs(max_slots) + 1) * 8);
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    for ([_]u32{ 32, 33, 63, 64, 65, 97, 127, 128, 129, 255, 257, 387, 508, 512 }) |width| {
        const slots = width * top_k;
        const jobs = compactJobs(slots);
        const threads = compactThreads(slots);
        for (0..4) |pattern| {
            var counts = [_]u32{0} ** 256;
            for (ids.slice(u32)[0..slots], 0..) |*id, i| {
                const row = i / top_k;
                id.* = @intCast(switch (pattern) {
                    0 => i % top_k, // all streams share the same eight
                    1 => i % 256,
                    2 => (row * 31 + (i % top_k) * 7) % 256,
                    else => if (i < 256) i else ((row - 32) / 4 * top_k + i % top_k) % 256,
                });
                counts[id.*] += 1;
            }
            const words = plan.slice(u32);
            @memset(words, 0xffffffff);
            var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
            try ws.cmd.dispatch1DWithThreadgroup(if (slots > 1024) prefill else compact, &.{ ids, plan, try ws.u32buf(slots), try ws.u32buf(jobs) }, threads, threads);
            try ws.commitAndWait();

            var seen = [_]bool{false} ** max_slots;
            var used: u32 = 0;
            for (0..jobs) |i| {
                const info = words[i * 2];
                const packed_slots = words[i * 2 + 1];
                const n = (info >> 8) & 255;
                if (n == 0) continue;
                try std.testing.expect(n <= 4);
                used += 1;
                for (0..n) |j| {
                    const lo = (packed_slots >> @intCast(8 * j)) & 255;
                    const hi = (info >> @intCast(16 + 4 * j)) & 15;
                    const slot = lo | (hi << 8);
                    try std.testing.expect(slot < slots and !seen[slot]);
                    try std.testing.expectEqual(ids.slice(u32)[slot], info & 255);
                    seen[slot] = true;
                }
            }
            var expected: u32 = 0;
            for (counts) |n| expected += (n + 3) / 4;
            try std.testing.expectEqual(expected, used);
            try std.testing.expect(std.mem.allEqual(bool, seen[0..slots], true));
            try std.testing.expect(std.mem.allEqual(u32, words[jobs * 2 ..], 0xffffffff));
        }
    }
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
    try std.testing.expectEqual(RouterRoute.nax, routerRoute(gpu.Family.parse("applegpu_g17d"), 2048, 256));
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
    try ws.cmd.dispatch1DWithThreadgroup(p.router, &.{ moe.router, x, logits }, experts * 32, 64);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.topk, &.{ logits, ids, probs, try ws.u32buf(experts) }, 32, 32);
    try ws.commitAndWait();

    // ids u32 [8], weights f32 [8], y bf16 [2048].
    const golden = @embedFile("testdata/moe-mlx.bin");
    try std.testing.expectEqual(top_k * 4 * 2 + hidden * 2, golden.len);
    try std.testing.expectEqualSlices(u8, golden[0 .. top_k * 4], std.mem.sliceAsBytes(ids.slice(u32)[0..top_k]));
    try std.testing.expectEqualSlices(u8, golden[top_k * 4 ..][0 .. top_k * 4], std.mem.sliceAsBytes(probs.slice(f32)[0..top_k]));
    try std.testing.expectEqualSlices(u8, golden[top_k * 8 ..], std.mem.sliceAsBytes(y.slice(u16)[0..hidden]));

    if (p.native) |native| {
        // Sharing the same weights across four requests must leave all
        // 256 FP32 logits unchanged, including ties outside the top eight.
        const count = 12;
        var multi = try device.createPipeline(library, "verify_router");
        defer multi.destroy();
        var sample: inputs.Stream = .{ .s = 0x5198 };
        const queries = try bufs.bf16(&sample, count * hidden, 125, 4, null);
        const separate = try bufs.alloc(count * experts * 4);
        const together = try bufs.alloc(count * experts * 4);
        ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try gpu.dispatchRows(&ws, p.router, &.{ moe.router, queries, separate }, experts * 32, 64, count);
        try gpu.dispatchRows(&ws, multi, &.{ moe.router, queries, together }, experts * 32, 256, count / 4);
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u32, separate.slice(u32), together.slice(u32));

        // Both SIMD groups must agree with their independent dispatches
        // before any BF16 rounding in the final mixture can hide an error.
        const gate = moe.shared_expert_gate;
        const single = try bufs.alloc(2);
        const scale = try bufs.alloc(2);
        @memset(ids.slice(u32), 0);
        @memset(probs.slice(f32), 0);
        ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try linear.encode(&ws, p.linear, gate, x, single);
        try ws.cmd.dispatch1DWithThreadgroup(native.route_gate, &.{
            logits, ids, probs, gate.weight, gate.scales, gate.biases, x, scale,
        }, 64, 64);
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u16, single.slice(u16), scale.slice(u16));
        try std.testing.expectEqualSlices(u8, golden[0 .. top_k * 4], ids.slice(u8));
        try std.testing.expectEqualSlices(u8, golden[top_k * 4 ..][0 .. top_k * 4], probs.slice(u8));
    }

    // Ordered keys must preserve signed-zero ties and place every NaN
    // (regardless of its sign bit) behind even -inf.
    const scores = logits.slice(f32)[0..experts];
    @memset(scores, std.math.nan(f32));
    scores[1] = -std.math.nan(f32);
    scores[92] = -std.math.inf(f32);
    scores[39] = -1;
    scores[5] = -0.0;
    scores[96] = 0;
    scores[238] = std.math.inf(f32);
    for ([_]u32{ experts, 244 }) |count| {
        ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try ws.cmd.dispatch1DWithThreadgroup(p.topk, &.{ logits, ids, probs, try ws.u32buf(count) }, 32, 32);
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u32, &.{ 238, 5, 96, 39, 92, 0, 1, 2 }, ids.slice(u32)[0..top_k]);
    }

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
    try ws.cmd.dispatch1DWithThreadgroup(p.combine, &.{ routed, probs, shared, shared_gate, y, try ws.u32buf(hidden), try ws.u32buf(hidden) }, hidden, 256);
    try ws.commitAndWait();
    try std.testing.expectEqual(@as(u16, 0x3100), y.slice(u16)[0]);

    // Exercise the plan consumers as well as the plan itself. The router
    // tie and independent activations must survive both slot encodings.
    if (!p.linear.family.m5Ultra()) return;
    var groups = try Groups.initBatch(&device, library);
    defer groups.deinit();
    var prep = try Inputs.init(&device, library, &queue);
    defer prep.deinit();
    const batch = try bufs.bf16(&rng, gpu.max_batch * hidden, 125, 4, null);
    const actual = try bufs.alloc(gpu.max_batch * hidden * 2);
    const expected = try bufs.alloc(gpu.max_batch * hidden * 2);
    for (0..gpu.max_batch) |i| {
        @memcpy(x.slice(u16), batch.slice(u16)[i * hidden ..][0..hidden]);
        ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encode(&ws, p, &moe, x, y);
        try ws.commitAndWait();
        @memcpy(expected.slice(u16)[i * hidden ..][0..hidden], y.slice(u16));
    }
    for ([_]u32{ 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 97, 127, 128 }) |count| {
        @memset(actual.slice(u16), 0x7fc0);
        ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeVerify(&ws, p, &moe, batch, count, actual, &groups, &prep);
        try ws.commitAndWait();
        const n = count * hidden;
        try std.testing.expectEqualSlices(u16, expected.slice(u16)[0..n], actual.slice(u16)[0..n]);
        try std.testing.expect(std.mem.allEqual(u16, actual.slice(u16)[n..], 0x7fc0));
    }
}

test "multi-row router matches mlx-lm bit for bit" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    // Native digests from MLX 0.32.5 on applegpu_g17d and air64_v27.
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

    // The draw order and digests match testdata/router_rows_golden.py: 16-row
    // tiles to 39 rows, 32-row tiles from 40, aligned and not, and the split
    // count halving past 32, 96 and 160 rows; then the regular GEMM past 1024
    // rows, its 64-row tiles aligned or not.
    const experts = 256;
    const cases = if (f.m5Ultra()) [_]struct { u32, *const [64]u8 }{
        .{ 2, "3ff31bd67f2f6dc2a57cb5bfc67af87f0b810f9bbcd4b619d22811e40d37ae40" },
        .{ 16, "9886a2c0b1c011289b5d580531c2d91ded9a650b9e1c15d72b90a303e5dafd7d" },
        .{ 17, "afe2dfe84efdf8ca07224281ad65bcccc399749c6ccb2af34aeef81f12f60477" },
        .{ 32, "5023c587eca1ffecadbb8aae8fe685dce0633fbd8b6c7901769070b166668841" },
        .{ 33, "1251afd8e2fedfdc94af53979d641aef06aed35159bed88dc10cc86b4eaac264" },
        .{ 40, "8aec018a4fa7dec398f1702e8cba673557b24e143ab83ed5bdbc263aabf5d731" },
        .{ 64, "0488b8afedde3d864eac2225b0ff2a863cd73da070f2e6d4852d3407fab7c143" },
        .{ 97, "4476d5c724d8fdbe6bcdf221fe497661cdaf396c494c5e5d6de34c1f3298bb73" },
        .{ 161, "9be7678d9a30d415b613033539f1207fc09d57ddabb6a618aef712610ab14a68" },
        .{ 1024, "345ab08cf36df743d8bbaa08b146d755aaf173a0da22cd9bbf2d41b5d2629eb2" },
        .{ 1025, "9b4f5a2c639e28b711a831429d1c63b01da2abba61c0e7774bce4cdcdd337e84" },
        .{ 1088, "42d005bd2b5794a418b9d1223eeac5a6ff23708fdfce4ed7030a091cafc0fb0a" },
        .{ 2048, "d26f3e8a37cd5029edea31f9bfd4ffe87a60684a035dce0368a76962a9081f55" },
    } else [_]struct { u32, *const [64]u8 }{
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

test "native expert fragments match the full tile and stop at the last routed row" {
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
    var p = try Pipelines.init(&device, library);
    defer p.deinit();
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x54494c45 };
    const inter = 512;
    const gate = try bufs.q4(&rng, 1, inter, hidden);
    const up = try bufs.q4(&rng, 1, inter, hidden);
    const down = try bufs.q4(&rng, 1, hidden, inter);
    const x = try bufs.bf16(&rng, 64 * hidden, 125, 4, null);
    const order = try bufs.alloc(128 * 4);
    for (order.slice(u32), 0..) |*row, i| row.* = @intCast(i * 17 % 64);
    const groups = try bufs.alloc(3 * 16);
    const act = try bufs.alloc(128 * inter * 2);
    const out = try bufs.alloc(128 * hidden * 2);
    // Route the same inputs through a full tile and a short final tile.
    for ([_]u32{ 1, 7, 15, 16, 17, 31, 32, 33 }) |n| {
        const slots = 64 + n;
        groups.slice(u32)[0..12].* = .{ 2, 0, 0, 0, 0, 0, 64, 0, 0, 64, n, 0 };
        @memset(act.slice(u16), 0xffff);
        @memset(out.slice(u16), 0xffff);
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeExpertsSorted(&ws, p, true, gate, groups, slots, x, act, .{ .order = order, .up = up });
        ws.barrier();
        try encodeExpertsSorted(&ws, p, true, down, groups, slots, act, out, null);
        try ws.commitAndWait();
        for ([_]metal.Buffer{ act, out }, [_]u32{ inter, hidden }) |buffer, stride| {
            const rows = buffer.slice(u16);
            try std.testing.expectEqualSlices(u16, rows[0 .. n * stride], rows[64 * stride .. slots * stride]);
            try std.testing.expect(std.mem.allEqual(u16, rows[slots * stride ..], 0xffff));
        }
    }
}

test "sparse MoE over several rows matches mlx-lm bit for bit" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    // Native digests from MLX 0.32.5 on applegpu_g17d and air64_v27.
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

    // The draw order and digests match testdata/moe_rows_golden.py.
    const cases = if (f.m5Ultra()) [_]struct { u32, *const [64]u8 }{
        .{ 2, "c905471f2ed61a1ed0aab93588cbb4cb3fe40c1d9508a9ab474a8ecbb44948d5" },
        .{ 3, "1f5c53207523a2c006ae5037dbceb474bd3729465a2e203702385b483ff561c2" },
        .{ 8, "b4d0dc54c60bd0a79eb2bbdf45dbd636bf3952611cb65fdea9dad2788537245a" },
        .{ 13, "7070cf05d725f71568c83806a213c2db2bf2cc6778be384d4b7c1951ad52c2d1" },
        .{ 19, "e03e4789f03fb8b890dddcf40671ed6e8e9347d872632fae53605f3b6321375d" },
        .{ 40, "c9de3e7ab9a7ddd892a7c32f3cc416d7afcc92b3ea87b140d799a831ad647a4b" },
        .{ 127, "65208119347576fad7b3a6e329d0de6cdd09baac6bc7e49f3653fe5a4bb9aae6" },
        .{ 128, "9d32cd193c43812cc803dcc60eb22ce330d76f04522b13076d7606524d7516ee" },
        .{ 129, "678908b42d0c073d5fac093908e04a04975837803497c5f9f0cf7decee8cb2cf" },
        .{ 520, "9ea8eed672243aef8437dc29ff5af2c05b9f80c4bbb85b74e90656303c63aee8" },
    } else [_]struct { u32, *const [64]u8 }{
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
