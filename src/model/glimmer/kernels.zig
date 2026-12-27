//! Glimmer-specific Metal dispatch. Each matrix and vector path preserves
//! a fixed row reduction, including when the target verifies a draft block.
const std = @import("std");
const m = @import("../../runtime/metal.zig");
const c = @import("config.zig");
const Linear = @import("weights.zig").Linear;
const Family = @import("../qwen4/gpu.zig").Family;
const B = m.Buffer;
const P = m.Pipeline;
const W = m.Workspace;
const Grid = [3]usize;
const S = [:0]const u8;

pub const Path = enum {
    /// MLX's batched matrix kernels, used for cold and cached prefill.
    prefill,
    /// A proposal model has no effect on the target's distribution.
    draft,
    /// All verifier rows must round like a single decode token.
    verify,
};

fn draftWide(l: Linear, rows: usize) bool {
    return rows > c.proposals and rows <= c.wide_rows and l.bits == .q8 and l.n >= c.dim;
}

const Wide = struct {
    draft: P,
    draft_tiled: P,
    normal: P,
    tiled: P,
    kv_normal: P,
    kv_tiled: P,
    gate: P,
    swiglu: P,

    fn shape(self: Wide, n: usize, use_tiles: bool) struct { pipeline: P, groups: usize } {
        // Retain more independent groups for the small KV projection.
        if (n == 2 * c.kv) return .{ .pipeline = if (use_tiles) self.kv_tiled else self.kv_normal, .groups = n / 16 };
        return .{ .pipeline = if (use_tiles) self.tiled else self.normal, .groups = n / 32 };
    }
};

const Tiles = struct {
    tail: [8]P,
    half: P,
    mma: P,
    matrix: P,
    split: P,
    mlp: P,
};

const Matrices = struct {
    single: P,
    wide: [7]P,
    verify: [3]P,
    mma: ?P,
    matrix: P,
    split: P,
    portable_split: P,
};

const Plain = enum {
    embed,
    norm,
    residual,
    qk,
    gate,
    swiglu,
    tap,
    publish,
    logits,
    copy_rows,
    sdpa_short,
    sdpa_partial,
    draft_short,
    draft_partial,
    sdpa_reduce,
    sdpa_gqa,
    tail_score,
    split_reduce,
};

pub const Kernels = struct {
    decode: c.Decode,
    native: bool,
    all: std.ArrayList(P) = .empty,
    a: std.mem.Allocator,
    plain: [std.meta.fields(Plain).len]P = undefined,
    mm: [2]?Matrices = .{ null, null },
    accum: P = undefined,
    lse_tiles: P = undefined,
    arg_tiles: P = undefined,
    arg_merge: P = undefined,
    // full, sliding, bidirectional draft
    attn: [3]?[4]P = .{ null, null, null },
    narrow_values: [3]?[4]P = .{ null, null, null },
    tail_pv: P = undefined,
    tail_softmax: P = undefined,
    split_attention: P = undefined,
    one_values: ?P = null,
    local_values: ?P = null,
    draft_heads: ?struct { partial: P, reduce: P } = null,
    tree_attention: ?P = null,
    global_tree: ?P = null,
    fused_gate: ?struct { narrow: P, wide: P, one_tile: P } = null,
    compact: ?struct { narrow: P, panels: P } = null,
    split_groups: usize = 0,
    mlp8: ?P = null,
    half_mma: ?P = null,
    tiles: ?Tiles = null,
    markers: ?struct { matrix: P, mlp: P } = null,
    wide: ?Wide = null,

    pub fn init(a: std.mem.Allocator, device: *m.Device, lib: m.Library, bits: c.Bits, draft: bool, decode: c.Decode) !Kernels {
        const f = Family.of(device);
        // Resolve the mode before building any conditional pipeline. The
        // verifier must use the same selection as the initializer.
        var k = Kernels{ .a = a, .native = f.nax(), .decode = try decode.select(bits, f.nax()) };
        errdefer k.deinit();
        inline for (std.meta.fields(Plain)) |field| {
            k.plain[field.value] = try k.add(device, lib, "glimmer_" ++ field.name);
        }
        k.lse_tiles = try k.add(device, lib, "qwen4_lse_tiles");
        k.arg_tiles = try k.add(device, lib, "qwen4_arg_tiles");
        k.arg_merge = try k.add(device, lib, "qwen4_arg_merge");
        k.accum = try k.add(device, lib, "steel_gemm_splitk_accum_bfloat16_float32");
        inline for ([_]c.Bits{ .q4, .q8 }, 0..) |b, index| {
            if (b == bits or (b == .q8 and draft)) {
                const q4 = b == .q4;
                const num = if (q4) "4" else "8";
                var p: Matrices = undefined;
                p.single = try k.add(device, lib, if (q4) "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4" else "glimmer_qmv_8");
                p.portable_split = try k.add(device, lib, if (q4) "affine_qmm_t_splitk_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32" else "glimmer_split_8");
                inline for (2..9) |n| {
                    p.wide[n - 2] = try k.add(device, lib, (if (q4) "qwen4_qmv_wide_" else "glimmer_wide_8_") ++ std.fmt.comptimePrint("{d}", .{n}));
                }
                inline for (.{ 2, 4, if (q4) 8 else 6 }, 0..) |r, j| {
                    p.verify[j] = try k.add(device, lib, "glimmer_verify_" ++ num ++ "_" ++ std.fmt.comptimePrint("{d}", .{r}));
                }
                if (k.native) {
                    p.mma = try k.add(device, lib, if (q4) "qwen4_qmv_nax" else "glimmer_qmv_nax_8");
                    p.matrix = try k.add(device, lib, if (q4) "qwen4_qmm_nax" else "glimmer_qmm_nax_8");
                    p.split = try k.add(device, lib, if (q4) "qwen4_qmm_nax_splitk" else "glimmer_split_nax_8");
                } else {
                    p.mma = null;
                    p.matrix = try k.add(device, lib, if (q4) "affine_qmm_t_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32" else "glimmer_qmm_8");
                    p.split = p.portable_split;
                }
                k.mm[index] = p;
            }
        }
        for (k.attn[0..if (draft) @as(usize, 3) else 2], 0..) |*set, kind| {
            const name = if (!k.native) "glimmer_attn" else if (kind == @intFromEnum(AttentionKind.full)) "glimmer_global_nax" else "glimmer_attn_nax";
            set.* = try k.attentionSet(device, lib, name, @enumFromInt(kind));
        }
        if (k.native and bits == .q8) {
            k.mlp8 = try k.add(device, lib, "glimmer_mlp8");
            k.half_mma = try k.add(device, lib, "glimmer_half_mma");
        }
        k.tail_softmax = try k.add(device, lib, "block_softmax_precise_bfloat16");
        if (k.native) {
            k.tail_pv = try k.add(device, lib, "glimmer_tail_pv_nax");
        } else {
            try k.all.ensureUnusedCapacity(a, 1);
            k.tail_pv = try device.createPipelineWithBoolConstants(lib, "steel_gemm_fused_nn_bfloat16_bfloat16_bm64_bn64_bk16_wm2_wn2", &.{
                .{ .index = 10, .value = true },   .{ .index = 100, .value = false }, .{ .index = 110, .value = false },
                .{ .index = 200, .value = false }, .{ .index = 201, .value = true },  .{ .index = 202, .value = false },
            });
            k.all.appendAssumeCapacity(k.tail_pv);
        }
        k.split_groups = if (k.native) 320 else 160;
        if (f.class == 'g' or f.class == 'p') k.split_groups /= 2;
        k.split_attention = try k.splitKernel(device, lib, if (k.native) "glimmer_split_attention_nax" else "glimmer_split_attention");
        if (k.native and draft and bits == .q8) k.tree_attention = try k.splitKernel(device, lib, "glimmer_tree_attention_nax");
        return k;
    }

    fn splitKernel(self: *Kernels, device: *m.Device, lib: m.Library, name: S) !P {
        try self.all.ensureUnusedCapacity(self.a, 1);
        const p = try device.createPipelineWithBoolConstants(lib, name, &.{
            .{ .index = 201, .value = false }, .{ .index = 301, .value = true },
        });
        self.all.appendAssumeCapacity(p);
        return p;
    }

    fn attentionSet(self: *Kernels, device: *m.Device, lib: m.Library, name: S, kind: AttentionKind) ![4]P {
        var group: [4]P = undefined;
        for (&group, 0..) |*p, i| {
            try self.all.ensureUnusedCapacity(self.a, 1);
            p.* = try device.createPipelineWithConstants(lib, name, &.{
                .{ .index = 200, .value = i & 2 != 0 }, .{ .index = 201, .value = i & 1 != 0 },
                .{ .index = 300, .value = false },      .{ .index = 301, .value = kind != .draft },
                .{ .index = 302, .value = false },      .{ .index = 303, .value = false },
            }, &.{.{ .index = 304, .value = if (kind == .sliding) c.window else 0 }});
            self.all.appendAssumeCapacity(p.*);
        }
        return group;
    }

    pub fn enableGlobalTree(self: *Kernels, device: *m.Device, lib: m.Library) !void {
        if (self.tree_attention == null or self.decode != .nax) return error.RequiresGlimmer8BitNaxDraft;
        self.global_tree = try self.splitKernel(device, lib, "glimmer_global_tree_nax");
    }

    pub fn enableFusedGate(self: *Kernels, device: *m.Device, lib: m.Library) !void {
        if (self.tree_attention == null or self.decode != .nax) return error.RequiresGlimmer8BitNaxDraft;
        self.fused_gate = .{
            .narrow = try self.add(device, lib, "glimmer_gated_merge"),
            .wide = try self.add(device, lib, "glimmer_gated_merge32"),
            .one_tile = try self.splitKernel(device, lib, "glimmer_one_tile_nax"),
        };
    }

    // The trial reuses the original 32 x 128 Q8 allocations. Changing the
    // number of channels changes the launch grid as well as the pipeline.
    pub fn enableCompact(self: *Kernels, device: *m.Device, lib: m.Library) !void {
        if (self.tiles == null or self.decode != .nax) return error.RequiresTiledGlimmer;
        self.compact = .{
            .narrow = try self.add(device, lib, "glimmer_tile_narrow"),
            .panels = try self.add(device, lib, "glimmer_tile_panels"),
        };
    }

    pub fn enableMarkers(self: *Kernels, device: *m.Device, lib: m.Library) !void {
        if (self.tiles == null or self.decode != .nax) return error.RequiresTiledGlimmer;
        self.markers = .{
            .matrix = try self.add(device, lib, "glimmer_decision_matrix"),
            .mlp = try self.add(device, lib, "glimmer_decision_mlp"),
        };
    }

    pub fn enableWide(self: *Kernels, device: *m.Device, lib: m.Library) !void {
        self.wide = .{
            .draft = try self.add(device, lib, "glimmer_draft32"),
            .draft_tiled = try self.add(device, lib, "glimmer_draft32_tiled"),
            .normal = try self.add(device, lib, "glimmer_verify32_linear"),
            .tiled = try self.add(device, lib, "glimmer_verify32_tiled"),
            .kv_normal = try self.add(device, lib, "glimmer_verify32_kv_linear"),
            .kv_tiled = try self.add(device, lib, "glimmer_verify32_kv_tiled"),
            .gate = try self.add(device, lib, "glimmer_gate32"),
            .swiglu = try self.add(device, lib, "glimmer_swiglu32"),
        };
    }

    pub fn enableTiles(self: *Kernels, device: *m.Device, lib: m.Library) !void {
        var t: Tiles = undefined;
        inline for (&t.tail, 1..) |*p, n| p.* = try self.add(device, lib, std.fmt.comptimePrint("glimmer_tile_tail_{d}", .{n}));
        inline for (.{ "half", "mma", "matrix", "split", "mlp" }, .{ "half", "qmv", "matrix", "split", "mlp" }) |field, name| {
            @field(t, field) = try self.add(device, lib, "glimmer_tile_" ++ name);
        }
        if (Family.of(device).m5Ultra()) {
            self.one_values = try self.splitKernel(device, lib, "glimmer_one_values_nax");
            if (self.tree_attention != null) {
                self.local_values = try self.splitKernel(device, lib, "glimmer_local_values_nax");
                self.draft_heads = .{
                    .partial = try self.add(device, lib, "glimmer_draft_grouped"),
                    .reduce = try self.add(device, lib, "glimmer_draft_reduce"),
                };
            }
            for (&self.narrow_values, 0..) |*set, i| {
                if (self.attn[i] == null) continue;
                const kind: AttentionKind = @enumFromInt(i);
                const name = if (kind == .draft) "glimmer_draft_values_nax" else "glimmer_values_nax";
                set.* = try self.attentionSet(device, lib, name, kind);
            }
        }
        self.tiles = t;
    }

    pub fn add(self: *Kernels, device: *m.Device, lib: m.Library, name: S) !P {
        try self.all.ensureUnusedCapacity(self.a, 1);
        const p = try device.createPipeline(lib, name);
        self.all.appendAssumeCapacity(p);
        return p;
    }

    pub fn deinit(self: *Kernels) void {
        for (self.all.items) |*p| p.destroy();
        self.all.deinit(self.a);
        self.* = undefined;
    }

    pub fn get(self: *const Kernels, op: Plain) P {
        return self.plain[@intFromEnum(op)];
    }

    /// The MLX sampler operates on logits minus BF16 logsumexp. A tie
    /// after this subtraction must go to the smallest token ID.
    pub fn select(self: *const Kernels, ws: *W, logits: B, next: B, rows: usize) !void {
        const n = try val(ws, c.vocab);
        const partial = try ws.scratch(rows * 32 * 8);
        const best = try ws.scratch(rows * 512 * 8);
        const lse = try ws.scratch(rows * 2);
        ws.barrier();
        try dispatch(ws, self.lse_tiles, &.{ logits, partial, n }, &.{}, .{ 32, rows, 1 }, .{ 32, 1, 1 });
        ws.barrier();
        try dispatch(ws, self.arg_tiles, &.{ logits, partial, best, n, lse }, &.{}, .{ 512, rows, 1 }, .{ 32, 1, 1 });
        ws.barrier();
        try dispatch(ws, self.arg_merge, &.{ best, next, try val(ws, 512) }, &.{}, .{ 1, rows, 1 }, .{ 32, 1, 1 });
    }

    pub fn linear(self: *const Kernels, ws: *W, l: Linear, x: B, rows: usize, out: B, path: Path) !void {
        return self.linearAt(ws, l, x, 0, rows, out, path);
    }

    pub fn linearAt(self: *const Kernels, ws: *W, l: Linear, x: B, start: usize, rows: usize, out: B, path: Path) !void {
        return self.linearShaped(ws, l, x, start, rows, out, path, rows);
    }

    // Choose the K reduction from the full cold matrix but dispatch
    // and size every buffer for only the rows being computed.
    pub fn linearShaped(self: *const Kernels, ws: *W, l: Linear, x: B, start: usize, rows: usize, out: B, path: Path, logical: usize) !void {
        std.debug.assert(logical == rows or (l.bits == .q8 and path == .prefill and rows >= 9 and logical > 128 and logical > rows and logical <= c.chunk));
        const offsets = [_]usize{ 0, 0, 0, start * l.k * 2 };
        const n = l.n;
        const k = l.k;
        std.debug.assert(rows > 0 and rows <= c.chunk and k % 512 == 0 and n % 64 == 0);
        std.debug.assert(x.length >= 2 * k * (start + rows) and out.length >= 2 * n * rows);
        const mm = if (self.mm[@intFromBool(l.bits == .q8)]) |*set| set else return error.MissingGlimmerPipeline;
        const r: Route = if (path == .verify and self.decode == .nax)
            .mma
        else
            route(self.native, path, logical, n, k, l.bits);
        var buffers = [_]B{ l.weight, l.scales, l.biases, x, out, try val(ws, k), try val(ws, n), try val(ws, rows), undefined, undefined };
        const io = buffers[0..8];
        if (path == .verify and rows > c.proposals) {
            const wide = self.wide orelse return error.MissingGlimmerPipeline;
            if (rows > c.wide_rows or l.bits != .q8 or start != 0 or x.length < c.wide_rows * 2 * k) return error.InvalidBlock;
            if (l.tiled and n == 2 * c.kv) {
                if (self.compact) |alt| return dispatch(ws, alt.panels, io, &offsets, .{ n / 16, 1, 1 }, .{ 32, 8, 1 });
            }
            const launch = wide.shape(n, l.tiled);
            return dispatch(ws, launch.pipeline, io, &offsets, .{ launch.groups, 1, 1 }, .{ 32, 8, 1 });
        }
        // The packed assistant usually has 17–32 positions and 24–30
        // vocabulary rows. Avoid 64-row prefill tiles on the largest
        // projections. No activation interleave, target or sampler change.
        if (path == .draft and self.wide != null and draftWide(l, rows)) {
            const wide = self.wide.?;
            return dispatch(ws, if (l.tiled) wide.draft_tiled else wide.draft, io, &offsets, .{ n / 32, 1, 1 }, .{ 32, 8, 1 });
        }
        if (l.tiled and self.tiles == null) return error.MissingGlimmerPipeline;
        const tiled: ?*const Tiles = if (l.tiled) &self.tiles.? else null;
        if (tiled) |t| {
            // Never dispatch a row-major reader on a tiled allocation.
            switch (r) {
                .single => return dispatch(ws, t.tail[0], io, &offsets, .{ 1, n / 8, 1 }, .{ 32, 2, 1 }),
                .wide => |v| return dispatch(ws, t.tail[v - 1], io, &offsets, .{ div(rows, v), n / 8, 1 }, .{ 32, 2, 1 }),
                .mma => {},
                .matrix => |s| if (!s.native or k % (s.parts * 128) != 0) return error.InvalidTiledShape,
                .verify => return error.InvalidTiledShape,
            }
        }
        switch (r) {
            .single => return dispatch(ws, mm.single, buffers[0..7], &offsets, .{ 1, n / 8, 1 }, .{ 32, 2, 1 }),
            .verify => |v| {
                const i: usize = if (v == 2) 0 else if (v == 4) 1 else 2;
                const outputs: usize = if (v == 8) 4 else 8;
                return dispatch(ws, mm.verify[i], io, &offsets, .{ div(rows, v), n / outputs, 1 }, .{ 32, 2, 1 });
            },
            .mma => {
                if (tiled != null and path != .prefill and rows > 8 and rows <= c.proposals and
                    (n == 2 * c.kv or n == 2 * c.mlp or n == c.vocab))
                {
                    if (self.compact) |alt| return dispatch(ws, alt.narrow, io, &offsets, .{ n / 16, 1, 1 }, .{ 32, 8, 1 });
                }
                const p = if (tiled) |t|
                    (if (rows <= 8) t.half else t.mma)
                else if (rows <= 8) self.half_mma orelse mm.mma else mm.mma;
                return dispatch(ws, p orelse return error.MissingGlimmerPipeline, io, &offsets, .{ n / 32, 1, 1 }, .{ 32, 8, 1 });
            },
            .wide => |v| return dispatch(ws, mm.wide[v - 2], io, &offsets, .{ div(rows, v), n / 8, 1 }, .{ 32, 2, 1 }),
            .matrix => |s| {
                const tile: usize = if (s.native) 64 else 32;
                const grid: Grid = .{ n / tile, div(rows, tile), s.parts };
                const group: Grid = if (s.native) .{ 128, 1, 1 } else .{ 32, 2, 2 };
                if (s.parts == 1) return dispatch(ws, if (tiled) |t| t.matrix else mm.matrix, io, &offsets, grid, group);
                const stride = rows * n;
                buffers[4] = try ws.scratch(s.parts * stride * 4);
                buffers[8] = try val(ws, k / s.parts);
                buffers[9] = try val(ws, stride);
                try dispatch(ws, if (tiled) |t| t.split else if (s.native) mm.split else mm.portable_split, &buffers, &offsets, grid, group);
                ws.barrier();
                try ws.cmd.dispatch1D(self.accum, &.{ buffers[4], out, try val(ws, s.parts), buffers[9], buffers[6] }, stride);
            },
        }
    }

    /// Only single-K-part tiled prompt projections can use this path.
    /// Marker rows always precede the prompt rows in the input and output.
    pub fn decisionLinear(self: *const Kernels, ws: *W, l: Linear, x: B, rows: usize, out: B, markers: usize) !void {
        const kernels = self.markers orelse return error.MissingGlimmerPipeline;
        const gate_up = l.n == 2 * c.mlp;
        if (!l.tiled or l.bits != .q8 or l.k < 1024 or l.k % 128 != 0 or
            (l.n != 2 * c.q and l.n != c.dim and !gate_up) or markers == 0 or markers > 4 or
            rows <= markers or rows > c.chunk) return error.InvalidTiledShape;
        const n = if (gate_up) c.mlp else l.n;
        std.debug.assert(x.length >= rows * l.k * 2 and out.length >= rows * n * 2);
        const groups = if (gate_up) n / 32 else n / 64;
        try dispatch(ws, if (gate_up) kernels.mlp else kernels.matrix, &.{ l.weight, x, out, try val(ws, l.k), try val(ws, n), try val(ws, rows), try val(ws, markers) }, &.{}, .{ groups, div(rows, 64), 1 }, .{ 5 * 32, 1, 1 });
    }

    pub fn norm(self: *const Kernels, ws: *W, x: B, weight: B, y: B, mode: u32, rows: usize) !void {
        try ws.cmd.dispatch1DWithThreadgroup(self.get(.norm), &.{ x, weight, y, try ws.u32buf(mode) }, rows * 1024, 1024);
    }

    pub fn fusedMlp(self: *const Kernels, path: Path, rows: usize) bool {
        return self.mlp8 != null and path == .prefill and rows >= 64;
    }

    pub fn mlp(self: *const Kernels, ws: *W, l: @import("weights.zig").MLP, input: B, output: B, gate_up: ?B, act: B, rows: usize, path: Path) !void {
        return self.mlpShaped(ws, l, input, output, gate_up, act, rows, path, rows);
    }

    pub fn mlpShaped(self: *const Kernels, ws: *W, l: @import("weights.zig").MLP, input: B, output: B, gate_up: ?B, act: B, rows: usize, path: Path, logical: usize) !void {
        if (self.fusedMlp(path, logical)) {
            const g = l.gate_up;
            std.debug.assert(g.bits == .q8 and g.k == c.dim and g.n == 2 * c.mlp);
            const projection = if (g.tiled) self.tiles.?.mlp else self.mlp8.?;
            try dispatch(ws, projection, &.{ g.weight, g.scales, g.biases, input, act, try val(ws, c.dim), try val(ws, c.mlp), try val(ws, rows) }, &.{}, .{ c.mlp / 32, div(rows, 64), 1 }, .{ 128, 1, 1 });
        } else {
            try self.linear(ws, l.gate_up, input, rows, gate_up.?, path);
            ws.barrier();
            const act_kernel = if (path == .verify and rows > c.proposals) self.wide.?.swiglu else self.get(.swiglu);
            try ws.cmd.dispatch1D(act_kernel, &.{ gate_up.?, act }, rows * c.mlp);
        }
        ws.barrier();
        try self.linearShaped(ws, l.down, act, 0, rows, output, path, logical);
    }

    fn attentionPipeline(self: *const Kernels, kind: AttentionKind, alignment: usize) !P {
        const group = self.attn[@intFromEnum(kind)] orelse return error.MissingGlimmerPipeline;
        return group[alignment];
    }

    fn tilePipeline(self: *const Kernels, tree: bool) !P {
        if (!tree) return self.split_attention;
        // A linear split would ignore the branch mask. Fail before Metal
        // sees a handle if a caller supplies depths without a tree kernel.
        return self.tree_attention orelse error.MissingGlimmerPipeline;
    }

    pub fn multiAttention(self: *const Kernels, ws: *W, q: B, kv: KV, out: B, rows: usize, prev: usize, kind: AttentionKind) !void {
        return self.multiAttentionAt(ws, q, kv, out, 0, rows, prev, kind, null);
    }

    // Packed decisions always leave at least nine rows per question.
    // This keeps them on the offset-aware fused attention path.
    pub fn multiAttentionAt(self: *const Kernels, ws: *W, q: B, kv: KV, out: B, start: usize, rows: usize, prev: usize, kind: AttentionKind, batch: ?*AttentionBatch) !void {
        std.debug.assert(start == 0 or kind == .draft or tailKind(rows, prev, kind) == .fused);
        const keys = rows + prev;
        const split = tailKind(rows, prev, kind);
        // Four query heads share each draft KV head. Up to eight rows
        // therefore fit MLX's 32-row bidirectional vector path.
        if (split == .vector) {
            const blocks = blockCount(keys);
            const v = Vector{
                .draft = true,
                .params = try ws.valueBuf(VectorArgs, .{ .previous = @intCast(keys), .rotation = 0, .sliding = 0, .blocks = @intCast(blocks) }),
                .blocks = blocks,
                .first_block = 0,
                .start = start,
                .rows = rows,
                .gqa = false,
            };
            const partials = if (blocks == 0) out else try ws.scratch(rows * c.q * blocks * 2);
            const stats = if (blocks == 0) out else try ws.scratch(rows * c.nq * 8 * blocks);
            return self.vectorAttention(ws, q, kv, out, v, partials, stats, batch);
        }
        if (split == .unfused) return self.tailAttention(ws, q, kv, out, rows, keys);
        // Native tiles share two 16-row query groups. Keep 32 keys per
        // reduction even on partial tiles and at the sliding boundary.
        const bq: usize = if (split == .split) 16 else 32;
        const bk: usize = if (self.native or split == .split) 32 else 16;
        const stride: i64 = if (kind == .draft) c.draft_kv else c.kv;
        const strides = [3]i64{ @as(i64, @intCast(keys)) * stride, c.h, stride };
        const alignment: usize = 2 * @as(usize, @intFromBool(rows % bq == 0)) + @intFromBool(keys % bk == 0);
        var params = AttnParams{
            .ql = @intCast(rows),
            .kl = @intCast(keys),
            .gqa_factor = @intCast(c.q / @as(usize, @intCast(stride))),
            .nq = @intCast(div(rows, bq)),
            .nk = @intCast(div(keys, bk)),
            .nq_aligned = @intCast(rows / bq),
            .nk_aligned = @intCast(keys / bk),
            .ql_rem = @intCast(rows % bq),
            .kl_rem = @intCast(keys % bk),
            .ql_off = @intCast(prev),
            .q_strides = .{ @intCast(rows * c.q), c.h, c.q },
            .k_strides = strides,
            .v_strides = strides,
            .o_strides = .{ @intCast(rows * c.q), c.h, c.q },
        };
        if (split == .split) {
            // Split the KV axis. All such tails have a full chunk as
            // prefix, so the last 32-key tile is always partial.
            std.debug.assert(keys % 32 != 0);
            const groups = div(rows * (c.nq / c.nk), if (self.native) 16 else 32);
            const nk = div(keys, 32);
            const span = div(nk, @max(1, self.split_groups / (c.nk * groups)));
            const tile = try Tile.init(ws, params, groups, span, 0);
            return tile.encode(self, ws, q, kv, out);
        }
        const group = self.narrow_values[@intFromEnum(kind)];
        const planes = if (group != null) valuePlanes(kind, rows, prev) else 1;
        const p = if (planes > 1) group.?[alignment] else try self.attentionPipeline(kind, alignment);
        if (planes > 1) params.sliceValues(planes);
        const offset = start * c.q * 2;
        try dispatch(ws, p, &.{ q, kv.keys, kv.values, out, try ws.valueBuf(AttnParams, params) }, &.{ offset, kv.k, kv.v, offset }, .{ div(rows, bq), c.nq, planes }, .{ 32, if (self.native) 2 else 4, 1 });
    }

    // MLX falls back to two matrix products and precise softmax for
    // 3..8 query rows when a window mask is present or K is very short.
    fn tailAttention(self: *const Kernels, ws: *W, q: B, kv: KV, out: B, rows: usize, keys: usize) !void {
        const scores = try ws.scratch(c.nq * rows * keys * 2);
        const m_buf = try val(ws, rows);
        const n_buf = try val(ws, keys);
        try dispatch(ws, self.get(.tail_score), &.{ q, kv.keys, scores, m_buf, n_buf }, &.{ 0, kv.k }, .{ keys, rows, c.nq }, .{ 32, 1, 1 });
        ws.barrier();
        const threads = 32 * div(keys, 128);
        try ws.cmd.dispatch1DWithThreadgroup(self.tail_softmax, &.{ scores, scores, n_buf }, rows * c.nq * threads, threads);
        ws.barrier();
        if (self.native) return dispatch(ws, self.tail_pv, &.{ scores, kv.values, out, m_buf, n_buf }, &.{ 0, kv.v }, .{ c.h / 32, 1, c.nq }, .{ 32, 1, 1 });

        const Gemm = @import("../qwen4/gpu.zig").GemmParams;
        const stride: i64 = @intCast(rows * keys);
        const params = Gemm{
            .m = @intCast(rows),
            .n = c.h,
            .k = @intCast(keys),
            .lda = @intCast(keys),
            .ldb = c.kv,
            .ldd = c.q,
            .tiles_n = c.h / 64,
            .tiles_m = 1,
            .batch_stride_d = c.h,
            .k_iterations = @intCast(keys / 16),
        };
        try ws.cmd.dispatchThreadgroups3D(self.tail_pv, &.{
            .{ .index = 0, .buffer = scores },                                          .{ .index = 1, .buffer = kv.values, .offset = kv.v },
            .{ .index = 3, .buffer = out },                                             .{ .index = 4, .buffer = try ws.valueBuf(Gemm, params) },
            .{ .index = 6, .buffer = try ws.valueBuf([2]i32, .{ c.nk, c.nq / c.nk }) }, .{ .index = 7, .buffer = try ws.valueBuf([4]i64, .{ (c.nq / c.nk) * stride, stride, c.h, 0 }) },
        }, .{ .x = c.h / 64, .y = 1, .z = c.nq }, .{ .x = 32, .y = 2, .z = 2 });
    }

    pub fn vectorAttention(self: *const Kernels, ws: *W, q: B, kv: KV, out: B, v: Vector, partials: B, stats: B, batch: ?*AttentionBatch) !void {
        const offset = v.start * c.q * 2;
        if (v.blocks == 0) return dispatch(ws, self.get(if (v.draft) .draft_short else .sdpa_short), &.{ q, kv.keys, kv.values, out, v.params }, &.{ offset, kv.k, kv.v, offset }, .{ c.nq, v.rows, 1 }, .{ 1024, 1, 1 });
        const po = v.first_block * c.q * 2;
        const so = v.first_block * c.nq * 8;
        std.debug.assert(partials.length >= po + v.rows * c.q * v.blocks * 2 and stats.length >= so + v.rows * c.nq * v.blocks * 8);
        const heads = if (v.draft and v.blocks == 128) self.draft_heads else null;
        if (heads) |pair| {
            try dispatch(ws, pair.partial, &.{ q, kv.keys, kv.values, partials, stats, v.params }, &.{ offset, kv.k, kv.v, po, so }, .{ c.nq / 4, v.rows, v.blocks }, .{ 32, 1, 1 });
        } else {
            const first = self.get(if (v.draft) .draft_partial else if (v.gqa) .sdpa_gqa else .sdpa_partial);
            // Grouped target attention uses four heads per SIMD group for
            // each half of the key block. Other paths use one head.
            const groups: usize = if (v.gqa) 8 else 16;
            try dispatch(ws, first, &.{ q, kv.keys, kv.values, partials, stats, v.params }, &.{ offset, kv.k, kv.v, po, so }, .{ c.nk, v.rows, v.blocks }, .{ 32, groups, 1 });
        }
        const reduction = VectorReduction{
            .partials = partials,
            .stats = stats,
            .params = v.params,
            .offsets = .{ po, so, offset },
            .rows = v.rows,
            .draft_reduce = if (heads) |pair| pair.reduce else null,
        };
        if (batch) |b| return b.add(.{ .vector = reduction });
        ws.barrier();
        try reduction.reduce(self, ws, out);
    }

    pub fn copy(self: *const Kernels, ws: *W, src: B, dst: B, src_offset: usize, dst_offset: usize, span: usize, src_stride: usize, dst_stride: usize, count: usize) !void {
        if (span == 0 or count == 0) return;
        std.debug.assert((span | src_offset | dst_offset | src_stride | dst_stride) % 16 == 0);
        std.debug.assert(src_offset + (count - 1) * src_stride + span <= src.length and dst_offset + (count - 1) * dst_stride + span <= dst.length);
        try ws.cmd.dispatch1DWithBindings(self.get(.copy_rows), &.{
            .{ .buffer = src, .offset = src_offset },    .{ .buffer = dst, .offset = dst_offset },
            .{ .buffer = try val(ws, span / 16) },       .{ .buffer = try val(ws, src_stride / 16) },
            .{ .buffer = try val(ws, dst_stride / 16) },
        }, count * span / 16);
    }
};

/// Share the same causal split as MLX's four-query global attention and
/// eight-query sliding attention. Keep the split a function of the key
/// position alone. The dispatch grid may pack a different number of real
/// queries, without padding the sequence or letting the verifier see future KV.
const Tile = struct {
    const keys_per_block = 32;
    const interior_start = 3072;
    depth: ?B = null,
    global_tree: bool = false,
    rolling: bool = false,
    queries: usize,
    batches: usize,
    groups: usize,
    blocks: usize,
    offset: usize,
    params: B,
    span_arg: B,
    one_tile: bool,
    blocks_arg: B,
    partials: B,
    sums: B,
    peaks: B,

    fn init(ws: *W, params: AttnParams, groups: usize, span: usize, start: usize) !Tile {
        const queries: usize = @intCast(params.ql);
        const batches: usize = @intCast(params.b);
        const blocks = div(@intCast(params.nk), span);
        const count = c.nq * queries * batches * blocks;
        return .{
            .queries = queries,
            .batches = batches,
            .groups = groups,
            .blocks = blocks,
            .offset = start * c.q * 2,
            .params = try ws.valueBuf(AttnParams, params),
            .span_arg = try val(ws, span),
            .one_tile = span == 1,
            .blocks_arg = try val(ws, blocks),
            .partials = try ws.scratch(count * c.h * 4),
            .sums = try ws.scratch(count * 4),
            .peaks = try ws.scratch(count * 4),
        };
    }

    fn encode(t: Tile, k: *const Kernels, ws: *W, q: B, kv: KV, out: B) !void {
        try t.partial(k, ws, q, kv, true);
        ws.barrier();
        return t.reduce(k, ws, out);
    }

    fn partial(t: Tile, k: *const Kernels, ws: *W, q: B, kv: KV, solo: bool) !void {
        const args = [_]B{ q, kv.keys, kv.values, t.partials, t.sums, t.peaks, t.params, t.span_arg, t.depth orelse t.span_arg };
        const inputs: []const B = if (t.depth != null) &args else args[0..8];
        // Neighboring tree rows visit the same prefix. Schedule each
        // pair together without changing any row's reduction order.
        const tree = t.depth != null;
        const width: usize = if (tree) 2 else if (k.native) 1 else 8;
        const z = if (tree) div(t.batches, 2) else t.batches;
        const ordinary = try k.tilePipeline(tree);
        var pipeline = if (t.global_tree) k.global_tree orelse ordinary else ordinary;
        // Multiple streams and long global trees already supply enough
        // parallelism. Keep their full-width loads and one writer per row.
        var planes: usize = 1;
        if (solo and !tree and t.queries == 1 and t.batches == 1) {
            if (k.one_values) |p| {
                pipeline = p;
                planes = 4;
            }
        } else if (solo and tree and t.one_tile) {
            if (k.fused_gate) |f| pipeline = f.one_tile;
        } else if (solo and tree and t.rolling and t.batches <= c.proposals) {
            if (k.local_values) |p| {
                pipeline = p;
                planes = 2;
            }
        }
        try dispatch(ws, pipeline, inputs, &.{ t.offset, kv.k, kv.v }, .{ t.blocks * t.groups, c.nk * planes, z }, .{ 32, width, 1 });
    }

    fn reduce(t: Tile, k: *const Kernels, ws: *W, out: B) !void {
        return dispatch(ws, k.get(.split_reduce), &.{ t.partials, t.sums, t.peaks, out, t.blocks_arg }, &.{ 0, 0, 0, t.offset }, .{ t.queries, c.nq, t.batches }, .{ 32, 1, 1 });
    }

    fn decode(ws: *W, start: usize, rows: usize, prev: usize, local: bool, depth: ?B) !Tile {
        // After the local window fills, consecutive queries each start
        // one key later. Treat them as single-query batches with overlapping
        // 2048-row spans. No physical ring rearrangement or mask is needed.
        const rolling = local and prev == c.window - 1;
        // A branch has its own logical query position. All sixteen
        // heads of each KV group can still share a single matrix tile.
        const individual = rolling or depth != null;
        const queries = if (individual) 1 else rows;
        const keys = prev + if (rolling) @as(usize, 1) else rows;
        const stride: i64 = if (rolling) c.kv else 0;
        const nk = div(keys, keys_per_block);
        const params = AttnParams{
            .b = @intCast(if (individual) rows else 1),
            .ql = @intCast(queries),
            .kl = @intCast(keys),
            .gqa_factor = c.nq / c.nk,
            .nq = 1,
            .nk = @intCast(nk),
            .nq_aligned = @intFromBool(queries == 16),
            .nk_aligned = @intCast(keys / keys_per_block),
            .ql_rem = @intCast(queries % 16),
            .kl_rem = @intCast(keys % keys_per_block),
            .ql_off = @intCast(prev),
            .q_strides = .{ c.q, c.h, c.q },
            .o_strides = .{ c.q, c.h, c.q },
            .k_strides = .{ stride, c.h, c.kv },
            .v_strides = .{ stride, c.h, c.kv },
        };
        const span = div(nk, if (local) local_blocks else global_blocks);
        var tile = try init(ws, params, queries, span, start);
        tile.depth = depth;
        tile.rolling = rolling;
        // Short queries benefit from a single loop. Never use the global
        // layout on the sliding window, even while it is still growing.
        tile.global_tree = depth != null and !local and prev >= interior_start;
        return tile;
    }

    const global_blocks = 40;
    const local_blocks = 20;
};

const VectorReduction = struct {
    partials: B,
    stats: B,
    params: B,
    offsets: [3]usize,
    rows: usize,
    draft_reduce: ?P,

    fn reduce(v: VectorReduction, k: *const Kernels, ws: *W, out: B) !void {
        if (v.draft_reduce) |p| return dispatch(ws, p, &.{ v.partials, v.stats, out }, &v.offsets, .{ c.nq * v.rows, 1, 1 }, .{ 1024, 1, 1 });
        try dispatch(ws, k.get(.sdpa_reduce), &.{ v.partials, v.stats, out, v.params }, &v.offsets, .{ c.nq * v.rows, 1, 1 }, .{ 1024, 1, 1 });
    }
};

/// Each stream owns its partials and output range. Run independent
/// partials together, keeping tiled plans and draft scratch alive
/// through finish. Fence the output before consuming it.
pub const AttentionBatch = struct {
    const Reduction = union(enum) { tile: *const Tile, vector: VectorReduction };
    // A decision can verify one marker per question in a full tile.
    pending: [c.proposals]Reduction = undefined,
    count: usize = 0,

    fn add(batch: *AttentionBatch, reduction: Reduction) void {
        batch.pending[batch.count] = reduction;
        batch.count += 1;
    }

    pub fn issue(batch: *AttentionBatch, plan: *const Attention, k: *const Kernels, ws: *W, q: B, kv: KV, out: B, partials: B, stats: B) !void {
        switch (plan.*) {
            .single => |v| try k.vectorAttention(ws, q, kv, out, v, partials, stats, batch),
            .tiled => |*t| {
                try t.partial(k, ws, q, kv, false);
                batch.add(.{ .tile = t });
            },
        }
    }

    pub fn finish(batch: *AttentionBatch, k: *const Kernels, ws: *W, out: B) !void {
        if (batch.count == 0) return;
        ws.barrier();
        for (batch.pending[0..batch.count]) |pending| switch (pending) {
            inline else => |r| try r.reduce(k, ws, out),
        };
        batch.count = 0;
    }
};

pub const Attention = union(enum) {
    tiled: Tile,
    single: Vector,

    pub fn init(k: *const Kernels, ws: *W, path: Path, start: usize, rows: usize, first_block: usize, prev: usize, rotation: ?usize, depth: ?B) !Attention {
        if (k.decode == .nax and path == .verify and prev + 1 >= 128) {
            // A linear proposal has a trivial ancestor chain. Pair its
            // queries on the global tree pipeline without changing the
            // sequence's own depth metadata or the sliding attention.
            const chain = depth == null and k.global_tree != null and rotation == null and
                prev >= Tile.interior_start and rows >= 2 and rows <= c.wide_rows;
            const indices = comptime blk: {
                var r: [c.wide_rows]u32 = undefined;
                for (&r, 0..) |*v, i| v.* = @intCast(i);
                break :blk r;
            };
            const mask = if (chain) try ws.valueBuf(@TypeOf(indices), indices) else depth;
            return .{ .tiled = try Tile.decode(ws, start, rows, prev, rotation != null, mask) };
        }
        return .{ .single = try Vector.init(ws, path, start, rows, first_block, prev, rotation) };
    }

    /// A single verifier owns all the Q rows. Its split fence therefore
    /// releases Q for reuse as the wide, gated projection input.
    pub fn tryGated(self: *const Attention, k: *const Kernels, ws: *W, q: B, kv: KV, qg: B, out: B, wide: bool) !bool {
        const f = k.fused_gate orelse return false;
        if (self.* != .tiled) return false;
        const t = &self.tiled;
        std.debug.assert(t.offset == 0);
        try t.partial(k, ws, q, kv, true);
        ws.barrier();
        try dispatch(ws, if (wide) f.wide else f.narrow, &.{ t.partials, t.sums, t.peaks, if (wide) q else out, t.blocks_arg, qg }, &.{}, .{ t.queries, c.nq, t.batches }, .{ 32, 1, 1 });
        return true;
    }

    pub fn vectorBlocks(self: Attention) usize {
        return switch (self) {
            .single => |v| v.blocks,
            .tiled => 0,
        };
    }

    pub fn encode(self: *const Attention, k: *const Kernels, ws: *W, q: B, kv: KV, out: B, partials: B, stats: B) !void {
        switch (self.*) {
            .single => |v| try k.vectorAttention(ws, q, kv, out, v, partials, stats, null),
            .tiled => |t| try t.encode(k, ws, q, kv, out),
        }
    }
};

/// Split spans must be the same as if each position were evaluated
/// separately. Clip a proposal at each span change or window transition.
pub fn matrixWidth(pos: usize, wanted: usize) usize {
    if (pos + 1 < 128) return @min(wanted, 127 - pos);
    const global_step = Tile.keys_per_block * Tile.global_blocks;
    const local_step = Tile.keys_per_block * Tile.local_blocks;
    var room = @min(wanted, global_step - pos % global_step);
    if (pos + 1 < c.window) room = @min(room, local_step - pos % local_step, c.window - 1 - pos);
    return room;
}

test "Glimmer matrix verification never changes the split of an accepted prefix" {
    for (0..c.context) |pos| {
        const count = matrixWidth(pos, c.wide_rows);
        try std.testing.expect(count >= 1 and count <= c.wide_rows);
        const first = pos + 1;
        const last = pos + count;
        try std.testing.expectEqual(first < 128, last < 128);
        try std.testing.expectEqual(first < c.window, last < c.window);
        try std.testing.expectEqual(div(div(first, 32), 40), div(div(last, 32), 40));
        try std.testing.expectEqual(div(div(@min(first, c.window), 32), 20), div(div(@min(last, c.window), 32), 20));
    }
}

pub const KV = struct {
    keys: B,
    values: B,
    k: usize = 0,
    v: usize = 0,
    pub fn skip(self: KV, rows: usize, width: usize) KV {
        const offset = rows * width * 2;
        return .{ .keys = self.keys, .values = self.values, .k = self.k + offset, .v = self.v + offset };
    }
};
pub const AttentionKind = enum { full, sliding, draft };
const TailKind = enum { fused, unfused, split, vector };

fn tailKind(rows: usize, prev: usize, kind: AttentionKind) TailKind {
    if (rows > 8) return .fused;
    if (kind == .draft) return .vector;
    std.debug.assert(rows >= 3);
    return if (kind == .full and prev + rows >= 128) .split else .unfused;
}

test "Glimmer verifier refuses unloaded pipelines before Metal dispatch" {
    // CPU-only stand-ins for distinct opaque handles. No GPU calls.
    var handles: [2]u8 = .{ 0, 0 };
    const split = P{ .handle = @ptrCast(&handles[0]) };
    const tree = P{ .handle = @ptrCast(&handles[1]) };
    var k = Kernels{ .a = std.testing.allocator, .native = true, .decode = .nax, .split_attention = split };
    try std.testing.expectEqual(split, try k.tilePipeline(false));
    try std.testing.expectError(error.MissingGlimmerPipeline, k.tilePipeline(true));
    try std.testing.expectError(error.MissingGlimmerPipeline, k.attentionPipeline(.draft, 0));
    try std.testing.expect(!k.fusedMlp(.prefill, 64));
    k.mlp8 = split;
    try std.testing.expect(k.fusedMlp(.prefill, 64));
    try std.testing.expect(!k.fusedMlp(.verify, 8));
    try std.testing.expect(!k.fusedMlp(.verify, 16));
    k.tree_attention = tree;
    try std.testing.expectEqual(tree, try k.tilePipeline(true));
    try std.testing.expectEqual(split, try k.tilePipeline(false));
}

test "Glimmer prefill tail distinguishes masked windows from full KV and proposal rows" {
    for (3..9) |n| {
        try std.testing.expectEqual(.unfused, tailKind(n, 0, .full));
        try std.testing.expectEqual(.unfused, tailKind(n, c.window - 1, .sliding));
        try std.testing.expectEqual(.split, tailKind(n, c.chunk, .full));
        try std.testing.expectEqual(.vector, tailKind(n, c.chunk, .draft));
    }
    try std.testing.expectEqual(.vector, tailKind(2, c.chunk, .draft));
    try std.testing.expectEqual(.fused, tailKind(9, 0, .draft));
    try std.testing.expectEqual(.fused, tailKind(9, 0, .full));
}

pub fn blockCount(n: usize) usize {
    return if (n < 1024) 0 else if (n < 16384) 128 else if (n < 65536) 512 else 1024;
}

/// A block spanning a reduction threshold would change one or more
/// verifier rows relative to serial decode. Stop before that row.
pub fn verifyWidth(pos: usize, wanted: usize) usize {
    for ([_]usize{ 1024, 8192, 16384, 65536 }) |n| {
        if (pos + 1 < n) return @min(wanted, n - 1 - pos);
    }
    return wanted;
}

// One plan for all global layers and one for all local layers of a
// stream. A packed forward shares only the independent projection math.
pub const Vector = struct {
    params: B,
    blocks: usize,
    first_block: usize,
    start: usize,
    rows: usize,
    gqa: bool,
    draft: bool = false,

    pub fn init(ws: *W, path: Path, start: usize, rows: usize, first_block: usize, prev: usize, rotation: ?usize) !Vector {
        const pair = path == .prefill and rows == 2;
        const blocks = blockCount(prev + 1);
        const params = try ws.valueBuf(VectorArgs, .{
            .previous = @intCast(prev),
            .rotation = @intCast(rotation orelse 0),
            .sliding = if (rotation == null) 0 else if (pair) 2 else 1,
            .blocks = @intCast(blocks),
        });
        return .{
            .params = params,
            .blocks = blocks,
            .first_block = first_block,
            .start = start,
            .rows = rows,
            .gqa = !pair and prev + 1 >= 8192 and rotation == null,
        };
    }
};
const VectorArgs = extern struct { previous: u32, rotation: u32, sliding: u32, blocks: u32 };
// Short queries leave most M5 Ultra cores idle. Repeat QK and softmax
// independently per value slice. Longer inputs already have enough tiles.
// Up to eight rows use separate split, vector or unfused paths.
fn valuePlanes(kind: AttentionKind, rows: usize, prev: usize) usize {
    if (rows <= 8) return 1;
    if (kind == .draft) return if (rows <= c.proposals) 4 else 1;
    return if (prev >= 512 and rows <= 160) 2 else 1;
}

const AttnParams = extern struct {
    b: i32 = 1,
    h: i32 = c.nq,
    d: i32 = c.h,
    ql: i32,
    kl: i32,
    gqa_factor: i32,
    scale: f32 = 1.0 / @sqrt(128.0),
    nq: i32,
    nk: i32,
    nq_aligned: i32,
    nk_aligned: i32,
    ql_rem: i32,
    kl_rem: i32,
    ql_off: i32,
    q_strides: [3]i64,
    k_strides: [3]i64,
    v_strides: [3]i64,
    o_strides: [3]i64,

    // Use the batch axis for columns of one head. Each plane reads
    // the same Q and K. Strides count BF16 elements.
    fn sliceValues(self: *AttnParams, planes: usize) void {
        std.debug.assert(self.b == 1 and (planes == 2 or planes == 4));
        self.b = @intCast(planes);
        self.q_strides[0] = 0;
        self.k_strides[0] = 0;
        self.v_strides[0] = @intCast(c.h / planes);
        self.o_strides[0] = self.v_strides[0];
    }
};

test "narrow attention partitions only value and output columns" {
    const eq = std.testing.expectEqual;
    inline for (.{ AttentionKind.full, AttentionKind.sliding }) |kind| {
        try eq(@as(usize, 1), valuePlanes(kind, 8, 61440));
        try eq(@as(usize, 1), valuePlanes(kind, 9, 511));
        try eq(@as(usize, 2), valuePlanes(kind, 9, 512));
        try eq(@as(usize, 2), valuePlanes(kind, 160, 110592));
        try eq(@as(usize, 1), valuePlanes(kind, 161, 110592));
    }
    try eq(@as(usize, 1), valuePlanes(.draft, 8, 2047));
    try eq(@as(usize, 4), valuePlanes(.draft, c.proposals, 2047));
    try eq(@as(usize, 1), valuePlanes(.draft, c.proposals + 1, 2047));
    inline for (.{ 2, 4 }) |n| {
        const pitch = if (n == 2) c.kv else c.draft_kv;
        var a = std.mem.zeroes(AttnParams);
        a.b = 1;
        a.q_strides = .{ 4096, c.h, c.q };
        a.k_strides = .{ 2048, c.h, pitch };
        a.v_strides = a.k_strides;
        a.o_strides = a.q_strides;
        a.sliceValues(n);
        try eq(@as(i32, n), a.b);
        try eq([3]i64{ 0, c.h, c.q }, a.q_strides);
        try eq([3]i64{ 0, c.h, pitch }, a.k_strides);
        try eq([3]i64{ c.h / n, c.h, pitch }, a.v_strides);
        try eq([3]i64{ c.h / n, c.h, c.q }, a.o_strides);
    }
}

pub fn val(ws: *W, n: usize) !B {
    return ws.u32buf(@intCast(n));
}
pub fn div(n: usize, d: usize) usize {
    return (n + d - 1) / d;
}
pub fn dispatch(ws: *W, p: P, buffers: []const B, offsets: []const usize, grid: Grid, group: Grid) !void {
    var bound: [16]m.IndexedBuffer = undefined;
    for (buffers, 0..) |b, i| bound[i] = .{ .index = i, .buffer = b, .offset = if (i < offsets.len) offsets[i] else 0 };
    try ws.cmd.dispatchThreadgroups3D(p, bound[0..buffers.len], try m.Grid3D.init(grid[0], grid[1], grid[2]), try m.Grid3D.init(group[0], group[1], group[2]));
}

const Route = union(enum) { single, verify: usize, wide: usize, mma, matrix: struct { native: bool, parts: usize } };

/// Split decisions depend on the original projection width, including
/// the two narrow 256-channel K and V projections. Packing doubles N only
/// in the dispatch grid, never in the heuristic.
fn route(nax: bool, path: Path, rows: usize, n: usize, k: usize, bits: c.Bits) Route {
    if (rows == 1) return .single;
    if (path == .verify) {
        // On Q8 a six-row tile shares each byte conversion across rows.
        // Prefer four if it covers the block in the same number of tiles.
        if (rows <= 2) return .{ .verify = 2 };
        const wide: usize = if (bits == .q8) 6 else 8;
        return .{ .verify = if (div(rows, 4) == div(rows, wide)) 4 else wide };
    }
    const packed_pair = switch (path) {
        .prefill => n == 2 * c.q or n == 2 * c.kv or n == 2 * c.mlp,
        .draft => n == 2 * c.draft_kv or n == 2 * c.mlp,
        .verify => unreachable,
    };
    const width = if (packed_pair) n / 2 else n;
    if (nax and width >= 512 and rows <= 16 and rows >= @as(usize, if (bits == .q4) 4 else 6)) return .mma;
    if (rows < 12) return .{ .wide = div(rows, div(rows, 8)) };
    if (nax) {
        const tiles = (width / 64) * div(rows, 64);
        if (tiles <= 128) {
            var parts: usize = 1;
            while (parts < 4 and parts * tiles * 2 <= 256 and k % (parts * 128) == 0 and k / (parts * 2) >= 256) parts *= 2;
            return .{ .matrix = .{ .native = true, .parts = parts } };
        }
    }
    var parts = @min(k / 64, 512 / ((width / 32) * div(rows, 32)));
    while (parts > 1 and k % (parts * 64) != 0) parts -= 1;
    return .{ .matrix = .{ .native = nax and parts <= 1, .parts = @max(parts, 1) } };
}

test "Glimmer verifier never crosses a vector reduction threshold" {
    for ([_]usize{ 1024, 8192, 16384, 65536 }) |n| {
        for (0..20) |d| {
            const p = n - 1 - d;
            const w = verifyWidth(p, 16);
            try std.testing.expect(w > 0 and w <= 16);
            try std.testing.expectEqual(blockCount(p + 1), blockCount(p + w));
            try std.testing.expect((p + 1 >= 8192) == (p + w >= 8192));
        }
    }
}

test "Glimmer packed projections take the original MLX split" {
    // Splitting by the stacked assistant KV width would use two parts.
    try std.testing.expectEqual(4, route(true, .draft, 173, 2 * c.draft_kv, c.dim, .q8).matrix.parts);
    try std.testing.expectEqual(2, route(true, .prefill, 2048, 2 * c.kv, c.dim, .q8).matrix.parts);
    try std.testing.expectEqual(1, route(true, .prefill, 2048, 2 * c.q, c.dim, .q8).matrix.parts);
    try std.testing.expectEqual(4, route(true, .prefill, 31, 2 * c.q, c.dim, .q8).matrix.parts);
}

test "Glimmer stock verifier covers every block with the compiled tiles" {
    const q8 = [_]usize{ 2, 4, 4, 6, 6, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6 };
    for (q8, 2..) |expected, rows| {
        try std.testing.expectEqual(expected, route(true, .verify, rows, 2 * c.q, c.dim, .q8).verify);
        const q4: usize = if (rows == 2) 2 else if (rows <= 4) 4 else 8;
        try std.testing.expectEqual(q4, route(false, .verify, rows, 2 * c.q, c.dim, .q4).verify);
    }
}

test "Glimmer tail checkpoint projection split matches actual Q8 dispatch for all eligible shapes" {
    for (129..c.chunk + 1) |rows| {
        const parts: usize = if (rows <= 1024) 4 else 2;
        try std.testing.expectEqual(parts, route(true, .prefill, rows, 2 * c.kv, c.dim, .q8).matrix.parts);
        try std.testing.expectEqual(1, route(true, .prefill, rows, 2 * c.q, c.dim, .q8).matrix.parts);
        try std.testing.expectEqual(1, route(true, .prefill, rows, c.dim, c.q, .q8).matrix.parts);
        try std.testing.expectEqual(1, route(true, .prefill, rows, c.dim, c.mlp, .q8).matrix.parts);
        try std.testing.expectEqual(1, route(true, .prefill, rows, 2 * c.mlp, c.dim, .q8).matrix.parts);
        try std.testing.expectEqual(TailKind.fused, tailKind(rows, c.window - 1, .sliding));
        try std.testing.expectEqual(TailKind.fused, tailKind(rows, 8192, .full));
    }
}

test "all native Q8 layer shapes use a supported tile and split alignment" {
    const Shape = struct { k: usize, n: usize };
    for ([_]Shape{
        .{ .k = c.dim, .n = 2 * c.q },
        .{ .k = c.dim, .n = 2 * c.kv },
        .{ .k = c.q, .n = c.dim },
        .{ .k = c.dim, .n = 2 * c.mlp },
        .{ .k = c.mlp, .n = c.dim },
    }) |s| {
        for (1..c.chunk + 1) |rows| {
            switch (route(true, .prefill, rows, s.n, s.k, .q8)) {
                .single => try std.testing.expectEqual(1, rows),
                .wide => |v| try std.testing.expect(v > 1 and v <= 8 and rows < 12),
                .mma => try std.testing.expect(rows <= c.proposals),
                .matrix => |plan| try std.testing.expect(plan.native and s.k % (plan.parts * 128) == 0),
                .verify => return error.InvalidTiledShape,
            }
        }
    }
}

test "wide assistant projections are confined to large Q8 projections in either layout" {
    var l = Linear{ .weight = undefined, .biases = undefined, .scales = undefined, .k = c.dim, .bits = .q8, .n = c.vocab };
    for (1..65) |n| try std.testing.expectEqual(n > 16 and n <= 32, draftWide(l, n));
    l.n = 2 * c.draft_kv;
    try std.testing.expect(!draftWide(l, 24));
    l.n = c.dim;
    try std.testing.expect(draftWide(l, 24));
    l.tiled = true;
    try std.testing.expect(draftWide(l, 24));
    l.tiled = false;
    l.bits = .q4;
    try std.testing.expect(!draftWide(l, 24));
}

test "linear Glimmer Q8 blocks reproduce isolated NAX attention including sliding and partial splits" {
    var dev = m.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.destroy();
    if (!Family.of(&dev).nax()) return error.SkipZigTest;
    var queue = try dev.createQueue();
    defer queue.destroy();
    var lib = try dev.loadDefaultLibrary();
    defer lib.destroy();
    var k = try Kernels.init(std.testing.allocator, &dev, lib, .q8, true, .nax);
    defer k.deinit();
    try k.enableGlobalTree(&dev, lib);
    const paired = k.global_tree;
    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    const cap = 8192 + c.wide_rows;
    var q = try dev.createSharedBuffer(c.wide_rows * c.q * 2);
    defer q.destroy();
    var keys = try dev.createSharedBuffer(cap * c.kv * 2);
    defer keys.destroy();
    var values = try dev.createSharedBuffer(cap * c.kv * 2);
    defer values.destroy();
    var serial = try dev.createSharedBuffer(q.length);
    defer serial.destroy();
    var joined = try dev.createSharedBuffer(q.length);
    defer joined.destroy();
    var r = std.Random.DefaultPrng.init(119);
    for ([_]B{ q, keys, values }) |buf| {
        r.random().bytes(buf.slice(u8));
        for (buf.slice(u16)) |*word| word.* = 0x3e00 | (word.* & 0x81ff);
    }
    const kv = KV{ .keys = keys, .values = values };
    for ([_]usize{ 127, 607, 1248, 2015, 2047, 3072, 8192 }) |pos| {
        for ([_]bool{ false, true }) |local| {
            const prev = if (local) @min(pos, c.window - 1) else pos;
            const rolling = local and prev == c.window - 1;
            const rotation: ?usize = if (local) pos % c.window else null;
            var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
            ws.reuse_scalars = true;
            const dummy = try ws.scratch(16);
            const mark = ws.scratchMark();
            for (0..c.wide_rows) |i| {
                const row = try Attention.init(&k, &ws, .verify, i, 1, 0, if (rolling) prev else prev + i, rotation, null);
                try row.encode(&k, &ws, q, if (rolling) kv.skip(i, c.kv) else kv, serial, dummy, dummy);
                ws.barrier();
                ws.resetReusableScratchTo(mark);
            }
            try ws.commitAndWait();
            for ([_]usize{ 2, 3, 4, 5, 8, 17, 23, 31, 32 }) |count| {
                for ([_]bool{ false, true }) |specialized| {
                    if (specialized and (prev < Tile.interior_start or local)) continue;
                    k.global_tree = if (specialized) paired else null;
                    try std.testing.expectEqual(count, matrixWidth(pos, count));
                    @memset(joined.slice(u16), 0x7fff);
                    var verify = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
                    const none = try verify.scratch(16);
                    const span = try Attention.init(&k, &verify, .verify, 0, count, 0, prev, rotation, null);
                    try std.testing.expectEqual(specialized, span.tiled.global_tree);
                    try span.encode(&k, &verify, q, kv, joined, none, none);
                    try verify.commitAndWait();
                    try std.testing.expect(std.mem.eql(u16, serial.slice(u16)[0 .. count * c.q], joined.slice(u16)[0 .. count * c.q]));
                    try std.testing.expect(std.mem.allEqual(u16, joined.slice(u16)[count * c.q ..], 0x7fff));
                }
                k.global_tree = paired;
            }
        }
    }
}

test "Glimmer fused verifier gate matches separate attention and gate on both sides of each split" {
    var dev = m.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.destroy();
    if (!Family.of(&dev).nax()) return error.SkipZigTest;
    var queue = try dev.createQueue();
    defer queue.destroy();
    var lib = try dev.loadDefaultLibrary();
    defer lib.destroy();
    var k = try Kernels.init(std.testing.allocator, &dev, lib, .q8, true, .nax);
    defer k.deinit();
    try k.enableGlobalTree(&dev, lib);
    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    try k.enableWide(&dev, lib);
    try k.enableFusedGate(&dev, lib);
    var reference = k;
    reference.fused_gate = null;

    const n = c.wide_rows * c.q;
    var q = try dev.createSharedBuffer(n * 2);
    defer q.destroy();
    var proj = try dev.createSharedBuffer(n * 4);
    defer proj.destroy();
    var keys = try dev.createSharedBuffer(4096 * c.kv * 2);
    defer keys.destroy();
    var values = try dev.createSharedBuffer(keys.length);
    defer values.destroy();
    var mask = try dev.createSharedBuffer(c.wide_rows * 4);
    defer mask.destroy();
    var expected = try dev.createSharedBuffer(q.length);
    defer expected.destroy();
    var actual = try dev.createSharedBuffer(q.length);
    defer actual.destroy();
    var rng = std.Random.DefaultPrng.init(4816);
    for ([_]B{ proj, keys, values }) |buf| {
        rng.random().bytes(buf.slice(u8));
        for (buf.slice(u16)) |*word| word.* = 0x3e00 | (word.* & 0x81ff);
    }
    const kv = KV{ .keys = keys, .values = values };
    for (mask.slice(u32), 0..) |*d, i| d.* = @intCast(if (i < 9) i else (i - 8) | ((i - 9) << 8));

    for ([_]usize{ 16, 17, 32 }) |rows| {
        const wide = rows > c.proposals;
        for ([_]bool{ true, false }) |local| {
            const boundary = (if (local) @as(usize, Tile.local_blocks) else Tile.global_blocks) * Tile.keys_per_block;
            for ([_]usize{ boundary - rows, boundary, if (local) c.window - 1 else 3083 }) |prev| {
                @memcpy(q.slice(u16), proj.slice(u16)[0..n]);
                @memcpy(expected.slice(u16), q.slice(u16));
                var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
                const plan = try Attention.init(&k, &ws, .verify, 0, rows, 0, prev, if (local) 0 else null, mask);
                try std.testing.expectEqual(prev < boundary, plan.tiled.one_tile);
                const temp = try ws.scratch(q.length);
                try plan.tiled.encode(&reference, &ws, q, kv, if (wide) temp else expected);
                ws.barrier();
                if (wide) {
                    try ws.cmd.dispatch1D(k.wide.?.gate, &.{ temp, proj, expected }, rows * c.q);
                } else try ws.cmd.dispatch1D(k.get(.gate), &.{ expected, proj }, rows * c.q);
                ws.barrier();
                try std.testing.expect(try plan.tryGated(&k, &ws, q, kv, proj, actual, wide));
                try ws.commitAndWait();
                const count = if (wide) n else rows * c.q;
                try std.testing.expect(std.mem.eql(u16, expected.slice(u16)[0..count], (if (wide) q else actual).slice(u16)[0..count]));
            }
        }
    }
}

test "Glimmer narrow values and global trees preserve every FP32 partial and BF16 output" {
    var dev = m.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.destroy();
    if (!Family.of(&dev).nax()) return error.SkipZigTest;
    var queue = try dev.createQueue();
    defer queue.destroy();
    var lib = try dev.loadDefaultLibrary();
    defer lib.destroy();
    var k = try Kernels.init(std.testing.allocator, &dev, lib, .q8, true, .nax);
    defer k.deinit();
    try k.enableGlobalTree(&dev, lib);
    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    const rows = c.proposals;
    const cap = 61440 + 2 * rows;
    var q = try dev.createSharedBuffer(rows * c.q * 2);
    defer q.destroy();
    var keys = try dev.createSharedBuffer(cap * c.kv * 2);
    defer keys.destroy();
    var values = try dev.createSharedBuffer(cap * c.kv * 2);
    defer values.destroy();
    var depth = try dev.createSharedBuffer(rows * 4);
    defer depth.destroy();
    var ref = try dev.createSharedBuffer(q.length);
    defer ref.destroy();
    var got = try dev.createSharedBuffer(q.length);
    defer got.destroy();
    const max_bytes = rows * c.nq * Tile.global_blocks * 4 * (c.h + 2);
    var partial0 = try dev.createSharedBuffer(max_bytes);
    defer partial0.destroy();
    var partial1 = try dev.createSharedBuffer(max_bytes);
    defer partial1.destroy();
    var r = std.Random.DefaultPrng.init(1234);
    for ([_]B{ q, keys, values }) |buf| {
        r.random().bytes(buf.slice(u8));
        for (buf.slice(u16)) |*word| word.* = 0x3e00 | (word.* & 0x81ff);
    }
    const v = KV{ .keys = keys, .values = values };
    if (Family.of(&dev).m5Ultra()) {
        try k.enableTiles(&dev, lib);
        try std.testing.expect(k.one_values != null and k.local_values != null);
    }
    try k.enableFusedGate(&dev, lib);
    for ([_]usize{ 127, c.window - 1, 3071, 3072, 3824, 4088, 8191, 61424, 61440, 61455 }) |pos| {
        for ([_]usize{ 1, 6, 9, 16 }) |count| {
            const first = count / 2 + 1;
            for (depth.slice(u32), 0..) |*meta, i| {
                meta.* = @intCast(if (i < first) i else (i - first + 2) | ((i - first) << 8));
            }
            const l = try matrixTreeProbe(&dev, &queue, &pool, &k, q, v, depth, ref, count, pos, false, partial0);
            const g = try matrixTreeProbe(&dev, &queue, &pool, &k, q, v, depth, got, count, pos, true, partial1);
            try std.testing.expectEqual(l, g);
            try std.testing.expect(std.mem.eql(u8, partial0.slice(u8)[0..l], partial1.slice(u8)[0..g]));
            try std.testing.expect(std.mem.eql(u16, ref.slice(u16)[0 .. count * c.q], got.slice(u16)[0 .. count * c.q]));
        }
    }
}

fn matrixTreeProbe(dev: *m.Device, queue: *m.Queue, pool: *m.ScratchPool, k: *const Kernels, q: B, kv: KV, depth: B, output: B, rows: usize, pos: usize, opt: bool, data: B) !usize {
    var ws = try W.beginConcurrentWithScratchPool(dev, queue, pool);
    const t = try Tile.decode(&ws, 0, rows, pos, pos == c.window - 1, if (rows == 1) null else depth);
    try std.testing.expectEqual(rows > 1 and pos >= 3072, t.global_tree);
    // Borrow the same handles for the ordinary full-width reference.
    var base = k.*;
    base.global_tree = null;
    base.fused_gate = null;
    base.one_values = null;
    base.local_values = null;
    try t.encode(if (opt) k else &base, &ws, q, kv, output);
    const count = rows * c.nq * t.blocks;
    // The attention temporaries are private GPU storage. Read back
    // every byte through a shared buffer before recycling the pool.
    const n = count * 4;
    try std.testing.expect(n * (c.h + 2) <= data.length);
    ws.barrier();
    try k.copy(&ws, t.partials, data, 0, 0, n * c.h, 0, 0, 1);
    try k.copy(&ws, t.sums, data, 0, n * c.h, n, 0, 0, 1);
    try k.copy(&ws, t.peaks, data, 0, n * (c.h + 1), n, 0, 0, 1);
    try ws.commitAndWait();
    return n * (c.h + 2);
}

test "Glimmer multi-stream reductions isolate partials with unequal KV, tree and short rows" {
    var dev = m.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.destroy();
    if (!Family.of(&dev).nax()) return error.SkipZigTest;
    var queue = try dev.createQueue();
    defer queue.destroy();
    var lib = try dev.loadDefaultLibrary();
    defer lib.destroy();
    var k = try Kernels.init(std.testing.allocator, &dev, lib, .q8, true, .nax);
    defer k.deinit();
    try k.enableGlobalTree(&dev, lib);
    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    const counts = [_]usize{ 1, 2, 3, 4, 6, 7, 8, 1 };
    const positions = [_]usize{ 13, 95, 128, 1701, 2047, 8192, 61440, 32768 };
    const cap = comptime blk: {
        var size: usize = 0;
        for (positions, counts) |p, n| size += p + n;
        break :blk size;
    };
    var q = try dev.createSharedBuffer(c.wide_rows * c.q * 2);
    defer q.destroy();
    var keys = try dev.createSharedBuffer(cap * c.kv * 2);
    defer keys.destroy();
    var values = try dev.createSharedBuffer(keys.length);
    defer values.destroy();
    var ref = try dev.createSharedBuffer(q.length);
    defer ref.destroy();
    var together = try dev.createSharedBuffer(q.length);
    defer together.destroy();
    var r = std.Random.DefaultPrng.init(291);
    for ([_]B{ q, keys, values }) |buf| {
        r.random().bytes(buf.slice(u8));
        for (buf.slice(u16)) |*word| word.* = 0x3e00 | (word.* & 0x81ff);
    }
    const kv = KV{ .keys = keys, .values = values };
    for ([_]bool{ false, true }) |local| {
        @memset(ref.slice(u16), 0);
        @memset(together.slice(u16), 0x7abc);
        var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
        {
            errdefer ws.abort();
            ws.reuse_scalars = true;
            var start: usize = 0;
            var offset: usize = 0;
            var plans: [counts.len]Attention = undefined;
            var src: [counts.len]KV = undefined;
            for (&plans, &src, positions, counts) |*plan, *input, pos, n| {
                try std.testing.expectEqual(n, matrixWidth(pos, n));
                const prev = if (local) @min(pos, c.window - 1) else pos;
                const depth: ?B = if (n >= 6) try ws.valueBuf([8]u32, .{ 0, 1, 2, 3, 4, 2, 259, 516 }) else null;
                plan.* = try Attention.init(&k, &ws, .verify, start, n, 0, prev, if (local) pos % c.window else null, depth);
                try std.testing.expectEqual(0, plan.vectorBlocks());
                input.* = kv.skip(offset + pos - prev, c.kv);
                offset += pos + n;
                start += n;
            }
            try std.testing.expectEqual(c.wide_rows, start);
            const dummy = try ws.scratch(16);
            for (&plans, src) |*plan, input| try plan.encode(&k, &ws, q, input, ref, dummy, dummy);
            ws.barrier();
            var batch: AttentionBatch = .{};
            for (&plans, src) |*plan, input| try batch.issue(plan, &k, &ws, q, input, together, dummy, dummy);
            try std.testing.expectEqual(6, batch.count);
            try batch.finish(&k, &ws, together);
            try std.testing.expectEqual(0, batch.count);
        }
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u16, ref.slice(u16), together.slice(u16));
    }

    if (Family.of(&dev).m5Ultra()) {
        try k.enableTiles(&dev, lib);
        try std.testing.expect(k.draft_heads != null);
    }
    var reference = k;
    reference.draft_heads = null;
    reference.narrow_values = .{ null, null, null };
    // The assistant mixes unsplit, split and fused attention in a
    // single submission. Include both sides of the 1,024-key boundary.
    const Case = struct { rows: []const usize, past: []const usize, deferred: usize };
    for ([_]Case{
        .{ .rows = &.{ 9, 4, 8, 2, 3, 6 }, .past = &.{ 2047, 1019, 1016, 2047, 3, 1800 }, .deferred = 3 },
        .{ .rows = &.{ 8, 7, 5, 4, 3, 2, 2, 1 }, .past = &.{ 1017, 1333, 2047, 2043, 1599, 1022, 2047, 1662 }, .deferred = c.max_streams },
        .{ .rows = &([_]usize{4} ** c.max_streams), .past = &([_]usize{2047} ** c.max_streams), .deferred = c.max_streams },
    }) |case| {
        @memset(ref.slice(u16), 0);
        @memset(together.slice(u16), 0x7abc);
        var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
        {
            errdefer ws.abort();
            ws.reuse_scalars = true;
            ws.grow_intermediates = true;
            var batch: AttentionBatch = .{};
            var start: usize = 0;
            var offset: usize = 0;
            for (case.rows, case.past) |n, prev| {
                const read = kv.skip(offset, c.draft_kv);
                offset += n + prev;
                try std.testing.expect(offset * c.draft_kv * 2 <= keys.length);
                try reference.multiAttentionAt(&ws, q, read, ref, start, n, prev, .draft, null);
                start += n;
            }
            try std.testing.expectEqual(c.wide_rows, start);
            ws.barrier();
            start = 0;
            offset = 0;
            for (case.rows, case.past) |n, prev| {
                try k.multiAttentionAt(&ws, q, kv.skip(offset, c.draft_kv), together, start, n, prev, .draft, &batch);
                start += n;
                offset += n + prev;
            }
            try std.testing.expectEqual(case.deferred, batch.count);
            try batch.finish(&k, &ws, together);
            try std.testing.expectEqual(0, batch.count);
        }
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u16, ref.slice(u16), together.slice(u16));
    }
}

// A marker cannot use a normal prompt GEMM. Compare every BF16 word
// against the pre-existing independent passes, including the BF16 pair
// roundings before SiLU. A ragged last K stripe catches wrap mistakes.
test "Glimmer decision tiles preserve both verifier and prefill projections" {
    var dev = m.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.destroy();
    if (!Family.of(&dev).nax()) return error.SkipZigTest;
    var queue = try dev.createQueue();
    defer queue.destroy();
    var lib = try dev.loadDefaultLibrary();
    defer lib.destroy();
    var k = try Kernels.init(std.testing.allocator, &dev, lib, .q8, false, .nax);
    defer k.deinit();
    try k.enableTiles(&dev, lib);
    try k.enableMarkers(&dev, lib);
    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    var rng = std.Random.DefaultPrng.init(10517);
    const K = 1536;
    for ([_]bool{ false, true }) |paired| {
        const n: usize = if (paired) c.mlp else 2 * c.q;
        const width = if (paired) 2 * n else n;
        var w = try dev.createSharedBuffer(width * K / 64 * 68);
        defer w.destroy();
        const l: Linear = .{ .weight = w, .scales = w, .biases = w, .k = K, .n = width, .bits = .q8, .tiled = true };
        const words = w.slice(u32);
        for (0..words.len / 1088) |i| {
            const tile = words[i * 1088 ..][0..1088];
            rng.random().bytes(std.mem.sliceAsBytes(tile[0..1024]));
            for (tile[1024..]) |*word| {
                // BF16 scale near 1/1024 and offset near -1/8.
                word.* = 0xbe00_3a80 | (rng.random().int(u32) & 0x000f_000f);
            }
        }
        for ([_]usize{ 54, 11, 162, 128 }, 1..) |rows, mcnt| {
            var x = try dev.createSharedBuffer(rows * K * 2);
            defer x.destroy();
            var a = try dev.createSharedBuffer(mcnt * K * 2);
            defer a.destroy();
            var control = try dev.createSharedBuffer(rows * n * 2);
            defer control.destroy();
            var mixed = try dev.createSharedBuffer(control.length + 16);
            defer mixed.destroy();
            @memset(mixed.slice(u16), 0x7fff);
            for (0..rows) |r| for (0..K) |i| {
                const val16 = 0x3c00 | (rng.random().int(u16) & 0x81ff);
                x.slice(u16)[if (paired) (i / 16 * rows + r) * 16 + i % 16 else r * K + i] = val16;
                if (r < mcnt) a.slice(u16)[r * K + i] = val16;
            };
            var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
            try k.decisionLinear(&ws, l, x, rows, mixed, mcnt);
            if (paired) {
                try dispatch(&ws, k.tiles.?.mlp, &.{ w, w, w, x, control, try val(&ws, K), try val(&ws, n), try val(&ws, rows) }, &.{}, .{ n / 32, div(rows, 64), 1 }, .{ 128, 1, 1 });
            } else try k.linearShaped(&ws, l, x, 0, rows, control, .prefill, 213);
            ws.barrier();
            if (paired) {
                const gu = try ws.scratch(mcnt * width * 2);
                try k.linear(&ws, l, a, mcnt, gu, .verify);
                ws.barrier();
                try ws.cmd.dispatch1D(k.get(.swiglu), &.{ gu, control }, mcnt * n);
            } else try k.linear(&ws, l, a, mcnt, control, .verify);
            try ws.commitAndWait();
            try std.testing.expectEqualSlices(u16, control.slice(u16), mixed.slice(u16)[0 .. rows * n]);
            try std.testing.expect(std.mem.allEqual(u16, mixed.slice(u16)[rows * n ..], 0x7fff));
        }
    }
}
