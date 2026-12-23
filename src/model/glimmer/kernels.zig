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
    sdpa_reduce,
    sdpa_gqa,
    tail_score,
    split_reduce,
};

pub const Kernels = struct {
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
    attn: [3][4]P = undefined,
    tail_pv: P = undefined,
    tail_softmax: P = undefined,
    split_attention: P = undefined,
    split_groups: usize = 0,

    pub fn init(a: std.mem.Allocator, device: *m.Device, lib: m.Library, bits: c.Bits, draft: bool) !Kernels {
        const f = Family.of(device);
        var k = Kernels{ .a = a, .native = f.nax() };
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
                inline for (.{ 2, 4, 8 }, 0..) |r, j| {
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
            for (set, 0..) |*p, i| {
                try k.all.ensureUnusedCapacity(a, 1);
                p.* = try device.createPipelineWithConstants(lib, if (k.native) "glimmer_attn_nax" else "glimmer_attn", &.{
                    .{ .index = 200, .value = i & 2 != 0 }, .{ .index = 201, .value = i & 1 != 0 },
                    .{ .index = 300, .value = false },      .{ .index = 301, .value = kind != 2 },
                    .{ .index = 302, .value = false },      .{ .index = 303, .value = false },
                }, &.{.{ .index = 304, .value = if (kind == 1) c.window else 0 }});
                k.all.appendAssumeCapacity(p.*);
            }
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
        try k.all.ensureUnusedCapacity(a, 1);
        k.split_attention = try device.createPipelineWithBoolConstants(lib, if (k.native) "glimmer_split_attention_nax" else "glimmer_split_attention", &.{
            .{ .index = 201, .value = false }, .{ .index = 301, .value = true },
        });
        k.all.appendAssumeCapacity(k.split_attention);
        return k;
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
        const offsets = [_]usize{ 0, 0, 0, start * l.k * 2 };
        const n = l.n;
        const k = l.k;
        std.debug.assert(rows > 0 and rows <= c.chunk and k % 512 == 0 and n % 64 == 0);
        std.debug.assert(x.length >= 2 * k * (start + rows) and out.length >= 2 * n * rows);
        const mm = &self.mm[@intFromBool(l.bits == .q8)].?;
        const r = route(self.native, path, rows, n, k, l.bits);
        var buffers = [_]B{ l.weight, l.scales, l.biases, x, out, try val(ws, k), try val(ws, n), try val(ws, rows), undefined, undefined };
        const io = buffers[0..8];
        switch (r) {
            .single => return dispatch(ws, mm.single, buffers[0..7], &offsets, .{ 1, n / 8, 1 }, .{ 32, 2, 1 }),
            .verify => |v| {
                const i: usize = if (v == 2) 0 else if (v == 4) 1 else 2;
                const outputs: usize = if (v == 8) 4 else 8;
                return dispatch(ws, mm.verify[i], io, &offsets, .{ div(rows, v), n / outputs, 1 }, .{ 32, 2, 1 });
            },
            .mma => return dispatch(ws, mm.mma.?, io, &offsets, .{ n / 32, 1, 1 }, .{ 32, 8, 1 }),
            .wide => |v| return dispatch(ws, mm.wide[v - 2], io, &offsets, .{ div(rows, v), n / 8, 1 }, .{ 32, 2, 1 }),
            .matrix => |s| {
                const tile: usize = if (s.native) 64 else 32;
                const grid: Grid = .{ n / tile, div(rows, tile), s.parts };
                const group: Grid = if (s.native) .{ 128, 1, 1 } else .{ 32, 2, 2 };
                if (s.parts == 1) return dispatch(ws, mm.matrix, io, &offsets, grid, group);
                const stride = rows * n;
                buffers[4] = try ws.scratch(s.parts * stride * 4);
                buffers[8] = try val(ws, k / s.parts);
                buffers[9] = try val(ws, stride);
                try dispatch(ws, if (s.native) mm.split else mm.portable_split, &buffers, &offsets, grid, group);
                ws.barrier();
                try ws.cmd.dispatch1D(self.accum, &.{ buffers[4], out, try val(ws, s.parts), buffers[9], buffers[6] }, stride);
            },
        }
    }

    pub fn norm(self: *const Kernels, ws: *W, x: B, weight: B, y: B, mode: u32, rows: usize) !void {
        try ws.cmd.dispatch1DWithThreadgroup(self.get(.norm), &.{ x, weight, y, try ws.u32buf(mode) }, rows * 1024, 1024);
    }

    pub fn mlp(self: *const Kernels, ws: *W, l: @import("weights.zig").MLP, input: B, output: B, gate_up: B, act: B, rows: usize, path: Path) !void {
        try self.linear(ws, l.gate_up, input, rows, gate_up, path);
        ws.barrier();
        try ws.cmd.dispatch1D(self.get(.swiglu), &.{ gate_up, act }, rows * c.mlp);
        ws.barrier();
        try self.linear(ws, l.down, act, rows, output, path);
    }

    pub fn multiAttention(self: *const Kernels, ws: *W, q: B, kv: KV, out: B, rows: usize, prev: usize, kind: AttentionKind) !void {
        const keys = rows + prev;
        const split = tailKind(rows, prev, kind);
        if (split == .unfused) return self.tailAttention(ws, q, kv, out, rows, keys);
        const bq: usize = if (split == .split) 16 else if (self.native) 64 else 32;
        const bk = if (split == .split) 32 else bq / 2;
        const stride: i64 = if (kind == .draft) c.draft_kv else c.kv;
        const strides = [3]i64{ @as(i64, @intCast(keys)) * stride, c.h, stride };
        const alignment: usize = 2 * @as(usize, @intFromBool(rows % bq == 0)) + @intFromBool(keys % bk == 0);
        const params = AttnParams{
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
            const blocks = div(nk, span);
            const count = c.nq * rows * blocks;
            const partials = try ws.scratch(count * c.h * 4);
            const sums = try ws.scratch(count * 4);
            const peaks = try ws.scratch(count * 4);
            try dispatch(ws, self.split_attention, &.{ q, kv.keys, kv.values, partials, sums, peaks, try ws.valueBuf(AttnParams, params), try val(ws, span) }, &.{ 0, kv.k, kv.v }, .{ blocks * groups, c.nk, 1 }, .{ 32, if (self.native) 1 else 8, 1 });
            ws.barrier();
            return dispatch(ws, self.get(.split_reduce), &.{ partials, sums, peaks, out, try val(ws, blocks) }, &.{}, .{ rows, c.nq, 1 }, .{ 32, 1, 1 });
        }
        const p = self.attn[@intFromEnum(kind)][alignment];
        try dispatch(ws, p, &.{ q, kv.keys, kv.values, out, try ws.valueBuf(AttnParams, params) }, &.{ 0, kv.k, kv.v }, .{ div(rows, bq), c.nq, 1 }, .{ 32, 4, 1 });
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

    pub fn vectorAttention(self: *const Kernels, ws: *W, q: B, kv: KV, out: B, v: Vector, partials: B, stats: B) !void {
        const offset = v.start * c.q * 2;
        if (v.blocks == 0) return dispatch(ws, self.get(.sdpa_short), &.{ q, kv.keys, kv.values, out, v.params }, &.{ offset, kv.k, kv.v, offset }, .{ c.nq, v.rows, 1 }, .{ 1024, 1, 1 });
        const po = v.first_block * c.q * 2;
        const so = v.first_block * c.nq * 8;
        std.debug.assert(partials.length >= po + v.rows * c.q * v.blocks * 2 and stats.length >= so + v.rows * c.nq * v.blocks * 8);
        const first = self.get(if (v.gqa) .sdpa_gqa else .sdpa_partial);
        try dispatch(ws, first, &.{ q, kv.keys, kv.values, partials, stats, v.params }, &.{ offset, kv.k, kv.v, po, so }, .{ c.nk, v.rows, v.blocks }, .{ 32, 16, 1 });
        ws.barrier();
        try dispatch(ws, self.get(.sdpa_reduce), &.{ partials, stats, out, v.params }, &.{ po, so, offset }, .{ c.nq * v.rows, 1, 1 }, .{ 1024, 1, 1 });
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
const TailKind = enum { fused, unfused, split };

fn tailKind(rows: usize, prev: usize, kind: AttentionKind) TailKind {
    if (kind == .draft or rows > 8) return .fused;
    std.debug.assert(rows >= 3);
    return if (kind == .full and prev + rows >= 128) .split else .unfused;
}

test "Glimmer prefill tail distinguishes masked windows from full KV and proposal rows" {
    for (3..9) |n| {
        try std.testing.expectEqual(.unfused, tailKind(n, 0, .full));
        try std.testing.expectEqual(.unfused, tailKind(n, c.window - 1, .sliding));
        try std.testing.expectEqual(.split, tailKind(n, c.chunk, .full));
        try std.testing.expectEqual(.fused, tailKind(n, c.chunk, .draft));
    }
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
};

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
    if (path == .verify) return .{ .verify = if (rows <= 2) 2 else if (rows <= 4) 4 else 8 };
    const width = if (path == .prefill and (n == 2 * c.q or n == 2 * c.kv or n == 2 * c.mlp)) n / 2 else n;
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
    try std.testing.expectEqual(2, route(true, .prefill, 2048, 2 * c.kv, c.dim, .q8).matrix.parts);
    try std.testing.expectEqual(1, route(true, .prefill, 2048, 2 * c.q, c.dim, .q8).matrix.parts);
    try std.testing.expectEqual(4, route(true, .prefill, 31, 2 * c.q, c.dim, .q8).matrix.parts);
    try std.testing.expectEqual(8, route(true, .verify, 13, 2 * c.q, c.dim, .q8).verify);
}
