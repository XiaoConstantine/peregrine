//! Glimmer's five-layer DFlash2 proposal model. Each round runs the
//! assistant, selector and target in one submission. Proposal KV is
//! ephemeral. Only hidden states from accepted target positions extend
//! the assistant context.
const std = @import("std");
const m = @import("../../runtime/metal.zig");
const c = @import("config.zig");
const gpu = @import("kernels.zig");
const model = @import("model.zig");
const State = model.State;
const Position = model.Position;
const B = m.Buffer;
const W = m.Workspace;
const P = m.Pipeline;

const keep = c.window - 1;
const capacity = c.draft_slots;
const row_bytes = 2 * c.draft_kv;
const stride = row_bytes * capacity;
const planes = 2 * c.taps.len;

pub const Context = struct {
    epoch: usize = 0,
    length: usize = 0,
    cursor: usize = 0,

    fn plan(self: Context, epoch: usize, pos: Position) Plan {
        // The first projection consumes only the last window, even if a
        // million-token prompt preceded it. A re-probe after a long scalar
        // interval can discard the entire previous window in the same way.
        const reset = epoch != self.epoch or pos.length < self.length or pos.length - self.length >= keep;
        const add = if (reset) @min(keep, pos.length) else pos.length - self.length;
        const move = !reset and self.cursor >= 2 * c.window;
        const base = if (reset) 0 else if (move) keep else self.cursor;
        return .{
            .count = add,
            .start = pos.length - add,
            .from = pos.cursor - add,
            .write = base,
            .copy = if (move) self.cursor - keep else null,
            .next = .{ .epoch = epoch, .cursor = base + add, .length = pos.length },
        };
    }
};
const Plan = struct {
    count: usize,
    start: usize,
    from: usize,
    write: usize,
    copy: ?usize,
    next: Context,
};

const Pipelines = struct {
    conv: P,
    query: P,
    kv: P,
    first: P,
    other: P,
    select: P,
    options: P,
    paths: P,
    fn init(target: *model.Model) !Pipelines {
        var p: Pipelines = undefined;
        inline for (std.meta.fields(Pipelines), .{ "glimmer_draft_conv", "glimmer_draft_query", "glimmer_draft_kv", "glimmer_df_first", "glimmer_df_other", "glimmer_draft_select", "glimmer_options", "glimmer_paths" }) |field, name| {
            @field(p, field.name) = try target.kernels.add(&target.device, target.lib, name);
        }
        return p;
    }
};

pub const Draft = struct {
    p: Pipelines,
    context: Context = .{},
    kv: B,
    ids: B,
    depth: B,

    pub fn init(target: *model.Model) !Draft {
        if (target.draft == null) return error.MissingDraft;
        return allocate(try Pipelines.init(target), target);
    }

    /// A second stream needs private KV and proposal IDs. Pipelines and
    /// parameters are immutable throughout the lifetime of the model.
    pub fn cloneEmpty(self: *const Draft, target: *model.Model) !Draft {
        return allocate(self.p, target);
    }

    fn allocate(p: Pipelines, target: *model.Model) !Draft {
        var kv = try target.device.createPrivateBuffer(stride * planes);
        errdefer kv.destroy();
        const width: usize = if (target.long_copy) c.wide_rows else c.proposals;
        var ids = try target.device.createSharedBuffer(width * 4);
        errdefer ids.destroy();
        return .{ .p = p, .kv = kv, .ids = ids, .depth = try target.device.createSharedBuffer(width * 4) };
    }

    pub fn deinit(self: *Draft) void {
        self.ids.destroy();
        self.depth.destroy();
        self.kv.destroy();
        self.* = undefined;
    }

    fn layer(self: *const Draft, i: usize) gpu.KV {
        return .{ .keys = self.kv, .values = self.kv, .k = 2 * i * stride, .v = (2 * i + 1) * stride };
    }

    fn writeKV(self: *const Draft, ws: *W, kv: gpu.KV, proj: B, norm: B, position: usize, start: usize, rows: usize) !void {
        try gpu.dispatch(ws, self.p.kv, &.{ proj, norm, kv.keys, kv.values, try gpu.val(ws, position) }, &.{ start * 2 * row_bytes, 0, kv.k, kv.v }, .{ rows * 8, 1, 1 }, .{ 32, 1, 1 });
    }

    fn extend(self: *const Draft, t: *const model.Model, ws: *W, features: B, plan: Plan) !void {
        const d = &t.draft.?;
        const k = &t.kernels;
        const rows = plan.count;
        const mark = ws.scratchMark();
        defer ws.resetReusableScratchTo(mark);
        if (plan.copy) |start| try k.copy(ws, self.kv, self.kv, start * row_bytes, 0, keep * row_bytes, stride, stride, planes);
        if (rows != 0) {
            const context = try ws.scratch(rows * c.dim * 2);
            try k.linearAt(ws, d.fc, features, plan.from, rows, context, .draft);
            ws.barrier();
            try k.norm(ws, context, d.hidden_norm, context, 2, rows);
            ws.barrier();
            const kv = try ws.scratch(rows * c.draft_kv * 2 * 2);
            const level = ws.scratchMark();
            for (&d.layers, 0..) |*l, i| {
                try k.linear(ws, l.kv, context, rows, kv, .draft);
                ws.barrier();
                try self.writeKV(ws, self.layer(i).skip(plan.write, c.draft_kv), kv, l.knorm, plan.start, 0, rows);
                ws.barrier();
                ws.resetReusableScratchTo(level);
            }
        }
        ws.barrier();
    }

    pub const Segment = struct {
        draft: *const Draft,
        features: B,
        extension: Plan,
        context_start: ?usize = null,
        rows: usize,
        tree: bool,
        // Extra siblings share the same positions and proposal logits.
        // Only the target and the path selector use the larger width.
        tree_rows: usize = 0,
        start: usize = 0,
        score_start: usize = 0,
    };

    // Layout of the *previous* accepted rows. A new request can have a
    // whole window to catch up. Keep those and rare rollover copies on
    // their own path, even while the other streams stay packed.
    fn contextLayout(segments: []Segment, limit: usize) usize {
        var n: usize = 0;
        var rows: usize = 0;
        for (segments) |*seg| {
            const p = seg.extension;
            seg.context_start = null;
            if (p.count == 0 or p.copy != null or p.count > limit - rows) continue;
            seg.context_start = rows;
            rows += p.count;
            n += 1;
        }
        if (n >= 2) return rows;
        for (segments) |*seg| seg.context_start = null;
        return 0;
    }

    // The context FC reads five full-width target taps. Project them
    // together once, then scatter the five layers' K/V to private caches
    // using each stream's absolute positions and ring cursor. The target
    // never reads these buffers. A different assistant route can change
    // proposals but does not consume a random draw.
    fn extendBatch(t: *const model.Model, ws: *W, segments: []Segment) !void {
        const rows = contextLayout(segments, if (t.kernels.wide != null) c.wide_rows else c.proposals);
        for (segments) |seg| {
            if (seg.context_start == null) try seg.draft.extend(t, ws, seg.features, seg.extension);
        }
        if (rows == 0) return;
        const d = &t.draft.?;
        const k = &t.kernels;
        const mark = ws.scratchMark();
        defer ws.resetReusableScratchTo(mark);
        const bytes = @import("state.zig").feature_bytes;
        const features = try ws.scratch(rows * bytes);
        for (segments) |seg| {
            const start = seg.context_start orelse continue;
            const p = seg.extension;
            try k.copy(ws, seg.features, features, p.from * bytes, start * bytes, p.count * bytes, 0, 0, 1);
        }
        ws.barrier();
        const context = try ws.scratch(rows * c.dim * 2);
        try k.linear(ws, d.fc, features, rows, context, .draft);
        ws.barrier();
        try k.norm(ws, context, d.hidden_norm, context, 2, rows);
        ws.barrier();
        var kv: [c.taps.len]B = undefined;
        for (&d.layers, &kv) |*l, *buf| {
            buf.* = try ws.scratch(rows * 2 * row_bytes);
            try k.linear(ws, l.kv, context, rows, buf.*, .draft);
        }
        ws.barrier();
        for (segments) |seg| {
            const start = seg.context_start orelse continue;
            const p = seg.extension;
            for (&d.layers, kv, 0..) |*l, buf, i| {
                const target = seg.draft.layer(i).skip(p.write, c.draft_kv);
                try seg.draft.writeKV(ws, target, buf, l.knorm, p.start, start, p.count);
            }
        }
        ws.barrier();
    }

    // Inputs include each anchor. The packed output omits every anchor,
    // so a projection row has a different index from its candidate row.
    fn layout(segments: []Segment) usize {
        var rows: usize = 0;
        for (segments, 0..) |*s, i| {
            std.debug.assert(s.rows >= 2 and s.rows <= c.proposals and rows + s.rows <= c.wide_rows);
            s.start = rows;
            s.score_start = rows - i;
            rows += s.rows;
        }
        return rows;
    }

    // Dynamic convolution reads row i-1. Restart the shader's row index
    // for every segment so an anchor never reads the previous stream.
    fn convolve(ws: *W, segments: []const Segment, src: B, base: B, delta: B, dst: B, post: B) !void {
        for (segments) |seg| {
            const off = seg.start * c.dim * 2;
            try ws.cmd.dispatch1DWithBindings(seg.draft.p.conv, &.{
                .{ .buffer = src, .offset = off },
                .{ .buffer = base },
                .{ .buffer = delta, .offset = seg.start * c.conv_dim * 2 },
                .{ .buffer = dst, .offset = off },
                .{ .buffer = post },
            }, seg.rows * c.dim);
        }
    }

    // Share the five layers' projections, MLPs and vocabulary read.
    // All positional or sequence-dependent work sees only its own rows.
    pub fn project(t: *model.Model, ws: *W, segments: []Segment) !void {
        std.debug.assert(segments.len > 0);
        try extendBatch(t, ws, segments);
        const rows = layout(segments);
        const pipelines = segments[0].draft.p;
        const d = &t.draft.?;
        const k = &t.kernels;
        const mark = ws.scratchMark();
        defer ws.resetReusableScratchTo(mark);
        const x = try ws.scratch(rows * c.dim * 2);
        const norm = try ws.scratch(rows * c.dim * 2);
        const prepared = try ws.scratch(rows * c.dim * 2);
        const branch = try ws.scratch(rows * c.dim * 2);
        const delta = try ws.scratch(rows * c.conv_dim * 2);
        const q = try ws.scratch(rows * c.q * 2);
        const kv = try ws.scratch(rows * 2 * c.draft_kv * 2);
        const attn = try ws.scratch(rows * c.q * 2);
        const gu = try ws.scratch(rows * 2 * c.mlp * 2);
        const act = try ws.scratch(rows * c.mlp * 2);
        const pre = try ws.u32buf(0);
        const post = try ws.u32buf(1);
        // No target embedding norm or target output scale is applied here.
        for (segments) |seg| try t.embedAt(ws, seg.draft.ids, x, seg.start, seg.rows);
        ws.barrier();
        const level = ws.scratchMark();
        for (&d.layers, 0..) |*l, i| {
            try k.norm(ws, x, l.pre, norm, 2, rows);
            ws.barrier();
            try k.linear(ws, l.attn_conv.proj, norm, rows, delta, .draft);
            ws.barrier();
            try convolve(ws, segments, norm, l.attn_conv.base, delta, prepared, pre);
            ws.barrier();
            try k.linear(ws, l.q, prepared, rows, q, .draft);
            try k.linear(ws, l.kv, prepared, rows, kv, .draft);
            ws.barrier();
            for (segments) |seg| {
                const context = seg.extension.next;
                const write = seg.draft.layer(i).skip(context.cursor, c.draft_kv);
                try gpu.dispatch(ws, seg.draft.p.query, &.{ q, l.qnorm, try gpu.val(ws, context.length) }, &.{seg.start * c.q * 2}, .{ seg.rows * c.nq, 1, 1 }, .{ 32, 1, 1 });
                try seg.draft.writeKV(ws, write, kv, l.knorm, context.length, seg.start, seg.rows);
            }
            ws.barrier();
            var reductions: gpu.AttentionBatch = .{};
            for (segments) |seg| {
                const previous = @min(keep, seg.extension.next.length);
                const read = seg.draft.layer(i).skip(seg.extension.next.cursor - previous, c.draft_kv);
                try k.multiAttentionAt(ws, q, read, attn, seg.start, seg.rows, previous, .draft, &reductions);
            }
            try reductions.finish(k, ws, attn);
            ws.barrier();
            try k.linear(ws, l.out, attn, rows, branch, .draft);
            ws.barrier();
            try convolve(ws, segments, branch, l.attn_conv.base, delta, x, post);
            ws.barrier();
            try k.norm(ws, x, l.post, norm, 2, rows);
            ws.barrier();
            try k.linear(ws, l.mlp_conv.proj, norm, rows, delta, .draft);
            ws.barrier();
            try convolve(ws, segments, norm, l.mlp_conv.base, delta, prepared, pre);
            ws.barrier();
            try k.mlp(ws, l.mlp, prepared, branch, gu, act, rows, .draft);
            ws.barrier();
            try convolve(ws, segments, branch, l.mlp_conv.base, delta, x, post);
            ws.barrier();
            ws.resetReusableScratchTo(level);
        }
        const count = rows - segments.len;
        for (segments) |seg| {
            const off = [_]usize{ (seg.start + 1) * c.dim * 2, 0, seg.score_start * c.dim * 2 };
            try gpu.dispatch(ws, k.get(.norm), &.{ x, d.norm, norm, try ws.u32buf(2) }, &off, .{ seg.rows - 1, 1, 1 }, .{ 1024, 1, 1 });
        }
        ws.barrier();
        const proj = try ws.scratch(count * c.rank * 2);
        var scores = try ws.scratch(count * c.vocab * 2);
        try k.linear(ws, d.projection, norm, count, proj, .draft);
        try k.linear(ws, t.target.head, norm, count, scores, .draft);
        ws.barrier();
        // Reuse Peregrine's generic top-16 reduction over 256 columns.
        var size: usize = c.vocab;
        while (size > 16) {
            const tiles = gpu.div(size, 256);
            const dest = try ws.scratch(count * tiles * 16 * 8);
            try gpu.dispatch(ws, if (size == c.vocab) pipelines.first else pipelines.other, &.{ scores, dest, try gpu.val(ws, size) }, &.{}, .{ tiles, count, 1 }, .{ 32, 1, 1 });
            ws.barrier();
            scores = dest;
            size = tiles * 16;
        }
        try choose(ws, segments, scores, proj, d.pred, d.succ);
    }

    fn choose(ws: *W, segments: []const Segment, scores: B, proj: B, pred: B, succ: B) !void {
        // Candidate scores and options are disjoint across segments.
        // Fence once before choosing paths, even for eight short trees.
        const Pending = struct { draft: *const Draft, options: B, n: B, offset: usize };
        var paths: [c.max_streams]Pending = undefined;
        var used: usize = 0;
        for (segments) |seg| {
            const part = seg.rows - 1;
            const n = try gpu.val(ws, @max(seg.rows, seg.tree_rows) - 1);
            const draft = seg.draft;
            // Each score row now contains 16 (f32, u32) candidates.
            const off = [_]usize{ seg.score_start * 16 * 8, seg.score_start * c.rank * 2 };
            if (seg.tree) {
                const options = try ws.scratch(part * 16 * 4 * 8);
                try gpu.dispatch(ws, draft.p.options, &.{ scores, proj, pred, succ, draft.ids, options }, &off, .{ 16 * part, 1, 1 }, .{ 512, 1, 1 });
                paths[used] = .{ .draft = draft, .options = options, .n = n, .offset = off[0] };
                used += 1;
            } else {
                try gpu.dispatch(ws, draft.p.select, &.{ scores, proj, pred, succ, draft.ids, n }, &off, .{ 1, 1, 1 }, .{ 512, 1, 1 });
            }
        }
        if (used != 0) {
            ws.barrier();
            for (paths[0..used]) |p| {
                const draft = p.draft;
                try gpu.dispatch(ws, draft.p.paths, &.{ scores, p.options, draft.ids, p.n, draft.depth }, &.{p.offset}, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            }
        }
        ws.barrier();
    }

    // Save the accepted context range for the subsequent grouped
    // projection. Each stream still supplies its own anchor and masks.
    // The caller commits the returned context after the GPU completes.
    pub fn stage(self: *Draft, s: *State, pos: Position, anchor: u32, rows: usize, tree: bool) Segment {
        std.debug.assert(rows >= 2 and (rows <= c.proposals or (tree and rows <= c.wide_rows)));
        std.debug.assert(rows * 4 <= self.ids.length and rows * 4 <= self.depth.length);
        const inputs = @min(rows, c.proposals);
        const ids = self.ids.slice(u32)[0..inputs];
        ids[0] = anchor;
        @memset(ids[1..], @import("format.zig").mask);
        const plan = self.context.plan(s.epoch, pos);
        return .{ .draft = self, .features = s.features.?, .extension = plan, .rows = inputs, .tree = tree, .tree_rows = if (tree) rows else 0 };
    }

    pub fn encode(self: *Draft, t: *model.Model, s: *State, ws: *W, pos: Position, anchor: u32, rows: usize, tree: bool) !Context {
        var segments = [_]Segment{self.stage(s, pos, anchor, rows, tree)};
        try project(t, ws, &segments);
        return segments[0].extension.next;
    }
};

test "Glimmer draft cache projects only accepted target positions and discards stale windows" {
    var p = Position{ .length = 110000, .cursor = 4095 };
    var d: Context = .{};
    const first = d.plan(1, p);
    try std.testing.expectEqual(keep, first.count);
    try std.testing.expectEqual(p.length - keep, first.start);
    d = first.next;
    for (0..6000) |i| {
        const n = i % c.proposals + 1;
        p = p.compacted().advanced(n, .verify);
        const next = d.plan(1, p.compacted());
        try std.testing.expectEqual(n, next.count);
        try std.testing.expectEqual(d.length, next.start);
        try std.testing.expect(next.next.cursor >= keep and next.next.cursor + c.proposals <= capacity);
        if (next.copy) |from| try std.testing.expect(from >= keep);
        d = next.next;
    }
    try std.testing.expectEqual(keep, d.plan(2, p).count);
    try std.testing.expectEqual(keep, d.plan(1, .{ .length = p.length + 4096, .cursor = 2112 }).count);
}

test "Glimmer packed drafts have separate anchors and contiguous mask scores" {
    const shapes = [_][]const usize{
        &.{16},
        &.{ 8, 8 },
        &.{ 16, 16 },
        &.{ 4, 4, 4, 4, 4, 4, 4, 4 },
        &.{ 8, 8, 2, 3, 5, 2, 2, 2 },
        &.{ 3, 12 },
        &.{ 2, 7, 5, 2 },
        &.{ 2, 2, 2, 2, 2, 2, 2, 2 },
    };
    for (shapes) |shape| {
        var segments: [c.max_streams]Draft.Segment = undefined;
        const items = segments[0..shape.len];
        for (shape, items) |n, *seg| {
            seg.* = .{ .draft = undefined, .features = undefined, .extension = undefined, .rows = n, .tree = n >= 6 };
        }
        const rows = Draft.layout(items);
        var inputs: usize = 0;
        var masks: usize = 0;
        for (items) |seg| {
            try std.testing.expectEqual(inputs, seg.start);
            try std.testing.expectEqual(masks, seg.score_start);
            for (1..seg.rows) |j| {
                try std.testing.expect(seg.start + j < rows);
                try std.testing.expectEqual(masks, seg.score_start + j - 1);
                masks += 1;
            }
            inputs += seg.rows;
        }
        try std.testing.expectEqual(rows, inputs);
        try std.testing.expectEqual(rows - items.len, masks);
    }
}

test "packed Glimmer context uses committed counts, not new widths, and excludes rollover copies" {
    var segments: [c.max_streams]Draft.Segment = undefined;
    for (&segments, [_]usize{ keep, 2, 0, 3, 1, 13, 5, 8 }, 0..) |*s, n, i| {
        const p = Position{ .length = 32768 + i, .cursor = 3000 + i };
        const previous = Context{ .cursor = if (i == 3) 2 * c.window else 2500, .length = p.length - n };
        s.* = .{ .features = undefined, .draft = undefined, .extension = previous.plan(0, p), .rows = 2, .tree = false };
    }
    const inputs = [_]?usize{ null, 0, null, null, 2, 3, null, null };
    try std.testing.expectEqual(c.proposals, Draft.contextLayout(&segments, c.proposals));
    for (segments, inputs, 0..) |s, at, i| {
        try std.testing.expectEqual(at, s.context_start);
        try std.testing.expectEqual(32768 + i, s.extension.start + s.extension.count);
        try std.testing.expectEqual(3000 + i, s.extension.from + s.extension.count);
        try std.testing.expectEqual(s.extension.write + s.extension.count, s.extension.next.cursor);
    }
    try std.testing.expect(segments[3].extension.copy != null);
    try std.testing.expectEqual(29, Draft.contextLayout(&segments, c.wide_rows));
    const wide = [_]?usize{ null, 0, null, null, 2, 3, 16, 21 };
    for (segments, wide) |seg, at| try std.testing.expectEqual(at, seg.context_start);
    try std.testing.expectEqual(0, Draft.contextLayout(segments[0..4], c.proposals));
    for (segments[0..4]) |s| try std.testing.expect(s.context_start == null);
    try std.testing.expectEqual(13, Draft.contextLayout(segments[6..], c.proposals));
    try std.testing.expectEqual(0, segments[6].context_start.?);
    try std.testing.expectEqual(5, segments[7].context_start.?);
}

test "packed Glimmer proposals let short uncertain paths fork without crossing into other streams" {
    var dev = m.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.destroy();
    if (!@import("../qwen4/gpu.zig").Family.of(&dev).nax()) return error.SkipZigTest;
    var queue = try dev.createQueue();
    defer queue.destroy();
    var lib = try dev.loadDefaultLibrary();
    defer lib.destroy();
    var p: Pipelines = undefined;
    p.options = try dev.createPipeline(lib, "glimmer_options");
    defer p.options.destroy();
    p.paths = try dev.createPipeline(lib, "glimmer_paths");
    defer p.paths.destroy();
    p.select = try dev.createPipeline(lib, "glimmer_draft_select");
    defer p.select.destroy();

    // Zero transition weights. Equal scores produce siblings, and a
    // clear maximum on each row produces a chain. Ties prefer index 15.
    const Candidate = extern struct { score: f32, id: u32 };
    const lengths = [_]usize{ 4, 2, 5, 6 };
    const count = c.proposals - 1;
    var zero = try dev.createSharedBuffer(count * 16 * c.rank * 2);
    defer zero.destroy();
    @memset(zero.slice(u8), 0);
    var scores = try dev.createSharedBuffer(count * 16 * @sizeOf(Candidate));
    defer scores.destroy();
    for (scores.slice(Candidate), 0..) |*v, i| {
        const confident = i / 16 >= 4 and i / 16 < 8;
        v.* = .{ .score = if (confident and i % 16 == 15) 80 else 0, .id = @intCast(i) };
    }

    var ds: [lengths.len]Draft = undefined;
    var segments: [ds.len]Draft.Segment = undefined;
    var initialized: usize = 0;
    defer for (ds[0..initialized]) |*d| {
        d.ids.destroy();
        d.depth.destroy();
    };
    for (&ds, &segments, lengths, 0..) |*d, *seg, n, i| {
        d.p = p;
        d.ids = try dev.createSharedBuffer(c.proposals * 4);
        errdefer d.ids.destroy();
        d.depth = try dev.createSharedBuffer(c.proposals * 4);
        initialized += 1;
        @memset(d.ids.slice(u32), 999);
        @memset(d.depth.slice(u32), 999);
        d.ids.slice(u32)[0] = @intCast(i);
        seg.* = .{ .draft = d, .tree = n > 2, .rows = n, .extension = undefined, .features = undefined };
    }
    try std.testing.expectEqual(4 + 2 + 5 + 6, Draft.layout(&segments));
    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
    {
        errdefer ws.abort();
        try Draft.choose(&ws, &segments, scores, zero, zero, zero);
    }
    try ws.commitAndWait();
    const ids = [_][]const u32{ &.{ 0, 15, 14, 13 }, &.{ 1, 63 }, &.{ 2, 79, 95, 111, 127 }, &.{ 3, 143, 159, 175, 142, 141 } };
    const depth = [_][]const u32{ &.{ 0, 1, 1, 1 }, &.{ 999, 999 }, &.{ 0, 1, 2, 3, 4 }, &.{ 0, 1, 2, 3, 1, 1 } };
    for (&ds, ids, depth) |*d, want, mask| {
        try std.testing.expectEqualSlices(u32, want, d.ids.slice(u32)[0..want.len]);
        try std.testing.expectEqualSlices(u32, mask, d.depth.slice(u32)[0..mask.len]);
        try std.testing.expectEqual(999, d.ids.slice(u32)[want.len]);
    }

    // Force a long main path and give the verifier more slots than
    // there are prediction levels. Only the first 15 levels exist.
    var ids32 = try dev.createSharedBuffer((c.wide_rows + 1) * 4);
    defer ids32.destroy();
    var depth32 = try dev.createSharedBuffer((c.wide_rows + 1) * 4);
    defer depth32.destroy();
    var wide = Draft{ .ids = ids32, .depth = depth32, .p = p, .kv = undefined };
    for (scores.slice(Candidate), 0..) |*v, i| v.score = if (i % 16 == 15) 80 else 0;
    for ([_]usize{ 17, 24, c.wide_rows }) |n| {
        @memset(ids32.slice(u32), 999);
        @memset(depth32.slice(u32), 999);
        ids32.slice(u32)[0] = 1;
        var single = [_]Draft.Segment{.{ .draft = &wide, .tree = true, .rows = c.proposals, .tree_rows = n, .extension = undefined, .features = undefined }};
        var cmd = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
        {
            errdefer cmd.abort();
            try Draft.choose(&cmd, &single, scores, zero, zero, zero);
        }
        try cmd.commitAndWait();
        for (1..n) |i| {
            const d = depth32.slice(u32)[i] & 255;
            try std.testing.expect(d > 0 and d < c.proposals);
            try std.testing.expectEqual(d - 1, ids32.slice(u32)[i] / 16);
            if (i < c.proposals) try std.testing.expectEqual(i, d);
        }
        try std.testing.expectEqual(999, ids32.slice(u32)[n]);
        try std.testing.expectEqual(999, depth32.slice(u32)[n]);
    }
}
