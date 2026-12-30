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

// Optional single-tree benchmark. These kernels are compiled into the
// library but no extra pipelines are created by an ordinary server.
pub const Shortlist = enum {
    standard,
    packed16,
    packed32,

    fn count(self: Shortlist) usize {
        return if (self == .packed32) 32 else 16;
    }
};

const Rank = struct {
    mode: Shortlist,
    first: P,
    other: P,
    options: P,
    paths: P,

    fn load(t: *model.Model, comptime mode: Shortlist, original: Pipelines) !Rank {
        const prefix = if (mode == .packed32) "glimmer_rank32_" else "glimmer_rank16_";
        return .{
            .mode = mode,
            .first = try t.kernels.add(&t.device, t.lib, prefix ++ "first"),
            .other = try t.kernels.add(&t.device, t.lib, prefix ++ "other"),
            .options = if (mode == .packed32) try t.kernels.add(&t.device, t.lib, "glimmer_options32") else original.options,
            .paths = if (mode == .packed32) try t.kernels.add(&t.device, t.lib, "glimmer_paths32") else original.paths,
        };
    }
};

pub const Draft = struct {
    p: Pipelines,
    rank: ?Rank = null,
    context: Context = .{},
    kv: B,
    ids: B,
    depth: B,

    pub fn init(target: *model.Model) !Draft {
        if (target.draft == null) return error.MissingDraft;
        return allocate(try Pipelines.init(target), target);
    }

    pub fn setShortlist(self: *Draft, t: *model.Model, mode: Shortlist) !void {
        self.rank = switch (mode) {
            .standard => null,
            inline else => |mde| try Rank.load(t, mde, self.p),
        };
    }

    pub fn shortlist(self: *const Draft) Shortlist {
        return if (self.rank) |r| r.mode else .standard;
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
        // The extra rank bits are temporary and removed before verification.
        priority: bool = false,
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
            std.debug.assert(s.rows >= 2 and rows + s.rows <= c.wide_rows);
            std.debug.assert(s.rows <= c.proposals or (s.tree and segments.len == 1));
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
        try t.endPhase(ws, .draft_extend);
        const rows = layout(segments);
        // A second proposal block or a linear forecast still needs the
        // reference 16-wide layout. Never reinterpret its candidate arrays.
        const primary = segments[0].draft;
        const rank = if (segments.len == 1 and segments[0].tree) primary.rank else null;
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
            try t.endPhase(ws, .draft_attention);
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
            try t.endPhase(ws, .draft_mlp);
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
        try t.endPhase(ws, .draft_head);
        ws.barrier();
        const width = if (rank) |r| r.mode.count() else 16;
        scores = try reduce(ws, scores, count, c.vocab, width, if (rank) |r| r.first else primary.p.first, if (rank) |r| r.other else primary.p.other);
        try choose(ws, segments, scores, proj, d.pred, d.succ, rank);
        try t.endPhase(ws, .draft_select);
    }

    fn reduce(ws: *W, logits: B, rows: usize, cols: usize, width: usize, first: P, other: P) !B {
        std.debug.assert(cols > width and (width == 16 or width == 32));
        var scores = logits;
        var size = cols;
        while (size > width) {
            const tiles = gpu.div(size, 256);
            const dest = try ws.scratch(rows * tiles * width * 8);
            try gpu.dispatch(ws, if (size == cols) first else other, &.{ scores, dest, try gpu.val(ws, size) }, &.{}, .{ tiles, rows, 1 }, .{ 32, 1, 1 });
            ws.barrier();
            scores = dest;
            size = tiles * width;
        }
        return scores;
    }

    fn choose(ws: *W, segments: []const Segment, scores: B, proj: B, pred: B, succ: B, rank: ?Rank) !void {
        const width = if (rank) |r| r.mode.count() else 16;
        // Candidate scores and options are disjoint across segments.
        // Fence once before choosing paths, even for eight short trees.
        const Pending = struct { draft: *const Draft, options: B, n: B, offset: usize };
        var paths: [c.max_streams]Pending = undefined;
        var used: usize = 0;
        for (segments) |seg| {
            const part = seg.rows - 1;
            const plan = if (seg.tree)
                (@max(seg.rows, seg.tree_rows) - 1) | (@as(usize, @intFromBool(seg.priority)) << 8) | (part << 16)
            else
                part;
            const n = try gpu.val(ws, plan);
            const draft = seg.draft;
            const off = [_]usize{ seg.score_start * width * 8, seg.score_start * c.rank * 2 };
            if (seg.tree) {
                const options = try ws.scratch(part * width * 4 * 8);
                try gpu.dispatch(ws, if (rank) |r| r.options else draft.p.options, &.{ scores, proj, pred, succ, draft.ids, options }, &off, .{ width * part, 1, 1 }, .{ 512, 1, 1 });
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
                try gpu.dispatch(ws, if (rank) |r| r.paths else draft.p.paths, &.{ scores, p.options, draft.ids, p.n, draft.depth }, &.{p.offset}, .{ 1, 1, 1 }, .{ 32, 1, 1 });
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
        return self.forecast(t, s, ws, pos, anchor, rows, tree, c.proposals);
    }

    fn forecastSize(cursor: usize, rows: usize, horizon: usize) !usize {
        const inputs = @min(horizon, rows, capacity -| cursor);
        if (inputs < c.proposals or inputs > c.wide_rows) return error.InvalidBlock;
        return inputs;
    }

    // The checkpoint was trained on a 16-row block. The direct benchmark
    // can extrapolate its parallel masks without changing any target math.
    // The last physical window only guarantees space for a normal block.
    pub fn forecast(self: *Draft, t: *model.Model, s: *State, ws: *W, pos: Position, anchor: u32, rows: usize, tree: bool, horizon: usize) !Context {
        var segments = [_]Segment{self.stage(s, pos, anchor, rows, tree)};
        const seg = &segments[0];
        if (tree and horizon > c.proposals and rows > c.proposals) {
            const n = try forecastSize(seg.extension.next.cursor, rows, horizon);
            @memset(self.ids.slice(u32)[seg.rows..n], @import("format.zig").mask);
            seg.rows = n;
        }
        try project(t, ws, &segments);
        return segments[0].extension.next;
    }
};

// Optional single-stream benchmarks. A rejected input or a draft that
// begins to quote the prompt can supply new continuations. These hints
// cannot consume a draw, change a committed ID, or advance the KV cursor.
// Compare https://arxiv.org/abs/2610.26531 with the greedy-only control.
pub const AnchorMode = enum {
    off,
    // Reuse target argmax IDs directly, without a second proposal block.
    jacobi,
    // Search the current prompt along the primary draft path, even when
    // no copy was available before the draft.
    prompt,
    // Condition the same assistant on a discarded prefix of length 1,
    // 2, 4, the furthest stable match (up to 6), or the last usable row.
    next,
    second,
    far,
    stable,
    last,
    // A second bidirectional forecast sharing the confirmed anchor. Keep
    // the ordinary tree intact. Both alternatives have private inputs and KV.
    short_block,
    infill,

    fn secondRows(mode: AnchorMode) usize {
        return if (mode == .short_block) c.proposals / 2 else c.proposals;
    }

    pub fn valid(mode: AnchorMode, cap: u32, min_match: u32) bool {
        const rows = if (mode == .prompt) c.wide_rows else mode.secondRows();
        const key: u32 = if (mode == .prompt) PromptIndex.key else 1;
        return mode != .off and cap > 0 and cap < rows and min_match >= key and min_match < mode.secondRows();
    }

    fn offset(mode: AnchorMode, predictions: []const u32, rejected: []const u32) usize {
        const n = predictions.len;
        if (n == 0) return 0;
        return switch (mode) {
            .off, .prompt, .short_block, .infill => 0,
            .jacobi => @intFromBool(n > 1),
            .next => 1,
            .second => @min(n, 2),
            .far => @min(n, 4),
            .last => n,
            .stable => blk: {
                var r = @min(6, n - 1);
                while (r > 0) : (r -= 1) if (predictions[r - 1] == rejected[r]) break :blk r;
                break :blk 1;
            },
        };
    }
};

// One per request, never part of a target snapshot. Each slot stores the
// position after the last copyable occurrence. A collision can only cost
// a proposal, since glimmer_prompt_link checks all six words before use.
const PromptIndex = struct {
    const key = 6;
    const header = 2 + c.proposals;

    fn words(length: usize) usize {
        std.debug.assert(length <= c.context);
        return header + length + std.math.ceilPowerOfTwoAssert(usize, @max(2, length * 2));
    }

    fn hash(ids: []const u32) u32 {
        std.debug.assert(ids.len == key);
        var h: u32 = 0;
        for (ids) |id| h = (h ^ id) *% 0x01000193;
        return h ^ (h >> 16);
    }

    fn build(data: []u32, prompt: []const u32) void {
        std.debug.assert(data.len == words(prompt.len));
        const slots = data[header + prompt.len ..];
        data[0] = @intCast(prompt.len);
        data[1] = @intCast(slots.len - 1);
        @memset(data[2..header], 0);
        @memcpy(data[header..][0..prompt.len], prompt);
        @memset(slots, 0);
        var end: usize = key;
        while (end + 3 <= prompt.len) : (end += 1)
            slots[hash(prompt[end - key .. end]) & data[1]] = @intCast(end);
    }

    fn shape(data: []u32, suffix: []const u32, rows: usize, cap: u32, min_match: u32) u32 {
        std.debug.assert(suffix.len <= c.proposals and rows <= c.wide_rows);
        @memcpy(data[header - suffix.len .. header], suffix);
        return @as(u32, @intCast(rows | (suffix.len << 8))) | (cap << 16) | (min_match << 24);
    }
};

pub const Reanchor = struct {
    mode: AnchorMode,
    cap: u32,
    overlap: u32,
    kernel: P,
    extra: ?Draft,
    predicted: B,
    result: B,
    offset: usize = 0,
    rejected: usize = 0,
    // Only the verified assistant prefix may be shared between attempts.
    mirror: ?Context = null,
    insert: usize = 0,
    linked: usize = 0,
    attempts: usize = 0,
    hits: usize = 0,
    rows: usize = 0,
    attachments: usize = 0,
    collisions: usize = 0,
    extended: usize = 0,

    pub fn init(t: *model.Model, draft: *Draft, mode: AnchorMode, cap: u32, overlap: u32, prompt: []const u32) !Reanchor {
        if (!mode.valid(cap, overlap) or !t.long_copy or prompt.len > c.context) return error.BadAnchorConfig;
        const extra = mode != .jacobi and mode != .prompt;
        const aux: usize = if (extra) c.draft_bytes + 2 * (c.wide_rows - c.proposals) * 4 else 0;
        const size = if (mode == .prompt) PromptIndex.words(prompt.len) else c.proposals;
        const budget = t.device.recommendedWorkingSet();
        if (budget != 0 and budget -| t.limits.total() < aux + (size + 4) * 4) return error.BadAnchorConfig;
        var predicted = try t.device.createSharedBuffer(size * 4);
        errdefer predicted.destroy();
        if (mode == .prompt) PromptIndex.build(predicted.slice(u32)[0..size], prompt);
        var result = try t.device.createSharedBuffer(4 * 4);
        errdefer result.destroy();
        var kernel = try t.device.createPipeline(t.lib, if (mode == .prompt) "glimmer_prompt_link" else "glimmer_link");
        errdefer kernel.destroy();
        return .{
            .kernel = kernel,
            .predicted = predicted,
            .result = result,
            .extra = if (extra) try draft.cloneEmpty(t) else null,
            .overlap = overlap,
            .cap = cap,
            .mode = mode,
        };
    }

    pub fn deinit(self: *Reanchor) void {
        if (self.extra) |*other| other.deinit();
        self.predicted.destroy();
        self.result.destroy();
        self.kernel.destroy();
        self.* = undefined;
    }

    fn discarded(depth: []const u32, at: usize) usize {
        var end = at;
        while (end < depth.len and end - at < c.proposals - 1 and depth[end] == end) end += 1;
        return end - at;
    }

    pub fn finish(self: *Reanchor, block: anytype, state: *State) void {
        self.offset = 0;
        self.rejected = 0;
        self.linked = 0;
        if (self.mode == .prompt or self.mode == .short_block) return;
        const depth = block.depth orelse return;
        // Compaction and window rotation can overwrite discarded taps.
        // Only contiguous main-path rows carry a usable causal prefix.
        if (state.pending_path != null or state.pos.cursor >= 2 * c.window) return;
        self.rejected = discarded(depth, block.at);
        const pred = self.predicted.slice(u32)[0..self.rejected];
        for (pred, block.at..) |*id, row| id.* = state.greedy(row);
        self.offset = self.mode.offset(pred, block.ids[block.at..]);
    }

    pub fn available(self: *const Reanchor) bool {
        return switch (self.mode) {
            .prompt, .short_block => true,
            .infill => self.rejected >= 2,
            else => self.offset > 0,
        };
    }

    // The old target forecast for discarded row j is a guess at j+1.
    // Leave the immediate successor masked and expose alternate later
    // guesses to the second block only. Its selector still predicts every
    // position, including the ones seeded here. Never advance a sampler.
    fn infill(ids: []u32, predictions: []const u32) void {
        var i: usize = 2;
        while (i < ids.len and i <= predictions.len) : (i += 2) ids[i] = predictions[i - 1];
    }

    pub fn ready(self: *Reanchor) void {
        self.attempts += 1;
        const info = self.result.slice(u32);
        self.linked = info[0];
        self.insert = info[1];
        self.rows += self.linked;
        self.attachments += @intFromBool(self.linked > 0);
        self.collisions += info[3];
        self.extended += @intFromBool(info[3] != 0 and self.linked != 0);
        self.offset = 0;
    }

    pub fn used(self: *Reanchor, row: usize) void {
        self.hits += @intFromBool(row >= self.insert and row < self.insert + self.linked);
    }

    // A private KV tail is necessary. Each proposal block writes its own
    // inputs at a different cursor after reading the same accepted prefix.
    fn copyCount(mirror: ?Context, existing: Context, ext: Plan) usize {
        const full = @min(keep, ext.next.length);
        if (ext.copy == null and mirror != null and std.meta.eql(existing, mirror.?) and
            ext.next.epoch == existing.epoch and ext.write == existing.cursor)
            return @min(full, ext.count);
        return full;
    }

    pub fn offer(self: *Reanchor, d: *Draft, t: *model.Model, state: *State, ws: *W, pos: Position, anchor: u32, width: usize, suffix: []const u32) !Context {
        std.debug.assert(width >= c.proposals and width <= c.wide_rows and self.available());
        var main = d.stage(state, pos, anchor, width, true);
        main.priority = true;
        const valid = main.extension.next;
        var hint = self.predicted;
        var count = self.rejected;
        if (self.extra) |*aux| {
            // Project the confirmed context once. Shifted starts append
            // a disposable tail overwritten at the next real extension.
            // Same-anchor forecasts never append discarded features.
            var ext = main.extension;
            ext.count += self.offset;
            ext.next.cursor += self.offset;
            ext.next.length += self.offset;
            if (ext.next.cursor + c.proposals > capacity or ext.from + ext.count > main.features.length / @import("state.zig").feature_bytes) return error.InvalidBlock;
            try d.extend(t, ws, main.features, ext);
            const n = copyCount(self.mirror, d.context, ext);
            const first = (ext.next.cursor - n) * row_bytes;
            try t.kernels.copy(ws, d.kv, aux.kv, first, first, n * row_bytes, stride, stride, planes);
            ws.barrier();
            self.mirror = valid;
            const predictions = self.predicted.slice(u32)[0..self.rejected];
            const token = if (self.offset == 0) anchor else predictions[self.offset - 1];
            const nrows = self.mode.secondRows();
            var other = aux.stage(state, pos.advanced(self.offset, .verify), token, nrows, false);
            if (self.mode == .infill) infill(aux.ids.slice(u32)[0..nrows], predictions);
            main.extension.count = 0;
            main.extension.copy = null;
            other.extension.count = 0;
            other.extension.copy = null;
            other.extension.next = ext.next;
            var segments = [_]Draft.Segment{ main, other };
            try Draft.project(t, ws, &segments);
            hint = aux.ids;
            count = nrows;
        } else {
            var tmp = [_]Draft.Segment{main};
            try Draft.project(t, ws, &tmp);
        }
        const info = if (self.mode == .prompt)
            PromptIndex.shape(hint.slice(u32), suffix, width, self.cap, self.overlap)
        else
            @as(u32, @intCast(width | (count << 8))) | (self.cap << 16) | (self.overlap << 24) | (@as(u32, @intCast(self.offset)) << 28);
        try gpu.dispatch(ws, self.kernel, &.{ d.ids, d.depth, hint, try ws.u32buf(info), self.result }, &.{}, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        ws.barrier();
        // Commit only the ordinary assistant context for the next step.
        return valid;
    }
};

test "Glimmer forecast clips the mask block to the cursor and verifier" {
    try std.testing.expectEqual(32, try Draft.forecastSize(4095, 32, 32));
    try std.testing.expectEqual(23, try Draft.forecastSize(4095, 32, 23));
    try std.testing.expectEqual(19, try Draft.forecastSize(4095, 19, 32));
    try std.testing.expectEqual(16, try Draft.forecastSize(capacity - 16, 32, 32));
    try std.testing.expectEqual(20, try Draft.forecastSize(capacity - 20, 32, 32));
    try std.testing.expectError(error.InvalidBlock, Draft.forecastSize(capacity - 15, 32, 32));
    try std.testing.expectError(error.InvalidBlock, Draft.forecastSize(capacity + 1, 32, 32));
}

test "Glimmer reanchor only sees consecutive rejected main rows" {
    const depths = [_]u32{ 0, 1, 2, 3, 4, 5, 1, 258, 2 };
    try std.testing.expectEqual(4, Reanchor.discarded(&depths, 2));
    try std.testing.expectEqual(0, Reanchor.discarded(&depths, 6));
    try std.testing.expectEqual(0, Reanchor.discarded(&depths, depths.len));
    var path: [c.wide_rows]u32 = undefined;
    for (&path, 0..) |*d, i| d.* = @intCast(i);
    try std.testing.expectEqual(c.proposals - 1, Reanchor.discarded(&path, 1));
    const ids = [_]u32{ 11, 7, 11, 7, 12 };
    const guess = [_]u32{ 7, 11, 7, 3, 1 };
    try std.testing.expectEqual(3, AnchorMode.stable.offset(&guess, &ids));
    try std.testing.expectEqual(0, AnchorMode.jacobi.offset(guess[0..1], &ids));
    try std.testing.expectEqual(1, AnchorMode.next.offset(&guess, &ids));
    try std.testing.expectEqual(2, AnchorMode.second.offset(&guess, &ids));
    try std.testing.expectEqual(4, AnchorMode.far.offset(&guess, &ids));
    try std.testing.expectEqual(5, AnchorMode.last.offset(&guess, &ids));
    try std.testing.expectEqual(0, AnchorMode.last.offset(&.{}, &.{}));
}

test "Glimmer infill leaves the anchor and immediate successor untouched" {
    const expect = std.testing.expect;
    try expect(AnchorMode.short_block.valid(7, 2));
    try expect(!AnchorMode.short_block.valid(8, 2));
    try expect(!AnchorMode.short_block.valid(3, 8));
    try expect(AnchorMode.infill.valid(15, 2));

    var probe: Reanchor = undefined;
    probe.offset = 0;
    probe.mode = .short_block;
    probe.rejected = 0;
    try expect(probe.available());
    probe.mode = .infill;
    try expect(!probe.available());
    probe.rejected = 1;
    try expect(!probe.available());
    probe.rejected = 2;
    try expect(probe.available());
    probe.mode = .next;
    try expect(!probe.available());
    probe.offset = 2;
    try expect(probe.available());

    const guesses = [_]u32{ 12, 18, 22, 28, 32, 38, 42, 48 };
    var ids = [_]u32{ 11, 0, 0, 0, 0, 0, 0, 0, 900 };
    Reanchor.infill(ids[0..8], guesses[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 11, 0, 18, 0, 0, 0, 0, 0, 900 }, &ids);
    Reanchor.infill(ids[0..8], &guesses);
    try std.testing.expectEqualSlices(u32, &.{ 11, 0, 18, 0, 28, 0, 38, 0, 900 }, &ids);
}

test "Glimmer reanchor private KV reuses only a proven common prefix" {
    var ctx = Context{ .epoch = 4, .length = 92000, .cursor = 3500 };
    const a = ctx.plan(4, .{ .length = 92008, .cursor = 3508 });
    try std.testing.expectEqual(keep, Reanchor.copyCount(null, ctx, a));
    try std.testing.expectEqual(8, Reanchor.copyCount(ctx, ctx, a));
    try std.testing.expectEqual(keep, Reanchor.copyCount(a.next, ctx, a));
    const reset = ctx.plan(5, .{ .length = 92008, .cursor = 3508 });
    try std.testing.expectEqual(keep, Reanchor.copyCount(ctx, ctx, reset));
    ctx.cursor = 2 * c.window;
    const roll = ctx.plan(4, .{ .length = 92008, .cursor = c.window + 8 });
    try std.testing.expectEqual(keep, Reanchor.copyCount(ctx, ctx, roll));
}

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

test "packed Glimmer proposals preserve stable BF16 ties across partial tiles" {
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
    // The last tile is short. Equal scores straddle multiple levels of
    // reduction, with opposite zero signs, non-finite and negative words.
    const n = 4096 + 21;
    const rows = 4;
    const Candidate = extern struct { score: f32, id: u32 };
    var logits = try dev.createSharedBuffer(rows * n * 2);
    defer logits.destroy();
    const raw = logits.slice(u16)[0 .. rows * n];
    for (0..n) |i| {
        raw[i] = 0xc120;
        raw[n + i] = if (i % 2 == 0) 0x0000 else 0x8000;
        raw[2 * n + i] = if (i % 73 == 0) 0x4050 else if (i % 29 == 0) 0x7fc0 else 0x4000;
        raw[3 * n + i] = if (i % 173 == 0) 0x7f80 else if (i % 373 == 0) 0xff80 else @intCast(0xbf00 + (i * 29) % 160);
    }
    var pool: m.ScratchPool = .{};
    defer pool.deinit();
    inline for (.{ "glimmer_df_", "glimmer_rank16_", "glimmer_rank32_" }, .{ 16, 16, 32 }) |prefix, k| {
        var first = try dev.createPipeline(lib, prefix ++ "first");
        defer first.destroy();
        var other = try dev.createPipeline(lib, prefix ++ "other");
        defer other.destroy();
        var readback = try dev.createSharedBuffer(rows * k * @sizeOf(Candidate));
        defer readback.destroy();
        var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
        const scores = Draft.reduce(&ws, logits, rows, n, k, first, other) catch |err| {
            ws.abort();
            return err;
        };
        try ws.commitAndWait();
        // The scratch pool owns this buffer until reuse or deinit.
        try queue.copyBuffer(scores, 0, readback, 0, rows * k * @sizeOf(Candidate));
        for (0..rows) |i| {
            var seen = std.StaticBitSet(n).initEmpty();
            for (readback.slice(Candidate)[i * k ..][0..k]) |cand| {
                var best: f32 = -std.math.inf(f32);
                var id: usize = 0;
                for (raw[i * n ..][0..n], 0..) |word, j| {
                    const score: f32 = @bitCast(@as(u32, word) << 16);
                    if (!seen.isSet(j) and std.math.isFinite(score) and score >= best) {
                        best = score;
                        id = j;
                    }
                }
                try std.testing.expectEqual(id, cand.id);
                try std.testing.expectEqual(best, cand.score);
                seen.set(id);
            }
        }
    }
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
    const count = c.wide_rows - 1;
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
        try Draft.choose(&ws, &segments, scores, zero, zero, zero, null);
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
    // there are prediction levels. Only scored rows may be selected.
    var ids32 = try dev.createSharedBuffer((c.wide_rows + 1) * 4);
    defer ids32.destroy();
    var depth32 = try dev.createSharedBuffer((c.wide_rows + 1) * 4);
    defer depth32.destroy();
    var wide = Draft{ .ids = ids32, .depth = depth32, .p = p, .kv = undefined };
    for (scores.slice(Candidate), 0..) |*v, i| v.score = if (i % 16 == 15) 80 else 0;
    for ([_][2]usize{ .{ 17, 16 }, .{ 24, 16 }, .{ 32, 16 }, .{ 32, 20 }, .{ 24, 24 }, .{ 32, 32 } }) |shape| {
        const n, const inputs = shape;
        @memset(ids32.slice(u32), 999);
        @memset(depth32.slice(u32), 999);
        ids32.slice(u32)[0] = 1;
        var single = [_]Draft.Segment{.{ .draft = &wide, .tree = true, .rows = inputs, .tree_rows = n, .extension = undefined, .features = undefined }};
        var cmd = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
        {
            errdefer cmd.abort();
            try Draft.choose(&cmd, &single, scores, zero, zero, zero, null);
        }
        try cmd.commitAndWait();
        for (1..n) |i| {
            const d = depth32.slice(u32)[i] & 255;
            try std.testing.expect(d > 0 and d < inputs);
            try std.testing.expectEqual(d - 1, ids32.slice(u32)[i] / 16);
            if (i < inputs) try std.testing.expectEqual(i, d);
        }
        try std.testing.expectEqual(999, ids32.slice(u32)[n]);
        try std.testing.expectEqual(999, depth32.slice(u32)[n]);
    }
}

// Exercise repeats, compact alternate spans and logits beyond the
// ordinary 15-token forecast with no model, weights or remote data.
test "packed Glimmer proposals extend only a fully matching sibling path" {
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
    var kernel = try dev.createPipeline(lib, "glimmer_link");
    defer kernel.destroy();
    var ids = try dev.createSharedBuffer((c.wide_rows + 1) * 4);
    defer ids.destroy();
    var meta = try dev.createSharedBuffer((c.wide_rows + 1) * 4);
    defer meta.destroy();
    var hint = try dev.createSharedBuffer(4 * 4);
    defer hint.destroy();
    var out = try dev.createSharedBuffer(4 * 4);
    defer out.destroy();
    var pool: m.ScratchPool = .{};
    defer pool.deinit();

    for ([_]u32{ 16, 23, 32 }) |n| {
        for (0..8) |kind| {
            // A shifted start should pick the closest 7. A shared anchor
            // must use row zero or decline, even if another 7 is nearby.
            const last: u32 = if (kind == 0) 14 else 9;
            const aim: u32 = if (kind >= 6) 0 else if (kind == 0) 14 else 2;
            const words = ids.slice(u32);
            const nodes = meta.slice(u32);
            @memset(words, 999);
            @memset(nodes, 999);
            for (0..n) |j| {
                const i: u32 = @intCast(j);
                words[j] = if (i == 2 or (i == 14 and kind == 0) or (i == 0 and kind == 6)) 7 else 100 + i;
                nodes[j] = (i << 16) | if (i <= last) i else 3;
            }
            // The last, lowest-priority branch will be pruned unless
            // the extension also protects its existing two ancestors.
            if (kind == 4 or kind == 5) {
                words[n - 2] = 42;
                words[n - 1] = if (kind == 4) 43 else 88;
                nodes[n - 1] = ((n - 1) << 16) | (1 << 8) | 4;
            }
            @memcpy(hint.slice(u32), &[_]u32{ if (kind == 3) 999 else 7, if (kind == 2) 110 else 42, 43, 44 });
            var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
            {
                errdefer ws.abort();
                const info = n | (4 << 8) | (3 << 16) | (1 << 24) | (aim << 28);
                try gpu.dispatch(&ws, kernel, &.{ ids, meta, hint, try ws.u32buf(info), out }, &.{}, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            }
            try ws.commitAndWait();
            const result = out.slice(u32);
            const count: u32 = switch (kind) {
                0, 1, 6 => @min(3, n - last - 1),
                2 => 2,
                4 => 1,
                else => 0,
            };
            try std.testing.expectEqual(count, result[0]);
            if (kind >= 6) try std.testing.expectEqual(@as(u32, if (kind == 6) 0 else 32), result[2]);
            try std.testing.expectEqual(@as(u32, @intFromBool(kind == 2 or kind == 4 or kind == 5)), result[3]);
            if (kind == 2 or kind == 4) {
                const start: u32 = if (kind == 2) 10 else n - 3;
                try std.testing.expectEqual(start + 3 - count, result[1]);
                try std.testing.expectEqualSlices(u32, &.{ if (kind == 2) 110 else 42, 43, 44 }, words[start..][0..3]);
                try std.testing.expectEqualSlices(u32, &.{ 3, 260, 517 }, nodes[start..][0..3]);
            } else if (kind == 5) {
                try std.testing.expectEqualSlices(u32, &.{ 42, 88 }, words[n - 2 .. n]);
                try std.testing.expectEqualSlices(u32, &.{ 3, 260 }, nodes[n - 2 .. n]);
            } else if (count != 0) {
                const at = if (kind == 0) last + 1 else n - count;
                try std.testing.expectEqual(at, result[1]);
                for (0..count) |j| {
                    const i: u32 = @intCast(j);
                    try std.testing.expectEqual(42 + i, words[at + j]);
                    try std.testing.expectEqual(aim + 1 + i | (if (kind == 0) 0 else i << 8), nodes[at + j]);
                }
            }
            for (nodes[0..n]) |node| try std.testing.expect(node <= 65535);
            try std.testing.expectEqual(999, words[n]);
            try std.testing.expectEqual(999, nodes[n]);
        }
    }
}

test "Glimmer prompt index bounds keys, slots and request-local suffixes" {
    try std.testing.expect(AnchorMode.prompt.valid(31, 6));
    try std.testing.expect(!AnchorMode.prompt.valid(32, 6));
    try std.testing.expect(!AnchorMode.prompt.valid(31, 5));
    try std.testing.expect(!AnchorMode.jacobi.valid(16, 6));
    try std.testing.expectEqual(18 + 3 * c.context, PromptIndex.words(c.context));
    const source = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 11, 12, 13 };
    var data: [PromptIndex.words(source.len)]u32 = undefined;
    for (0..source.len + 1) |n| {
        const table = data[0..PromptIndex.words(n)];
        PromptIndex.build(table, source[0..n]);
        try std.testing.expectEqualSlices(u32, source[0..n], table[PromptIndex.header..][0..n]);
        const slots = table[PromptIndex.header + n ..];
        for (slots, 0..) |end, slot| {
            if (end == 0) continue;
            try std.testing.expect(end >= 6 and end + 3 <= n);
            try std.testing.expectEqual(slot, PromptIndex.hash(source[end - 6 .. end]) & table[1]);
        }
        if (n == source.len) {
            try std.testing.expectEqual(15, slots[PromptIndex.hash(source[0..6]) & table[1]]);
            _ = PromptIndex.shape(table, &.{ 10, 11 }, 32, 15, 6);
            try std.testing.expectEqualSlices(u32, &.{ 10, 11 }, table[PromptIndex.header - 2 .. PromptIndex.header]);
        }
    }
}

test "packed Glimmer proposals attach only exact prompt keys inside the forecast" {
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
    var kernel = try dev.createPipeline(lib, "glimmer_prompt_link");
    defer kernel.destroy();
    var ids = try dev.createSharedBuffer((c.wide_rows + 1) * 4);
    defer ids.destroy();
    var meta = try dev.createSharedBuffer((c.wide_rows + 1) * 4);
    defer meta.destroy();
    var hint = try dev.createSharedBuffer(PromptIndex.words(64) * 4);
    defer hint.destroy();
    var out = try dev.createSharedBuffer(4 * 4);
    defer out.destroy();
    var pool: m.ScratchPool = .{};
    defer pool.deinit();

    var prompt: [64]u32 = undefined;
    for (&prompt, 95..) |*id, i| id.* = @intCast(i);
    const data = hint.slice(u32)[0..PromptIndex.words(prompt.len)];
    for ([_]u32{ 16, 23, 32 }) |n| {
        for (0..5) |kind| {
            PromptIndex.build(data, &prompt);
            const words = ids.slice(u32);
            const nodes = meta.slice(u32);
            @memset(words, 999);
            @memset(nodes, 999);
            for (0..n) |j| {
                const i: u32 = @intCast(j);
                words[j] = if (i <= 5) 100 + i else 200 + i;
                nodes[j] = (i << 16) | if (i <= 5) i else 3;
            }
            // An exact key can bridge previous output and the new draft.
            // A collision, too little history or an insufficient match
            // never consumes a slot. No history is needed after six rows.
            if (kind == 1 or kind == 3) words[3] = 800;
            if (kind == 2) @memset(data[PromptIndex.header + prompt.len ..], 40);
            const suffix = if (kind >= 3) prompt[5..6] else prompt[0..6];
            const info = PromptIndex.shape(data, suffix, n, 31, 6);
            var ws = try W.beginConcurrentWithScratchPool(&dev, &queue, &pool);
            {
                errdefer ws.abort();
                try gpu.dispatch(&ws, kernel, &.{ ids, meta, hint, try ws.u32buf(info), out }, &.{}, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            }
            try ws.commitAndWait();
            const count = out.slice(u32)[0];
            const skipped = kind == 2 or kind == 3;
            try std.testing.expectEqual(if (skipped) 0 else n - 6, count);
            for (0..count) |j| {
                const i: u32 = @intCast(j);
                const d = if (kind == 1) 3 + i else 6 + i;
                try std.testing.expectEqual(100 + d, words[6 + i]);
                try std.testing.expectEqual(d | (if (kind == 1) i << 8 else 0), nodes[6 + i]);
            }
            for (nodes[0..n]) |node| try std.testing.expect(node <= 65535);
            try std.testing.expectEqual(999, words[n]);
            try std.testing.expectEqual(999, nodes[n]);
        }
    }
}
