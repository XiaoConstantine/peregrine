//! Native text inference for Muse Glimmer 1.5. Prompt prefill leaves
//! the last token for the one-row path, just like generate_step in mlx-lm.
//! The same forward pass serves scalar decode and speculative verification.
const std = @import("std");
const m = @import("../../runtime/metal.zig");
const c = @import("config.zig");
const weights = @import("weights.zig");
const gpu = @import("kernels.zig");
const states = @import("state.zig");
const st = @import("../safetensors.zig");
const clock = @import("../../runtime/time.zig");
pub const sampling = @import("../qwen4/sampling.zig");
pub const State = states.State;
pub const Position = states.Position;
const B = m.Buffer;
const A = std.mem.Allocator;
const W = m.Workspace;
const S = []const u8;

pub const Config = struct {
    capacity: usize,
    cache_tokens: usize,
    draft_dir: ?S = null,
};

pub const Prefill = struct {
    reused: usize = 0,
    saved: usize = 0,
    gpu_ns: u64 = 0,
    elapsed_ns: u64 = 0,
};

pub const Limits = struct {
    weights: usize,
    states: usize,
    scratch: usize,
    pub fn total(self: Limits) usize {
        return self.weights + self.states + self.scratch;
    }
};

pub fn memory(target: usize, draft: usize, cfg: Config) Limits {
    // Include both a complete prefill workspace and the longest verification
    // split. The assistant needs its own KV and context projections.
    return .{
        .weights = target + draft,
        .states = states.bytes(cfg.capacity, cfg.cache_tokens >= c.chunk, draft != 0),
        .scratch = (800 << 20) + @as(usize, if (draft != 0) 512 << 20 else 0),
    };
}

pub const Model = struct {
    a: A,
    device: m.Device,
    queue: m.Queue,
    lib: m.Library,
    bits: c.Bits,
    weights: weights.Store,
    target: weights.Target,
    draft: ?weights.Draft,
    kernels: gpu.Kernels,
    pool: *m.ScratchPool,
    limits: Limits,
    gpu_ns: u64 = 0,

    /// Keep the device address stable for buffers and memory accounting.
    pub fn open(a: A, io: std.Io, repo: *const st.Repository, bits: c.Bits, cfg: Config) !*Model {
        if (cfg.capacity == 0 or cfg.capacity > c.context) return error.InvalidContext;
        const target = try weights.inspect(repo, bits, weights.Target);
        var assistant: ?st.Repository = null;
        defer if (assistant) |*d| d.deinit();
        const draft_bytes = if (cfg.draft_dir) |path| blk: {
            try c.verifyDraft(a, io, path);
            assistant = try st.Repository.openSingle(a, io, path);
            break :blk (try weights.inspect(&assistant.?, .q8, weights.Draft)).bytes;
        } else 0;
        const self = try a.create(Model);
        errdefer a.destroy(self);
        self.a = a;
        self.bits = bits;
        self.gpu_ns = 0;
        self.limits = memory(target.bytes, draft_bytes, cfg);
        self.device = try m.Device.create();
        errdefer self.device.destroy();
        const room = self.device.recommendedWorkingSet();
        if (room > 0 and self.limits.total() > room) {
            std.log.err("Glimmer needs {d:.2} GiB for weights, KV and scratch. Metal recommends {d:.2} GiB. Reduce --max-context, use --no-dflash or choose the 4-bit model.", .{
                @as(f64, @floatFromInt(self.limits.total())) / (1 << 30), @as(f64, @floatFromInt(room)) / (1 << 30),
            });
            return error.InsufficientMemory;
        }
        self.queue = try self.device.createQueue();
        errdefer self.queue.destroy();
        self.lib = try self.device.loadDefaultLibrary();
        errdefer self.lib.destroy();
        self.kernels = try gpu.Kernels.init(a, &self.device, self.lib, bits, assistant != null);
        errdefer self.kernels.deinit();
        self.pool = try a.create(m.ScratchPool);
        errdefer a.destroy(self.pool);
        self.pool.* = .{};
        self.weights = .{ .a = a, .device = &self.device };
        errdefer self.weights.deinit();
        try self.weights.load(repo, bits, &self.target);
        self.draft = null;
        if (assistant) |*d| {
            self.draft = @as(weights.Draft, undefined);
            try self.weights.load(d, .q8, &self.draft.?);
        }
        return self;
    }

    pub fn close(self: *Model) void {
        self.pool.deinit();
        self.a.destroy(self.pool);
        self.weights.deinit();
        self.kernels.deinit();
        self.lib.destroy();
        self.queue.destroy();
        self.device.destroy();
        self.a.destroy(self);
    }

    pub fn state(self: *Model, cfg: Config) !State {
        return State.init(self.a, &self.device, cfg.capacity, cfg.cache_tokens, self.draft != null);
    }

    pub fn begin(self: *Model) !W {
        var ws = try W.beginConcurrentWithScratchPool(&self.device, &self.queue, self.pool);
        ws.grow_intermediates = true;
        ws.reuse_scalars = true;
        return ws;
    }

    pub fn wait(self: *Model, ws: *W) !void {
        var pending = ws.commitPooled();
        self.gpu_ns += try pending.waitProfile() orelse 0;
    }

    /// Encode the checkpoint restore before the first prompt product. Only
    /// publish complete chunk boundaries. Skip the vocabulary projection
    /// on every chunk which cannot generate the next token.
    pub fn prefill(self: *Model, s: *State, ids: []const u32) !Prefill {
        return self.prefillWhile(s, ids, {}, uninterrupted);
    }

    fn uninterrupted(_: void) bool {
        return true;
    }

    pub fn prefillWhile(self: *Model, s: *State, ids: []const u32, ctx: anytype, comptime keepGoing: fn (@TypeOf(ctx)) bool) !Prefill {
        if (ids.len == 0 or ids.len > s.capacity) return error.ContextExceeded;
        for (ids) |id| if (id >= c.vocab) return error.InvalidToken;
        const start = clock.monotonicNowNs();
        const gpu_start = self.gpu_ns;
        var result: Prefill = .{};
        const save = s.savePoint(ids.len);
        var first = true;
        errdefer s.checkpoint = 0;
        while (true) {
            if (!keepGoing(ctx)) return error.Canceled;
            var ws = try self.begin();
            var submitted = false;
            errdefer if (!submitted) ws.abort();
            if (first) {
                result.reused = try s.restore(&self.kernels, &ws, ids);
                first = false;
            }
            const from = s.pos.length;
            const last = from == ids.len - 1;
            const rows = if (last) 1 else @min(c.chunk, ids.len - 1 - from);
            const pos = try s.prepare(&self.kernels, &ws, rows);
            const path: gpu.Path = if (last) .verify else .prefill;
            try self.forward(&ws, s, pos, try tokens(&ws, ids[from..][0..rows]), rows, path);
            const after = pos.advanced(rows, path);
            if (!last and after.length == save) {
                ws.barrier();
                try s.save(&self.kernels, &ws, ids, after);
                result.saved = after.length;
            }
            submitted = true;
            try self.wait(&ws);
            s.pos = after;
            if (last) break;
        }
        result.gpu_ns = self.gpu_ns - gpu_start;
        result.elapsed_ns = clock.monotonicNowNs() - start;
        return result;
    }

    pub fn step(self: *Model, s: *State, id: u32) !void {
        if (id >= c.vocab) return error.InvalidToken;
        const pos = try self.verify(s, &.{id});
        s.pos = pos.advanced(1, .verify);
    }

    /// Verification is a transaction. The caller advances through the
    /// longest accepted prefix only, and leaves the excess rows invisible.
    pub fn verify(self: *Model, s: *State, ids: []const u32) !Position {
        if (ids.len == 0 or ids.len > gpu.verifyWidth(s.pos.length, c.proposals)) return error.InvalidBlock;
        for (ids) |id| if (id >= c.vocab) return error.InvalidToken;
        var ws = try self.begin();
        const pos = blk: {
            errdefer ws.abort();
            const p = try s.prepare(&self.kernels, &ws, ids.len);
            try self.forward(&ws, s, p, try tokens(&ws, ids), ids.len, .verify);
            break :blk p;
        };
        try self.wait(&ws);
        return pos;
    }

    pub fn tokens(ws: *W, ids: []const u32) !B {
        var buf = try ws.constant(ids.len * @sizeOf(u32));
        @memcpy(buf.slice(u32), ids);
        return buf;
    }

    pub fn embed(self: *const Model, ws: *W, ids: B, x: B, rows: usize) !void {
        const e = self.target.embed;
        try ws.cmd.dispatch1D(self.kernels.get(.embed), &.{ e.weight, e.scales, e.biases, ids, x, try ws.u32buf(@intFromEnum(e.bits)) }, rows * c.dim);
    }

    pub fn forward(self: *Model, ws: *W, s: *State, pos: Position, ids: B, rows: usize, path: gpu.Path) !void {
        const k = &self.kernels;
        const x = try ws.scratch(rows * c.dim * 2);
        const norm = try ws.scratch(rows * c.dim * 2);
        const branch = try ws.scratch(rows * c.dim * 2);
        const qg = try ws.scratch(rows * 2 * c.q * 2);
        const kv = try ws.scratch(rows * 2 * c.kv * 2);
        const q = try ws.scratch(rows * c.q * 2);
        const attn = try ws.scratch(rows * c.q * 2);
        const gu = try ws.scratch(rows * 2 * c.mlp * 2);
        const act = try ws.scratch(rows * c.mlp * 2);
        const vector = path == .verify or rows <= 2;
        const blocks = if (vector) gpu.blockCount(pos.length + 1) else 0;
        const partials = try ws.scratch(@max(16, rows * c.q * blocks * 2));
        const stats = try ws.scratch(@max(16, rows * c.nq * blocks * 8));
        try self.embed(ws, ids, x, rows);
        ws.barrier();
        try k.norm(ws, x, self.target.norm, x, 0, rows);
        ws.barrier();
        try k.norm(ws, x, self.target.layers[0].pre, norm, 1, rows);
        ws.barrier();
        const mark = ws.scratchMark();
        const absolute = try gpu.val(ws, pos.length);
        const yes = try ws.u32buf(1);
        const no = try ws.u32buf(0);
        for (&self.target.layers, 0..) |*l, i| {
            const local = c.local(i);
            const write_pos = if (local) pos.cursor else pos.length;
            const previous = if (local) @min(pos.length, c.window - 1) else pos.length;
            const base = s.kv(i);
            const write = base.skip(write_pos, c.kv);
            const read = base.skip(write_pos - previous, c.kv);
            try k.linear(ws, l.qg, norm, rows, qg, path);
            try k.linear(ws, l.kv, norm, rows, kv, path);
            ws.barrier();
            try gpu.dispatch(ws, k.get(.qk), &.{ qg, kv, q, write.keys, write.values, absolute, if (local) yes else no }, &.{ 0, 0, 0, write.k, write.v }, .{ rows * (c.nq + c.nk), 1, 1 }, .{ 32, 1, 1 });
            ws.barrier();
            if (vector) {
                try k.vectorAttention(ws, q, read, attn, rows, previous, if (local) pos.rotation else null, partials, stats, path);
            } else {
                try k.multiAttention(ws, q, read, attn, rows, previous, if (local) .sliding else .full);
            }
            ws.barrier();
            try ws.cmd.dispatch1D(k.get(.gate), &.{ attn, qg }, rows * c.q);
            ws.barrier();
            try k.linear(ws, l.out, attn, rows, branch, path);
            ws.barrier();
            try ws.cmd.dispatch1DWithThreadgroup(k.get(.residual), &.{ x, branch, l.post, l.pre_ff, norm, no }, rows * 1024, 1024);
            ws.barrier();
            try k.mlp(ws, l.mlp, norm, branch, gu, act, rows, path);
            ws.barrier();
            const last = i + 1 == c.layers;
            const next = if (last) self.target.norm else self.target.layers[i + 1].pre;
            try ws.cmd.dispatch1DWithThreadgroup(k.get(.residual), &.{ x, branch, l.post_ff, next, norm, if (last) yes else no }, rows * 1024, 1024);
            ws.barrier();
            if (s.features) |f| {
                if (std.mem.indexOfScalar(u32, &c.taps, @intCast(i))) |j| {
                    const off = pos.cursor * states.feature_bytes + j * c.dim * 2;
                    try ws.cmd.dispatch1DWithBindings(k.get(.tap), &.{
                        .{ .buffer = x }, .{ .buffer = f, .offset = off }, .{ .buffer = try gpu.val(ws, states.feature_width) },
                    }, rows * c.dim / 4);
                    // The next projection consumes norm. The barrier after
                    // it completes the tap before x can be overwritten.
                }
            }
            ws.resetReusableScratchTo(mark);
        }
        if (path == .verify) {
            try k.linear(ws, self.target.head, norm, rows, s.logits, .verify);
            ws.barrier();
            try ws.cmd.dispatch1D(k.get(.logits), &.{s.logits}, rows * c.vocab);
            try k.select(ws, s.logits, s.best, rows);
        }
    }
};
