//! Same-sequence Qwen4 verification for live or replayed proposals.
//! Callers may only observe the result once all submitted commands are done.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const q = @import("model.zig");
const inv = @import("inventory.zig");
const Sampler = @import("sampling.zig").Sampler;
const Selection = @import("sampling.zig").Selection;
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const Inputs = @import("prepared.zig").Inputs;
const hyper = @import("hyper.zig");
const gdn = @import("gdn.zig");
const attention = @import("attention.zig");
const moe = @import("moe.zig");
const ple = @import("ple.zig");
const gpu = @import("gpu.zig");

const Buffer = metal.Buffer;
const Workspace = metal.Workspace;
pub const Mode = enum {
    plain,
    rolling,
    store,
    retain,
    grouped,
    adaptive,
    fn chained(self: Mode) bool {
        return self != .plain and self != .rolling;
    }
};
pub const width = @import("prompt.zig").max_span;
// A larger multi-client pass never lengthens a single prediction.
pub const batch_width = 2 * width;
comptime {
    std.debug.assert(batch_width <= gpu.max_batch);
}
const layers = inv.num_layers;
const logit_bytes = inv.vocab * 2;
extern fn prg_chain_clock() u64;
const Interval = metal.PendingCommandBuffer.Interval;
pub const Stats = struct {
    gpu: u64 = 0,
    first: u64 = std.math.maxInt(u64),
    last: u64 = 0,
    count: u32 = 0,
    committed: u64 = 0,
    returned: u64 = 0,
    entered: u64 = 0,
    ready: u64 = 0,
    sent: u64 = 0,
    done: u64 = 0,
    fn add(self: *Stats, t: Interval) void {
        self.gpu += t.duration_ns;
        self.first = @min(self.first, t.start_ns);
        self.last = @max(self.last, t.start_ns + t.duration_ns);
        self.count += 1;
    }
};

// Hand groups to the GPU as soon as possible. A queued drafter on the
// same queue reads the completed target decisions without a CPU wait.
const Pending = struct {
    list: [layers + 1]metal.PendingCommandBuffer = undefined,
    n: usize = 0,
    ready: u64 = 0,
    sent: u64 = 0,
    fn submit(self: *Pending, ws: *Workspace) !void {
        const next = try ws.queue.beginConcurrentCommandBuffer();
        if (self.n == 0) self.ready = prg_chain_clock();
        self.list[self.n] = ws.cmd.commit();
        if (self.n == 0) self.sent = prg_chain_clock();
        self.n += 1;
        ws.cmd = next;
    }
    fn wait(self: *Pending, stats: *Stats) !void {
        while (self.n > 0) {
            self.n -= 1;
            if (try self.list[self.n].waitTimed()) |t| stats.add(t);
        }
    }
    fn drain(self: *Pending) void {
        for (self.list[0..self.n]) |*item| item.wait() catch {};
    }
};

pub const Result = struct {
    accepted: u32,
    next: [width]u32,
    stats: Stats,
};

/// Independent chains share a matrix of at most batch_width rows. Their row
/// ranges change at every acceptance, admission and removal. The prefix
/// of each convolution window occupies extra space between the ranges.
pub const max_chains = 8;
const conv_row = gdn.conv_state_bytes / 3;
const ple_row = ple.conv_state_bytes / 9;

const Region = struct {
    row: u32 = 0,
    index: u32 = 0,

    fn raw(self: Region) u32 {
        return self.row + 3 * self.index;
    }

    fn pleRow(self: Region) u32 {
        return self.row + 9 * self.index;
    }
};

/// Tracks the committed prefix in the most recent journal bank. Flush
/// before skipping a round or resuming the state with scalar decoding.
pub const Cursor = struct {
    region: Region = .{},
    accepted: u32 = 0,
    epoch: u64 = 0,

    pub fn first(self: Cursor) usize {
        return self.region.row;
    }
};

pub const Part = struct {
    state: *q.State,
    cursor: *Cursor,
    selection: Selection = .{},
    // A new stream can submit just its last prompt token.
    ids: []const u32,
    limit: usize,
};

const Layout = struct {
    parts: []const Part,
    regions: [max_chains]Region = undefined,
    lengths: [max_chains]u32 = undefined,
    rows: u32 = 0,
    longest: u32 = 0,

    fn init(parts: []const Part, epoch: u64, capacity: usize) !Layout {
        if (parts.len == 0 or parts.len > max_chains) return error.InvalidBatch;
        var layout: Layout = .{ .parts = parts };
        for (parts, 0..) |part, i| {
            if (part.ids.len == 0 or part.ids.len > width or part.ids.len > capacity - layout.rows or part.limit == 0) return error.InvalidBatch;
            for (parts[0..i]) |prior| if (prior.state == part.state or prior.cursor == part.cursor) return error.DuplicateStream;
            if (part.cursor.accepted != 0 and part.cursor.epoch != epoch) return error.StaleVerifierState;
            if (part.ids.len > part.state.capacity -| part.state.pos) return error.ContextFull;
            for (part.ids) |id| if (id >= inv.vocab) return error.InvalidToken;
            layout.regions[i] = .{ .row = layout.rows, .index = @intCast(i) };
            layout.lengths[i] = @intCast(part.ids.len);
            layout.rows += layout.lengths[i];
            layout.longest = @max(layout.longest, layout.lengths[i]);
        }
        if (layout.rows < 2) return error.InvalidBatch;
        return layout;
    }

    fn encodePle(self: *const Layout, chain: *Chain, ws: *Workspace, pl: *const weights.Ple, b: Prefix) !void {
        var streams: [max_chains]ple.Stream = undefined;
        for (self.parts, 0..) |part, k| {
            const old = part.cursor;
            streams[k] = .{
                .src = if (old.accepted == 0) part.state.ple.conv else chain.conv[chain.bank],
                .dst = chain.conv[chain.bank ^ 1],
                .accepted = old.region.pleRow() + old.accepted,
            };
        }
        const n = self.parts.len;
        try ple.encodeSegments(ws, chain.model.pipelines.ple, pl, streams[0..n], b.staged, self.rows, b.h, self.lengths[0..n], &.{});
    }

    fn encodeAttention(self: *const Layout, chain: *Chain, ws: *Workspace, layer: usize, sa: *const weights.SparseAttention, x: Buffer, y: Buffer) !void {
        var streams: [max_chains]attention.Stream = undefined;
        for (self.parts, 0..) |part, k| streams[k] = .{ .cache = part.state.layers[layer].sparse, .pos = part.state.pos };
        const n = self.parts.len;
        try attention.encodeChains(ws, chain.model.pipelines.attention, sa, streams[0..n], self.lengths[0..n], x, y, if (self.rows >= 5) &chain.prepared else null);
    }

    fn convolve(self: *const Layout, chain: *Chain, ws: *Workspace, layer: usize, qkv: Buffer, filter: Buffer) !void {
        const banks = &chain.journal[layer].banks;
        const bank = &banks[chain.bank ^ 1];
        const eps = try ws.f32buf(@floatCast(1e-6 / 128.0));
        for (self.parts, 0..) |part, k| {
            const old = part.cursor;
            const input = if (old.accepted == 0) part.state.layers[layer].linear.conv else banks[chain.bank].raw;
            const region = self.regions[k];
            const row = region.row * conv_row;
            try gpu.dispatchAt(ws, chain.prep, &.{ qkv, input, filter, bank.raw, bank.conv, eps, try ws.u32buf(old.accepted) }, &.{
                row, old.region.raw() * conv_row, 0, region.raw() * conv_row, row, 0, 0,
            }, 64 * 32, 32, self.lengths[k]);
        }
    }

    fn recurrent(self: *const Layout, chain: *Chain, ws: *Workspace, layer: usize, pipeline: metal.Pipeline, beta: Buffer, core: Buffer, z: Buffer, norm: Buffer, fuse: bool, pack: bool) !void {
        const banks = &chain.journal[layer].banks;
        const bank = &banks[chain.bank ^ 1];
        const old = &banks[chain.bank];
        const stride: u32 = if (pack) Inputs.bytes(4096) else 8192;
        for (self.parts, 0..) |part, k| {
            const from = part.cursor.region.row;
            const to = self.regions[k].row;
            try gpu.dispatchAt(ws, pipeline, &.{
                bank.conv, bank.decay, beta,      part.state.layers[layer].linear.recurrent, core,                                bank.raw,
                old.conv,  old.decay,  old.delta, bank.delta,                                try ws.u32buf(part.cursor.accepted), try ws.u32buf(self.lengths[k]),
                z,         norm,
            }, &.{
                to * conv_row,   to * 128,   to * 64,      0,          to * stride, 0,
                from * conv_row, from * 128, from * 16384, to * 16384, 0,           0,
                to * 8192,       0,
            }, 32768, if (fuse) 1024 else 128, 1);
        }
    }
};

const Bank = struct {
    raw: Buffer,
    conv: Buffer,
    decay: Buffer,
    delta: Buffer,

    fn init(d: *metal.Device, rows: usize) !Bank {
        var raw = try d.createPrivateBuffer(max_chains * gdn.conv_state_bytes + rows * 16384);
        errdefer raw.destroy();
        var conv = try d.createPrivateBuffer(rows * 16384);
        errdefer conv.destroy();
        var decay = try d.createPrivateBuffer(rows * 128);
        errdefer decay.destroy();
        return .{ .raw = raw, .conv = conv, .decay = decay, .delta = try d.createPrivateBuffer(rows * 4096 * 4) };
    }
    fn deinit(self: *Bank) void {
        self.raw.destroy();
        self.conv.destroy();
        self.decay.destroy();
        self.delta.destroy();
    }
};
const Journal = struct {
    banks: [2]Bank,
    checkpoints: ?Buffer,
    fn init(d: *metal.Device, save: bool, rows: usize) !Journal {
        var a = try Bank.init(d, rows);
        errdefer a.deinit();
        var b = try Bank.init(d, rows);
        errdefer b.deinit();
        return .{ .banks = .{ a, b }, .checkpoints = if (save) try d.createPrivateBuffer(width * gdn.recurrent_state_bytes) else null };
    }
    fn deinit(self: *Journal) void {
        if (self.checkpoints) |*b| b.destroy();
        for (&self.banks) |*b| b.deinit();
    }
};

const Prefix = struct {
    staged: Buffer,
    h: Buffer,
    x: Buffer,
    y: Buffer,
    inject: Buffer,
    fn allocate(ws: *Workspace, count: u32) !Prefix {
        return .{ .staged = try ws.scratch(count * @sizeOf(ple.Staged)), .h = try ws.scratch(count * inv.hc_dim * 2), .x = try ws.scratch(count * inv.hidden * 2), .y = try ws.scratch(count * inv.hidden * 2), .inject = try ws.scratch(count * inv.hc_count * 2) };
    }
};
pub const Chain = struct {
    waiting: ?metal.PendingCommandBuffer,
    early: Prefix,
    model: *const q.Model,
    device: *metal.Device,
    queue: *metal.Queue,
    pools: []metal.ScratchPool,
    mode: Mode,
    split: u32,
    logits: Buffer,
    next: Buffer,
    conv: [2]Buffer,
    prev: u32,
    bank: u1,
    epoch: u64,
    prep: metal.Pipeline,
    advance: metal.Pipeline,
    recurrent: metal.Pipeline,
    normalized: metal.Pipeline,
    packed_norm: metal.Pipeline,
    flush: metal.Pipeline,
    journal: [layers]Journal,
    groups: moe.Groups,
    prepared: Inputs,
    history: [layers][8]gdn.State,
    // Read back plans in audits only. Timing always uses normal GPU scratch.
    audit_plans: ?*[layers]Buffer,
    pub fn grouping(self: *const Chain, n: usize) bool {
        return self.mode == .grouped or (self.mode == .adaptive and n >= 4);
    }

    pub fn init(self: *Chain, m: *const q.Model, d: *metal.Device, lib: metal.Library, queue: *metal.Queue, pools: []metal.ScratchPool, mode: Mode, split: u32) !void {
        if (m.resident == null or !m.pipelines.linear.family.m5Ultra() or pools.len < 2) return error.BadConfiguration;
        self.model = m;
        self.waiting = null;
        self.device = d;
        self.queue = queue;
        self.pools = pools;
        self.mode = mode;
        self.prepared = try Inputs.init(d, lib, queue);
        errdefer self.prepared.deinit();
        // Long copies use the same compact expert plan as a wide batch.
        // Attention and recurrent updates still follow one causal sequence.
        self.groups = if (mode == .adaptive) try moe.Groups.initBatch(d, lib) else try moe.Groups.init(d, lib);
        self.audit_plans = null;
        errdefer self.groups.deinit();
        self.prep = try d.createPipeline(lib, "verify_conv");
        errdefer self.prep.destroy();
        self.advance = try d.createPipeline(lib, "verify_step");
        errdefer self.advance.destroy();
        self.recurrent = try d.createPipeline(lib, if (mode == .store) "verify_store" else "verify_retain");
        errdefer self.recurrent.destroy();
        self.normalized = try d.createPipeline(lib, "verify_norm");
        errdefer self.normalized.destroy();
        self.packed_norm = try d.createPipeline(lib, "verify_pack_norm");
        errdefer self.packed_norm.destroy();
        if (self.packed_norm.maxThreads() < 1024 or self.normalized.maxThreads() < 1024) return error.UnsupportedVerifier;
        self.flush = try d.createPipeline(lib, "verify_flush");
        errdefer self.flush.destroy();
        self.split = split;
        try self.allocateRows(width);
    }

    pub fn capacity(self: *const Chain) usize {
        return self.next.length / @sizeOf(u32);
    }

    // Replace only the mutable buffers at startup. If any allocation
    // fails, the original verifier still serves a full 64-row pass.
    pub fn expandBatch(self: *Chain) !void {
        if (self.mode != .adaptive or self.epoch != 0 or self.waiting != null or self.audit_plans != null) return error.BadConfiguration;
        if (self.capacity() == batch_width) return;
        var expanded = self.*;
        try expanded.allocateRows(batch_width);
        self.freeStorage();
        self.* = expanded;
    }

    fn allocateRows(self: *Chain, rows: usize) !void {
        const d = self.device;
        const mode = self.mode;
        self.next = try d.createSharedBuffer(rows * 4);
        errdefer self.next.destroy();
        self.logits = try d.createSharedBuffer(rows * logit_bytes);
        errdefer self.logits.destroy();
        self.bank = 0;
        self.epoch = 0;
        self.prev = 0;
        for (&self.conv, 0..) |*buf, index| {
            errdefer for (self.conv[0..index]) |*done| done.destroy();
            buf.* = try d.createSharedBuffer(max_chains * ple.conv_state_bytes + rows * inv.hc_dim * 2);
        }
        errdefer for (&self.conv) |*buf| buf.destroy();
        for (&self.history, 0..) |*l, i| {
            if (!inv.isLinear(i)) continue;
            errdefer self.freeHistory(i);
            if (mode.chained()) {
                self.journal[i] = try Journal.init(d, mode == .store, rows);
                continue;
            }
            for (l, 0..) |*row, j| {
                errdefer freeRows(l[0..j]);
                row.conv = try d.createSharedBuffer(gdn.conv_state_bytes + if (mode != .plain and j < 2) @as(usize, width * 16384) else 0);
                errdefer row.conv.destroy();
                row.recurrent = try d.createSharedBuffer(gdn.recurrent_state_bytes);
            }
        }
    }

    fn freeRows(rows: []gdn.State) void {
        for (rows) |*r| {
            r.recurrent.destroy();
            r.conv.destroy();
        }
    }
    fn freeHistory(self: *Chain, n: usize) void {
        for (self.history[0..n], 0..) |*l, i| if (inv.isLinear(i)) {
            if (self.mode.chained()) self.journal[i].deinit() else freeRows(l);
        };
    }
    pub fn deinit(self: *Chain) void {
        self.freeStorage();
        self.prep.destroy();
        self.prepared.deinit();
        self.groups.deinit();
        self.advance.destroy();
        self.recurrent.destroy();
        self.normalized.destroy();
        self.packed_norm.destroy();
        self.flush.destroy();
    }
    fn freeStorage(self: *Chain) void {
        self.freeHistory(layers);
        self.next.destroy();
        self.logits.destroy();
        for (&self.conv) |*buf| buf.destroy();
    }
    pub fn rowLogits(self: *Chain, i: usize) []const u8 {
        return self.logits.slice(u8)[i * logit_bytes ..][0..logit_bytes];
    }

    // All k rows use the same projections as independent decoding. For
    // the control, each row consumes its predecessor's two rolling states
    // and produces a complete replacement. The CPU can retain any prefix.
    fn sequential(self: *Chain, ws: *Workspace, s: gdn.State, i: usize, la: *const weights.LinearAttention, x: Buffer, y: Buffer, count: u32, layout: ?*const Layout) !void {
        const p = self.model.pipelines.gdn;
        const qkv = try ws.scratch(count * 8192 * 2);
        const z = try ws.scratch(count * 4096 * 2);
        const g = if (self.mode.chained()) self.journal[i].banks[self.bank ^ 1].decay else try ws.scratch(count * 32 * 4);
        const beta = try ws.scratch(count * 32 * 2);
        const reuse = self.mode == .adaptive and count >= 3;
        const pack_norm = reuse and !self.prepared.wide(count);
        const normed = try ws.scratch(if (pack_norm) Inputs.bytes(count * 4096) else count * 4096 * 2);
        const a = la.in_a;
        const b = la.in_b;
        const input_x = if (reuse) try self.prepared.prepareDense(ws, x, count, inv.hidden) else x;
        if (reuse) ws.barrier();
        // Gate projections read the original input. Issue them alongside
        // the wide projection so both can use the same consumer barrier.
        try gpu.dispatchRows(ws, p.project_gates, &.{
            a.weight, a.scales,     a.biases,   b.weight, b.scales, b.biases,
            x,        la.a_log_f32, la.dt_bias, g,        beta,
        }, 32 * 32, 32, count);
        if (reuse) try self.prepared.project(ws, la.in_qkv, input_x, count, qkv, false) else try linear.encodeBatch(ws, p.linear, la.in_qkv, x, count, qkv);
        if (self.mode.chained()) {
            const j = &self.journal[i];
            const old = &j.banks[self.bank];
            const bank = &j.banks[self.bank ^ 1];
            const fuse = self.mode == .adaptive and (if (layout) |l| l.longest else count) <= 8;
            const core = if (fuse) normed else try ws.scratch(count * 8192);
            const accepted = try ws.u32buf(self.prev);
            const input = if (self.prev == 0) s.conv else old.raw;
            ws.barrier();
            if (layout) |l| {
                try l.convolve(self, ws, i, qkv, la.conv_weight);
            } else try gpu.dispatchRows(ws, self.prep, &.{ qkv, input, la.conv_weight, bank.raw, bank.conv, try ws.f32buf(@floatCast(1e-6 / 128.0)), accepted }, 64 * 32, 32, count);
            if (reuse) {
                try self.prepared.project(ws, la.in_z, input_x, count, z, false);
            } else try linear.encodeBatch(ws, p.linear, la.in_z, x, count, z);
            ws.barrier();
            const recurrence = if (!fuse) self.recurrent else if (pack_norm) self.packed_norm else self.normalized;
            if (layout) |l| {
                try l.recurrent(self, ws, i, recurrence, beta, core, z, la.norm, fuse, fuse and pack_norm);
            } else try ws.cmd.dispatch1DWithThreadgroup(recurrence, &.{
                bank.conv, g, beta, s.recurrent, core, j.checkpoints orelse bank.raw, old.conv, old.decay, old.delta, bank.delta, accepted, try ws.u32buf(count), z, la.norm,
            }, 32768, if (fuse) 1024 else 128);
            ws.barrier();
            if (!fuse) {
                try ws.cmd.dispatch1DWithThreadgroup(if (pack_norm) self.prepared.norm else p.norm, &.{ core, z, la.norm, normed, try ws.f32buf(1e-6) }, count * 32 * 32, 32);
                ws.barrier();
            }
            if (reuse) {
                const packed_y = if (pack_norm) normed else try self.prepared.prepareDense(ws, normed, count, 4096);
                if (!pack_norm) ws.barrier();
                return self.prepared.project(ws, la.out_proj, packed_y, count, y, false);
            }
            return linear.encodeBatch(ws, p.linear, la.out_proj, normed, count, y);
        }
        if (self.mode == .rolling) {
            const conv = try ws.scratch(count * 16384);
            const core = try ws.scratch(count * 8192);
            const bank = self.history[i][self.bank ^ 1].conv;
            const input = if (self.prev == 0) s.conv else self.history[i][self.bank].conv;
            ws.barrier();
            try gpu.dispatchRows(ws, self.prep, &.{ qkv, input, la.conv_weight, bank, conv, try ws.f32buf(@floatCast(1e-6 / 128.0)), try ws.u32buf(self.prev) }, 64 * 32, 32, count);
            try linear.encodeBatch(ws, p.linear, la.in_z, x, count, z);
            var previous = s.recurrent;
            for (self.history[i][0..count], 0..) |dst, row| {
                ws.barrier();
                try gpu.dispatchRow(ws, self.advance, row, &.{ conv, g, beta, previous, core, dst.recurrent }, &.{ 16384, 128, 64, 0, 8192, 0 }, 32768, 128);
                previous = dst.recurrent;
            }
            ws.barrier();
            try ws.cmd.dispatch1DWithThreadgroup(p.norm, &.{ core, z, la.norm, normed, try ws.f32buf(1e-6) }, count * 32 * 32, 32);
            ws.barrier();
            return linear.encodeBatch(ws, p.linear, la.out_proj, normed, count, y);
        }
        try linear.encodeBatch(ws, p.linear, la.in_z, x, count, z);
        var src = s;
        for (self.history[i][0..count], 0..) |dst, row| {
            ws.barrier();
            try gpu.dispatchRow(ws, p.recurrence_norm_next, row, &.{
                qkv,           g,        beta,           src.recurrent, normed,                                  try ws.u32buf(1), z, la.norm, try ws.f32buf(1e-6),
                dst.recurrent, src.conv, la.conv_weight, dst.conv,      try ws.f32buf(@floatCast(1e-6 / 128.0)),
            }, &.{ 16384, 128, 64, 0, 8192, 0, 8192, 0, 0, 0, 0, 0, 0, 0 }, 32 * 1024, 1024);
            src = dst;
        }
        ws.barrier();
        try linear.encodeBatch(ws, p.linear, la.out_proj, normed, count, y);
    }

    fn head(self: *Chain, ws: *Workspace, x: Buffer, count: u32) !void {
        const p = &self.model.pipelines;
        const partial = try ws.scratch(count * 32 * 8);
        const best = try ws.scratch(count * 512 * 8);
        const lse = try ws.scratch(count * 2);
        const vocab = try ws.u32buf(inv.vocab);
        const tiles = try ws.u32buf(512);
        if (self.mode == .adaptive) {
            const projected = try self.prepared.prepareDense(ws, x, count, inv.hidden);
            ws.barrier();
            try self.prepared.project(ws, self.model.weights.lm_head, projected, count, self.logits, true);
        } else try linear.encodeBatch(ws, p.linear, self.model.weights.lm_head, x, count, self.logits);
        ws.barrier();
        try gpu.dispatchRows(ws, p.lse_tiles, &.{ self.logits, partial, vocab }, 1024, 32, count);
        ws.barrier();
        try gpu.dispatchRows(ws, p.arg_tiles, &.{ self.logits, partial, best, vocab, lse }, 512 * 32, 32, count);
        ws.barrier();
        try gpu.dispatchRows(ws, p.arg_merge, &.{ best, self.next, tiles }, 32, 32, count);
    }

    pub fn start(self: *Chain, s: *q.State, anchor: u32, result: Buffer, stage: metal.Pipeline) !void {
        std.debug.assert(self.waiting == null and self.mode == .adaptive);
        var ws = try Workspace.beginConcurrentWithScratchPool(self.device, self.queue, &self.pools[0]);
        ws.reuse_scalars = true;
        ws.grow_intermediates = true;
        {
            errdefer ws.abort();
            const ids = try ws.scratch(10 * 4);
            const src = try ws.valueBuf([3]u32, .{ s.ple.history[0], s.ple.history[1], anchor });
            try ws.cmd.dispatch1DWithThreadgroup(stage, &.{ result, src, ids }, 32, 32);
            ws.barrier();
            self.early = try Prefix.allocate(&ws, 8);
            try self.model.resident.?.encodeIds(&ws, ids, 8, self.early.h, self.early.staged);
            try self.layersFrom(&ws, null, s, 8, self.early, 0, null);
        }
        self.waiting = ws.commitPooled();
    }
    pub fn cancelEarly(self: *Chain) void {
        if (self.waiting) |*cmd| cmd.wait() catch {};
        self.waiting = null;
    }
    fn encode(self: *Chain, ws: *Workspace, pending: *Pending, state: *q.State, ids: []const u32) !void {
        const count: u32 = @intCast(ids.len);
        if (self.waiting) |cmd| {
            self.waiting = null;
            std.debug.assert(count <= 8);
            pending.list[0] = cmd;
            pending.n = 1;
            return self.layersFrom(ws, pending, state, count, self.early, 1, null);
        }
        const b = try Prefix.allocate(ws, count);
        try self.model.resident.?.encodePrompt(ws, state.ple.history, ids, b.h, b.staged);
        if (state.capture != null) try pending.submit(ws);
        return self.layersFrom(ws, pending, state, count, b, 0, null);
    }
    fn layersFrom(self: *Chain, ws: *Workspace, after: ?*Pending, state: *q.State, count: u32, b: Prefix, begin: usize, layout: ?*const Layout) !void {
        const p = &self.model.pipelines;
        const w = self.model.weights;
        const staged = b.staged;
        // Beyond two 32-row tiles, the wide input pack also pays for
        // itself in the low-rank mixer.
        const mix: hyper.Mode = .{ .batch = if (count > width) &self.prepared else null };
        const h = b.h;
        const x = b.x;
        const y = b.y;
        const inject = b.inject;
        const residual: hyper.Residual = .{ .y = y, .inject = inject };
        // Prefix buffers and residuals stay live for the full chain.
        // Only private stage temporaries above this mark can be reused
        // after a barrier. Constants live through all submissions.
        const mark = ws.scratchMark();
        for (&w.layers, &state.layers, 0..) |*layer, *ls, i| {
            if (i < begin) continue;
            if (layer.ple) |*pl| {
                if (i != 0) {
                    try hyper.encodeInject(ws, p.hyper, count, h, y, inject);
                    ws.barrier();
                    ws.resetReusableScratchTo(mark);
                }
                if (layout) |l| {
                    try l.encodePle(self, ws, pl, b);
                } else try ple.encodeBatch(ws, p.ple, pl, &.{.{
                    .src = if (self.prev == 0) state.ple.conv else self.conv[self.bank],
                    .dst = self.conv[self.bank ^ 1],
                    .accepted = self.prev,
                }}, staged, count, h);
                ws.barrier();
                ws.resetReusableScratchTo(mark);
            }
            try hyper.encode(ws, p.hyper, &layer.attn_hc, count, h, x, inject, if (i == 0 or layer.ple != null) null else residual, mix);
            ws.barrier();
            ws.resetReusableScratchTo(mark);
            if (layout) |l| {
                if (i >= 20 and i <= 36 and i % 4 == 0) for (l.parts, 0..) |part, k| {
                    if (part.state.capture) |tap| try tap.collectAt(ws, i, x, part.state.pos, l.lengths[k], l.regions[k].row);
                };
            } else if (state.capture) |tap| try tap.collect(ws, i, x, state.pos, count);
            switch (layer.mixer) {
                .linear => |*la| try self.sequential(ws, ls.linear, i, la, x, y, count, layout),
                .sparse => |*sa| if (layout) |l|
                    try l.encodeAttention(self, ws, i, sa, x, y)
                else
                    try attention.encodeChain(ws, p.attention, sa, ls.sparse, state.pos, count, x, y, if (self.mode == .adaptive and count >= 5) &self.prepared else null),
            }
            ws.barrier();
            ws.resetReusableScratchTo(mark);
            try hyper.encode(ws, p.hyper, &layer.mlp_hc, count, h, x, inject, residual, mix);
            ws.barrier();
            ws.resetReusableScratchTo(mark);
            self.groups.audit_plan = if (self.audit_plans) |buffers| buffers[i] else null;
            try moe.encodeVerify(ws, p.moe, &layer.moe, x, count, y, if (self.grouping(count)) &self.groups else null, if (self.mode == .adaptive or self.mode == .grouped) &self.prepared else null);
            ws.barrier();
            ws.resetReusableScratchTo(mark);
            const pending = after orelse {
                if (i == 0) return;
                continue;
            };
            if (self.split == 1) {
                if (state.capture != null) {
                    if (i == begin or i == 2 or i == 5 or i == 12 or i == 25) try pending.submit(ws);
                } else if (i == 0 or i == 2 or i == 6 or i == 14 or i == 27) try pending.submit(ws);
            } else if (self.split == 2) {
                if (i == 1 or i == 6 or i == 17) try pending.submit(ws);
            } else if (self.split != 0 and i + 1 < layers and (i + 1) % self.split == 0) try pending.submit(ws);
        }
        try hyper.encode(ws, p.hyper, &w.final_mixer, count, h, x, null, residual, mix);
        ws.barrier();
        ws.resetReusableScratchTo(mark);
        try self.head(ws, x, count);
    }

    fn keep(self: *Chain, state: *q.State, ids: []const u32, n: usize) void {
        for (&state.layers, 0..) |*l, i| {
            if (!inv.isLinear(i)) continue;
            if (self.mode.chained()) continue;
            if (self.mode == .plain) {
                std.mem.swap(gdn.State, &l.linear, &self.history[i][n - 1]);
            } else {
                std.mem.swap(Buffer, &l.linear.recurrent, &self.history[i][n - 1].recurrent);
            }
        }
        self.prev = @intCast(n);
        self.bank ^= 1;
        self.epoch +%= 1;
        state.ple.history = .{ if (n == 1) state.ple.history[1] else ids[n - 2], ids[n - 1] };
        state.pos += @intCast(n);
    }

    pub fn verify(self: *Chain, state: *q.State, anchor: u32, proposals: []const u32, limit: usize) !Result {
        return self.verifyThen(state, anchor, proposals, limit, null, null);
    }

    fn choose(self: *Chain, row: usize, input: []const u32, predictions: []u32, limit: usize, selection: Selection) u32 {
        const logits: []u16 = if (selection.needsHost()) self.logits.slice(u16) else &.{};
        return chooseRows(logits, row, input, predictions, limit, selection);
    }

    /// A proposal is just a guess. Draw from each target distribution in
    /// order until the first mismatch, including that correction. Unreachable
    /// rows must never change the RNG or penalties of a later position.
    fn chooseRows(logits: []u16, row: usize, input: []const u32, predictions: []u32, limit: usize, selection: Selection) u32 {
        const count = @min(input.len, limit);
        var n: u32 = 0;
        while (n < count) {
            const choice = selection.at(n);
            if (choice.needsHost()) {
                const scores = logits[(row + n) * inv.vocab ..][0..inv.vocab];
                predictions[n] = choice.pick(scores, predictions[n]);
            }
            n += 1;
            if (n < count and predictions[n - 1] != input[n]) break;
        }
        return n;
    }

    pub fn verifyThen(self: *Chain, state: *q.State, anchor: u32, proposals: []const u32, limit: usize, sampler: ?*Sampler, after: anytype) !Result {
        if (proposals.len < 1 or proposals.len >= width or limit == 0) return error.InvalidBatch;
        const count = proposals.len + 1;
        if (count > 8 and self.mode != .adaptive) return error.InvalidBatch;
        if (count > state.capacity -| state.pos) return error.ContextFull;
        var input: [width]u32 = undefined;
        input[0] = anchor;
        @memcpy(input[1..count], proposals);
        for (input[0..count]) |t| if (t >= inv.vocab) return error.InvalidToken;
        const entered = prg_chain_clock();
        var pending: Pending = .{};
        defer pending.drain();
        var ws = try Workspace.beginConcurrentWithScratchPool(self.device, self.queue, &self.pools[1]);
        ws.reuse_scalars = true;
        // Only the early layer and the drafter can overlap a round.
        // All completed rounds reuse pool 1, regardless of width.
        ws.grow_intermediates = true;
        {
            errdefer ws.abort();
            try self.encode(&ws, &pending, state, input[0..count]);
        }
        pending.list[pending.n] = ws.commitPooled();
        pending.n += 1;
        var result: Result = .{ .accepted = 1, .next = @splat(0), .stats = .{} };
        result.stats.entered = entered;
        result.stats.ready = pending.ready;
        result.stats.sent = pending.sent;
        result.stats.committed = prg_chain_clock();
        var staged: ?@import("dflash.zig").Lookahead.Prepared = null;
        errdefer if (staged) |*work| work.abort();
        if (comptime @TypeOf(after) != @TypeOf(null)) {
            if (limit > count) {
                if (sampler == null) {
                    try after.submit(self.device, self.queue, self.next, state.pos, proposals);
                } else {
                    staged = try after.prepare(self.device, self.queue);
                }
            }
        }
        try pending.wait(&result.stats);
        result.stats.returned = prg_chain_clock();
        @memcpy(result.next[0..count], self.next.slice(u32)[0..count]);
        // Commit the input rows generating the visible outputs. The final
        // output is the corrected or bonus token (next round's anchor).
        result.accepted = self.choose(0, input[0..count], result.next[0..count], limit, .{ .sampler = sampler });
        self.keep(state, input[0..count], result.accepted);
        if (comptime @TypeOf(after) != @TypeOf(null)) {
            if (staged) |*work| work.submit(after, result.next[result.accepted - 1], state.pos, result.accepted);
        }
        result.stats.done = prg_chain_clock();
        return result;
    }

    /// Verify disjoint causal ranges in one pass through the target.
    /// All continuing parts must participate on every call. An error in
    /// a submitted pass invalidates every state submitted to that pass.
    pub fn verifyBatch(self: *Chain, parts: []const Part) !Stats {
        return self.verifyBatchThen(parts, null);
    }

    pub fn verifyBatchThen(self: *Chain, parts: []const Part, after: anytype) !Stats {
        if (self.mode != .adaptive or self.prev != 0 or self.waiting != null) return error.InvalidBatch;
        const layout = try Layout.init(parts, self.epoch, self.capacity());
        var pending: Pending = .{};
        defer pending.drain();
        var ws = try Workspace.beginConcurrentWithScratchPool(self.device, self.queue, &self.pools[1]);
        ws.reuse_scalars = true;
        ws.grow_intermediates = true;
        {
            errdefer ws.abort();
            const b = try Prefix.allocate(&ws, layout.rows);
            for (parts, 0..) |part, i| {
                try self.model.resident.?.encodePromptAt(&ws, part.state.ple.history, part.ids, b.h, b.staged, layout.regions[i].row);
            }
            try pending.submit(&ws);
            try self.layersFrom(&ws, &pending, parts[0].state, layout.rows, b, 0, &layout);
        }
        pending.list[pending.n] = ws.commitPooled();
        pending.n += 1;
        // next and all captured rows are ordered ahead of this command
        // on the same queue. CPU submission overlaps the last target layers.
        if (comptime @TypeOf(after) != @TypeOf(null)) try after.submit(self.next);
        var stats: Stats = .{};
        try pending.wait(&stats);
        self.bank ^= 1;
        self.epoch +%= 1;
        const next = self.next.slice(u32);
        for (parts, 0..) |part, i| {
            const region = layout.regions[i];
            const predictions = next[region.row..][0..part.ids.len];
            const n = self.choose(region.row, part.ids, predictions, part.limit, part.selection);
            part.cursor.* = .{ .region = region, .accepted = n, .epoch = self.epoch };
            const state = part.state;
            state.ple.history = .{ if (n == 1) state.ple.history[1] else part.ids[n - 2], part.ids[n - 1] };
            state.pos += n;
        }
        return stats;
    }

    pub fn acceptedTokens(self: *const Chain, cursor: Cursor) []const u32 {
        std.debug.assert(cursor.epoch == self.epoch);
        return self.next.slice(u32)[cursor.first()..][0..cursor.accepted];
    }

    /// Resolve only this stream's retained updates. Other streams remain
    /// in the same bank, ready to continue in any order.
    pub fn finishPart(self: *Chain, state: *q.State, cursor: *Cursor) !void {
        if (cursor.accepted == 0) return;
        if (cursor.epoch != self.epoch) return error.StaleVerifierState;
        const row = cursor.region.row;
        var ws = try Workspace.beginConcurrentWithScratchPool(self.device, self.queue, &self.pools[0]);
        {
            errdefer ws.abort();
            const n = try ws.u32buf(cursor.accepted);
            const replay = try ws.u32buf(1);
            for (&state.layers, 0..) |*l, i| {
                if (!inv.isLinear(i)) continue;
                const b = &self.journal[i].banks[self.bank];
                try gpu.dispatchAt(&ws, self.flush, &.{
                    l.linear.recurrent, b.conv, b.decay, b.delta, n, l.linear.conv, b.raw, b.conv, replay,
                }, &.{ 0, row * conv_row, row * 128, row * 16384, 0, 0, cursor.region.raw() * conv_row, 0, 0 }, 32768, 128, 1);
            }
        }
        try ws.commitAndWait();
        const offset = (cursor.region.pleRow() + cursor.accepted) * ple_row;
        @memcpy(state.ple.conv.slice(u8)[0..ple.conv_state_bytes], self.conv[self.bank].slice(u8)[offset..][0..ple.conv_state_bytes]);
        cursor.* = .{};
    }

    pub fn finish(self: *Chain, state: *q.State) !Stats {
        if (self.prev == 0) return .{};
        const offset = self.prev * inv.hc_dim * 2;
        var stats: Stats = .{};
        if (self.mode.chained()) {
            var ws = try Workspace.beginConcurrentWithScratchPool(self.device, self.queue, &self.pools[0]);
            {
                errdefer ws.abort();
                const n = try ws.u32buf(self.prev);
                const replay = try ws.u32buf(@intFromBool(self.mode != .store));
                for (&state.layers, 0..) |*l, i| {
                    if (!inv.isLinear(i)) continue;
                    const j = &self.journal[i];
                    const b = &j.banks[self.bank];
                    try ws.cmd.dispatch1DWithThreadgroup(self.flush, &.{
                        l.linear.recurrent, b.conv, b.decay, b.delta, n, l.linear.conv, b.raw, j.checkpoints orelse b.conv, replay,
                    }, 32768, 128);
                }
            }
            var last = ws.commitPooled();
            if (try last.waitTimed()) |t| stats.add(t);
        }
        if (self.mode == .rolling) for (&state.layers, 0..) |*l, i| {
            if (!inv.isLinear(i)) continue;
            @memcpy(l.linear.conv.slice(u8)[0..gdn.conv_state_bytes], self.history[i][self.bank].conv.slice(u8)[offset..][0..gdn.conv_state_bytes]);
        };
        @memcpy(state.ple.conv.slice(u8)[0..ple.conv_state_bytes], self.conv[self.bank].slice(u8)[offset..][0..ple.conv_state_bytes]);
        self.prev = 0;
        return stats;
    }
};

test "Qwen4 forced close protects only the retry's seed in a packed verifier" {
    const a = std.testing.allocator;
    const logits = try a.alloc(u16, 3 * inv.vocab);
    defer a.free(logits);
    @memset(logits, 0);
    const eos = @import("sampling.zig").eos;
    // A packed retry can start at a nonzero row. Give its two peers
    // different runners-up so selecting from the wrong row is visible.
    for (0..3) |row| {
        logits[row * inv.vocab + eos[0]] = 0x42c8;
        logits[row * inv.vocab + eos[1]] = 0x42c6;
        logits[row * inv.vocab + 10 + row] = 0x4248;
    }
    var sampled = try Sampler.init(a, std.testing.io, .{ .temperature = 1, .top_k = 2, .seed = 17 }, inv.vocab, &.{});
    defer sampled.deinit(a);
    for ([_]?*Sampler{ null, &sampled }) |sampler| {
        var ids = [_]u32{eos[0]} ** 3;
        for (0..3) |row| {
            const selection: Selection = .{ .sampler = if (row == 1) sampler else null, .suppress_eos = row == 1 };
            try std.testing.expectEqual(1, Chain.chooseRows(logits, row, &.{1}, ids[row..][0..1], 1, selection));
        }
        try std.testing.expectEqualSlices(u32, &.{ eos[0], 11, eos[0] }, &ids);
    }
}
