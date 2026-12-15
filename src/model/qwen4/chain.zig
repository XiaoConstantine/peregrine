//! Isolated, same-sequence Qwen4 greedy verification for recorded proposals.
//! Callers may only observe the result once all submitted commands are done.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const q = @import("model.zig");
const inv = @import("inventory.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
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
const width = 8;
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

// Hand groups to the GPU as soon as possible. No command is encoded for
// the following round until this one has completed and been accepted.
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
            stats.add(try self.list[self.n].waitTimed() orelse return error.TimestampsUnavailable);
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

const Bank = struct {
    raw: Buffer,
    conv: Buffer,
    decay: Buffer,
    delta: Buffer,

    fn init(d: *metal.Device) !Bank {
        var raw = try d.createPrivateBuffer(gdn.conv_state_bytes + width * 16384);
        errdefer raw.destroy();
        var conv = try d.createPrivateBuffer(width * 16384);
        errdefer conv.destroy();
        var decay = try d.createPrivateBuffer(width * 128);
        errdefer decay.destroy();
        return .{ .raw = raw, .conv = conv, .decay = decay, .delta = try d.createPrivateBuffer(width * 4096 * 4) };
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
    fn init(d: *metal.Device, save: bool) !Journal {
        var a = try Bank.init(d);
        errdefer a.deinit();
        var b = try Bank.init(d);
        errdefer b.deinit();
        return .{ .banks = .{ a, b }, .checkpoints = if (save) try d.createPrivateBuffer(width * gdn.recurrent_state_bytes) else null };
    }
    fn deinit(self: *Journal) void {
        if (self.checkpoints) |*b| b.destroy();
        for (&self.banks) |*b| b.deinit();
    }
};

pub const Chain = struct {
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
    prep: metal.Pipeline,
    advance: metal.Pipeline,
    recurrent: metal.Pipeline,
    flush: metal.Pipeline,
    journal: [layers]Journal,
    groups: moe.Groups,
    history: [layers][width]gdn.State,
    // Read back plans in audits only. Timing always uses normal GPU scratch.
    audit_plans: ?*[layers]Buffer,
    pub fn grouping(self: *const Chain, n: usize) bool {
        return self.mode == .grouped or (self.mode == .adaptive and n >= 4);
    }

    pub fn init(self: *Chain, m: *const q.Model, d: *metal.Device, lib: metal.Library, queue: *metal.Queue, pools: []metal.ScratchPool, mode: Mode, split: u32) !void {
        if (m.resident == null or !m.pipelines.linear.family.m5Ultra() or pools.len != width) return error.BadConfiguration;
        self.model = m;
        self.device = d;
        self.queue = queue;
        self.pools = pools;
        self.mode = mode;
        self.groups = try moe.Groups.init(d, lib);
        self.groups.pair_only = mode == .adaptive;
        self.audit_plans = null;
        if (mode == .adaptive) self.groups.tile = 3;
        errdefer self.groups.deinit();
        self.prep = try d.createPipeline(lib, "verify_conv");
        errdefer self.prep.destroy();
        self.advance = try d.createPipeline(lib, "verify_step");
        errdefer self.advance.destroy();
        self.recurrent = try d.createPipeline(lib, if (mode == .store) "verify_store" else "verify_retain");
        errdefer self.recurrent.destroy();
        self.flush = try d.createPipeline(lib, "verify_flush");
        errdefer self.flush.destroy();
        self.split = split;
        self.next = try d.createSharedBuffer(width * 4);
        errdefer self.next.destroy();
        self.logits = try d.createSharedBuffer(width * logit_bytes);
        errdefer self.logits.destroy();
        self.bank = 0;
        self.prev = 0;
        for (&self.conv, 0..) |*buf, index| {
            errdefer for (self.conv[0..index]) |*done| done.destroy();
            buf.* = try d.createSharedBuffer(ple.conv_state_bytes + width * inv.hc_dim * 2);
        }
        errdefer for (&self.conv) |*buf| buf.destroy();
        for (&self.history, 0..) |*l, i| {
            if (!inv.isLinear(i)) continue;
            errdefer self.freeHistory(i);
            if (mode.chained()) {
                self.journal[i] = try Journal.init(d, mode == .store);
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
        self.freeHistory(layers);
        self.prep.destroy();
        self.groups.deinit();
        self.advance.destroy();
        self.recurrent.destroy();
        self.flush.destroy();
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
    fn sequential(self: *Chain, ws: *Workspace, s: gdn.State, i: usize, la: *const weights.LinearAttention, x: Buffer, y: Buffer, count: u32) !void {
        const p = self.model.pipelines.gdn;
        const qkv = try ws.scratch(count * 8192 * 2);
        const z = try ws.scratch(count * 4096 * 2);
        const g = if (self.mode.chained()) self.journal[i].banks[self.bank ^ 1].decay else try ws.scratch(count * 32 * 4);
        const beta = try ws.scratch(count * 32 * 2);
        const normed = try ws.scratch(count * 4096 * 2);
        const a = la.in_a;
        const b = la.in_b;
        try gpu.dispatchRows(ws, p.project_gates, &.{
            a.weight, a.scales,     a.biases,   b.weight, b.scales, b.biases,
            x,        la.a_log_f32, la.dt_bias, g,        beta,
        }, 32 * 32, 32, count);
        try linear.encodeBatch(ws, p.linear, la.in_qkv, x, count, qkv);
        if (self.mode.chained()) {
            const j = &self.journal[i];
            const old = &j.banks[self.bank];
            const bank = &j.banks[self.bank ^ 1];
            const core = try ws.scratch(count * 8192);
            const accepted = try ws.u32buf(self.prev);
            const input = if (self.prev == 0) s.conv else old.raw;
            ws.barrier();
            try gpu.dispatchRows(ws, self.prep, &.{ qkv, input, la.conv_weight, bank.raw, bank.conv, try ws.f32buf(@floatCast(1e-6 / 128.0)), accepted }, 64 * 32, 32, count);
            try linear.encodeBatch(ws, p.linear, la.in_z, x, count, z);
            ws.barrier();
            try ws.cmd.dispatch1DWithThreadgroup(self.recurrent, &.{
                bank.conv, g, beta, s.recurrent, core, j.checkpoints orelse bank.raw, old.conv, old.decay, old.delta, bank.delta, accepted, try ws.u32buf(count),
            }, 32768, 128);
            ws.barrier();
            try ws.cmd.dispatch1DWithThreadgroup(p.norm, &.{ core, z, la.norm, normed, try ws.f32buf(1e-6) }, count * 32 * 32, 32);
            ws.barrier();
            return linear.encodeBatch(ws, p.linear, la.out_proj, normed, count, y);
        }
        if (self.mode != .plain) {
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
        const lse = try ws.scratch(count * 4);
        const vocab = try ws.u32buf(inv.vocab);
        const tiles = try ws.u32buf(512);
        try linear.encodeBatch(ws, p.linear, self.model.weights.lm_head, x, count, self.logits);
        ws.barrier();
        for (0..count) |i| try gpu.dispatchRow(ws, p.lse_tiles, i, &.{ self.logits, partial, vocab }, &.{ logit_bytes, 32 * 8, 0 }, 1024, 32);
        ws.barrier();
        for (0..count) |i| try gpu.dispatchRow(ws, p.arg_tiles, i, &.{ self.logits, partial, best, vocab, lse }, &.{ logit_bytes, 32 * 8, 512 * 8, 0, 4 }, 512 * 32, 32);
        ws.barrier();
        for (0..count) |i| try gpu.dispatchRow(ws, p.arg_merge, i, &.{ best, self.next, tiles }, &.{ 512 * 8, 4, 0 }, 32, 32);
    }

    fn encode(self: *Chain, ws: *Workspace, pending: *Pending, state: *q.State, ids: []const u32) !void {
        const p = &self.model.pipelines;
        const w = self.model.weights;
        const count: u32 = @intCast(ids.len);
        const staged = try ws.scratch(count * @sizeOf(ple.Staged));
        const h = try ws.scratch(count * inv.hc_dim * 2);
        const x = try ws.scratch(count * inv.hidden * 2);
        const y = try ws.scratch(count * inv.hidden * 2);
        const inject = try ws.scratch(count * inv.hc_count * 2);
        try self.model.resident.?.encodePrompt(ws, state.ple.history, ids, h, staged);
        const residual: hyper.Residual = .{ .y = y, .inject = inject };
        var group_mark: ?usize = null;
        for (&w.layers, &state.layers, 0..) |*layer, *ls, i| {
            if (layer.ple) |*pl| {
                if (i != 0) {
                    try hyper.encodeInject(ws, p.hyper, count, h, y, inject);
                    ws.barrier();
                }
                try ple.encodeBatch(ws, p.ple, pl, &.{.{
                    .src = if (self.prev == 0) state.ple.conv else self.conv[self.bank],
                    .dst = self.conv[self.bank ^ 1],
                    .accepted = self.prev,
                }}, staged, count, h);
                ws.barrier();
            }
            try hyper.encodeBatch(ws, p.hyper, &layer.attn_hc, count, h, x, inject, if (i == 0 or layer.ple != null) null else residual);
            ws.barrier();
            switch (layer.mixer) {
                .linear => |*la| try self.sequential(ws, ls.linear, i, la, x, y, count),
                .sparse => |*sa| try attention.encodeChain(ws, p.attention, sa, ls.sparse, state.pos, count, x, y),
            }
            ws.barrier();
            try hyper.encodeBatch(ws, p.hyper, &layer.mlp_hc, count, h, x, inject, residual);
            ws.barrier();
            self.groups.audit_plan = if (self.audit_plans) |buffers| buffers[i] else null;
            try moe.encodeVerify(ws, p.moe, &layer.moe, x, count, y, if (self.grouping(count)) &self.groups else null);
            ws.barrier();
            if (!inv.isLinear(i) and i + 1 != layers) {
                if (group_mark) |mark| ws.resetReusableScratchTo(mark) else group_mark = ws.scratchMark();
            }
            if (self.split == 1) {
                if (i == 0 or i == 2 or i == 6 or i == 14 or i == 27) try pending.submit(ws);
            } else if (self.split == 2) {
                if (i == 1 or i == 6 or i == 17) try pending.submit(ws);
            } else if (self.split != 0 and i + 1 < layers and (i + 1) % self.split == 0) try pending.submit(ws);
        }
        try hyper.encodeBatch(ws, p.hyper, &w.final_mixer, count, h, x, null, residual);
        ws.barrier();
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
        state.ple.history = .{ if (n == 1) state.ple.history[1] else ids[n - 2], ids[n - 1] };
        state.pos += @intCast(n);
    }

    pub fn verify(self: *Chain, state: *q.State, anchor: u32, proposals: []const u32, limit: usize) !Result {
        if (proposals.len < 1 or proposals.len >= width or limit == 0) return error.InvalidBatch;
        const count = proposals.len + 1;
        if (count > state.capacity -| state.pos) return error.ContextFull;
        var input: [width]u32 = undefined;
        input[0] = anchor;
        @memcpy(input[1..count], proposals);
        for (input[0..count]) |t| if (t >= inv.vocab) return error.InvalidToken;
        const entered = prg_chain_clock();
        var pending: Pending = .{};
        defer pending.drain();
        var ws = try Workspace.beginConcurrentWithScratchPool(self.device, self.queue, &self.pools[count - 1]);
        ws.reuse_scalars = true;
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
        try pending.wait(&result.stats);
        result.stats.returned = prg_chain_clock();
        @memcpy(result.next[0..count], self.next.slice(u32)[0..count]);
        // Commit the input rows generating the visible outputs. The final
        // output is the corrected or bonus token (next round's anchor).
        while (result.accepted < @min(limit, count) and result.next[result.accepted - 1] == input[result.accepted]) result.accepted += 1;
        self.keep(state, input[0..count], result.accepted);
        result.stats.done = prg_chain_clock();
        return result;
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
            stats.add(try last.waitTimed() orelse return error.TimestampsUnavailable);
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
