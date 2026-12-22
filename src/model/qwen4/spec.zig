//! Exact, single-stream Qwen4 verification of DFlash2 proposals.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const safetensors = @import("../safetensors.zig");
const q = @import("model.zig");
const inv = @import("inventory.zig");
const Selection = @import("sampling.zig").Selection;
const Repeater = @import("repeat.zig").Repeater;
const Lookup = @import("prompt.zig").Lookup;
const df = @import("dflash.zig");
const oracle = @import("chain.zig");
extern fn prg_chain_clock() u64;

pub const Proposal = enum { dflash, prompt, repeat };

pub const Stats = struct {
    rounds: usize = 0,
    rows: usize = 0,
    emitted: usize = 0,
    draft_ns: u64 = 0,
    draft_gpu_ns: u64 = 0,
    verify_ns: u64 = 0,
    verify_gpu_ns: u64 = 0,
    fallback: usize = 0,
    probes: usize = 0,
    ordinary: usize = 0,
    retired: bool = false,
    prompt_rounds: usize = 0,
    prompt_emitted: usize = 0,
    repeat_rounds: usize = 0,
    repeat_emitted: usize = 0,
    // Last emitted token. Its input row belongs to the regular decoder
    // when a waiting request turns a single stream into a batch.
    next_anchor: ?u32 = null,
};

// Expected verifier time on M5 Ultra in microseconds for widths 2..8.
// Selection uses a calibrated probability of reaching each successive
// position. The common cost of the drafter cancels when comparing widths.
pub const Policy = struct {
    const latency = [_]u32{ 4650, 5370, 6110, 6840, 7390, 8200, 8880 };
    const draft_us = 750;

    pub fn width(block: df.Block, rate: f32) u32 {
        var reach: f32 = 1;
        var expected: f32 = 1;
        var best: f32 = -std.math.inf(f32);
        var rows: u32 = 2;
        for (block.path, 0..) |c, i| {
            reach /= 1 + @exp(-0.7 * (@min(13.8, c.odds) - 1.0));
            expected += reach;
            const score = expected - rate * @as(f32, @floatFromInt(latency[i])) / 1000.0;
            if (score > best) {
                best = score;
                rows = @intCast(i + 2);
            }
        }
        return rows;
    }

    // Compare fixed-cost windows of 32 rounds with ordinary decode.
    // Decisions depend only on draft widths and verified token counts,
    // so preemption, tracing, and first-use costs cannot change the path.
    us: u64 = 0,
    tokens: u64 = 0,
    sampled: bool = false,
    probing: bool = false,
    fn slow(self: *Policy, rounds: usize, rows: usize, kept: usize, drafted: bool, full: bool) bool {
        self.us += if (rows <= 8) latency[rows - 2] else if (rows < 16)
            latency[6] + 640 * (rows - 8)
        else
            13900 + 425 * (rows - 16);
        if (drafted) self.us += if (full) draft_us + 170 else draft_us;
        self.tokens += kept;
        // Check expensive full-head proposals early, without forgetting
        // prior progress after a good check. A brief difficult span in an
        // otherwise predictable answer shouldn't retire the draft.
        const end = rounds % 32 == 0;
        // Sixteen straight corrections are stronger evidence than a
        // modest acceptance rate. Skip an expensive second half-window.
        const dry = self.sampled and rounds == 16 and self.tokens == rounds;
        const early = if (self.sampled) dry or (self.probing and rounds == 8) else full and rounds % 4 == 0;
        if (!end and !early) return false;
        // The time model predates CPU draws. On the Ultra, short sampled
        // rounds take about 6.1 ms versus 5.4 ms here. A nominal 229 in
        // these units corresponds to about 203 actual tokens/s. Pipelined
        // greedy decode has a higher break-even point.
        const rate: u64 = if (self.sampled) 229 else 258;
        const fallback = self.tokens * 1_000_000 < rate * self.us;
        if (end) self.* = .{ .sampled = self.sampled };
        return fallback;
    }
};

test "the full draft head retires early only on weak verified progress" {
    var weak: Policy = .{};
    var good: Policy = .{};
    var small: Policy = .{};
    for (1..5) |n| {
        try std.testing.expectEqual(n == 4, weak.slow(n, 2, 1, true, true));
        try std.testing.expect(!good.slow(n, 2, 2, true, true));
        try std.testing.expect(!small.slow(n, 2, 1, true, false));
    }
    for (5..9) |n| try std.testing.expect(!good.slow(n, 2, 1, true, true));
    for (5..33) |n| try std.testing.expectEqual(n == 32, small.slow(n, 2, 1, true, false));
}

/// A match against an older tool call often lasts only a few tokens.
/// Pay for a wide verifier only after the current copy keeps matching.
const CopyWidth = struct {
    rows: usize = 8,

    fn feedback(self: *CopyWidth, source: Proposal, width: usize, kept: usize) void {
        self.rows = if (source == .prompt and kept == width)
            @min(oracle.width, width * 2)
        else
            8;
    }
};

test "prompt guesses grow on complete matches and reset after a miss or a switch" {
    var copying: CopyWidth = .{};
    for ([_]usize{ 8, 16, 32, 64, 64 }) |width| {
        try std.testing.expectEqual(width, copying.rows);
        copying.feedback(.prompt, width, width);
    }
    copying.feedback(.prompt, 64, 5);
    try std.testing.expectEqual(8, copying.rows);
    copying.feedback(.prompt, 8, 8);
    copying.feedback(.dflash, 5, 5);
    try std.testing.expectEqual(8, copying.rows);
}

test "sampled retirement uses its own cost and checks failed re-entry early" {
    var greedy: Policy = .{};
    var sampled: Policy = .{ .sampled = true };
    var probe: Policy = .{ .sampled = true, .probing = true };
    for (1..33) |n| {
        // 42 tokens in 172.8 estimated milliseconds, between the two rates.
        const kept: usize = if (n % 3 == 0) 2 else 1;
        try std.testing.expectEqual(n == 32, greedy.slow(n, 2, kept, true, false));
        try std.testing.expect(!sampled.slow(n, 2, kept, true, false));
        if (n <= 8) try std.testing.expectEqual(n == 8, probe.slow(n, 2, 1, true, false));
    }
    var dry: Policy = .{ .sampled = true };
    for (1..17) |n| try std.testing.expectEqual(n == 16, dry.slow(n, 2, 1, true, false));
    try std.testing.expect(sampled.sampled);
    for (33..65) |n| try std.testing.expectEqual(n == 64, sampled.slow(n, 2, 1, true, true));
}

// Skip the high end of the draft vocabulary for streams that rarely
// use it. Three high token IDs within the last 32 ordinary tokens enable
// the complete head for the rest of this request. Chat control tokens
// do not count. The target always scores the entire vocabulary.
pub const Vocabulary = struct {
    recent: u32 = 0,
    pub fn include(self: *Vocabulary, draft: anytype, id: u32) void {
        if (id >= 248044 or draft.columns == inv.vocab) return;
        self.recent = (self.recent << 1) | @as(u32, @intFromBool(id >= df.short_vocab));
        if (@popCount(self.recent) >= 3) draft.columns = inv.vocab;
    }
};

pub const Spec = struct {
    chain: oracle.Chain,
    draft: df.Draft,
    // Token spellings borrowed from the target tokenizer.
    pieces: []const []const u8,
    // The direct benchmark can measure DFlash2 alone as a control.
    local_proposals: bool = true,
    pools: []metal.ScratchPool,
    gpa: std.mem.Allocator,
    // A single stream pays the fixed draft cost on every neural round.
    // The packed verifier shares it across requests and favors narrower
    // guesses. Both rates are fixed so timing noise cannot change the path.
    pub const target_per_ms: f32 = 0.43;
    const isolated_per_ms: f32 = 0.33;
    // The draft and both verifier pools retain their largest buffers.
    // Budget for a 64-row copy as well as the full draft context.
    pub const scratch_reserve = 512 << 20;

    pub fn scratchBytes(self: *const Spec) usize {
        var bytes: usize = 0;
        for (self.pools) |*pool| bytes += pool.retainedBytes();
        return bytes;
    }

    pub fn create(gpa: std.mem.Allocator, io: std.Io, model: *const q.Model, d: *metal.Device, queue: *metal.Queue, lib: metal.Library, dir: []const u8, pieces: []const []const u8) !*Spec {
        const self = try gpa.create(Spec);
        errdefer gpa.destroy(self);
        self.* = .{ .chain = undefined, .draft = undefined, .pieces = pieces, .pools = try gpa.alloc(metal.ScratchPool, 3), .gpa = gpa };
        for (self.pools) |*pool| pool.* = .{};
        errdefer self.freePools();
        var repo = try safetensors.Repository.openSingle(gpa, io, dir);
        defer repo.deinit();
        try self.draft.init(model, d, lib, &self.pools[0], &repo);
        errdefer self.draft.deinit();
        try self.draft.prepare(d, queue);
        try self.chain.init(model, d, lib, queue, self.pools[1..], .adaptive, 1);
        return self;
    }
    fn freePools(self: *Spec) void {
        for (self.pools) |*pool| pool.deinit();
        self.gpa.free(self.pools);
    }
    pub fn destroy(self: *Spec) void {
        self.chain.deinit();
        self.draft.deinit();
        self.freePools();
        self.gpa.destroy(self);
    }
    pub fn promptCapture(self: *const Spec, tokens: usize) q.Capture {
        return self.capture(@intCast(tokens -| df.window));
    }
    pub fn capture(self: *const Spec, origin: u32) q.Capture {
        return .{ .pipeline = self.draft.p.tap, .buffer = self.draft.taps, .origin = origin };
    }

    pub fn generate(self: *Spec, pools: *[2]metal.ScratchPool, s: *q.State, prompt: []const u32, limit: usize, context: anytype) !Stats {
        return self.generateWithSelection(pools, s, prompt, limit, .{}, context);
    }

    pub fn generateWithSelection(self: *Spec, pools: *[2]metal.ScratchPool, s: *q.State, prompt: []const u32, limit: usize, selection: Selection, context: anytype) !Stats {
        const c = &self.chain;
        var stats: Stats = .{};
        defer s.capture = null;
        // An interrupted request discards its private state. No speculative
        // history or past target features may carry over to a new request.
        c.prev = 0;
        defer c.prev = 0;
        if (limit == 0) return stats;
        if (limit > s.capacity -| s.pos or s.capture == null or s.capture.?.origin < (s.pos + 1 -| df.window) or s.capture.?.origin > s.pos) return error.InvalidDraftParameters;
        if (prompt.len != s.pos + 1) return error.InvalidDraftParameters;
        self.draft.origin = s.capture.?.origin;
        var vocab: Vocabulary = .{};
        self.draft.columns = df.short_vocab;
        for (prompt) |id| vocab.include(&self.draft, id);
        const first = s.choose(selection, try c.model.step(c.device, c.queue, &pools[0], s, prompt[prompt.len - 1]));
        if (comptime std.meta.hasMethod(@TypeOf(context), "observe")) context.observe(s.logits.slice(u8)[0 .. inv.vocab * 2], self.draft.taps.slice(u8)[0 .. (s.pos - s.capture.?.origin) * df.features * 2]);
        if (!try context.token(first) or limit == 1) return stats;
        var anchor = first;
        const sampler = selection.sampler;
        const use_repeat = self.local_proposals and Repeater.supported(self.pieces);
        var lookup = Lookup.init(prompt, if (self.local_proposals) oracle.width else 0);
        lookup.pieces = self.pieces;
        vocab.include(&self.draft, first);
        lookup.append(first);
        var repeat: Repeater = .{};
        if (use_repeat) repeat.append(first);
        var origin = s.capture.?.origin;
        var remaining: usize = limit - 1;
        var policy: Policy = .{ .sampled = sampler != null };
        var rounds: usize = 0;
        var cooldown: usize = 64;
        var copying: CopyWidth = .{};
        var ahead: df.Lookahead = .{ .draft = &self.draft };
        defer ahead.drain();
        defer c.cancelEarly();
        const handoff = comptime std.meta.hasMethod(@TypeOf(context), "yieldToBatch");
        // A one- or two-token answer can end well before the output cap.
        // In the server, let the target check for EOS before paying for
        // draft setup. Only extend the seed while its capture still fits.
        while (handoff and limit - remaining < 3 and s.pos - origin < df.window and !context.yieldToBatch()) {
            anchor = s.choose(.{ .sampler = sampler }, try c.model.step(c.device, c.queue, &pools[0], s, anchor));
            if (comptime std.meta.hasMethod(@TypeOf(context), "observe")) {
                const row = (s.pos - origin - 1) * df.features * 2;
                context.observe(s.logits.slice(u8)[0 .. inv.vocab * 2], self.draft.taps.slice(u8)[row..][0 .. df.features * 2]);
            }
            remaining -= 1;
            if (!try context.token(anchor) or remaining == 0) return stats;
            vocab.include(&self.draft, anchor);
            lookup.append(anchor);
            if (use_repeat) repeat.append(anchor);
        }
        while (remaining != 0) {
            // A single free input row can still produce the last output.
            if (s.capacity - s.pos == 1) break;
            const t = prg_chain_clock();
            const matches = lookup.next();
            const copied = matches[0..@min(matches.len, copying.rows - 1)];
            const span = if (use_repeat and copied.len == 0) repeat.next() else copied;
            const source: Proposal = if (copied.len != 0) .prompt else if (span.len != 0) .repeat else .dflash;
            // During non-neural proposals accumulate only verified target features.
            // Once we need DFlash2 again, project that contiguous range once.
            if (ahead.pending != null and span.len == 0 and s.capacity - s.pos >= 8)
                try c.start(s, anchor, self.draft.result, self.draft.lookup());
            var draft: ?df.Block = null;
            if (ahead.pending != null or span.len == 0 or s.pos - origin + span.len + 1 > df.window) {
                draft = if (ahead.pending != null) try ahead.receive() else try self.draft.propose(c.device, c.queue, anchor, s.pos, s.pos - origin);
                origin = s.pos;
            }
            // The early pass can already have committed the anchor state.
            // If so, consume it using exactly the proposal df_input read.
            // Starting over would apply the recurrent update twice.
            const invalid = if (draft) |d| !d.valid else false;
            if (invalid and c.waiting == null) break;
            var path: [7]u32 = undefined;
            const proposals: []const u32 = if (span.len != 0) span else blk: {
                const k = if (invalid) @as(u32, 2) else Policy.width(draft.?, isolated_per_ms);
                if (k < 2 or k > 8) return error.InvalidDraftParameters;
                for (draft.?.path, 0..) |choice, i| path[i] = choice.token;
                break :blk path[0 .. k - 1];
            };
            const width = @min(proposals.len + 1, remaining + 1, s.capacity - s.pos);
            const prior = s.ple.history;
            s.capture = self.capture(origin);
            const offset = s.pos - origin;
            const ready = prg_chain_clock();
            const result = if (span.len != 0 or invalid)
                try c.verifyThen(s, anchor, proposals[0 .. width - 1], remaining, sampler, null)
            else
                try c.verifyThen(s, anchor, proposals[0 .. width - 1], remaining, sampler, &ahead);
            const end = prg_chain_clock();
            stats.rounds += 1;
            stats.rows += width;
            stats.draft_ns += ready - t;
            stats.verify_ns += end - ready;
            if (draft) |d| stats.draft_gpu_ns += d.gpu_ns;
            copying.feedback(source, width, result.accepted);
            repeat.feedback(width, if (source == .repeat) result.accepted else 0);
            if (source == .repeat) stats.repeat_rounds += 1;
            if (source == .prompt) stats.prompt_rounds += 1;
            stats.verify_gpu_ns += result.stats.gpu;
            if (comptime std.meta.hasMethod(@TypeOf(context), "recordRound")) context.recordRound(draft, source, result, width, ready - t, end - ready);
            const count = result.accepted;
            for (result.next[0..count], 0..) |token, i| {
                if (comptime std.meta.hasMethod(@TypeOf(context), "observe")) context.observe(c.rowLogits(i), self.draft.taps.slice(u8)[(i + offset) * df.features * 2 ..][0 .. df.features * 2]);
                lookup.append(token);
                if (use_repeat) repeat.append(token);
                vocab.include(&self.draft, token);
                // A stop or cancellation can truncate a verified span.
                if (source == .prompt) stats.prompt_emitted += 1;
                if (source == .repeat) stats.repeat_emitted += 1;
                stats.emitted += 1;
                remaining -= 1;
                if (!try context.token(token) or remaining == 0) {
                    if (i + 1 < count) {
                        const consumed: u32 = @intCast(i + 1);
                        s.pos -= count - consumed;
                        c.prev = consumed;
                        s.ple.history = .{ if (i == 0) prior[1] else if (i == 1) anchor else proposals[i - 2], if (i == 0) anchor else proposals[i - 1] };
                    }
                    _ = try c.finish(s);
                    return stats;
                }
            }
            anchor = result.next[count - 1];
            if (invalid or (handoff and context.yieldToBatch())) break;
            if (comptime std.meta.hasMethod(@TypeOf(context), "forceFallback")) {
                if (context.forceFallback(stats.rounds)) break;
            }
            rounds += 1;
            if (!policy.slow(rounds, width, count, draft != null, self.draft.columns == inv.vocab)) continue;
            if (rounds < 32 and policy.tokens == rounds) cooldown = @max(cooldown, 256);
            if (!handoff or sampler == null or remaining <= cooldown + 128 or s.pos - origin + cooldown > df.window) {
                stats.retired = true;
                break;
            }

            // Flush the verified state before taking ordinary sampled steps.
            // Capture their targets in the same contiguous tap buffer. The next
            // draft projects the whole verified range, including these rows.
            if (comptime handoff) {
                ahead.drain();
                _ = try c.finish(s);
                const Pause = struct {
                    ctx: @TypeOf(context),
                    table: *Lookup,
                    vocab: *Vocabulary,
                    draft: *df.Draft,
                    repeat: ?*Repeater,
                    last: u32,
                    emitted: usize = 0,
                    stopped: bool = false,

                    pub fn token(p: *@This(), id: u32) !bool {
                        p.emitted += 1;
                        p.last = id;
                        if (!try p.ctx.token(id)) {
                            p.stopped = true;
                            return false;
                        }
                        p.table.append(id);
                        p.vocab.include(p.draft, id);
                        if (p.repeat) |rep| rep.append(id);
                        return !p.ctx.yieldToBatch();
                    }
                };
                var pause: Pause = .{ .ctx = context, .table = &lookup, .vocab = &vocab, .draft = &self.draft, .repeat = if (use_repeat) &repeat else null, .last = anchor };
                try c.model.decodeWithSelection(c.device, c.queue, pools, s, anchor, cooldown, .{ .sampler = sampler }, &pause);
                stats.ordinary += pause.emitted;
                if (pause.stopped) return stats;
                anchor = pause.last;
                remaining -= pause.emitted;
                if (pause.emitted != cooldown or context.yieldToBatch()) break;
                stats.probes += 1;
                cooldown = if (rounds > 32) 64 else @min(512, cooldown * 2);
                rounds = 0;
                policy = .{ .sampled = true, .probing = true };
            }
        }
        ahead.drain();
        s.capture = null;
        _ = try c.finish(s);
        stats.fallback = remaining;
        if (handoff) {
            stats.next_anchor = anchor;
        } else {
            const Rest = struct {
                ctx: @TypeOf(context),
                state: *q.State,
                pub fn token(self_rest: *@This(), id: u32) !bool {
                    if (comptime std.meta.hasMethod(@TypeOf(context), "observe")) self_rest.ctx.observe(self_rest.state.logits.slice(u8)[0 .. inv.vocab * 2], &.{});
                    return self_rest.ctx.token(id);
                }
            };
            var rest: Rest = .{ .ctx = context, .state = s };
            try c.model.decodeWithSelection(c.device, c.queue, pools, s, anchor, remaining, .{ .sampler = sampler }, &rest);
        }
        return stats;
    }
};
