//! One private scoring lane, shared only by System One requests.
//! Its memory comes from headroom above the full chat reservation. It is
//! never a batch slot, a prefix lender or a consumer of the chat KV pool.
const std = @import("std");
const gl = @import("../model/glimmer/model.zig");
const c = @import("../model/glimmer/config.zig");
const states = @import("../model/glimmer/state.zig");
const decision = @import("../model/glimmer/decision.zig");
const systemone = @import("../systemone.zig");
const Batch = @import("glimmer_batch.zig");
const Cache = @import("decision_cache.zig");
const Checkpoints = @import("glimmer_checkpoints.zig");
const max_questions = systemone.max_questions;
const now = @import("../runtime/time.zig").monotonicNowNs;

pub const Lane = struct {
    limit: usize,
    labels: decision.Labels,
    mutex: std.Io.Mutex = .init,
    // This lane never outlives its loaded model and template. Keys use
    // the full rendered IDs, including the date, not the request JSON.
    answers: Cache = .{},
    checkpoints: Checkpoints = .{},

    const answer_slots = max_questions;

    pub fn initCache(self: *Lane, a: std.mem.Allocator, context: usize, budget: usize, reserved: usize, recommended: u64) void {
        // Never trade admitted chat or decision capacity for RAM hits.
        if (budget < c.chunk or self.limit == 0) return;
        self.checkpoints = Checkpoints.init(self.limit, budget, reservation(context, self.limit));
        if (capacity(context, reserved + Cache.bytesFor(answer_slots), recommended) < self.limit) return;
        self.answers = Cache.initCount(a, answer_slots) catch .{};
    }

    pub fn deinit(self: *Lane, a: std.mem.Allocator) void {
        self.checkpoints.clear();
        self.answers.deinit(a);
    }

    fn key(self: *const Lane, q: systemone.Question, input: decision.Input, i: usize, ids: *[systemone.max_choice_options]u32) Cache.Key {
        for (q.options, 0..) |option, j| ids[j] = self.labels[systemone.labelIndex(option.label)];
        return .{
            .prefix = std.mem.sliceAsBytes(input.storage[0..input.prefix_tokens]),
            .suffix = std.mem.sliceAsBytes(input.suffixes[i]),
            .labels = ids[0..q.options.len],
            .temperature = decision.temperatures.get(q.kind),
        };
    }

    fn misses(self: *Lane, io: std.Io, questions: []const systemone.Question, input: decision.Input, indices: *[max_questions]usize, timing: *Timing) []const usize {
        var count: usize = 0;
        for (questions, 0..) |q, i| {
            var ids: [systemone.max_choice_options]u32 = undefined;
            if (self.answers.lookup(io, self.key(q, input, i, &ids), input.probabilities[i], null) != null) {
                timing.cached += 1;
                timing.reused += input.suffixes[i].len;
            } else {
                indices[count] = i;
                count += 1;
            }
        }
        if (count == 0) timing.reused += input.prefix_tokens;
        return indices[0..count];
    }

    /// The model's reservation includes every worker, draft, workspace
    /// and the entire sparse pool, including stripes not mapped yet.
    /// Reserve the worst private window, retry bank and layer yields.
    fn reservation(context: usize, tokens: usize) usize {
        return states.bytes(tokens, true, false) + states.retryBytes(false) + gl.State.activationBytes(context);
    }

    pub fn capacity(context: usize, reserved: usize, recommended: u64) usize {
        const fixed = reservation(context, 0);
        const free = recommended -| reserved -| fixed;
        return @min(context, free / states.per_token);
    }

    pub fn run(self: *Lane, batch: *Batch, target: anytype, questions: []const systemone.Question, input: decision.Input) !Timing {
        if (input.storage.len > self.limit) return error.DecisionCapacity;
        const queued = now();
        if (!target.connected()) return error.ConnectionResetByPeer;
        var indices: [max_questions]usize = undefined;
        var timing: Timing = .{};
        // Hits can bypass a long score in progress. If anything was
        // missing, recheck under the lane lock after the owner publishes.
        if (!self.mutex.tryLock()) {
            if (self.misses(batch.io, questions, input, &indices, &timing).len == 0) return timing;
            timing = .{};
            self.mutex.lockUncancelable(batch.io);
        }
        defer self.mutex.unlock(batch.io);
        if (!target.connected()) return error.ConnectionResetByPeer;
        const work = self.misses(batch.io, questions, input, &indices, &timing);
        if (work.len == 0) {
            timing.queue_ns = now() -| queued;
            return timing;
        }

        // Only allocation, destruction and actual forwards need GPU
        // tickets. The lane mutex exclusively owns any retained state.
        // A hit need not wait behind a decoder merely to bind it.
        const checkpoint = target.checkpoint(self, input.prompt(work[0]), input.storage.len, work.len);
        const retained = blk: {
            const allocate = checkpoint == null or !checkpoint.?.ready;
            if (allocate) batch.beginChunk();
            defer if (allocate) batch.leave();
            if (!target.connected()) return error.ConnectionResetByPeer;
            timing.queue_ns = now() -| queued;
            const multiple = work.len > 1;
            // A cacheable terminal row needs a following slot. Leave it
            // room unless the request itself fills the reservation.
            const size = if (multiple) @min(self.limit, @max(input.storage.len, c.chunk) + 1) else input.storage.len;
            // Keep the complete shared chunks even if a later question
            // spans several more. Compatible partial tiles are restored
            // by the same cold-equivalent rules used for ordinary chat.
            const edge = input.prefix_tokens / c.chunk * c.chunk;
            const budget = if (multiple) @max(c.chunk, edge + c.chunk - 1) else 0;
            const transfer = checkpoint != null and checkpoint.?.transfer;
            const start = if (transfer) now() else 0;
            const keep = try target.open(self, checkpoint, size, budget);
            if (transfer) timing.score_ns += now() -| start;
            break :blk keep;
        };
        var complete = false;
        defer {
            const destroy = !retained;
            if (destroy) batch.beginChunk();
            defer if (destroy) batch.leave();
            target.close(complete);
        }

        var at: usize = 0;
        while (at < work.len) {
            const width = target.plan(input, work[at..]);
            const ids = input.prompt(work[at]);
            var p: gl.Prefill = .{};
            var first = true;
            while (true) {
                const submitted = now();
                const competing = batch.beginPrompt();
                defer batch.leave();
                timing.queue_ns += now() -| submitted;
                if (!target.connected()) return error.ConnectionResetByPeer;
                if (try target.turn(ids, first, &p, competing)) break;
                first = false;
            }
            timing.score_ns += p.elapsed_ns;
            timing.yields += p.yields;
            timing.fused += p.fused_markers;
            timing.width = @max(timing.width, width);
            if (!target.connected()) return error.ConnectionResetByPeer;
            for (work[at..][0..width], 0..) |i, row| {
                const reused = if (row == 0) p.reused else p.shared;
                timing.forwarded += input.prefix_tokens + input.suffixes[i].len - reused;
                // Charge the shared prefix once, even when several
                // questions reuse the same KV rows inside this request.
                timing.reused += if (at + row == 0) reused else reused -| input.prefix_tokens;
                try decision.score(questions[i], &self.labels, target.row(row), input.probabilities[i]);
            }
            at += width;
        }
        complete = true;
        // A failed or disconnected group never publishes partial results.
        for (work) |i| {
            var ids: [systemone.max_choice_options]u32 = undefined;
            const k = self.key(questions[i], input, i, &ids);
            self.answers.put(batch.io, k, input.probabilities[i], .{ .prefix = input.prefix_tokens, .suffix = input.suffixes[i].len });
        }
        return timing;
    }
};

pub const Timing = struct {
    queue_ns: u64 = 0,
    score_ns: u64 = 0,
    forwarded: usize = 0,
    width: usize = 0,
    fused: usize = 0,
    cached: usize = 0,
    reused: usize = 0,
    yields: usize = 0,
};

pub const Target = struct {
    model: *gl.Model,
    socket: std.posix.fd_t,
    temporary: gl.State = undefined,
    state: *gl.State = undefined,
    pack: bool = false,
    fuse: bool = false,
    block: gl.Model.DecisionBlock = .{},

    fn connected(self: *Target) bool {
        return Batch.connected(self.socket);
    }

    fn checkpoint(self: *const Target, lane: *const Lane, ids: []const u32, longest: usize, count: usize) ?Checkpoints.Plan {
        if (!self.model.kernels.native or self.model.bits != .q8) return null;
        const p = lane.checkpoints.plan(ids, longest) orelse return null;
        if (!self.pack or count < 2 or longest > gl.State.flat_limit / 2) return p;
        return lane.checkpoints.forGroup(p, longest * count);
    }

    fn open(self: *Target, lane: *Lane, plan_slot: ?Checkpoints.Plan, size: usize, budget: usize) !bool {
        const m = self.model;
        if (plan_slot) |slot| {
            if (lane.checkpoints.acquire(m, slot)) |state| {
                self.state = state;
                return true;
            } else |err| switch (err) {
                // A larger reusable allocation is optional. Try the
                // admitted one-shot shape after releasing the cache.
                error.OutOfMemory, error.BufferCreateFailed => {},
                else => return err,
            }
        }
        lane.checkpoints.clear();
        // No assistant taps, draft KV, logits for wider trees or sparse
        // mappings. Neither the draft nor its sampler runs for decisions.
        const fine = m.kernels.native and m.bits == .q8;
        self.temporary = try gl.State.init(m.a, &m.device, size, budget, false, false, fine, null);
        self.state = &self.temporary;
        errdefer self.state.deinit();
        if (size > 256) try self.state.keepActivations();
        return false;
    }

    fn close(self: *Target, complete: bool) void {
        if (self.state == &self.temporary) {
            self.state.deinit();
        } else if (!complete) self.state.invalidate();
    }

    fn plan(self: *Target, input: decision.Input, pending: []const usize) usize {
        self.block = .{};
        if (!self.pack or !self.state.decision or (!self.fuse and pending.len < 2)) return 1;
        for (pending) |i| {
            if (!self.block.append(self.state, input.prompt(i))) break;
        }
        self.block.fuse = self.fuse and self.block.canFuse();
        return @max(self.block.count, 1);
    }

    fn turn(self: *Target, ids: []const u32, first: bool, result: *gl.Prefill, competing: bool) !bool {
        if (self.block.count >= 2 or self.block.fuse) return self.model.decisionTurn(self.state, &self.block, first, result, competing);
        return self.model.prefillTurn(self.state, ids, first, result, &.{}, competing);
    }

    fn row(self: *Target, i: usize) []const u16 {
        return self.state.row(i);
    }
};

const testing = std.testing;

// A tiny CPU forward. Keep the real state prefix matcher and queue.
// Replace Metal tensors with a rolling value and one row of BF16 scores.
const Synthetic = struct {
    prefix: [c.chunk]u32 = undefined,
    state: gl.State = undefined,
    saved: u32 = 0,
    logits: [systemone.label_texts.len]u16 = undefined,
    opens: u32 = 0,
    closes: u32 = 0,
    turns: u32 = 0,
    disconnect_after: ?u32 = null,
    fail_open: bool = false,
    simulate_retention: bool = false,
    retained: bool = false,

    fn connected(self: *Synthetic) bool {
        return if (self.disconnect_after) |n| self.turns < n else true;
    }

    fn checkpoint(self: *const Synthetic, _: *const Lane, _: []const u32, longest: usize, _: usize) ?Checkpoints.Plan {
        if (!self.simulate_retention or longest > gl.State.decision_rows) return null;
        return .{ .index = 0, .capacity = gl.State.decision_rows, .ready = self.retained };
    }

    fn open(self: *Synthetic, _: *Lane, plan_slot: ?Checkpoints.Plan, size: usize, budget: usize) !bool {
        if (self.fail_open) return error.BufferCreateFailed;
        self.opens += 1;
        self.state.prefix = &self.prefix;
        self.state.checkpoint = 0;
        self.state.limit = @min(size - 1, budget);
        self.state.retry = null;
        // Represent ownership only. This test state never owns Metal buffers.
        self.retained = plan_slot != null;
        return self.retained;
    }

    fn close(self: *Synthetic, _: bool) void {
        self.closes += 1;
    }

    fn plan(_: *Synthetic, _: decision.Input, _: []const usize) usize {
        return 1;
    }

    fn turn(self: *Synthetic, ids: []const u32, first: bool, p: *gl.Prefill, competing: bool) !bool {
        self.turns += 1;
        if (first) {
            p.reused = self.state.reusable(ids);
            if (competing) {
                p.yields += 1;
                return false;
            }
        }
        var x: u32 = if (p.reused > 0) self.saved else 0;
        const save = self.state.savePoint(ids.len);
        for (ids[p.reused..], p.reused..) |id, i| {
            x = x *% 31 +% id;
            if (i + 1 == save) {
                @memcpy(self.prefix[0..save], ids[0..save]);
                self.saved = x;
                self.state.checkpoint = save;
            }
        }
        for (&self.logits, 0..) |*value, i| {
            x = x *% 31 +% @as(u32, @intCast(i));
            value.* = 0x3f00 + @as(u16, @truncate(x % 256));
        }
        return true;
    }

    fn row(self: *Synthetic, i: usize) []const u16 {
        std.debug.assert(i == 0);
        return &self.logits;
    }
};

fn testLane(limit: usize) Lane {
    var lane = Lane{ .limit = limit, .labels = undefined };
    for (&lane.labels, 0..) |*id, i| id.* = @intCast(i);
    return lane;
}

fn fixture() !systemone.Request {
    return systemone.parseUser(testing.allocator,
        \\{"state":"x","questions":{"yes":{"type":"noul"},"pick":{"type":"choice","criteria":["x","y","z"]},"level":{"type":"score","criteria":["cold","hot"]}}}
    , struct {
        fn accepts(_: []const u8) bool {
            return true;
        }
    }.accepts);
}

test "Glimmer decision grouping shares a chunk and equals isolated scoring with a full chat pool" {
    var req = try fixture();
    defer req.deinit();
    var prefix = [_]u32{72} ** c.chunk;
    var slots = [_]Batch.Slot{ .{ .stream = undefined, .last = 7, .published = c.chunk }, .{ .stream = undefined, .busy = true, .decoding = true, .reserved = 2 } };
    slots[0].stream.state.prefix = &prefix;
    slots[0].stream.state.checkpoint = c.chunk;
    slots[0].stream.state.retry = null;
    var batch = Batch{ .io = testing.io, .slots = &slots, .decoders = 1, .active = 1, .pool = 2, .reserved = 2 };
    var lane = testLane(3 * c.chunk);
    // Even a long question must not displace the common chunk.
    const long = [_]u32{9} ** (c.chunk + 9);
    const suffixes = [_][]const u32{ &.{4}, &long, &.{ 5, 6 } };
    var storage = [_]u32{39} ** (c.chunk + long.len);
    var values: [3][3]f64 = undefined;
    var p = [_][]f64{ values[0][0..2], &values[1], values[2][0..2] };
    const input = decision.Input{ .storage = &storage, .prefix_tokens = c.chunk, .suffixes = &suffixes, .probabilities = &p, .input_tokens = c.chunk + 3 + long.len };
    var grouped: Synthetic = .{};
    const time = try lane.run(&batch, &grouped, req.questions, input);
    try testing.expectEqual(1, grouped.opens);
    try testing.expectEqual(1, grouped.closes);
    try testing.expectEqual(input.input_tokens, time.forwarded);
    try testing.expectEqual(3, time.yields);
    for (req.questions, 0..) |q, i| {
        var single: Synthetic = .{};
        var scores: [3]f64 = undefined;
        const part = decision.Input{ .storage = storage[0 .. c.chunk + suffixes[i].len], .prefix_tokens = c.chunk, .suffixes = suffixes[i..][0..1], .probabilities = &.{scores[0..q.options.len]}, .input_tokens = c.chunk + suffixes[i].len };
        const cold = try lane.run(&batch, &single, req.questions[i..][0..1], part);
        try testing.expectEqual(part.input_tokens, cold.forwarded);
        try testing.expectEqualSlices(f64, scores[0..q.options.len], p[i]);
    }
    try testing.expectEqual(batch.issued, batch.serving);
    try testing.expectEqual(2, batch.reserved);
    try testing.expectEqual(1, batch.active);
    try testing.expectEqual(1, batch.decoders);
    try testing.expectEqual(7, slots[0].last);
    try testing.expectEqual(c.chunk, slots[0].published);
    try testing.expectEqual(c.chunk, slots[0].stream.state.reusable(&([_]u32{72} ** (c.chunk + 1))));
    try testing.expect(slots[1].busy and slots[1].decoding);
}

test "Glimmer decision disconnects and failed admission release tickets and private state" {
    var req = try fixture();
    defer req.deinit();
    var batch = Batch{ .io = testing.io, .slots = &.{}, .decoders = 1 };
    var lane = testLane(2);
    var storage = [_]u32{ 1, 0 };
    var scores: [2]f64 = undefined;
    const input = decision.Input{ .storage = &storage, .prefix_tokens = 1, .suffixes = &.{&.{2}}, .probabilities = &.{&scores}, .input_tokens = 2 };
    for (0..3) |n| {
        var fake = Synthetic{ .disconnect_after = @intCast(n) };
        try testing.expectError(error.ConnectionResetByPeer, lane.run(&batch, &fake, req.questions[0..1], input));
        try testing.expectEqual(n, fake.turns);
        try testing.expectEqual(fake.opens, fake.closes);
        try testing.expectEqual(batch.issued, batch.serving);
        try testing.expect(lane.mutex.tryLock());
        lane.mutex.unlock(batch.io);
    }
    var target = Synthetic{ .fail_open = true };
    try testing.expectError(error.BufferCreateFailed, lane.run(&batch, &target, req.questions[0..1], input));
    try testing.expectEqual(batch.issued, batch.serving);
    const before = batch.issued;
    for (0..2) |limit| {
        lane.limit = limit;
        try testing.expectError(error.DecisionCapacity, lane.run(&batch, &target, req.questions[0..1], input));
        try testing.expectEqual(before, batch.issued);
    }
    lane.limit = 2;
    target.fail_open = false;
    _ = try lane.run(&batch, &target, req.questions[0..1], input);
    try testing.expectEqual(1, target.opens);
    try testing.expectEqual(1, target.closes);
}

test "Glimmer decision admission leaves room for every chat slot, draft and pool stripe" {
    const context = 272 * 1024;
    const reserved = gl.memory(29_000_000_000, 4_300_000_000, .{
        .streams = 4,
        .capacity = context,
        .cache_tokens = context,
        .kv_pool_tokens = context,
        .tile_q8 = true,
        .cache_retries = true,
        .long_copy = true,
    }).total();
    try testing.expectEqual(0, Lane.capacity(context, reserved, 0));
    try testing.expectEqual(0, Lane.capacity(context, reserved, reserved));
    for ([_]usize{ 1, 2049, 60000, context }) |n| {
        const total = reserved + states.bytes(n, true, false) + states.retryBytes(false) + gl.State.activationBytes(context);
        try testing.expectEqual(n - 1, Lane.capacity(context, reserved, total - 1));
        try testing.expectEqual(n, Lane.capacity(context, reserved, total));
    }
    try testing.expectEqual(context, Lane.capacity(context, reserved, 96 << 30));
}

test "Glimmer answer hits skip the GPU even while another decision holds the lane" {
    var req = try fixture();
    defer req.deinit();
    var batch = Batch{ .io = testing.io, .slots = &.{} };
    var lane = testLane(4096);
    lane.initCache(testing.allocator, 4096, c.chunk, 0, 2 << 30);
    defer lane.deinit(testing.allocator);

    var ids = [_]u32{ 12, 27, 0, 0 };
    var suffix = [_]u32{ 13, 95 };
    const suffixes = [_][]const u32{ &.{11}, &suffix, &.{28} };
    var values: [3][3]f64 = @splat(@splat(0));
    const input = decision.Input{
        .storage = &ids,
        .prefix_tokens = 2,
        .suffixes = &suffixes,
        .probabilities = &.{ values[0][0..2], &values[1], values[2][0..req.questions[2].options.len] },
        .input_tokens = 6,
    };
    var fake: Synthetic = .{};
    const cold = try lane.run(&batch, &fake, req.questions, input);
    try testing.expectEqual(0, cold.cached);
    try testing.expectEqual(10, cold.forwarded);
    const original = values;
    const before = batch.issued;
    values = @splat(@splat(0));
    const warm = blk: {
        lane.mutex.lockUncancelable(batch.io);
        defer lane.mutex.unlock(batch.io);
        break :blk try lane.run(&batch, &fake, req.questions, input);
    };
    try testing.expectEqualDeep(original, values);
    try testing.expectEqual(3, warm.cached);
    try testing.expectEqual(6, warm.reused);
    try testing.expectEqual(0, warm.forwarded);
    try testing.expectEqual(0, warm.score_ns);
    try testing.expectEqual(before, batch.issued);
    try testing.expectEqual(1, fake.opens);

    // A changed suffix must run. Its neighbors still come from RAM.
    suffix[0] += 1;
    const mixed = try lane.run(&batch, &fake, req.questions, input);
    try testing.expectEqual(2, mixed.cached);
    try testing.expectEqual(2, mixed.reused);
    try testing.expectEqual(4, mixed.forwarded);
    try testing.expectEqualDeep(original[0], values[0]);
    try testing.expectEqualDeep(original[2], values[2]);
    // A date token changed in the immutable prefix.
    ids[1] += 1;
    const tomorrow = try lane.run(&batch, &fake, req.questions, input);
    try testing.expectEqual(0, tomorrow.cached);
    try testing.expectEqual(cold.forwarded, tomorrow.forwarded);
    // No hit after a model reload, even with the very same rendered IDs.
    var other = testLane(4096);
    other.initCache(testing.allocator, 4096, c.chunk, 0, 2 << 30);
    defer other.deinit(testing.allocator);
    try testing.expectEqual(0, (try other.run(&batch, &fake, req.questions, input)).cached);
}

test "Glimmer answer reuse honors the opt-out, memory boundary and cancellation" {
    const context = 4096;
    var lane = testLane(context);
    defer lane.deinit(testing.allocator);
    const need = states.bytes(context, true, false) + states.retryBytes(false) +
        gl.State.activationBytes(context) + Cache.bytesFor(Lane.answer_slots);
    lane.initCache(testing.allocator, context, 1, 0, need);
    try testing.expectEqual(0, lane.answers.entries.len);
    lane.initCache(testing.allocator, context, c.chunk, 0, need - 1);
    try testing.expectEqual(0, lane.answers.entries.len);
    lane.initCache(testing.allocator, context, c.chunk, 0, need);
    try testing.expectEqual(Lane.answer_slots, lane.answers.entries.len);
    var batch = Batch{ .io = testing.io, .slots = &.{} };
    var req = try fixture();
    defer req.deinit();
    var ids = [_]u32{ 17, 0 };
    var scores: [2][3]f64 = undefined;
    const input = decision.Input{ .storage = &ids, .prefix_tokens = 1, .input_tokens = 3, .suffixes = &.{ &.{21}, &.{22} }, .probabilities = &.{ scores[0][0..2], &scores[1] } };
    var fake = Synthetic{ .disconnect_after = 2 };
    try testing.expectError(error.ConnectionResetByPeer, lane.run(&batch, &fake, req.questions[0..2], input));
    try testing.expectEqual(0, lane.answers.used);
    try testing.expectEqual(batch.issued, batch.serving);
    fake.disconnect_after = null;
    const clean = try lane.run(&batch, &fake, req.questions[0..2], input);
    try testing.expectEqual(0, clean.cached);
    try testing.expectEqual(2, lane.answers.used);
    // Admission checks still run when all answers would be hits.
    lane.limit = 1;
    try testing.expectError(error.DecisionCapacity, lane.run(&batch, &fake, req.questions[0..2], input));
}

test "a packed decision skips the cached middle question and snapshots the original storage" {
    var prefix = [_]u32{7} ** gl.State.decision_rows;
    var state: gl.State = undefined;
    state.prefix = &prefix;
    state.checkpoint = 213;
    state.capacity = prefix.len;
    state.decision = true;
    var target = Target{ .state = &state, .model = undefined, .socket = -1 };
    var storage = [_]u32{7} ** 184;
    var tails = [_][16]u32{ @splat(1), @splat(2), @splat(3) };
    const input = decision.Input{
        .storage = &storage,
        .prefix_tokens = 168,
        .suffixes = &.{ &tails[0], &tails[1], &tails[2] },
        .input_tokens = 216,
        .probabilities = &.{},
    };
    try testing.expectEqual(1, target.plan(input, &.{ 0, 2 }));
    target.pack = true;
    try testing.expectEqual(2, target.plan(input, &.{ 0, 2 }));
    _ = input.prompt(1);
    try testing.expectEqual(160, target.block.shared);
    try testing.expectEqualSlices(u32, &tails[0], target.block.prompt(0)[168..]);
    try testing.expectEqualSlices(u32, &tails[2], target.block.prompt(1)[168..]);
    try testing.expectEqual(1, target.plan(input, &.{1}));
    try testing.expectEqual(0, target.block.count);
    target.fuse = true;
    try testing.expectEqual(1, target.plan(input, &.{1}));
    try testing.expect(target.block.fuse);
    try testing.expectEqual(2, target.plan(input, &.{ 0, 2 }));
    try testing.expect(target.block.fuse);
    state.decision = false;
    try testing.expectEqual(1, target.plan(input, &.{ 0, 1, 2 }));
}

test "retained decisions take tickets only for real forwards and allocation changes" {
    var req = try fixture();
    defer req.deinit();
    var batch = Batch{ .io = testing.io, .slots = &.{} };
    var lane = testLane(2 * c.chunk);
    var fake: Synthetic = .{ .simulate_retention = true };
    var storage = [_]u32{7} ** (gl.State.decision_rows + 1);
    var values: [2]f64 = undefined;
    var input = decision.Input{ .storage = storage[0..2], .prefix_tokens = 1, .input_tokens = 2, .suffixes = &.{&.{11}}, .probabilities = &.{&values} };
    const q = req.questions[0..1];
    _ = try lane.run(&batch, &fake, q, input);
    try testing.expectEqual(2, batch.issued); // allocate, forward
    _ = try lane.run(&batch, &fake, q, input);
    try testing.expectEqual(3, batch.issued); // forward only
    batch.decoders = 1;
    _ = try lane.run(&batch, &fake, q, input);
    try testing.expectEqual(5, batch.issued); // both halves of a yield
    input.storage = &storage;
    input.prefix_tokens = storage.len - 1;
    input.input_tokens = storage.len;
    _ = try lane.run(&batch, &fake, q, input);
    try testing.expectEqual(9, batch.issued); // replace, two forwards, destroy
    try testing.expectEqual(batch.issued, batch.serving);
    try testing.expect(!fake.retained);
}

test "a rejected decision invalidates only the borrowed document checkpoint" {
    var state: gl.State = undefined;
    state.checkpoint = 4096;
    state.retry = null;
    var target = Target{ .state = &state, .model = undefined, .socket = -1 };
    target.close(true);
    try testing.expectEqual(4096, state.checkpoint);
    target.close(false);
    try testing.expectEqual(0, state.checkpoint);
}
