//! One temporary target-only state for an entire System One request.
//! Its memory comes from headroom above the full chat reservation. It is
//! never a batch slot, a prefix lender or a consumer of the chat KV pool.
const std = @import("std");
const gl = @import("../model/glimmer/model.zig");
const c = @import("../model/glimmer/config.zig");
const states = @import("../model/glimmer/state.zig");
const decision = @import("../model/glimmer/decision.zig");
const systemone = @import("../systemone.zig");
const Batch = @import("glimmer_batch.zig");
const now = @import("../runtime/time.zig").monotonicNowNs;

pub const Lane = struct {
    limit: usize,
    labels: decision.Labels,
    mutex: std.Io.Mutex = .init,

    /// The model's reservation includes every worker, draft, workspace
    /// and the entire sparse pool, including stripes not mapped yet.
    /// Reserve the worst private window, retry bank and layer yields.
    pub fn capacity(context: usize, reserved: usize, recommended: u64) usize {
        const fixed = states.bytes(0, true, false) + states.retryBytes(false) + gl.State.activationBytes(context);
        const free = recommended -| reserved -| fixed;
        return @min(context, free / states.per_token);
    }

    pub fn run(self: *Lane, batch: *Batch, target: anytype, questions: []const systemone.Question, input: decision.Input) !Timing {
        if (input.storage.len > self.limit) return error.DecisionCapacity;
        const queued = now();
        if (!target.connected()) return error.ConnectionResetByPeer;
        self.mutex.lockUncancelable(batch.io);
        defer self.mutex.unlock(batch.io);

        // Keep allocation and destruction on a GPU ticket too. Metal's
        // allocation accounting and the forward scratch pool are shared.
        var timing: Timing = .{};
        {
            batch.beginChunk();
            defer batch.leave();
            if (!target.connected()) return error.ConnectionResetByPeer;
            timing.queue_ns = now() -| queued;
            const multiple = questions.len > 1;
            // A cacheable terminal row needs a following slot. Leave it
            // room unless the request itself fills the reservation.
            const size = if (multiple) @min(self.limit, @max(input.storage.len, c.chunk) + 1) else input.storage.len;
            // Keep the complete shared chunks even if a later question
            // spans several more. Compatible partial tiles are restored
            // by the same cold-equivalent rules used for ordinary chat.
            const edge = input.prefix_tokens / c.chunk * c.chunk;
            const budget = if (multiple) @max(c.chunk, edge + c.chunk - 1) else 0;
            try target.open(size, budget);
        }
        defer {
            batch.beginChunk();
            defer batch.leave();
            target.close();
        }

        for (questions, input.probabilities, 0..) |q, probabilities, i| {
            const ids = input.prompt(i);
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
            timing.forwarded += ids.len - p.reused;
            if (!target.connected()) return error.ConnectionResetByPeer;
            try decision.score(q, &self.labels, target.row(), probabilities);
        }
        return timing;
    }
};

pub const Timing = struct {
    queue_ns: u64 = 0,
    score_ns: u64 = 0,
    forwarded: usize = 0,
    yields: usize = 0,
};

pub const Target = struct {
    model: *gl.Model,
    socket: std.posix.fd_t,
    state: gl.State = undefined,

    fn connected(self: *Target) bool {
        return Batch.connected(self.socket);
    }

    fn open(self: *Target, size: usize, budget: usize) !void {
        const m = self.model;
        // No assistant taps, draft KV, logits for wider trees or sparse
        // mappings. Neither the draft nor its sampler runs for decisions.
        const fine = m.kernels.native and m.bits == .q8;
        self.state = try gl.State.init(m.a, &m.device, size, budget, false, false, fine, null);
        errdefer self.state.deinit();
        if (size > 256) try self.state.keepActivations();
    }

    fn close(self: *Target) void {
        self.state.deinit();
    }

    fn turn(self: *Target, ids: []const u32, first: bool, result: *gl.Prefill, competing: bool) !bool {
        return self.model.prefillTurn(&self.state, ids, first, result, &.{}, competing);
    }

    fn row(self: *Target) []const u16 {
        return self.state.row(0);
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

    fn connected(self: *Synthetic) bool {
        return if (self.disconnect_after) |n| self.turns < n else true;
    }

    fn open(self: *Synthetic, size: usize, budget: usize) !void {
        if (self.fail_open) return error.BufferCreateFailed;
        self.opens += 1;
        self.state.prefix = &self.prefix;
        self.state.checkpoint = 0;
        self.state.limit = @min(size - 1, budget);
        self.state.retry = null;
    }

    fn close(self: *Synthetic) void {
        self.closes += 1;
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

    fn row(self: *Synthetic) []const u16 {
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
