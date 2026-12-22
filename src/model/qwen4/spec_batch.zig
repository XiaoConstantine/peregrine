//! A worker may own one group of independent DFlash2 sessions. The target
//! always verifies all proposed tokens. Only scratch and weights are shared.
const std = @import("std");
const df = @import("dflash.zig");
const spec = @import("spec.zig");
const verify = @import("chain.zig");
const q = @import("model.zig");
const Lookup = @import("prompt.zig").Lookup;
const Repeater = @import("repeat.zig").Repeater;

pub const max_streams = verify.max_chains;
const width = verify.width;

pub const Lane = struct {
    context: df.Context,
    cursor: verify.Cursor,
    lookup: Lookup,
    repeat: Repeater,
    use_repeat: bool,
    vocab: spec.Vocabulary,
    origin: u32,
    ready: bool,
    source: spec.Proposal,
    ids: [width]u32,
    count: usize,

    pub fn capture(self: *const Lane, engine: *const spec.Spec, start: u32) q.Capture {
        return .{ .pipeline = engine.draft.p.tap, .buffer = self.context.taps, .origin = start };
    }

    /// The target may have restored a prefix or handed off a generation in
    /// progress. Only freshly captured rows belong to this draft context.
    pub fn begin(self: *Lane, engine: *const spec.Spec, start: u32, prompt: []const u32, emitted: []const u32) void {
        self.origin = start;
        self.context.origin = start;
        self.ready = false;
        self.context.columns = df.short_vocab;
        self.cursor = .{};
        self.lookup = Lookup.init(prompt, width);
        self.lookup.pieces = engine.pieces;
        self.use_repeat = Repeater.supported(engine.pieces);
        self.repeat = .{};
        self.vocab = .{};
        for (prompt) |id| self.vocab.include(&self.context, id);
        for (emitted) |id| self.append(id);
    }

    pub fn append(self: *Lane, id: u32) void {
        self.lookup.append(id);
        if (self.use_repeat) self.repeat.append(id);
        self.vocab.include(&self.context, id);
        self.ids[0] = id;
    }

    fn prepare(self: *Lane, pos: u32) ?df.Request {
        const copy = self.lookup.next();
        const span = if (copy.len == 0 and self.use_repeat) self.repeat.next() else copy;
        self.source = if (copy.len != 0) .prompt else if (span.len != 0) .repeat else .dflash;
        const ready = self.ready;
        self.ready = false;
        if (ready) self.origin = pos;
        if (span.len != 0) {
            @memcpy(self.ids[1..][0..span.len], span);
            self.count = span.len + 1;
            if (pos - self.origin + self.count <= df.window) return null;
        }
        if (ready) return null;
        const amount = pos - self.origin;
        self.origin = pos;
        return .{ .context = &self.context, .pos = pos, .seed = .{ .current = .{ .token = self.ids[0], .amount = amount } } };
    }

    fn choose(self: *Lane, remaining: usize) void {
        if (self.source == .dflash) {
            const block = self.context.read(0);
            self.count = if (block.valid) spec.Policy.width(block, spec.Spec.target_per_ms) else 2;
            for (block.path, 1..) |choice, i| self.ids[i] = choice.token;
        }
        self.count = @min(self.count, remaining + 1);
    }
};

pub const Job = struct {
    lane: *Lane,
    state: *q.State,
    selection: @import("sampling.zig").Selection = .{},
    remaining: usize,
    // A new client needs one target step before it can propose.
    seed: ?u32 = null,
};

/// Water-fill the available rows. An easy copy may use the spare rows
/// left by shorter neural predictions but cannot displace another client.
fn distribute(lengths: []usize, capacity: usize) void {
    var used: usize = 0;
    var largest: usize = 0;
    for (lengths) |n| {
        used += n;
        largest = @max(largest, n);
    }
    while (used > capacity) : (largest -= 1) {
        for (lengths) |*n| {
            if (n.* != largest) continue;
            n.* -= 1;
            used -= 1;
            if (used == capacity) return;
        }
    }
}

// When a neural proposal has room to continue, the GPU can compute the
// next anchor from its section of the target output. Resolve the entire
// command before releasing any request back to the scheduler.
const Ahead = struct {
    jobs: []const Job,
    engine: *spec.Spec,

    pub fn submit(self: Ahead, next: @import("../../runtime/metal.zig").Buffer) !void {
        const c = &self.engine.chain;
        var requests: [max_streams]df.Request = undefined;
        var n: usize = 0;
        var row: usize = 0;
        for (self.jobs) |job| {
            const lane = job.lane;
            defer row += lane.count;
            // Only the greedy next anchor is known on the GPU.
            if (job.selection.needsHost() or job.seed != null or lane.source != .dflash or job.remaining <= lane.count) continue;
            requests[n] = .{ .context = &lane.context, .pos = job.state.pos, .seed = .{ .verified = .{ .next = next, .row = row, .proposals = lane.ids[1..lane.count] } } };
            lane.ready = true;
            n += 1;
        }
        try self.engine.draft.proposeBatch(c.device, c.queue, requests[0..n]);
    }
};

pub const Batch = struct {
    engine: *spec.Spec,
    lanes: []Lane,

    // Up to 256 MiB for the extra target journal and output buffers,
    // and 256 MiB of additional scratch. Retain the smaller plan when
    // the configured batch, context or prefix cache needs this space.
    pub const wider_scratch = 256 << 20;
    pub const wider_bytes = (256 << 20) + wider_scratch;

    pub fn bytes(n: usize) usize {
        return (n - 1) * df.Context.bytes;
    }

    pub fn init(engine: *spec.Spec, count: usize) !Batch {
        if (count < 2 or count > max_streams) return error.InvalidBatch;
        const lanes = try engine.gpa.alloc(Lane, count);
        errdefer engine.gpa.free(lanes);
        // Lane zero borrows the idle single-stream cache. The two paths
        // never overlap. None of the other streams borrow its state.
        lanes[0].context = engine.draft.context();
        for (lanes[1..], 1..) |*lane, i| {
            errdefer for (lanes[1..i]) |*done| done.context.deinit();
            lane.context = try df.Context.init(engine.chain.device);
        }
        return .{ .engine = engine, .lanes = lanes };
    }

    pub fn deinit(self: *Batch) void {
        for (self.lanes[1..]) |*lane| lane.context.deinit();
        self.engine.gpa.free(self.lanes);
    }

    pub fn verifyRound(self: *Batch, jobs: []const Job) !void {
        if (jobs.len == 0 or jobs.len > self.lanes.len) return error.InvalidBatch;
        const c = &self.engine.chain;
        var requests: [max_streams]df.Request = undefined;
        var drafts: usize = 0;
        for (jobs, 0..) |job, i| {
            if (job.remaining == 0 or job.remaining >= job.state.capacity -| job.state.pos) return error.ContextFull;
            for (jobs[0..i]) |prior| if (prior.lane == job.lane or prior.state == job.state) return error.DuplicateStream;
            if (job.seed) |id| {
                if (jobs.len == 1 or job.lane.cursor.accepted != 0) return error.InvalidBatch;
                job.lane.ids[0] = id;
                job.lane.count = 1;
            } else if (job.lane.prepare(job.state.pos)) |request| {
                requests[drafts] = request;
                drafts += 1;
            }
        }
        try self.engine.draft.proposeBatch(c.device, c.queue, requests[0..drafts]);
        var lengths: [max_streams]usize = undefined;
        for (jobs, 0..) |job, i| {
            if (job.seed == null) job.lane.choose(job.remaining);
            lengths[i] = job.lane.count;
        }
        distribute(lengths[0..jobs.len], c.capacity());
        var parts: [max_streams]verify.Part = undefined;
        for (jobs, 0..) |job, i| {
            const lane = job.lane;
            lane.count = lengths[i];
            job.state.capture = lane.capture(self.engine, lane.origin);
            parts[i] = .{ .state = job.state, .cursor = &lane.cursor, .ids = lane.ids[0..lane.count], .limit = job.remaining, .selection = job.selection };
        }
        _ = try c.verifyBatchThen(parts[0..jobs.len], Ahead{ .jobs = jobs, .engine = self.engine });
        for (jobs) |job| {
            const l = job.lane;
            if (job.seed == null) l.repeat.feedback(l.count, if (l.source == .repeat) l.cursor.accepted else 0);
        }
    }
};

test "verification divides rows among live clients without padding" {
    var lengths = [_]usize{ 64, 2, 64, 8 };
    distribute(&lengths, width);
    try std.testing.expectEqualSlices(usize, &.{ 27, 2, 27, 8 }, &lengths);
    var full = [_]usize{64} ** max_streams;
    distribute(&full, width);
    for (full) |n| try std.testing.expectEqual(@as(usize, 8), n);
    var wide = [_]usize{ width, 2, width, 8 };
    distribute(&wide, verify.batch_width);
    try std.testing.expectEqualSlices(usize, &.{ 59, 2, 59, 8 }, &wide);
    var pair = [_]usize{ width, width };
    distribute(&pair, verify.batch_width);
    try std.testing.expectEqualSlices(usize, &.{ width, width }, &pair);
    var small = [_]usize{ 5, 2, 6 };
    distribute(&small, width);
    try std.testing.expectEqualSlices(usize, &.{ 5, 2, 6 }, &small);
}
