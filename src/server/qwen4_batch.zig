//! One worker owns the Metal queue, scratch pools and prefix cache. Each
//! connection submits a prompt and consumes its own growing token prefix.
//! Tokenization, text stops, response formatting and I/O stay off the worker.

const std = @import("std");
const Io = std.Io;
const metal = @import("../runtime/metal.zig");
const inventory = @import("../model/qwen4/inventory.zig");
const qwen4 = @import("../model/qwen4/model.zig");
const Spec = @import("../model/qwen4/spec.zig").Spec;
const stop_sequences = @import("../stop_sequences.zig");

/// generation_config.json's eos_token_id: <|im_end|>, <|endoftext|>.
const eos = [_]u32{ 248046, 248044 };

/// Receives the ids generated so far after each step, and says when their
/// text has reached a stop sequence.
pub const Sink = struct {
    context: *anyopaque,
    emit: *const fn (context: *anyopaque, generated: []const u32) anyerror!void,
    stopped: *const fn (context: *anyopaque) bool,
};

/// Snapshots of recent prompts at prefill boundaries, keyed by the tokens
/// before them, least recently used first; up to `budget` snapshot tokens
/// in all.
const PrefixCache = struct {
    budget: usize,
    entries: std.ArrayList(Entry) = .empty,
    tokens: usize = 0,

    const Entry = struct { ids: []u32, snap: qwen4.Snapshot };

    fn deinit(self: *PrefixCache, gpa: std.mem.Allocator) void {
        for (self.entries.items) |*e| free(gpa, e);
        self.entries.deinit(gpa);
    }

    fn free(gpa: std.mem.Allocator, e: *Entry) void {
        gpa.free(e.ids);
        e.snap.deinit(gpa);
    }

    /// The longest snapshot that `ids` continues with at least one more
    /// token, now the most recently used.
    fn lookup(self: *PrefixCache, ids: []const u32) ?*const qwen4.Snapshot {
        var best: ?usize = null;
        for (self.entries.items, 0..) |e, i| {
            if (e.ids.len >= ids.len or !std.mem.startsWith(u32, ids, e.ids)) continue;
            if (best == null or e.ids.len > self.entries.items[best.?].ids.len) best = i;
        }
        const e = self.entries.orderedRemove(best orelse return null);
        self.entries.appendAssumeCapacity(e);
        return &self.entries.items[self.entries.items.len - 1].snap;
    }

    /// Evicts the entry for `ids`, then the least recently used, until a
    /// snapshot after `ids` fits the budget; false, evicting nothing, when
    /// none can. Call before taking the snapshot, so memory peaks at the
    /// budget.
    fn makeRoom(self: *PrefixCache, gpa: std.mem.Allocator, ids: []const u32) bool {
        if (ids.len > self.budget) return false;
        for (self.entries.items, 0..) |e, i| if (std.mem.eql(u32, e.ids, ids)) {
            self.remove(gpa, i);
            break;
        };
        while (self.tokens + ids.len > self.budget) self.remove(gpa, 0);
        return true;
    }

    fn remove(self: *PrefixCache, gpa: std.mem.Allocator, i: usize) void {
        const e = &self.entries.items[i];
        self.tokens -= e.ids.len;
        free(gpa, e);
        _ = self.entries.orderedRemove(i);
    }

    /// Keeps `snap`, the state after `ids`, which makeRoom made room for.
    /// Takes ownership; a failed allocation leaves it uncached, since the
    /// cache only speeds requests up.
    fn insert(self: *PrefixCache, gpa: std.mem.Allocator, ids: []const u32, snap: qwen4.Snapshot) void {
        var e: Entry = .{ .ids = gpa.dupe(u32, ids) catch &.{}, .snap = snap };
        if (e.ids.len != ids.len) return free(gpa, &e);
        self.entries.append(gpa, e) catch return free(gpa, &e);
        self.tokens += ids.len;
    }
};

/// State for one prompt and its continuation.
pub const Sequence = struct {
    state: qwen4.State,
    last: u32,
    /// Prompt tokens restored from the cache.
    cached: u32 = 0,

    /// Admits a sequence of `ids` plus up to `max_new` generated tokens and
    /// prefills all of `ids` but the last, as generate_step does: from the
    /// longest cached snapshot it continues, stopping at the last
    /// 2048-token boundary to snapshot it. Refuses before any response when
    /// the GPU cannot hold it or a route is not ported.
    pub fn start(gpa: std.mem.Allocator, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, cache: *PrefixCache, ids: []const u32, max_new: u32) !Sequence {
        var scratch: metal.ScratchPool = .{};
        defer scratch.deinit();
        return startInterleaved(gpa, model, device, queue, &scratch, cache, ids, max_new, null, {});
    }

    fn startInterleaved(gpa: std.mem.Allocator, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, scratch: *metal.ScratchPool, cache: *PrefixCache, ids: []const u32, max_new: u32, capture: ?qwen4.Capture, progress: anytype) !Sequence {
        if (ids.len == 0) return error.EmptyInput;
        if (ids[ids.len - 1] >= inventory.vocab) return error.InvalidToken;
        var state = try model.initState(device, std.math.cast(u32, ids.len + max_new) orelse return error.SequenceTooLong);
        errdefer state.deinit();
        if (cache.lookup(ids)) |snap| try state.restoreInterleaved(snap, progress);
        const cached = state.pos;
        // Snapshots contain the exact target state. A drafter can start
        // with only the suffix we prefill now. Keep the absolute RoPE
        // positions and never attend to leftover KV from another request.
        if (capture) |tap| {
            state.capture = tap;
            state.capture.?.origin = @max(cached, tap.origin);
        }
        // Check the entire prompt before computing or caching part of it.
        try model.checkPrefill(&state, ids[state.pos..]);
        const boundary = (ids.len - 1) / qwen4.snapshot_step * qwen4.snapshot_step;
        if (boundary > state.pos and boundary <= cache.budget) {
            try model.prefillInterleaved(device, queue, scratch, &state, ids[state.pos .. boundary + 1], progress);
            if (cache.makeRoom(gpa, ids[0..boundary])) {
                if (state.snapshotInterleaved(gpa, progress)) |snap| {
                    cache.insert(gpa, ids[0..boundary], snap);
                } else |err| {
                    // An unavailable cache entry is optional. Cancellation is final.
                    if (err != error.OutOfMemory) return err;
                }
            }
        }
        try model.prefillInterleaved(device, queue, scratch, &state, ids[state.pos..], progress);
        return .{ .state = state, .last = ids[ids.len - 1], .cached = cached };
    }

    pub fn deinit(self: *Sequence) void {
        self.state.deinit();
    }

    /// Greedy tokens into `out` until an EOS (not kept), `out` is full, or a
    /// stop sequence ends the output's tokens or the sink's text. Returns how
    /// many it wrote.
    pub fn decode(self: *Sequence, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, pools: *[2]metal.ScratchPool, out: []u32, stop_tokens: []const []const u32, sink: Sink) !usize {
        if (out.len == 0) return 0;
        var gen: Generation = .{ .out = out, .stop_tokens = stop_tokens, .sink = sink };
        try model.decodeBounded(device, queue, pools, &self.state, self.last, out.len, &gen);
        return gen.n;
    }
};

const Generation = struct {
    out: []u32,
    stop_tokens: []const []const u32,
    sink: Sink,
    scheduler: ?*Engine = null,
    n: usize = 0,

    pub fn yieldToBatch(self: *const Generation) bool {
        const engine = self.scheduler orelse return false;
        return engine.limit() > 1 and engine.queued();
    }

    pub fn token(g: *@This(), t: u32) !bool {
        if (std.mem.indexOfScalar(u32, &eos, t) != null) return false;
        g.out[g.n] = t;
        g.n += 1;
        try g.sink.emit(g.sink.context, g.out[0..g.n]);
        return g.n < g.out.len and !g.sink.stopped(g.sink.context) and !stop_sequences.generatedEndsWith(g.out[0..g.n], g.stop_tokens);
    }
};

/// Lives on the connection thread's stack through close(). The engine mutex
/// protects queue links, status and publication of the output length. Only
/// the worker writes out, and it never changes a published prefix.
pub const Request = struct {
    engine: *Engine,
    socket: std.posix.fd_t,
    ids: []const u32,
    out: []u32,
    stop_tokens: []const []const u32,
    next: ?*Request = null,
    changed: Io.Condition = .init,
    cached: ?u32 = null,
    produced: usize = 0,
    cancelled: bool = false,
    done: bool = false,
    failure: ?anyerror = null,

    /// The connection thread owns the socket until this request retires.
    /// On Darwin, polling for reads also reports HUP for a write half-close.
    /// Watch only the write side so clients can still receive their response.
    /// Never read from the socket here. It can already hold the next request.
    fn checkConnection(self: *const Request) error{ConnectionResetByPeer}!void {
        const P = std.posix.POLL;
        var fds = [_]std.posix.pollfd{.{ .fd = self.socket, .events = P.OUT, .revents = 0 }};
        _ = std.posix.poll(&fds, 0) catch return;
        if (fds[0].revents & (P.HUP | P.ERR | P.NVAL) != 0) return error.ConnectionResetByPeer;
    }

    pub fn submit(self: *Request) !u32 {
        if (self.out.len == 0) return error.EmptyInput;
        if (self.ids.len + self.out.len > std.math.maxInt(u32)) return error.SequenceTooLong;
        const e = self.engine;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        if (e.tail) |tail| tail.next = self else e.head = self;
        e.tail = self;
        e.ready.signal(e.io);
        while (self.cached == null and !self.done) self.changed.waitUncancelable(e.io, &e.mutex);
        return self.cached orelse return self.failure.?;
    }

    /// The connection can fall behind (for example, during a socket write).
    /// Replay each prefix in order so text stops and SSE chunks stay identical.
    pub fn consume(self: *Request, sink: Sink) !usize {
        const e = self.engine;
        var n: usize = 0;
        while (true) {
            e.mutex.lockUncancelable(e.io);
            while (n == self.produced and !self.done) self.changed.waitUncancelable(e.io, &e.mutex);
            const end = self.produced;
            const failure = self.failure;
            e.mutex.unlock(e.io);
            if (n == end) {
                if (failure) |err| return err;
                return n;
            }
            while (n < end) {
                // A JSON response may go thousands of tokens without a write.
                if (n % 16 == 0) try self.checkConnection();
                n += 1;
                try sink.emit(sink.context, self.out[0..n]);
                if (sink.stopped(sink.context)) {
                    self.close();
                    return n;
                }
            }
        }
    }

    /// Also runs on a disconnected client. A command already in flight must
    /// retire before the connection may free its prompt and output buffers.
    pub fn close(self: *Request) void {
        const e = self.engine;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        self.cancelled = true;
        while (!self.done) self.changed.waitUncancelable(e.io, &e.mutex);
    }

    fn admit(self: *Request, cached: u32) void {
        const e = self.engine;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        self.cached = cached;
        self.changed.signal(e.io);
    }

    fn finish(self: *Request, failure: ?anyerror) void {
        const e = self.engine;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        self.finishLocked(failure);
    }

    fn finishLocked(self: *Request, failure: ?anyerror) void {
        self.failure = failure;
        self.done = true;
        self.changed.signal(self.engine.io);
    }

    fn sinkForWorker(self: *Request) Sink {
        return .{ .context = self, .emit = publish, .stopped = stopped };
    }

    fn publish(context: *anyopaque, ids: []const u32) !void {
        const self: *Request = @ptrCast(@alignCast(context));
        const e = self.engine;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        self.produced = ids.len;
        self.changed.signal(e.io);
    }

    fn stopped(context: *anyopaque) bool {
        const self: *Request = @ptrCast(@alignCast(context));
        const e = self.engine;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        return self.cancelled;
    }
};

/// A slot stays at a stable address until all GPU references retire. Batch
/// rows are compacted every round, independently of these slot indices.
const Slot = struct {
    job: *Request,
    seq: Sequence,
    gen: Generation,
    stream: ?qwen4.DecodeStream = null,
    closed: bool = false,
    failure: ?anyerror = null,

    fn activate(self: *Slot, rounds: *Rounds) !void {
        const e = rounds.engine;
        // An idle worker can answer a one-token request in place. There
        // is no successor to queue, so it needs no second rolling state.
        // A request joining other streams still shares their next round.
        if (e.model.resident == null or (self.gen.out.len == 1 and !rounds.hasStreams())) return self.runAlone(e);
        if (self.seq.state.capture != null) {
            if (!e.queued() or e.limit() == 1) {
                self.job.admit(self.seq.cached);
                const stats = try e.spec.?.generate(&e.pools, &self.seq.state, self.job.ids, self.gen.out.len, &self.gen);
                std.log.scoped(.peregrine_serve).info("Qwen4 DFlash2 rounds={d} verified_rows={d} emitted_after_seed={d} prompt_rounds={d} prompt_emitted={d} resume={any} repeat_rounds={d} repeat_emitted={d}", .{ stats.rounds, stats.rows, stats.emitted, stats.prompt_rounds, stats.prompt_emitted, stats.next_anchor != null, stats.repeat_rounds, stats.repeat_emitted });
                self.seq.last = stats.next_anchor orelse {
                    self.closed = true;
                    return;
                };
            } else self.seq.state.capture = null;
        }
        const stream = qwen4.DecodeStream.init(e.device, &self.seq.state, self.seq.last) catch |err| switch (err) {
            error.BufferCreateFailed => {
                // A serial fallback owns the worker until it finishes. Keep
                // this prompt prefilled and out of the batch while older
                // streams finish and release their rolling state first.
                while (rounds.hasStreams()) {
                    try self.job.checkConnection();
                    rounds.step();
                }
                return self.runAlone(e);
            },
            else => return err,
        };
        self.stream = stream;
        if (self.gen.n == 0) self.job.admit(self.seq.cached);
    }

    fn runAlone(self: *Slot, e: *Engine) !void {
        if (self.gen.n == 0) self.job.admit(self.seq.cached);
        try e.model.decodeBounded(e.device, e.queue, &e.pools, &self.seq.state, self.seq.last, self.gen.out.len - self.gen.n, &self.gen);
        self.closed = true;
    }

    fn fail(self: *Slot, err: anyerror) void {
        self.closed = true;
        self.failure = err;
    }

    fn release(self: *Slot) void {
        if (self.stream) |*stream| {
            std.debug.assert(stream.pending == 0);
            stream.deinit();
        }
        self.seq.deinit();
        self.job.finish(self.failure);
    }
};

const Flight = struct {
    cmd: metal.PendingCommandBuffer,
    slots: [qwen4.max_batch]*Slot,
    count: usize,

    fn complete(self: *Flight) void {
        self.cmd.wait() catch |err| {
            for (self.slots[0..self.count]) |s| {
                s.stream.?.pending -= 1;
                s.fail(err);
            }
            return;
        };
        for (self.slots[0..self.count]) |s| {
            const stream = &s.stream.?;
            if (s.closed) {
                // The previous step ended this stream. Discard its successor.
                stream.pending -= 1;
                continue;
            }
            const more = s.gen.token(stream.accept()) catch |err| {
                s.fail(err);
                continue;
            };
            s.closed = !more;
        }
    }
};

/// Only one previous round can be awaiting publication. Keep each
/// submission's own row map even if streams stop or join between them.
const Rounds = struct {
    engine: *Engine,
    active: []?Slot,
    pending: ?Flight = null,

    fn hasStreams(self: *const Rounds) bool {
        for (self.active) |*entry| {
            if (entry.*) |*slot| if (slot.stream != null) return true;
        }
        return false;
    }

    fn drain(self: *Rounds) void {
        if (self.pending) |*prior| prior.complete();
        self.pending = null;
        // Let finished connections return even in the middle of a long prompt.
        for (self.active) |*entry| {
            const s = if (entry.*) |*slot| slot else continue;
            if (!s.closed or (s.stream != null and s.stream.?.pending != 0)) continue;
            s.release();
            entry.* = null;
        }
    }

    fn step(self: *Rounds) void {
        // Commit N+1 before waiting for N.
        const next = self.engine.submitRound(self.active);
        self.drain();
        self.pending = next;
    }
};

const Admission = struct {
    rounds: *Rounds,
    job: *const Request,

    // The last submitted group may have been in flight for an entire chunk.
    pub fn afterPrefillChunk(self: Admission) !void {
        try self.job.checkConnection();
    }

    /// Check after each group of layers. Copying tens of megabytes of
    /// cache on the CPU can hide a full independent round on the GPU.
    pub fn afterCacheCopy(self: Admission, before: usize, after: usize) !void {
        try self.job.checkConnection();
        const interval = 64 << 20;
        if (after / interval != before / interval) self.rounds.step();
    }

    /// Put up to five decode rounds near the centers of equal stretches
    /// of prefill work. Submit the next group before waiting on each round.
    pub fn afterPrefillGroup(self: Admission, rows: u32, done: usize, groups: usize) !void {
        try self.job.checkConnection();
        // Give active streams a turn while the CPU prepares the next
        // chunk, including any prefix snapshot.
        if (done == groups and rows == qwen4.snapshot_step) return self.rounds.step();
        if (done == groups or rows < 128) return self.rounds.drain();
        const rounds = 1 + rows / 512;
        const end = done * rounds + groups / 2;
        if (end / groups != (end - rounds) / groups) self.rounds.step() else self.rounds.drain();
    }
};

pub const Engine = struct {
    io: Io,
    gpa: std.mem.Allocator,
    device: *metal.Device,
    queue: *metal.Queue,
    model: *const qwen4.Model,
    cache: PrefixCache,
    spec: ?*Spec = null,
    batch_limit: usize,
    pools: [2]metal.ScratchPool = .{ .{}, .{} },
    turn: u1 = 0,

    mutex: Io.Mutex = .init,
    ready: Io.Condition = .init,
    head: ?*Request = null,
    tail: ?*Request = null,
    stopping: bool = false,

    pub fn init(io: Io, gpa: std.mem.Allocator, device: *metal.Device, queue: *metal.Queue, model: *const qwen4.Model, budget: usize, batch_limit: usize) Engine {
        std.debug.assert(batch_limit >= 1 and batch_limit <= qwen4.max_batch);
        return .{
            .io = io,
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .model = model,
            .cache = .{ .budget = budget },
            .batch_limit = batch_limit,
        };
    }

    pub fn limit(self: *const Engine) usize {
        return if (self.model.resident != null) self.batch_limit else 1;
    }

    fn queued(self: *Engine) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.head) |job| {
            // The connection thread is blocked in submit and cannot mark a
            // disconnect yet. Retire a dead head before handing off a live
            // speculative stream. A nonblocking poll preserves half-closes.
            job.checkConnection() catch |err| {
                self.head = job.next;
                if (self.head == null) self.tail = null;
                job.finishLocked(err);
                continue;
            };
            return self.model.canCoexist(self.device, @intCast(job.ids.len + job.out.len));
        }
        return false;
    }

    pub fn start(self: *Engine) !std.Thread {
        return std.Thread.spawn(.{ .stack_size = 16 << 20 }, run, .{self});
    }

    pub fn shutdown(self: *Engine, worker: std.Thread) void {
        self.mutex.lockUncancelable(self.io);
        self.stopping = true;
        self.ready.signal(self.io);
        self.mutex.unlock(self.io);
        worker.join();
        self.cache.deinit(self.gpa);
        for (&self.pools) |*pool| pool.deinit();
    }

    /// Leave the oldest request queued if it fits alone but needs a running
    /// sequence to release memory. Only an idle worker waits here.
    fn take(self: *Engine, busy: bool, scratch: *metal.ScratchPool) ?*Request {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.head == null and !busy and !self.stopping) self.ready.waitUncancelable(self.io, &self.mutex);
        const job = self.head orelse return null;
        const capacity: u32 = @intCast(job.ids.len + job.out.len);
        if (self.model.resident != null and !self.model.canCoexist(self.device, capacity)) {
            // Cached scratch must never delay a request or reduce the
            // capacity of an otherwise idle server.
            scratch.deinit();
            if (busy and capacity <= self.model.maxCapacity(self.device) and !self.model.canCoexist(self.device, capacity)) return null;
        }
        self.head = job.next;
        if (self.head == null) self.tail = null;
        return job;
    }

    fn run(self: *Engine) void {
        // Prefill and decode can be in flight together. Only the next
        // prefill can reuse these buffers, after the last group completes.
        var scratch: metal.ScratchPool = .{};
        defer scratch.deinit();
        var slots: [qwen4.max_batch]?Slot = @splat(null);
        const active = slots[0..self.limit()];
        var rounds: Rounds = .{ .engine = self, .active = active };
        while (true) {
            var empty: ?*?Slot = null;
            var busy = false;
            for (active) |*entry| {
                if (entry.* != null) {
                    busy = true;
                } else if (empty == null) empty = entry;
            }

            // Admit one prompt in FIFO order. Existing streams keep running
            // between groups of prefill layers, using separate scratch.
            if (empty) |entry| {
                if (self.take(busy, &scratch)) |job| {
                    job.checkConnection() catch |err| {
                        job.finish(err);
                        rounds.step();
                        continue;
                    };
                    rounds.drain();
                    const admission = Admission{ .rounds = &rounds, .job = job };
                    const tap = if (self.spec != null and !busy and job.out.len >= 8) self.spec.?.promptCapture(job.ids.len) else null;
                    const seq = Sequence.startInterleaved(self.gpa, self.model, self.device, self.queue, &scratch, &self.cache, job.ids, @intCast(job.out.len), tap, admission) catch |err| {
                        scratch.deinit();
                        job.finish(err);
                        rounds.step();
                        continue;
                    };
                    // Retain at most one full native chunk's reusable buffers.
                    // Give them back on the smaller CPU-lookup working set.
                    if (self.model.resident == null or scratch.retainedBytes() > 256 << 20) scratch.deinit();
                    rounds.drain();
                    entry.* = .{
                        .job = job,
                        .seq = seq,
                        .gen = .{ .out = job.out, .stop_tokens = job.stop_tokens, .sink = job.sinkForWorker(), .scheduler = self },
                    };
                    const slot = &entry.*.?;
                    slot.activate(&rounds) catch |err| slot.fail(err);
                } else if (!busy) return;
            }
            rounds.step();
        }
    }

    fn submitRound(self: *Engine, active: []?Slot) ?Flight {
        var streams: [qwen4.max_batch]*qwen4.DecodeStream = undefined;
        var flight: Flight = .{ .cmd = undefined, .slots = undefined, .count = 0 };
        for (active) |*entry| {
            const s = if (entry.*) |*slot| slot else continue;
            if (s.closed or s.stream == null) continue;
            if (Request.stopped(s.job)) {
                s.closed = true;
                continue;
            }
            const stream = &s.stream.?;
            if (s.gen.n + stream.pending >= s.gen.out.len) continue;
            streams[flight.count] = stream;
            flight.slots[flight.count] = s;
            flight.count += 1;
        }
        if (flight.count == 0) return null;
        flight.cmd = self.model.submitBatch(self.device, self.queue, &self.pools[self.turn], streams[0..flight.count]) catch |err| {
            for (flight.slots[0..flight.count]) |s| s.fail(err);
            return null;
        };
        self.turn ^= 1;
        return flight;
    }
};

test "PrefixCache returns the longest continued prefix and evicts the least recently used" {
    const gpa = std.testing.allocator;
    var cache: PrefixCache = .{ .budget = 6 };
    defer cache.deinit(gpa);
    const put = struct {
        fn f(c: *PrefixCache, ids: []const u32) !void {
            try std.testing.expect(c.makeRoom(std.testing.allocator, ids));
            c.insert(std.testing.allocator, ids, .{ .pos = @intCast(ids.len), .history = .{ 0, 0 }, .bytes = try std.testing.allocator.alloc(u8, 1) });
        }
    }.f;
    try put(&cache, &.{ 1, 2 });
    try put(&cache, &.{ 1, 2, 3, 4 });
    // A prompt must continue past a snapshot by at least its last token.
    try std.testing.expectEqual(@as(u32, 2), cache.lookup(&.{ 1, 2, 3, 4 }).?.pos);
    try std.testing.expectEqual(@as(u32, 4), cache.lookup(&.{ 1, 2, 3, 4, 5 }).?.pos);
    try std.testing.expect(cache.lookup(&.{ 1, 9, 3 }) == null);
    // {1,2} was used last; fitting 3 more tokens evicts {1,2,3,4}.
    _ = cache.lookup(&.{ 1, 2, 7 });
    try put(&cache, &.{ 5, 6, 7 });
    try std.testing.expectEqual(@as(usize, 5), cache.tokens);
    try std.testing.expectEqual(@as(u32, 2), cache.lookup(&.{ 1, 2, 3, 4, 5 }).?.pos);
    // Replacing the most recently used entry evicts nothing else.
    _ = cache.lookup(&.{ 5, 6, 7, 8 });
    try put(&cache, &.{ 5, 6, 7 });
    try std.testing.expectEqual(@as(usize, 5), cache.tokens);
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
    // A prefix over the budget is refused before any snapshot or eviction.
    try std.testing.expect(!cache.makeRoom(gpa, &.{ 1, 2, 3, 4, 5, 6, 7 }));
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
}
