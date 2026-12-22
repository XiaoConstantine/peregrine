//! One worker owns the Metal queue, scratch pools and prefix cache. Each
//! connection submits a prompt and consumes its own growing token prefix.
//! Tokenization, text stops, response formatting and I/O stay off the worker.

const std = @import("std");
const Io = std.Io;
const now = @import("../runtime/time.zig").monotonicNowNs;
const metrics = @import("metrics.zig");
const metal = @import("../runtime/metal.zig");
const inventory = @import("../model/qwen4/inventory.zig");
const qwen4 = @import("../model/qwen4/model.zig");
const sampling = @import("../model/qwen4/sampling.zig");
const Sampler = sampling.Sampler;
const Disk = @import("qwen4_disk.zig");
const CachePlan = @import("qwen4_cache_plan.zig");
const Standby = @import("qwen4_standby.zig");
const Spec = @import("../model/qwen4/spec.zig").Spec;
const multi = @import("../model/qwen4/spec_batch.zig");
const stop_sequences = @import("../stop_sequences.zig");

const eos = sampling.eos;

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
    byte_limit: u64 = std.math.maxInt(u64),
    disk: ?*Disk = null,
    standby: Standby = .{},
    entries: std.ArrayList(Entry) = .empty,
    tokens: usize = 0,
    evictions: u64 = 0,
    turn: u64 = 0,

    fn snapshot(self: *const PrefixCache) metrics.CacheSnapshot {
        return .{
            .cached_tokens = @intCast(self.tokens),
            .max_cache_tokens = if (self.budget >= qwen4.snapshot_step) @intCast(self.budget) else 0,
            .resident_entries = @intCast(self.entries.items.len),
            .resident_tokens = @intCast(self.tokens),
            .reserved_tokens = @intCast(self.tokens),
            .pinned_entries = 0,
            .cached_logits = false,
            .evictions_total = self.evictions,
        };
    }

    const Entry = struct { ids: []u32, snap: qwen4.Snapshot, last_used: u64 };

    pub fn deinit(self: *PrefixCache, gpa: std.mem.Allocator) void {
        self.standby.clear(gpa);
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

    const Plan = struct {
        shared: usize = 0,
        tail: usize = 0,
        replace: bool = false,
    };

    // Prefill runs on the admission worker. Until it publishes its
    // snapshots, a disconnect must not age out unrelated sessions.
    fn rollbackTurn(self: *PrefixCache, turn: u64, last_used: u64) void {
        if (self.turn == turn) return;
        if (self.entries.items.len != 0) {
            const last = &self.entries.items[self.entries.items.len - 1];
            // makeRoom may already have removed the matched entry.
            if (last.last_used == self.turn) last.last_used = last_used;
        }
        self.turn = turn;
    }

    /// A lone prompt gets the whole budget. Returning sessions can grow
    /// into free space and displace stale entries in LRU order.
    fn plan(self: *PrefixCache, ids: []const u32, cached: usize) Plan {
        const step = qwen4.snapshot_step;
        const sessions = CachePlan.protected_sessions;
        // Count original turns only. A hit refreshes its protection even
        // when the prompt hasn't crossed the next snapshot boundary.
        self.turn += 1;
        const entries = self.entries.items;
        if (cached != 0) entries[entries.len - 1].last_used = self.turn;
        // The final token belongs to decode. Only complete prefill chunks
        // have exactly the same state as an uninterrupted cold prefill.
        const wanted = @min(ids.len - 1, self.budget) / step * step;
        if (wanted <= cached) return .{};
        const system = systemBoundary(ids);
        // Replace even a shared header if the budget cannot hold both
        // the header and a snapshot at the very next boundary.
        const replace = cached != 0 and (cached != system or self.budget - cached < cached + step or
            CachePlan.cost(2 * cached + step, 2) > self.byte_limit);
        // LRU rank alone never changes on repeated hits to the same
        // header. Only protect peers used in the previous three turns.
        // On a miss always leave the oldest entry available for eviction.
        const end = entries.len - @intFromBool(replace);
        const keep = @min(sessions - 1, entries.len -| 1);
        var room = self.budget;
        var bytes = self.byte_limit;
        for (entries[end - keep .. end]) |e| {
            if (self.turn - e.last_used >= sessions) continue;
            room -= e.ids.len;
            bytes -= CachePlan.cost(e.ids.len, 1);
        }
        // A cache sized for one long tail can reach the byte limit first
        // when several short sessions each need their own recurrent state.
        room = @min(room, (bytes -| CachePlan.fixed) / CachePlan.per_token);
        // A first private snapshot normally gets a quarter. A matched
        // header already that long needs one more block to make progress.
        const share = @max(cached + step, self.budget / sessions);
        const limit = if (replace or entries.len == 0) room else @min(room, share);
        const tail = @min(wanted, limit) / step * step;
        if (tail <= cached) return .{};
        // A shared header is worth the extra copy only if we can still
        // fit four private tails of this size. On a hit we have the header
        // or have already passed it.
        const shared = if (cached == 0 and system < tail and system + tail <= room and
            system + sessions * tail <= self.budget and CachePlan.cost(system + tail, 2) <= bytes and
            CachePlan.cost(system + sessions * tail, sessions + 1) <= self.byte_limit) system else 0;
        return .{ .shared = shared, .tail = tail, .replace = replace };
    }

    /// A second copy of a deep standby hit need not displace a peer.
    /// A miss (including a returning session after another client) still
    /// follows the regular LRU policy so stale entries cannot strand it.
    fn redundantGrowth(self: *const PrefixCache, plan0: Plan, ram: usize, restored: usize) bool {
        if (!plan0.replace or restored <= ram) return false;
        const total = self.tokens - ram + plan0.tail;
        return total > self.budget or CachePlan.cost(total, self.entries.items.len) > self.byte_limit;
    }

    /// The checkpoint encodes each system or developer turn as
    /// <|im_start|>system. qwen_escape protects the turn prefix in content.
    /// This is only a placement hint. Lookup still compares every token.
    fn systemBoundary(ids: []const u32) usize {
        const im_start = 248045;
        const system = 8678;
        for (ids[0 .. ids.len - 1], 0..) |id, i| {
            if (id == im_start and ids[i + 1] != system)
                return i / qwen4.snapshot_step * qwen4.snapshot_step;
        }
        return 0;
    }

    /// Drop the superseded turn first. lookup moved it to the back and
    /// the worker never admits another prompt during an interleaved prefill.
    fn makeRoom(self: *PrefixCache, gpa: std.mem.Allocator, pos: usize, staged: usize, replace: bool, progress: anytype) !void {
        const incoming = pos + staged;
        const copies = 1 + @as(usize, @intFromBool(staged != 0));
        if (incoming > self.budget or CachePlan.cost(incoming, copies) > self.byte_limit)
            return error.PrefixCacheTooLarge;
        if (replace) self.remove(gpa, self.entries.items.len - 1);
        // Many short entries can hit the byte bound before the token
        // bound. Include both copies when a shared header is staged.
        while (self.tokens > self.budget - incoming or
            CachePlan.cost(self.tokens + incoming, self.entries.items.len + copies) > self.byte_limit)
        {
            const victim = &self.entries.items[0];
            if (self.disk) |disk| try disk.evictRam(victim.ids, &victim.snap, progress);
            self.remove(gpa, 0);
            self.evictions += 1;
        }
    }

    /// Evicts entries until a snapshot of `tokens` more fits both bounds,
    /// for a caller that frees it before the next insert. False, evicting
    /// nothing, when it cannot fit.
    fn reserve(self: *PrefixCache, gpa: std.mem.Allocator, tokens: usize, progress: anytype) !bool {
        if (tokens > self.budget or CachePlan.cost(tokens, 1) > self.byte_limit) return false;
        try self.makeRoom(gpa, tokens, 0, false, progress);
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
        var e: Entry = .{ .ids = gpa.dupe(u32, ids) catch &.{}, .snap = snap, .last_used = self.turn };
        if (e.ids.len != ids.len) return free(gpa, &e);
        self.entries.append(gpa, e) catch return free(gpa, &e);
        self.tokens += ids.len;
    }
};

/// State for one prompt and its continuation.
pub const Sequence = struct {
    state: qwen4.State,
    last: u32,
    hold: ?Disk.Hold = null,
    recent: ?Standby.Hold = null,
    /// Prompt tokens restored from the cache.
    cached: u32 = 0,
    /// Newly computed tokens covered by the published RAM snapshots.
    cache_write_tokens: u32 = 0,

    /// Admits a sequence of `ids` plus up to `max_new` generated tokens and
    /// prefills all of `ids` but the last, as generate_step does: from the
    /// longest cached snapshot it continues, saving snapshots only at
    /// 2048-token boundaries. Refuses before any response when
    /// the GPU cannot hold it or a route is not ported.
    pub fn start(gpa: std.mem.Allocator, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, cache: *PrefixCache, ids: []const u32, max_new: u32) !Sequence {
        var scratch: metal.ScratchPool = .{};
        defer scratch.deinit();
        return startInterleaved(gpa, model, device, queue, &scratch, cache, ids, max_new, null, {});
    }

    fn startInterleaved(gpa: std.mem.Allocator, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, scratch: *metal.ScratchPool, cache: *PrefixCache, ids: []const u32, max_new: u32, capture: ?qwen4.Capture, progress: anytype) !Sequence {
        if (ids.len == 0) return error.EmptyInput;
        if (ids[ids.len - 1] >= inventory.vocab) return error.InvalidToken;
        const need = std.math.cast(u32, ids.len + max_new) orelse return error.SequenceTooLong;
        // The shared LRU and disk only index client prompts. A replayable
        // thought can extend the last idle slot using actual prefill state.
        const prompt = if (@TypeOf(progress) == Admission) ids[0 .. progress.job.original_prompt_len orelse ids.len] else ids;
        const ram = cache.lookup(prompt);
        const ram_pos = if (ram) |snap| snap.pos else 0;
        if (need > inventory.max_context_tokens) return error.ContextTooLarge;
        // A new session may get only a share of the RAM cache. Cover
        // the gap between its actual tail and the last reusable chunk.
        const previous_turn = cache.turn;
        const previous_use = if (ram != null) cache.entries.items[cache.entries.items.len - 1].last_used else 0;
        const plan = if (prompt.len == ids.len) cache.plan(prompt, ram_pos) else PrefixCache.Plan{};
        errdefer cache.rollbackTurn(previous_turn, previous_use);
        const boundary = if (cache.disk) |disk| disk.boundary(prompt.len, @max(ram_pos, plan.tail)) else 0;
        // The isolated verifier leaves its slot's second recurrent state
        // unused. Ordinary decode needs both states, so it can keep the
        // checkpoint only while an additional slot is idle.
        const park = if (@TypeOf(progress) == Admission and cache.standby.context != 0 and
            progress.job.decision == null and !progress.rounds.hasStreams() and
            (capture != null or progress.idleSlots() >= 2))
            Standby.boundary(prompt.len, ids.len, ram_pos, progress.job.replay_thought)
        else
            0;
        // Allow growth without allocating a full 1M KV on the first turn.
        const reserve = if (boundary != 0) cache.disk.?.context else if (park != 0) cache.standby.context else 0;
        const capacity = if (reserve == 0) need else @min(reserve, std.math.ceilPowerOfTwoAssert(u32, need));
        if (capacity < need) return error.ContextTooLarge;
        const idle = if (@TypeOf(progress) == void) 1 else progress.idleSlots();
        const restored = if (cache.disk) |disk| try disk.acquire(model, device, prompt, capacity, ram_pos, idle, progress) else null;
        // With three idle slots even ordinary decode can keep one peer:
        // current state, peer and a spare for the rolling copy. The peer's
        // key fits in its unused second rolling state. Busy admissions
        // reclaim the peer before allocating anything.
        var saved: ?Standby.Tail = null;
        defer if (saved) |*part| part.deinit(gpa);
        // With a spare slot, a growing session can move directly to
        // larger KV buffers even when the RAM checkpoint lags far behind.
        const can_grow = park != 0 and idle >= 4 and cache.standby.count() != 0 and
            model.pipelines.batch != null and model.canCoexist(device, capacity);
        var parked = cache.standby.take(gpa, prompt, if (can_grow) 0 else need, ram_pos, park != 0 and idle >= 3, &saved);
        if (parked) |*prev| if (prev.capacity < need) {
            const end = if (saved) |*part| part.saved.end else prev.pos;
            model.growIdle(device, queue, prev, capacity, end) catch |err| {
                prev.deinit();
                if (err != error.BufferCreateFailed) return err;
                // Release the outgrown slot before a normal allocation.
                if (saved) |*part| part.deinit(gpa);
                saved = null;
                parked = null;
            };
        };
        if (parked == null and cache.standby.count() != 0 and !model.canCoexist(device, capacity))
            cache.standby.clear(gpa);
        var state = if (restored) |r| r.state else parked orelse try model.initState(device, capacity);
        var original = if (restored) |r| r.original else null;
        errdefer |err| {
            // Prefill drains submitted work before returning. Only the
            // original, complete boundary can be reused after a reset.
            // Always discard a state that has seen a GPU error.
            if (original != null and @as(anyerror, err) == error.ConnectionResetByPeer) {
                original.?.finish(&state);
            } else {
                if (original) |*h| h.cancel();
                state.deinit();
            }
        }
        if (restored == null and parked == null and ram != null) try state.restoreInterleaved(ram.?, progress);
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
        var reused = cached;
        // If another full boundary is coming, complete the open chunk
        // using its original dimensions before staging any new snapshot.
        if (saved) |*part| if (park > cached) {
            reused = try part.resumeChunk(&state, model, device, queue, scratch, ids, progress);
        };
        // Stage both copies until the entire prefill succeeds. A reset or
        // a failed later chunk must not publish a partial request.
        var staged: [2]?qwen4.Snapshot = .{ null, null };
        errdefer for (&staged) |*item| {
            if (item.*) |*snap| snap.deinit(gpa);
        };
        var reserved: usize = 0;
        const tail = if (parked != null and cache.redundantGrowth(plan, ram_pos, cached)) 0 else plan.tail;
        for ([_]usize{ plan.shared, tail }, &staged) |pos, *item| {
            // A disk hit exactly at a planned boundary can return to
            // the host LRU. Never roll back to save a shorter prefix.
            if (pos == 0 or pos < state.pos) continue;
            try model.prefillInterleaved(device, queue, scratch, &state, ids[state.pos .. pos + 1], progress);
            item.* = try stageSnapshot(gpa, &state, cache, reserved, plan.replace, progress);
            if (item.* != null) reserved += pos;
        }
        var hold: ?Disk.Hold = null;
        errdefer if (hold) |*h| h.cancel();
        const reuse = original != null and boundary == cached;
        if (boundary != 0 and !reuse) {
            try model.prefillInterleaved(device, queue, scratch, &state, ids[state.pos .. boundary + 1], progress);
            hold = cache.disk.?.hold(ids[0..boundary], &state);
        }
        var recent: ?Standby.Hold = null;
        errdefer if (recent) |*h| h.cancel();
        if (park != 0) {
            std.debug.assert(park >= state.pos);
            if (park > state.pos)
                try model.prefillInterleaved(device, queue, scratch, &state, ids[state.pos .. park + 1], progress);
            recent = cache.standby.hold(gpa, ids[0..park], &state);
            // This turn may end inside the same chunk. Save the aligned
            // rollback point before resuming the terminal segment.
            if (saved) |*part| if (park == cached) {
                reused = try part.resumeChunk(&state, model, device, queue, scratch, ids, progress);
            };
        }
        try model.prefillInterleaved(device, queue, scratch, &state, ids[state.pos..], progress);
        if (recent) |*h| {
            // Reuse an identical terminal segment across repeats and a
            // force-close retry. Never record generated or repaired text.
            if (saved != null and park == cached and reused + 1 == prompt.len and reused == saved.?.saved.end) {
                h.tail = saved;
                saved = null;
            } else if (idle >= 4 and prompt.len == ids.len and state.pos >= park + 128) {
                if (saved) |*part| part.deinit(gpa);
                saved = null;
                h.tail = Standby.Tail.save(gpa, &state, ids[park..]) catch null;
            }
        }
        var stored = cached;
        for (staged) |item| if (item) |snap| {
            const before = cache.tokens;
            cache.insert(gpa, ids[0..snap.pos], snap);
            // A shared snapshot can overlap the session snapshot. Count a
            // prompt token once and only if the insertion succeeded.
            if (cache.tokens > before) stored = @max(stored, snap.pos);
        };
        if (original) |*h| {
            if (reuse) hold = h.* else h.cancel();
        }
        return .{ .state = state, .last = ids[ids.len - 1], .cached = reused, .cache_write_tokens = stored -| reused, .hold = hold, .recent = recent };
    }

    fn stageSnapshot(gpa: std.mem.Allocator, state: *const qwen4.State, cache: *PrefixCache, reserved: usize, replace: bool, progress: anytype) !?qwen4.Snapshot {
        // A matched private entry is last in the LRU. Transfer ownership
        // before growing it, so a cancelled prefill cannot publish it.
        var previous: ?qwen4.Snapshot = null;
        if (replace and cache.disk == null) {
            const old = cache.entries.pop().?;
            cache.tokens -= old.ids.len;
            gpa.free(old.ids);
            previous = old.snap;
        }
        cache.makeRoom(gpa, state.pos, reserved, replace and previous == null, progress) catch |err| {
            if (previous) |*s| s.deinit(gpa);
            return err;
        };
        // A cache allocation is optional. A disconnect still cancels admission.
        const staged = if (cache.disk == null)
            state.extendSnapshot(gpa, previous, progress)
        else
            state.snapshotInterleaved(gpa, progress);
        return staged catch |err| {
            if (err == error.OutOfMemory) return null;
            return err;
        };
    }

    pub fn deinit(self: *Sequence) void {
        if (self.recent) |*h| return h.finish(&self.state);
        if (self.hold) |*h| h.finish(&self.state) else self.state.deinit();
    }

    fn discardRecent(self: *Sequence) void {
        if (self.recent) |*h| h.cancel();
        self.recent = null;
    }

    /// A failed sequence cannot publish a checkpoint.
    fn cancelHold(self: *Sequence) void {
        self.discardRecent();
        if (self.hold) |*h| h.cancel();
        self.hold = null;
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

/// A System One decision: questions that share a prefix, each answered by
/// the logits of its option labels after the question's last token.
/// Nothing is generated.
pub const Decision = struct {
    /// The tokens every question shares.
    prefix: []const u32,
    /// Each question's tokens after the prefix.
    suffixes: []const []const u32,
    /// Each question's option label tokens.
    labels: []const []const u32,
    /// Receives each label's logit, in question and option order.
    logits: []f64,
    /// Tests turn this off to cover the paths taken when a state cannot
    /// rewind to the prefix end.
    rewind: bool = true,

    /// Positions the largest question needs: the prefix and its suffix.
    pub fn capacity(self: *const Decision) usize {
        var longest: usize = 0;
        for (self.suffixes) |s| longest = @max(longest, s.len);
        return self.prefix.len + longest;
    }

    /// Zero if this request needs more than one suffix pass. A large
    /// request still groups its own questions in runQuestions.
    fn groupRows(self: *const Decision, model: *const qwen4.Model) usize {
        if (model.segmentLimit(self.prefix.len) == 0) return 0;
        const limit = model.segmentLimit(self.suffixes[0].len -| 1);
        var rows: usize = 0;
        for (self.suffixes) |ids| {
            const n = ids.len -| 1;
            if (model.segmentLimit(n) != limit) return 0;
            rows += n;
            if (rows > limit) return 0;
        }
        return rows;
    }

    const Question = struct {
        index: usize,
        at: usize,
        rows: usize,

        fn shorter(_: void, a: Question, b: Question) bool {
            return a.rows < b.rows;
        }
    };

    fn scoreAt(self: *const Decision, state: *qwen4.State, index: usize, at: usize) qwen4.Score {
        const ids = self.suffixes[index];
        const labels = self.labels[index];
        return .{ .state = state, .id = ids[ids.len - 1], .labels = labels, .logits = self.logits[at..][0..labels.len] };
    }

    /// Fork a prefix into otherwise idle slots. Bound the per-branch KV
    /// copy to 24K positions. Longer states use the rolling rewind path.
    fn runQuestions(self: *const Decision, gpa: std.mem.Allocator, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, scratch: *metal.ScratchPool, steps: *metal.ScratchPool, first: *qwen4.State, room: usize, progress: anytype) !bool {
        if (room < 2 or self.suffixes.len < 2 or first.capacity > 24 * 1024 or !qwen4.State.canRewind(first.pos, self.capacity())) return false;
        if (self.suffixes.len > qwen4.max_segments) return false;
        var order: [qwen4.max_segments]Question = undefined;
        // Adjacent projections can merge when their routes agree. Keep
        // output slices in the original question order.
        var at: usize = 0;
        var packable: usize = 0;
        for (self.suffixes, self.labels, 0..) |ids, labels, i| {
            const n = ids.len -| 1;
            if (model.segmentLimit(n) != 0) packable += 1;
            order[i] = .{ .index = i, .at = at, .rows = n };
            at += labels.len;
        }
        if (packable < 2) return false;
        std.mem.sortUnstable(Question, order[0..self.suffixes.len], {}, Question.shorter);
        var width = @min(room, packable, qwen4.max_segments);
        while (width > 1 and device.memory.current + qwen4.Model.batchBytes(first.capacity, width - 1) > device.recommendedWorkingSet()) width -= 1;
        if (width < 2) return false;
        var states: [qwen4.max_segments - 1]qwen4.State = undefined;
        var initialized: usize = 0;
        defer for (states[0..initialized]) |*state| state.deinit();
        for (states[0 .. width - 1]) |*state| {
            state.* = model.initState(device, first.capacity) catch return false;
            initialized += 1;
        }
        const base = first.pos;
        var rolling: ?qwen4.Snapshot = null;
        defer if (rolling) |*r| r.deinit(gpa);
        var start: usize = 0;
        while (start < self.suffixes.len) {
            const limit = model.segmentLimit(order[start].rows);
            var prompts: [qwen4.max_segments]qwen4.Prompt = undefined;
            var scores: [qwen4.max_segments]qwen4.Score = undefined;
            var count: usize = 0;
            var rows: usize = 0;
            while (count < width and start + count < self.suffixes.len) : (count += 1) {
                const q = order[start + count];
                const ids = self.suffixes[q.index];
                rows += q.rows;
                // An unusually long or short question runs alone, without
                // forcing all the other questions down the serial path.
                if (count != 0 and (limit == 0 or rows > limit or model.segmentLimit(q.rows) != limit)) break;
                const state = if (count == 0) first else &states[count - 1];
                prompts[count] = .{ .state = state, .ids = ids };
                scores[count] = self.scoreAt(state, q.index, q.at);
            }
            if (rolling) |*r| {
                first.rewind(base, r);
            } else if (count < self.suffixes.len) {
                rolling = first.snapshotRolling(gpa) catch return false;
            }
            if (count == 1) {
                try model.prefillInterleaved(device, queue, scratch, first, prompts[0].ids, progress);
            } else {
                try model.forkStates(queue, first, states[0 .. count - 1]);
                try model.prefillSegments(device, queue, scratch, prompts[0..count], progress);
            }
            try model.score(device, queue, steps, scores[0..count]);
            if (@TypeOf(progress) != void) try progress.afterDecisionQuestion();
            start += count;
        }
        return true;
    }

    /// Prefills the prefix once, from the prefix cache like a chat prompt.
    /// Each question continues that state with its suffix and one step. A
    /// suffix's prefill starts at the prefix end, not at a 2048-token
    /// boundary, so answers match mlx-lm on the same prompt only up to
    /// rounding. Returns the prompt tokens restored from the cache.
    ///
    /// `scratch` serves the prefills and `steps` the single decode steps.
    /// A prefill reuses buffers by size and a step by position, so sharing
    /// one pool strands a few buffers per question until its slots run out.
    pub fn run(self: *const Decision, gpa: std.mem.Allocator, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, scratch: *metal.ScratchPool, steps: *metal.ScratchPool, cache: *PrefixCache, progress: anytype) !u32 {
        // The prefix and one more token, so the sequence prefills exactly
        // the prefix and admits the rest of the longest suffix.
        const first = try std.mem.concat(gpa, u32, &.{ self.prefix, self.suffixes[0][0..1] });
        defer gpa.free(first);
        const rest: u32 = @intCast(self.capacity() - first.len);
        var seq: ?Sequence = null;
        if (@TypeOf(progress) != void and self.rewind) {
            const engine = progress.rounds.engine;
            seq = try engine.decision_states.document.start(engine, first, rest, scratch, progress);
        }
        if (seq == null) seq = try Sequence.startInterleaved(gpa, model, device, queue, scratch, cache, first, rest, null, progress);
        defer if (seq) |*s| s.deinit();
        errdefer if (seq) |*s| s.cancelHold();
        const cached = seq.?.cached;
        const state_capacity = seq.?.state.capacity;
        // Refuse a suffix route this GPU lacks before any question runs.
        for (self.suffixes) |suffix| try model.checkPrefill(&seq.?.state, suffix);
        // A question only appends to the prefix state, so a later question
        // can rewind it: restore what a prefill overwrites (about 60 MiB,
        // whatever the prefix length) and reuse the prefix's KV rows in
        // place. That needs no second state and no room in the cache.
        if (@TypeOf(progress) != void and self.rewind) {
            const room = progress.decisionRoom(cache);
            if (try self.runQuestions(gpa, model, device, queue, scratch, steps, &seq.?.state, room, progress)) return cached;
        }
        const base = seq.?.state.pos;
        const several = self.suffixes.len > 1;
        var rolling: ?qwen4.Snapshot = if (several and self.rewind and qwen4.State.canRewind(base, self.capacity())) try seq.?.state.snapshotRolling(gpa) else null;
        defer if (rolling) |*r| r.deinit(gpa);
        // Otherwise the worker admits nothing else while a decision runs,
        // so a host copy of the prefix state for later questions only needs
        // room in the cache while it lives. Without room, each later
        // question prefills the prefix again. It is not cached: off a
        // 2048-token boundary, chat prompts restored from it would no
        // longer match a cold prefill.
        var shared: ?qwen4.Snapshot = if (several and rolling == null and try cache.reserve(gpa, self.prefix.len, progress)) try seq.?.state.snapshotInterleaved(gpa, progress) else null;
        defer if (shared) |*s| s.deinit(gpa);
        // Admission counts one state, so only one may be alive at a time.
        var fresh: ?qwen4.State = null;
        defer if (fresh) |*f| f.deinit();
        var at: usize = 0;
        for (self.suffixes, self.labels, 0..) |suffix, labels, i| {
            if (i > 0) {
                if (rolling) |*r| {
                    seq.?.state.rewind(base, r);
                } else {
                    if (seq) |*s| s.deinit();
                    seq = null;
                    if (fresh) |*f| f.deinit();
                    fresh = null;
                    if (shared) |*snap| {
                        fresh = try model.initState(device, state_capacity);
                        try fresh.?.restoreInterleaved(snap, progress);
                    } else seq = try Sequence.startInterleaved(gpa, model, device, queue, scratch, cache, first, rest, null, progress);
                }
            }
            const state = if (seq) |*s| &s.state else &fresh.?;
            try model.prefillInterleaved(device, queue, scratch, state, suffix, progress);
            try model.score(device, queue, steps, &.{self.scoreAt(state, i, at)});
            at += labels.len;
            if (@TypeOf(progress) != void) try progress.afterDecisionQuestion();
        }
        return cached;
    }
};

const Generation = struct {
    out: []u32,
    stop_tokens: []const []const u32,
    sink: Sink,
    scheduler: ?*Engine = null,
    n: usize = 0,
    accepted: u32 = 0,
    attempted: u32 = 0,

    // The verifier already has the counts on the host. Exclude the anchor
    // and the guaranteed correction/bonus, and ignore non-neural proposals.
    pub fn recordRound(g: *Generation, _: anytype, source: @import("../model/qwen4/spec.zig").Proposal, result: anytype, width: usize, _: u64, _: u64) void {
        if (source != .dflash) return;
        g.attempted += @intCast(width - 1);
        g.accepted += @intCast(result.accepted - 1);
    }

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
    /// Set only for an internal continuation of a request already counted.
    original_prompt_len: ?usize = null,
    replay_thought: bool = false,
    selection: sampling.Selection = .{},
    out: []u32,
    stop_tokens: []const []const u32,
    /// Answers a decision instead of generating into `out`, which is empty.
    /// submit returns once its logits are written.
    decision: ?*const Decision = null,
    next: ?*Request = null,
    changed: Io.Condition = .init,
    cached: ?u32 = null,
    cache_write_tokens: u32 = 0,
    produced: usize = 0,
    cancelled: bool = false,
    done: bool = false,
    failure: ?anyerror = null,

    /// The worker owns these observations until close, except for the
    /// enqueue and first receipt times, which belong to the connection.
    queued_ns: u64 = 0,
    started_ns: u64 = 0,
    admitted_ns: u64 = 0,
    first_ns: u64 = 0,
    finished_ns: u64 = 0,
    peak_batch: u32 = 0,
    rounds: u32 = 0,
    probes: u32 = 0,
    paused_tokens: u32 = 0,
    retired_tokens: u32 = 0,
    continuation_prefill_ns: u64 = 0,
    continuation_computed_tokens: u32 = 0,
    emitted: u32 = 0,
    accepted: u32 = 0,
    attempted: u32 = 0,
    occupancy: metrics.CacheSnapshot = undefined,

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
        if (self.out.len == 0 and self.decision == null) return error.EmptyInput;
        if (self.capacity() > std.math.maxInt(u32)) return error.SequenceTooLong;
        const e = self.engine;
        self.queued_ns = now();
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        if (e.tail) |tail| tail.next = self else e.head = self;
        e.tail = self;
        e.ready.set(e.io);
        while (self.cached == null and !self.done) self.changed.waitUncancelable(e.io, &e.mutex);
        return self.cached orelse return self.failure.?;
    }

    /// Positions the request needs: its prompt and output, or its decision.
    fn capacity(self: *const Request) usize {
        if (self.decision) |d| return d.capacity();
        return self.ids.len + self.out.len;
    }

    fn waitForOutput(self: *Request, n: usize) !usize {
        const e = self.engine;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        while (n == self.produced and !self.done) self.changed.waitUncancelable(e.io, &e.mutex);
        if (n == self.produced) if (self.failure) |err| return err;
        return self.produced;
    }

    /// The connection can fall behind (for example, during a socket write).
    /// Replay each prefix in order so text stops and SSE chunks stay identical.
    pub fn consume(self: *Request, sink: Sink) !usize {
        var n: usize = 0;
        var end = try self.waitForOutput(0);
        if (end != 0) self.first_ns = now();
        while (n != end) : (end = try self.waitForOutput(n)) {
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
        return n;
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
        self.admitted_ns = now();
        e.publishCache();
        if (self.decision == null) {
            self.peak_batch = 1;
            e.view.active_streams += 1;
        }
        if (self.decision == null and self.original_prompt_len == null) {
            const stats = &e.view.stats;
            if (cached != 0) stats.hits += 1 else stats.misses += 1;
            stats.hit_tokens += cached;
            stats.computed_tokens += self.ids.len - cached;
        }
        self.changed.signal(e.io);
    }

    /// Both jobs have retired. Keep the original TTFT and prompt statistics
    /// while accounting for the full decode, including the intervention.
    pub fn includeContinuation(self: *Request, later: *const Request) void {
        std.debug.assert(self.done and later.done);
        self.finished_ns = later.finished_ns;
        self.peak_batch = @max(self.peak_batch, later.peak_batch);
        self.rounds += later.rounds;
        self.probes += later.probes;
        self.paused_tokens += later.paused_tokens;
        self.retired_tokens += later.retired_tokens;
        self.continuation_prefill_ns = later.admitted_ns -| later.started_ns;
        if (later.cached) |cached| self.continuation_computed_tokens = @intCast(later.ids.len - cached);
        self.emitted += later.emitted;
        self.accepted += later.accepted;
        self.attempted += later.attempted;
        self.occupancy = later.occupancy;
    }

    fn finish(self: *Request, failure: ?anyerror) void {
        const e = self.engine;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        self.finishLocked(failure);
    }

    fn finishLocked(self: *Request, failure: ?anyerror) void {
        const e = self.engine;
        self.finished_ns = now();
        if (self.cached != null and self.decision == null) e.view.active_streams -= 1;
        e.publishCache();
        self.occupancy = e.view.cache;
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
    lane: ?*multi.Lane = null,
    retired_at: ?usize = null,
    closed: bool = false,
    failure: ?anyerror = null,

    // Prefill (including a cache hit) leaves the final prompt token
    // for decode. Only published outputs advance this stream's position.
    fn selection(self: *const Slot) sampling.Selection {
        return self.job.selection.at(self.gen.n);
    }

    fn activate(self: *Slot, rounds: *Rounds, candidate: ?*multi.Lane, joint: bool) !void {
        const e = rounds.engine;
        // An idle worker can answer a one-token request in place. There
        // is no successor to queue, so it needs no second rolling state.
        // A request joining other streams still shares their next round.
        if (e.model.resident == null or (self.gen.out.len == 1 and (candidate != null or !rounds.hasStreams()))) return self.runAlone(e);
        if (self.seq.state.capture != null) {
            // Only the idle single-stream path may borrow the first draft
            // context. It yields at a verified boundary when a client joins.
            const single = self.seq.state.capture.?.buffer.handle == e.spec.?.draft.taps.handle;
            if (single and !joint and !rounds.hasStreams() and (!e.queued() or e.limit() == 1)) {
                self.job.admit(self.seq.cached);
                const stats = try e.spec.?.generateWithSelection(&e.pools, &self.seq.state, self.job.ids, self.gen.out.len, self.selection(), &self.gen);
                self.job.rounds = @intCast(stats.rounds);
                self.job.probes = @intCast(stats.probes);
                self.job.paused_tokens = @intCast(stats.ordinary);
                if (stats.retired) self.retired_at = self.gen.n;
                self.job.emitted = @intCast(stats.emitted);
                std.log.scoped(.peregrine_serve).info("Qwen4 DFlash2 rounds={d} verified_rows={d} emitted_after_seed={d} prompt_rounds={d} prompt_emitted={d} resume={any} repeat_rounds={d} repeat_emitted={d} probes={d} ordinary={d}", .{ stats.rounds, stats.rows, stats.emitted, stats.prompt_rounds, stats.prompt_emitted, stats.next_anchor != null, stats.repeat_rounds, stats.repeat_emitted, stats.probes, stats.ordinary });
                self.seq.last = stats.next_anchor orelse {
                    self.closed = true;
                    return;
                };
            }
            if (e.limit() == 1 or e.queued() or rounds.hasStreams())
                self.seq.discardRecent();
            if (candidate) |lane| {
                if (self.gen.n == 0 or e.queued()) return self.join(e, lane, joint);
            }
            self.seq.state.capture = null;
        }
        const stream = self.openStream(e, self.seq.last) catch |err| switch (err) {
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

    fn openStream(self: *Slot, e: *Engine, last: u32) !qwen4.DecodeStream {
        // A parked prefix can be reused after a stop. Keep its complete
        // rolling state, as well as the normal path at smaller widths.
        return if (self.seq.hold == null and self.seq.recent == null)
            qwen4.DecodeStream.initTerminal(e.device, &self.seq.state, last, e.limit())
        else
            qwen4.DecodeStream.init(e.device, &self.seq.state, last);
    }

    fn join(self: *Slot, e: *Engine, lane: *multi.Lane, joint: bool) !void {
        const spec = e.spec.?;
        const state = &self.seq.state;
        // A yielded single-stream request already consumed its prompt.
        // Start the new draft history with the next verified anchor.
        const origin = if (state.capture) |tap| tap.origin else state.pos;
        state.capture = lane.capture(spec, origin);
        if (self.gen.n == 0) self.job.admit(self.seq.cached);
        lane.begin(spec, origin, self.job.ids, self.gen.out[0..self.gen.n]);
        self.lane = lane;
        // A packed prompt can also share its first step. Start isolated
        // and returning clients immediately to avoid a scheduling delay.
        if (!joint or self.gen.n != 0) try self.seed(e);
    }

    fn seed(self: *Slot, e: *Engine) !void {
        const greedy = try e.model.step(e.device, e.queue, &e.pools[0], &self.seq.state, self.seq.last);
        const id = self.seq.state.choose(self.selection(), greedy);
        if (try self.gen.token(id)) self.lane.?.append(id) else self.closed = true;
    }

    fn runAlone(self: *Slot, e: *Engine) !void {
        if (self.gen.n == 0) self.job.admit(self.seq.cached);
        try e.model.decodeWithSelection(e.device, e.queue, &e.pools, &self.seq.state, self.seq.last, self.gen.out.len - self.gen.n, self.selection(), &self.gen);
        self.closed = true;
    }

    fn fail(self: *Slot, err: anyerror) void {
        self.closed = true;
        self.failure = err;
    }

    fn release(self: *Slot) void {
        if (self.retired_at) |at| self.job.retired_tokens = @intCast(self.gen.n - at);
        self.job.accepted = self.gen.accepted;
        self.job.attempted = self.gen.attempted;
        if (self.stream) |*stream| {
            std.debug.assert(stream.pending == 0);
            stream.deinit();
        }
        if (self.lane) |lane| {
            // Release references to the previous client's proposal history.
            std.log.scoped(.peregrine_serve).info("Qwen4 batch verification rounds={d} emitted={d} peak={d} scratch={d}", .{ self.job.rounds, self.job.emitted, self.job.peak_batch, self.job.engine.spec.?.scratchBytes() });
            lane.lookup = undefined;
        }
        if (self.failure != null) self.seq.cancelHold();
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
            // A prefill can drain the command without another admission
            // scan. Discard a cancelled row before advancing its sampler.
            if (s.closed or Request.stopped(s.job)) {
                s.closed = true;
                stream.pending -= 1;
                continue;
            }
            const greedy = stream.accept();
            const id = stream.state.choose(s.selection(), greedy);
            const more = s.gen.token(id) catch |err| {
                s.fail(err);
                continue;
            };
            s.closed = !more;
        }
    }
};

/// At most three deferrals before active decoders get another turn.
/// The last prompt in a group always runs with normal interleaving.
const ShortGroup = struct {
    const max_prompts = qwen4.max_prompts;
    const max_tokens = 512;
    joined: usize = 0,
    tokens: usize = 0,

    fn admit(self: *ShortGroup, tokens: usize) bool {
        if (tokens > max_tokens) return false;
        self.joined += 1;
        self.tokens += tokens;
        return self.joined < max_prompts and self.tokens < max_tokens;
    }
};

/// Compare verified progress against ordinary batching. Wider batches
/// amortize a normal step better, so they need a higher acceptance rate.
/// Check earlier if most drafters score the full vocabulary. No timing
/// decisions or counters survive a change in the active group.
const Acceptance = struct {
    rounds: usize = 0,
    kept: usize = 0,

    fn slow(self: *Acceptance, width: usize, kept: usize, full: usize) bool {
        self.rounds += 1;
        self.kept += kept;
        const expensive = full * 2 >= width;
        const window: usize = if (expensive) 4 else 16;
        if (self.rounds < window) return false;
        // Break even near 1.5, 1.75 and 2 tokens per client per round.
        const quarters: usize = if (expensive or width >= 4) 8 else if (width == 1) 6 else 7;
        const drop = 4 * self.kept < quarters * self.rounds * width;
        self.* = .{};
        return drop;
    }
};

/// Only one previous round can be awaiting publication. Keep each
/// submission's own row map even if streams stop or join between them.
const Rounds = struct {
    engine: *Engine,
    active: []?Slot,
    pending: ?Flight = null,
    short: ShortGroup = .{},
    prepaid: usize = 0,
    acceptance: Acceptance = .{},

    // Wide ordinary batches and speculative groups can share a prefill
    // when more clients are already waiting. Never wait to fill a group.
    fn groupShortPrompt(self: *Rounds, tokens: usize) bool {
        if (self.active.len <= 32 and self.engine.spec_batch == null) return false;
        return self.short.admit(tokens) and self.engine.queued();
    }

    fn hasStreams(self: *const Rounds) bool {
        for (self.active) |*entry| {
            if (entry.*) |*slot| if (slot.stream != null or slot.lane != null) return true;
        }
        return false;
    }

    /// A live group is either entirely pipelined or entirely speculative.
    /// Bind the capture destination before prefill can yield to older jobs.
    fn laneFor(self: *const Rounds, entry: *?Slot) ?*multi.Lane {
        const batch = self.engine.spec_batch orelse return null;
        var selected: ?*multi.Lane = null;
        for (self.active, 0..) |*other, i| {
            if (entry == other) selected = &batch.lanes[i];
            if (other.*) |*slot| if (slot.stream != null) return null;
        }
        return selected;
    }

    // Reserve every rolling state first. Allocation failure leaves the
    // original speculative group intact. Once the journal has been
    // materialized each stream can start at its own last output token.
    fn resumeBatch(self: *Rounds, slots: []const *Slot, batch: *multi.Batch) void {
        for (slots, 0..) |s, i| {
            s.stream = s.openStream(self.engine, s.lane.?.ids[0]) catch {
                for (slots[0..i]) |prior| {
                    prior.stream.?.deinit();
                    prior.stream = null;
                }
                return;
            };
        }
        for (slots) |s| {
            const lane = s.lane.?;
            s.seq.state.capture = null;
            s.lane = null;
            batch.engine.chain.finishPart(&s.seq.state, &lane.cursor) catch |err| s.fail(err);
        }
        std.log.scoped(.peregrine_serve).info("Qwen4 resumed ordinary decode for {d} streams after low acceptance", .{slots.len});
    }

    fn verify(self: *Rounds, batch: *multi.Batch) bool {
        var jobs: [multi.max_streams]multi.Job = undefined;
        var slots: [multi.max_streams]*Slot = undefined;
        var count: usize = 0;
        for (self.active) |*entry| {
            const s = if (entry.*) |*slot| slot else continue;
            if (s.closed) continue;
            const lane = s.lane orelse continue;
            if (Request.stopped(s.job)) {
                s.closed = true;
                self.acceptance = .{};
                continue;
            }
            jobs[count] = .{
                .lane = lane,
                .state = &s.seq.state,
                .selection = s.selection(),
                .remaining = s.gen.out.len - s.gen.n,
                .seed = if (s.gen.n == 0) s.seq.last else null,
            };
            slots[count] = s;
            count += 1;
        }
        if (count == 0) return false;
        std.debug.assert(self.pending == null);
        // All other clients in a packed prompt may already have left.
        if (count == 1 and jobs[0].seed != null) {
            slots[0].seed(self.engine) catch |err| slots[0].fail(err);
            return true;
        }
        batch.verifyRound(jobs[0..count]) catch |err| {
            for (slots[0..count]) |s| s.fail(err);
            return true;
        };
        var fewest: usize = 8;
        var emitted: usize = 0;
        var full: usize = 0;
        var changed = false;
        for (slots[0..count]) |s| {
            const l = s.lane.?;
            fewest = @min(fewest, l.cursor.accepted);
            emitted += l.cursor.accepted;
            const initial = s.gen.n == 0;
            if (initial) {
                changed = true;
            } else {
                full += @intFromBool(l.source == .dflash and l.context.columns == inventory.vocab);
                s.job.rounds += 1;
                s.gen.recordRound(null, l.source, l.cursor, l.count, 0, 0);
            }
            for (batch.engine.chain.acceptedTokens(l.cursor)) |id| {
                if (!initial) s.job.emitted += 1;
                const more = s.gen.token(id) catch |err| {
                    s.fail(err);
                    break;
                };
                if (!more) {
                    s.closed = true;
                    break;
                }
                l.append(id);
            }
            changed = changed or s.closed;
        }
        if (changed) {
            self.acceptance = .{};
        } else if (self.acceptance.slow(count, emitted, full)) {
            self.resumeBatch(slots[0..count], batch);
        }
        // A full copy can produce dozens of tokens. Count up to eight of
        // them toward the turns due during a prefill, for every live client.
        self.prepaid = fewest - 1;
        return true;
    }

    fn interleave(self: *Rounds) void {
        if (self.prepaid == 0) return self.step();
        self.prepaid -= 1;
        self.drain();
    }

    // The worker can prepare a short prefill while the preceding decode
    // is running. Publish that decode once the first group is queued.
    // Each packed connection is checked separately after GPU completion.
    pub fn afterPrefillGroup(self: *Rounds, _: u32, done: usize, _: usize) !void {
        if (done == 1) self.drain();
    }

    // An encoded successor can still reference a slot that just stopped.
    // Release slots only after that command has been committed or aborted.
    fn complete(self: *Rounds) void {
        if (self.pending) |*prior| prior.complete();
        self.pending = null;
    }

    // An earlier row can cancel while a later one is being sampled. Check
    // the whole candidate set again before committing or reporting an error.
    fn completeAndPrune(self: *Rounds, slots: []const *Slot) bool {
        self.complete();
        var changed = false;
        for (slots) |s| {
            if (!s.closed and !Request.stopped(s.job)) continue;
            s.closed = true;
            changed = true;
        }
        return changed;
    }

    fn drain(self: *Rounds) void {
        self.complete();
        // Let finished connections return even in the middle of a long prompt.
        for (self.active) |*entry| {
            const s = if (entry.*) |*slot| slot else continue;
            if (!s.closed or (s.stream != null and s.stream.?.pending != 0)) continue;
            s.release();
            entry.* = null;
        }
    }

    fn step(self: *Rounds) void {
        self.short = .{};
        self.prepaid = 0;
        if (self.engine.spec_batch) |batch| {
            if (self.verify(batch)) return self.drain();
        }
        self.stepOrdinary(self.engine.model);
    }

    fn stepOrdinary(self: *Rounds, model: anytype) void {
        const next = self.engine.submitRound(self, model);
        self.drain();
        self.pending = next;
    }
};

const Admission = struct {
    rounds: *Rounds,
    job: *const Request,
    group_short: bool,
    // For a group, retire connections independently once the GPU is done.
    joint: bool = false,

    fn decisionRoom(self: Admission, cache: *const PrefixCache) usize {
        if (cache.disk) |disk| if (disk.parked.items.len != 0) return 1;
        return @min(self.idleSlots(), qwen4.max_segments);
    }

    fn idleSlots(self: Admission) usize {
        var idle: usize = 0;
        for (self.rounds.active) |*entry| idle += @intFromBool(entry.* == null);
        return idle;
    }

    // The last submitted group may have been in flight for an entire chunk.
    pub fn afterPrefillChunk(self: Admission) !void {
        try self.job.checkConnection();
    }

    /// A short suffix prefill only retires the previous round. Give active
    /// streams one round per question, about as often as a long prefill does.
    pub fn afterDecisionQuestion(self: Admission) !void {
        try self.job.checkConnection();
        self.rounds.interleave();
    }

    /// Copies and SSD transfers yield even within a single long KV head.
    pub fn afterCacheCopy(self: Admission, before: usize, after: usize) !void {
        try self.job.checkConnection();
        const interval = 32 << 20;
        if (after / interval != before / interval) self.rounds.interleave();
    }

    /// Put up to five decode rounds near the centers of equal stretches
    /// of prefill work. Submit the next group before waiting on each round.
    pub fn afterPrefillGroup(self: Admission, rows: u32, done: usize, groups: usize) !void {
        if (!self.joint) try self.job.checkConnection();
        // A packed decision used to yield when each saved question was
        // copied back. Schedule explicitly now that forks stay on the GPU.
        // Short vector expert reductions take about four times as long
        // per row as a large matrix prefill. Bound work per layer group.
        if (self.job.decision != null) {
            if (!self.rounds.hasStreams()) return self.rounds.drain();
            const quantum: usize = if (rows >= 1024) 128 else 32;
            const turns = @min(16, (rows + quantum - 1) / quantum);
            const before = ((done - 1) * turns + groups / 2) / groups;
            const after = (done * turns + groups / 2) / groups;
            if (before == after) return self.rounds.drain();
            for (before..after) |_| self.rounds.interleave();
            return;
        }
        // Give active streams a turn while the CPU prepares the next
        // chunk, including any prefix snapshot.
        if (done == groups and rows == qwen4.snapshot_step) return self.rounds.interleave();
        if (done == groups or rows < 128 or self.group_short) return self.rounds.drain();
        const rounds = 1 + rows / 512;
        const end = done * rounds + groups / 2;
        if (end / groups != (end - rounds) / groups) self.rounds.interleave() else self.rounds.drain();
    }
};

/// Keep the last long decision's exact state when the next question
/// changes. The chat cache stops at complete chunks. Replaying its tail
/// can cost much more than copying this state, even for a 2K document.
/// The worker owns one immutable fork. Never borrow a parked disk slot.
const DecisionDocument = struct {
    const Entry = struct { ids: []u32, state: qwen4.State };
    entry: ?Entry = null,
    limit: u32 = 0,

    fn clear(self: *DecisionDocument, gpa: std.mem.Allocator) void {
        if (self.entry) |*e| {
            gpa.free(e.ids);
            e.state.deinit();
            self.entry = null;
        }
    }

    fn start(self: *DecisionDocument, e: *Engine, first: []const u32, rest: u32, scratch: *metal.ScratchPool, progress: Admission) !?Sequence {
        const ids = first[0 .. first.len - 1];
        if (ids.len <= qwen4.max_segment or rest > qwen4.max_segment or first.len + rest > self.limit or e.cache.disk != null) return null;
        // Give different question lengths the same capacity so they can
        // fork directly. Only the prefix IDs belong to the key.
        const capacity: u32 = @intCast(@min(self.limit, first.len + qwen4.max_segment));
        if (self.entry) |*doc| {
            if (std.mem.eql(u32, ids, doc.ids) and e.model.canCoexist(e.device, capacity)) {
                var one = [1]qwen4.State{e.model.initState(e.device, capacity) catch return null};
                errdefer one[0].deinit();
                try e.model.forkStates(e.queue, &doc.state, &one);
                return .{ .state = one[0], .last = first[ids.len], .cached = one[0].pos };
            }
            self.clear(e.gpa);
        }
        if (e.device.memory.current + qwen4.Model.batchBytes(capacity, 2) > e.device.recommendedWorkingSet()) return null;
        const extra: u32 = @intCast(capacity - first.len);
        var seq = try Sequence.startInterleaved(e.gpa, e.model, e.device, e.queue, scratch, &e.cache, first, extra, null, progress);
        errdefer seq.deinit();
        var saved = [1]qwen4.State{e.model.initState(e.device, capacity) catch return seq};
        defer if (self.entry == null) saved[0].deinit();
        try e.model.forkStates(e.queue, &seq.state, &saved);
        self.entry = .{ .ids = e.gpa.dupe(u32, ids) catch return seq, .state = saved[0] };
        return seq;
    }
};

/// Short decision prefixes are off the chat model's 2048-token boundaries.
/// Only the worker holds these states. They never enter the chat cache or
/// go to disk. A match requires the complete prefix length as well as the
/// cached token IDs, since that length controls the reduction schedule.
const DecisionStates = struct {
    const capacity = CachePlan.header_capacity;
    const Header = struct {
        rows: u32,
        ids: [capacity]u32,
        state: qwen4.State,
    };

    document: DecisionDocument = .{},
    entries: [CachePlan.max_headers]?Header = @splat(null),
    limit: usize = 0,
    next: usize = 0,
    previous: [capacity]u32 = undefined,
    previous_len: usize = 0,
    shared_rows: usize = 0,
    streak: usize = 0,

    fn clear(self: *DecisionStates, gpa: std.mem.Allocator) void {
        self.document.clear(gpa);
        for (&self.entries) |*entry| if (entry.*) |*h| {
            h.state.deinit();
            entry.* = null;
        };
        self.previous_len = 0;
        self.streak = 0;
    }

    fn shared(self: *DecisionStates, e: *Engine, jobs: []const *Request, width: usize, scratch: *metal.ScratchPool, progress: Admission, fresh: *bool) !?*const Header {
        if (self.limit == 0) return null;
        if (e.cache.disk) |disk| if (disk.parked.items.len != 0) return null;
        const first = jobs[0].decision.?;
        const ids = first.prefix;
        var common = ids.len;
        for (jobs) |job| {
            if (job.capacity() > capacity or job.ids.len != ids.len) return null;
            common = std.mem.findDiff(u32, ids[0..common], job.ids[0..common]) orelse common;
        }
        if (e.device.memory.current + qwen4.Model.batchBytes(capacity, width) > e.device.recommendedWorkingSet()) return null;
        // For serial traffic, learn a header only after seeing three
        // successive requests of the same shape. Avoid an extra prefill
        // on single-use lengths.
        const same = self.previous_len == ids.len;
        const overlap = if (same) std.mem.findDiff(u32, self.previous[0..ids.len], ids) orelse ids.len else 0;
        const repeated = overlap == ids.len;
        self.streak = if (same) @min(3, self.streak + 1) else 1;
        self.shared_rows = if (same) @min(self.shared_rows, overlap, common) else common;
        self.previous_len = ids.len;
        @memcpy(self.previous[0..ids.len], ids);
        const complete = common == ids.len and (jobs.len > 1 or repeated);
        var best: ?*const Header = null;
        for (&self.entries) |*entry| if (entry.*) |*h| {
            const n = h.state.pos;
            if (h.rows == ids.len and n <= common and (best == null or n > best.?.state.pos) and std.mem.eql(u32, h.ids[0..n], ids[0..n])) best = h;
        };
        if (best) |h| if (!complete or h.state.pos == ids.len) return h;
        // A split pays for an extra prefill and fork. Require observed
        // reuse, and leave enough tail rows for the original kernels.
        if (jobs.len < 3 and !complete) {
            if (self.streak < 3) return null;
            common = self.shared_rows;
        }
        const n = if (complete) ids.len else @min(common, ids.len -| 17);
        if (!complete and n < 24) return null;
        if (e.device.memory.current + qwen4.Model.batchBytes(capacity, width + 1) > e.device.recommendedWorkingSet()) return best;

        const entry = &self.entries[self.next];
        if (entry.*) |*old| {
            old.state.deinit();
            entry.* = null;
        }
        var state = e.model.initState(e.device, capacity) catch return null;
        errdefer state.deinit();
        var tokens: [capacity]u32 = undefined;
        @memcpy(tokens[0..n], ids[0..n]);
        tokens[n] = if (complete) first.suffixes[0][0] else ids[n];
        const rows: u32 = @intCast(ids.len);
        try e.model.prefillSegments(e.device, e.queue, scratch, &.{.{
            .state = &state,
            .ids = tokens[0 .. n + 1],
            .prefix_rows = if (complete) 0 else rows,
        }}, progress);
        entry.* = .{ .state = state, .rows = rows, .ids = undefined };
        @memcpy(entry.*.?.ids[0..n], ids[0..n]);
        self.next = (self.next + 1) % self.limit;
        fresh.* = true;
        return &entry.*.?;
    }
};

/// Last published counters, owned by the worker. Polling threads only
/// copy this value under the existing queue mutex.
pub const View = struct {
    cache: metrics.CacheSnapshot,
    active_streams: u32 = 0,
    disk_bytes: u64 = 0,
    parked_entries: usize = 0,
    stats: metrics.CumulativeCacheStats = .{
        .hits = 0,
        .misses = 0,
        .hit_tokens = 0,
        .computed_tokens = 0,
        .evictions = 0,
        .prefill_chunk_tokens = qwen4.snapshot_step,
        .prefill_chunk_group_size = 1,
    },
};

// The M5 Ultra starts dropping idle allocations after about a second.
// Space refreshes well inside that interval, even on a coalesced timer.
// Neither a timer tick nor an early wakeup extends the window.
const WarmWindow = struct {
    const interval = 700 * std.time.ns_per_ms;
    const typing = 6 * std.time.ns_per_s;

    until: u64 = 0,
    next: u64 = 0,

    fn afterWork(self: *WarmWindow, t: u64, seconds: u32) void {
        self.until = @max(self.until, t + std.time.ns_per_s * @as(u64, seconds));
        self.next = t + interval;
    }

    fn hint(self: *WarmWindow, t: u64) void {
        self.until = @max(self.until, t + typing);
    }

    // Null means sleep indefinitely. Zero means refresh now, including
    // on the first keystroke after the model has gone cold.
    fn delay(self: WarmWindow, t: u64) ?u64 {
        if (t >= self.until or self.next >= self.until) return null;
        return self.next -| t;
    }
};

test "idle refresh deadlines never extend themselves, and typing coalesces" {
    const second = std.time.ns_per_s;
    const tick = WarmWindow.interval;
    var window: WarmWindow = .{};
    window.afterWork(0, 60);
    try std.testing.expectEqual(tick, window.delay(0).?);
    window.hint(1);
    try std.testing.expectEqual(60 * second, window.until);
    try std.testing.expectEqual(0, window.delay(tick).?);
    window.next = 60 * second;
    try std.testing.expectEqual(null, window.delay(60 * second - 1));
    try std.testing.expectEqual(null, window.delay(61 * second));
    window.hint(65 * second);
    try std.testing.expectEqual(0, window.delay(65 * second).?);
    window.next = 65 * second + tick;
    window.hint(65 * second + 10);
    try std.testing.expectEqual(tick - 10, window.delay(65 * second + 10).?);
    try std.testing.expectEqual(null, window.delay(72 * second));
    window.afterWork(90 * second, 0);
    try std.testing.expectEqual(null, window.delay(90 * second));
}

pub const Engine = struct {
    io: Io,
    gpa: std.mem.Allocator,
    device: *metal.Device,
    queue: *metal.Queue,
    model: *const qwen4.Model,
    cache: PrefixCache,
    view: View,
    spec: ?*Spec = null,
    spec_batch: ?*multi.Batch = null,
    decision_states: DecisionStates = .{},
    batch_limit: usize,
    pools: [2]metal.ScratchPool = .{ .{}, .{} },
    turn: u1 = 0,

    mutex: Io.Mutex = .init,
    ready: Io.Event = .unset,
    residency: ?*const metal.IdleResidency = null,
    keep_warm_seconds: u32 = 0,
    warm: WarmWindow = .{},
    head: ?*Request = null,
    tail: ?*Request = null,
    stopping: bool = false,

    pub fn init(io: Io, gpa: std.mem.Allocator, device: *metal.Device, queue: *metal.Queue, model: *const qwen4.Model, budget: usize, batch_limit: usize) Engine {
        std.debug.assert(batch_limit >= 1 and batch_limit <= qwen4.max_batch);
        const cache: PrefixCache = .{ .budget = budget };
        return .{
            .io = io,
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .model = model,
            .cache = cache,
            .view = .{ .cache = cache.snapshot() },
            .batch_limit = batch_limit,
        };
    }

    fn publishCache(self: *Engine) void {
        self.view.cache = self.cache.snapshot();
        self.view.stats.evictions = self.cache.evictions;
        self.view.parked_entries = self.cache.standby.count();
        if (self.cache.disk) |d| {
            self.view.disk_bytes = d.used;
            self.view.parked_entries = d.parked.items.len;
        }
    }

    pub fn snapshot(self: *Engine) View {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.view;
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
            return self.canAdmit(@intCast(job.capacity()), true);
        }
        return false;
    }

    pub fn start(self: *Engine) !std.Thread {
        return std.Thread.spawn(.{ .stack_size = 16 << 20 }, run, .{self});
    }

    pub fn shutdown(self: *Engine, worker: std.Thread) void {
        self.mutex.lockUncancelable(self.io);
        self.stopping = true;
        self.ready.set(self.io);
        self.mutex.unlock(self.io);
        worker.join();
        self.cache.deinit(self.gpa);
        for (&self.pools) |*pool| pool.deinit();
    }

    fn canAdmit(self: *Engine, capacity: u32, busy: bool) bool {
        if (self.cache.disk) |disk| if (disk.parked.items.len != 0) return true;
        if (self.cache.standby.count() != 0) {
            // Only an isolated admission can take a parked state. A
            // queued peer may need much more than the reclaimed slot.
            if (!busy) return true;
            self.cache.standby.clear(self.gpa);
        }
        return self.model.canCoexist(self.device, capacity);
    }

    pub fn typingHint(self: *Engine) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.residency == null or self.stopping) return;
        self.warm.hint(now());
        self.ready.set(self.io);
    }

    // Called with the queue locked, only on the transition to idle. The
    // worker is the sole waiter. Reset under the same lock used by every
    // producer so a submit between unlock and wait cannot be lost.
    fn waitForJob(self: *Engine) void {
        if (self.residency != null) self.warm.afterWork(now(), self.keep_warm_seconds);
        while (self.head == null and !self.stopping) {
            const delay = if (self.residency != null) self.warm.delay(now()) else null;
            if (delay == 0) {
                const set = self.residency.?;
                self.mutex.unlock(self.io);
                const ok = set.refresh(self.queue);
                self.mutex.lockUncancelable(self.io);
                self.warm.next = now() + WarmWindow.interval;
                if (!ok) {
                    self.residency = null;
                    std.log.warn("Metal idle refresh failed. Continuing without it.", .{});
                }
                continue;
            }
            self.ready.reset();
            self.mutex.unlock(self.io);
            if (delay) |ns| {
                self.ready.waitTimeout(self.io, .{ .duration = .{ .clock = .awake, .raw = .fromNanoseconds(ns) } }) catch {};
            } else self.ready.waitUncancelable(self.io);
            self.mutex.lockUncancelable(self.io);
        }
    }

    /// Leave the oldest request queued if it fits alone but needs a running
    /// sequence to release memory. Only an idle worker waits here.
    fn take(self: *Engine, busy: bool, scratch: *metal.ScratchPool) ?*Request {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (!busy and self.head == null) self.waitForJob();
        const job = self.head orelse return null;
        const capacity: u32 = @intCast(job.capacity());
        if (self.model.resident != null and !self.canAdmit(capacity, busy)) {
            // Cached scratch must never delay a request or reduce the
            // capacity of an otherwise idle server.
            scratch.deinit();
            self.decision_states.clear(self.gpa);
            if (busy and capacity <= self.model.maxCapacity(self.device) and !self.canAdmit(capacity, busy)) return null;
        }
        self.head = job.next;
        if (self.head == null) self.tail = null;
        job.started_ns = now();
        return job;
    }

    /// Consume a contiguous prefix only. The worker is the sole reader
    /// of the queue. Connection threads can still append while we prefill.
    fn takeShort(self: *Engine, first: *Request, group: ShortGroup, jobs: []*Request) usize {
        jobs[0] = first;
        var n: usize = 1;
        var tokens = group.tokens;
        var capacity: u32 = @intCast(first.ids.len + first.out.len);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (n < jobs.len) {
            const next = self.head orelse break;
            // A decision's prefix is not a prompt to decode.
            if (next.decision != null or !self.model.canPack(next.ids.len) or tokens + next.ids.len > ShortGroup.max_tokens) break;
            next.checkConnection() catch break;
            capacity = @max(capacity, @as(u32, @intCast(next.ids.len + next.out.len)));
            if (self.device.memory.current + qwen4.Model.batchBytes(capacity, n + 1) > self.device.recommendedWorkingSet()) break;
            self.head = next.next;
            if (self.head == null) self.tail = null;
            next.started_ns = now();
            jobs[n] = next;
            tokens += next.ids.len;
            n += 1;
        }
        return n;
    }

    // Jobs from the queue still link to each other. The last job's
    // successor may have changed while the queue was empty.
    fn putBack(self: *Engine, jobs: []const *Request) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const last = jobs[jobs.len - 1];
        last.next = self.head;
        if (self.tail == null) self.tail = last;
        self.head = jobs[0];
    }

    /// No prompt here reaches a cache boundary. Publish nothing until
    /// all commands have retired, including any per-slot draft captures.
    fn prefillShort(self: *Engine, scratch: *metal.ScratchPool, jobs: []const *Request, states: []qwen4.State, empty: []const *?Slot, rounds: *Rounds, reserved: bool) !void {
        var prompts: [qwen4.max_prompts]qwen4.Prompt = undefined;
        var initialized: usize = @intFromBool(reserved);
        errdefer for (states[0..initialized]) |*state| state.deinit();
        for (jobs, states, 0..) |job, *state, i| {
            if (job.ids[job.ids.len - 1] >= inventory.vocab) return error.InvalidToken;
            if (i == initialized) {
                state.* = try self.model.initState(self.device, @intCast(job.ids.len + job.out.len));
                initialized += 1;
            }
            if (rounds.laneFor(empty[i])) |lane| state.capture = lane.capture(self.spec.?, 0);
            prompts[i] = .{ .state = state, .ids = job.ids };
        }
        if (jobs.len == 1) {
            const progress: Admission = .{ .rounds = rounds, .job = jobs[0], .group_short = false };
            return self.model.prefillInterleaved(self.device, self.queue, scratch, &states[0], jobs[0].ids, progress);
        }
        try self.model.prefillTogether(self.device, self.queue, scratch, prompts[0..jobs.len], rounds);
    }

    // null falls back to the original single-prompt admission. Otherwise
    // the result says whether another admission can precede the next round.
    fn admitShort(self: *Engine, first: *Request, rounds: *Rounds, scratch: *metal.ScratchPool, reserve: bool) ?bool {
        if (!self.model.canPack(first.ids.len)) return null;
        // A parked checkpoint occupies a slot even without an active job.
        if (self.cache.disk) |disk| if (disk.parked.items.len != 0) return null;
        std.debug.assert(rounds.short.joined > 0 and rounds.short.joined < qwen4.max_prompts);
        var empty: [qwen4.max_prompts]*?Slot = undefined;
        var room: usize = 0;
        for (rounds.active) |*entry| {
            if (entry.* != null) continue;
            empty[room] = entry;
            room += 1;
            if (room == 1 + qwen4.max_prompts - rounds.short.joined) break;
        }
        if (room < 2) return null;
        // Setup for the first client is useful work even when no more
        // clients arrive. Check the queue after it finishes, without a timer.
        var states: [qwen4.max_prompts]qwen4.State = undefined;
        if (reserve) states[0] = self.model.initState(self.device, @intCast(first.ids.len + first.out.len)) catch return null;
        var jobs: [qwen4.max_prompts]*Request = undefined;
        const count = self.takeShort(first, rounds.short, jobs[0..room]);
        if (count == 1 and !reserve) return null;
        self.prefillShort(scratch, jobs[0..count], states[0..count], empty[0..count], rounds, reserve) catch {
            // Discard partially updated states. Retry the first job alone
            // and return the others ahead of any clients that just arrived.
            scratch.deinit();
            if (count > 1) self.putBack(jobs[1..count]);
            return null;
        };
        if (scratch.retainedBytes() > 256 << 20) scratch.deinit();
        // A shared seed is due before prefill for any later clients.
        const seed_due = count > 1 and states[0].capture != null;
        var may_defer = true;
        for (jobs[1..count]) |job| may_defer = rounds.short.admit(job.ids.len);
        for (jobs[0..count], empty[0..count], states[0..count]) |job, entry, *state| {
            job.checkConnection() catch |err| {
                state.deinit();
                job.finish(err);
                may_defer = false;
                continue;
            };
            const seq: Sequence = .{ .state = state.*, .last = job.ids[job.ids.len - 1] };
            if (!self.activate(entry, job, seq, rounds, count > 1)) may_defer = false;
        }
        return !seed_due and may_defer and self.queued();
    }

    /// Group adjacent requests when all states and all questions fit one
    /// pass apiece. Charge one slot per question. Never wait to fill a group.
    fn takeDecisions(self: *Engine, first: *Request, jobs: []*Request) usize {
        jobs[0] = first;
        var count: usize = 1;
        var prefixes = first.ids.len;
        const front = first.decision.?;
        var width = front.suffixes.len;
        if (width > jobs.len) return 0;
        var suffixes = front.groupRows(self.model);
        if (suffixes == 0) return 0;
        const prefix_limit = self.model.segmentLimit(prefixes);
        const suffix_limit = self.model.segmentLimit(front.suffixes[0].len - 1);
        var capacity: u32 = @intCast(first.capacity());
        if (width > 1 and self.device.memory.current + qwen4.Model.batchBytes(capacity, width) > self.device.recommendedWorkingSet()) return 0;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (count < jobs.len) : (count += 1) {
            const next = self.head orelse break;
            const d = next.decision orelse break;
            width += d.suffixes.len;
            if (width > jobs.len) break;
            const n = d.groupRows(self.model);
            if (n == 0) break;
            if (self.model.segmentLimit(d.prefix.len) != prefix_limit or self.model.segmentLimit(d.suffixes[0].len - 1) != suffix_limit) break;
            prefixes += d.prefix.len;
            suffixes += n;
            if (prefixes > prefix_limit or suffixes > suffix_limit) break;
            next.checkConnection() catch break;
            capacity = @max(capacity, @as(u32, @intCast(d.capacity())));
            if (self.device.memory.current + qwen4.Model.batchBytes(capacity, width) > self.device.recommendedWorkingSet()) break;
            self.head = next.next;
            if (self.head == null) self.tail = null;
            next.started_ns = now();
            jobs[count] = next;
        }
        return count;
    }

    fn scoreDecisions(self: *Engine, jobs: []const *Request, scratch: *metal.ScratchPool, steps: *metal.ScratchPool, progress: Admission) !u32 {
        var states: [qwen4.max_segments]qwen4.State = undefined;
        var inputs: [qwen4.max_segments][2 * qwen4.max_segment + 1]u32 = undefined;
        const first = jobs[0].decision.?;
        const row_limit = self.model.segmentLimit(first.prefix.len);
        var width: usize = 0;
        for (jobs) |job| width += job.decision.?.suffixes.len;
        var fresh = false;
        const cached = try self.decision_states.shared(self, jobs, width, scratch, progress, &fresh);
        const skip = if (cached) |h| h.state.pos else 0;
        const complete = skip == first.prefix.len;
        var total: usize = 0;
        for (jobs) |job| total += job.capacity() - 1 - skip;
        const together = !complete and width == jobs.len and self.model.segmentLimit(first.suffixes[0].len - 1) == row_limit and total <= row_limit;
        var prompts: [qwen4.max_segments]qwen4.Prompt = undefined;
        var scores: [qwen4.max_segments]qwen4.Score = undefined;
        var initialized: usize = 0;
        defer for (states[0..initialized]) |*state| state.deinit();
        for (jobs, 0..) |job, i| {
            const d = job.decision.?;
            states[i] = try self.model.initState(self.device, if (cached != null) DecisionStates.capacity else @intCast(d.capacity()));
            initialized += 1;
            scores[i] = d.scoreAt(&states[i], 0, 0);
            if (complete) continue;
            const suffix = if (together) d.suffixes[0] else d.suffixes[0][0..1];
            const prefix = d.prefix[skip..];
            const ids = inputs[i][0 .. prefix.len + suffix.len];
            @memcpy(ids[0..prefix.len], prefix);
            @memcpy(ids[prefix.len..], suffix);
            prompts[i] = .{
                .state = &states[i],
                .ids = ids,
                .split = if (together) @intCast(prefix.len) else 0,
                .prefix_rows = if (skip != 0 and !complete) @intCast(d.prefix.len) else 0,
            };
        }
        if (!complete) {
            if (cached) |h| try self.model.forkStates(self.queue, &h.state, states[0..jobs.len]);
            try self.model.prefillSegments(self.device, self.queue, scratch, prompts[0..jobs.len], progress);
        }
        if (!together) {
            for (jobs, 0..) |job, i| {
                const d = job.decision.?;
                prompts[i] = .{ .state = &states[i], .ids = d.suffixes[0] };
                const branch_start = initialized;
                var at = d.labels[0].len;
                for (d.suffixes[1..], 1..) |ids, j| {
                    const branch = &states[initialized];
                    branch.* = try self.model.initState(self.device, states[i].capacity);
                    prompts[initialized] = .{ .state = branch, .ids = ids };
                    scores[initialized] = d.scoreAt(branch, j, at);
                    initialized += 1;
                    at += d.labels[j].len;
                }
                if (!complete and initialized > branch_start) try self.model.forkStates(self.queue, &states[i], states[branch_start..initialized]);
            }
            if (complete) try self.model.forkStates(self.queue, &cached.?.state, states[0..width]);
            // Only move prompts. The score destinations still point to
            // the original state and client for each question.
            std.mem.sortUnstable(qwen4.Prompt, prompts[0..width], {}, struct {
                fn before(_: void, a: qwen4.Prompt, b: qwen4.Prompt) bool {
                    return a.ids.len < b.ids.len;
                }
            }.before);
            try self.model.prefillSegments(self.device, self.queue, scratch, prompts[0..width], progress);
        }
        try self.model.score(self.device, self.queue, steps, scores[0..width]);
        // Don't count a header built during this group as a cache hit.
        return if (fresh) 0 else skip;
    }

    fn admitDecisions(self: *Engine, admission: Admission, scratch: *metal.ScratchPool, steps: *metal.ScratchPool, first: *Request) bool {
        const room = admission.decisionRoom(&self.cache);
        var jobs: [qwen4.max_segments]*Request = undefined;
        const count = self.takeDecisions(first, jobs[0..room]);
        if (count == 0) return false;
        var joint = admission;
        joint.joint = count > 1;
        const reused = self.scoreDecisions(jobs[0..count], scratch, steps, joint) catch |err| {
            scratch.deinit();
            steps.deinit();
            if (count > 1) self.putBack(jobs[1..count]);
            if (err == error.ConnectionResetByPeer) {
                first.finish(err);
                return true;
            }
            std.log.warn("System One batch failed ({s}), retrying separately", .{@errorName(err)});
            return false;
        };
        if (scratch.retainedBytes() > 256 << 20) scratch.deinit();
        for (jobs[0..count]) |job| {
            job.checkConnection() catch |err| {
                job.finish(err);
                continue;
            };
            job.admit(reused);
            job.finish(null);
        }
        return true;
    }

    fn activate(self: *Engine, entry: *?Slot, job: *Request, seq: Sequence, rounds: *Rounds, joint: bool) bool {
        entry.* = .{
            .job = job,
            .seq = seq,
            .gen = .{ .out = job.out, .stop_tokens = job.stop_tokens, .sink = job.sinkForWorker(), .scheduler = self },
        };
        const slot = &entry.*.?;
        rounds.acceptance = .{};
        slot.activate(rounds, rounds.laneFor(entry), joint) catch |err| slot.fail(err);
        // Concurrency can only grow on admission. Avoid scanning or
        // counting on every token, including when a speculative job joins.
        if (!slot.closed and self.view.active_streams > 1) {
            for (rounds.active) |*other| {
                const s = if (other.*) |*live| live else continue;
                if (!s.closed) s.job.peak_batch = @max(s.job.peak_batch, self.view.active_streams);
            }
        }
        return !slot.closed;
    }

    fn run(self: *Engine) void {
        // Prefill and decode can be in flight together. Only the next
        // prefill can reuse these buffers, after the last group completes.
        var scratch: metal.ScratchPool = .{};
        defer scratch.deinit();
        defer self.decision_states.clear(self.gpa);
        // The single steps that end decision questions.
        var steps: metal.ScratchPool = .{};
        defer steps.deinit();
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

            // Keep admissions FIFO. Existing streams can decode between
            // groups of prefill layers, using separate scratch.
            if (empty) |entry| {
                if (self.take(busy, &scratch)) |job| {
                    job.checkConnection() catch |err| {
                        job.finish(err);
                        rounds.step();
                        continue;
                    };
                    // A short prompt cannot own a prefix snapshot. Its private
                    // state and scratch can be set up alongside a pending
                    // decode. Longer and disk-backed admissions can reuse
                    // parked states, so retire the old round first.
                    // A decision restores and snapshots its prefix, so
                    // it too starts from a retired round.
                    if (active.len <= 32 or job.ids.len > ShortGroup.max_tokens or self.cache.disk != null or job.decision != null)
                        rounds.drain();
                    const admission = Admission{
                        .rounds = &rounds,
                        .job = job,
                        // A decision generates nothing, so it never joins a group.
                        .group_short = job.decision == null and rounds.groupShortPrompt(job.ids.len),
                    };
                    // Reclaim a checkpoint borrowed from a second slot
                    // before another request can allocate its own state.
                    if (busy and self.cache.standby.context != 0) {
                        for (active) |*other| {
                            if (other.*) |*slot| slot.seq.discardRecent();
                        }
                    }
                    // Short and System One admissions can bypass lookup.
                    // A running job may have retired into standby during drain.
                    if (busy or job.decision != null or job.ids.len <= qwen4.snapshot_step)
                        self.cache.standby.clear(self.gpa);
                    if (job.decision) |d| {
                        if (self.admitDecisions(admission, &scratch, &steps, job)) {
                            rounds.step();
                            continue;
                        }
                        const cached = d.run(self.gpa, self.model, self.device, self.queue, &scratch, &steps, &self.cache, admission) catch |err| {
                            scratch.deinit();
                            job.finish(err);
                            rounds.step();
                            continue;
                        };
                        if (self.model.resident == null or scratch.retainedBytes() > 256 << 20) scratch.deinit();
                        job.admit(cached);
                        job.finish(null);
                        rounds.step();
                        continue;
                    }
                    // For a small output cap the draft setup and final partial
                    // block can cost more than they save. A client joining a
                    // live speculative group still shares its verifier.
                    const draft = self.spec != null and (busy or job.out.len > 32);
                    const reserve = draft and !busy and self.spec_batch != null and self.model.canPack(job.ids.len);
                    if (admission.group_short or reserve) {
                        if (self.admitShort(job, &rounds, &scratch, reserve)) |may_defer| {
                            if (!may_defer) rounds.step();
                            continue;
                        }
                    }
                    const tap = if (draft) cap: {
                        const spec = self.spec.?;
                        const initial = spec.promptCapture(job.ids.len);
                        if (rounds.laneFor(entry)) |lane| break :cap lane.capture(spec, initial.origin);
                        break :cap if (busy) null else initial;
                    } else null;
                    const seq = Sequence.startInterleaved(self.gpa, self.model, self.device, self.queue, &scratch, &self.cache, job.ids, @intCast(job.out.len), tap, admission) catch |err| {
                        scratch.deinit();
                        job.finish(err);
                        rounds.step();
                        continue;
                    };
                    job.cache_write_tokens = seq.cache_write_tokens;
                    // Retain at most one full native chunk's reusable buffers.
                    // Give them back on the smaller CPU-lookup working set.
                    if (self.model.resident == null or scratch.retainedBytes() > 256 << 20) scratch.deinit();
                    rounds.drain();
                    if (self.activate(entry, job, seq, &rounds, false) and admission.group_short) continue;
                } else if (!busy) return;
            }
            rounds.step();
        }
    }

    fn submitRound(self: *Engine, rounds: *Rounds, model: anytype) ?Flight {
        var streams: [qwen4.max_batch]*qwen4.DecodeStream = undefined;
        var flight: Flight = .{ .cmd = undefined, .slots = undefined, .count = 0 };
        var needs_host = false;
        for (rounds.active) |*entry| {
            const s = if (entry.*) |*slot| slot else continue;
            if (s.closed or s.stream == null) continue;
            if (Request.stopped(s.job)) {
                s.closed = true;
                continue;
            }
            const stream = &s.stream.?;
            if (s.gen.n + stream.pending >= s.gen.out.len) continue;
            if (stream.pending != 0 and s.selection().needsHost()) needs_host = true;
            streams[flight.count] = stream;
            flight.slots[flight.count] = s;
            flight.count += 1;
        }
        if (flight.count == 0) return null;
        const slots = flight.slots[0..flight.count];
        var batch = model.prepareBatch(self.device, self.queue, &self.pools[self.turn], streams[0..flight.count]) catch |err| {
            // A smaller batch may fit after releasing the retired slots.
            // Only the first attempt can have a predecessor.
            const can_retry = err == error.BufferCreateFailed and rounds.pending != null;
            const changed = rounds.completeAndPrune(slots);
            if (can_retry and changed) {
                rounds.drain();
                return self.submitRound(rounds, model);
            }
            for (slots) |s| if (!s.closed) s.fail(err);
            return null;
        };
        // A sampled row or the first row after a forced close can
        // override the GPU winner. Publish it before its successor runs.
        if (needs_host and rounds.completeAndPrune(slots)) {
            batch.ws.abort();
            rounds.drain();
            return self.submitRound(rounds, model);
        }
        flight.cmd = batch.commit();
        self.turn ^= 1;
        return flight;
    }
};

test "DFlash2 counters exclude local proposals, anchors and bonus tokens" {
    var g: Generation = .{ .out = &.{}, .stop_tokens = &.{}, .sink = undefined };
    g.recordRound(null, .prompt, .{ .accepted = 7 }, 8, 0, 0);
    g.recordRound(null, .repeat, .{ .accepted = 3 }, 4, 0, 0);
    g.recordRound(null, .dflash, .{ .accepted = 1 }, 2, 0, 0);
    g.recordRound(null, .dflash, .{ .accepted = 4 }, 6, 0, 0);
    try std.testing.expectEqual(3, g.accepted);
    try std.testing.expectEqual(6, g.attempted);
}

test "wide prompt admission bounds deferrals by both request count and cumulative tokens" {
    var group: ShortGroup = .{};
    try std.testing.expect(!group.admit(513));
    try std.testing.expectEqual(@as(usize, 0), group.joined);
    for (0..3) |_| try std.testing.expect(group.admit(50));
    try std.testing.expect(!group.admit(50));
    group = .{};
    try std.testing.expect(group.admit(300));
    try std.testing.expect(group.admit(211));
    try std.testing.expect(!group.admit(1));
    group = .{};
    try std.testing.expect(!group.admit(512));
}

test "a wide server never waits to fill a group and resets it after interrupted admission" {
    const engine = try std.testing.allocator.create(Engine);
    defer std.testing.allocator.destroy(engine);
    engine.* = Engine.init(std.testing.io, std.testing.allocator, undefined, undefined, undefined, 0, 33);
    const slots = try std.testing.allocator.alloc(?Slot, 33);
    defer std.testing.allocator.free(slots);
    @memset(slots, null);
    var rounds: Rounds = .{ .engine = engine, .active = slots };
    try std.testing.expect(!rounds.groupShortPrompt(68)); // no queued client
    rounds.step();
    try std.testing.expectEqual(ShortGroup{}, rounds.short);
    try std.testing.expect(rounds.short.admit(400));
    // The disconnect and failed-prefill paths both call step.
    rounds.step();
    try std.testing.expect(rounds.short.admit(400));
}

test "check the whole acceptance window and reset after a decision" {
    var a: Acceptance = .{};
    for (0..15) |_| try std.testing.expect(!a.slow(4, 8, 0));
    try std.testing.expect(a.slow(4, 7, 0));
    for (0..16) |_| try std.testing.expect(!a.slow(4, 8, 0));
    try std.testing.expectEqual(Acceptance{}, a);
    for (0..3) |_| try std.testing.expect(!a.slow(2, 3, 2));
    try std.testing.expect(a.slow(2, 3, 2));
    try std.testing.expectEqual(Acceptance{}, a);
}

test "verified tokens pay for intervening prefill turns but never delay normal decode" {
    const engine = try std.testing.allocator.create(Engine);
    defer std.testing.allocator.destroy(engine);
    engine.* = Engine.init(std.testing.io, std.testing.allocator, undefined, undefined, undefined, 0, 8);
    var rounds: Rounds = .{ .engine = engine, .active = &.{}, .prepaid = 3 };
    rounds.interleave();
    try std.testing.expectEqual(@as(usize, 2), rounds.prepaid);
    rounds.step();
    try std.testing.expectEqual(@as(usize, 0), rounds.prepaid);
    rounds.interleave();
    try std.testing.expectEqual(@as(usize, 0), rounds.prepaid);
}

test "failed grouped prefill restores FIFO order even if the queue was empty" {
    const engine = try std.testing.allocator.create(Engine);
    defer std.testing.allocator.destroy(engine);
    engine.* = Engine.init(std.testing.io, std.testing.allocator, undefined, undefined, undefined, 0, 33);
    var requests: [3]Request = undefined;
    for (&requests) |*job| job.* = .{ .engine = engine, .socket = -1, .ids = &.{1}, .out = &.{}, .stop_tokens = &.{} };
    const first = &requests[0];
    const second = &requests[1];
    const late = &requests[2];
    first.next = second;
    engine.putBack(&.{ first, second });
    try std.testing.expect(engine.head == first and engine.tail == second and second.next == null);
    engine.head = late;
    engine.tail = late;
    engine.putBack(&.{ first, second });
    try std.testing.expect(engine.head == first and first.next == second and second.next == late);
    try std.testing.expect(engine.tail == late and late.next == null);
}

fn insertTestSnapshot(c: *PrefixCache, ids: []const u32) !void {
    c.insert(std.testing.allocator, ids, .{ .pos = @intCast(ids.len), .history = .{ 0, 0 }, .bytes = try std.testing.allocator.alloc(u8, 1) });
}

fn putTestSnapshot(c: *PrefixCache, ids: []const u32, replace: bool) !void {
    try c.makeRoom(std.testing.allocator, ids.len, 0, replace, {});
    try insertTestSnapshot(c, ids);
}

// CPU fixture for the Studio. The target includes the idle refresh buffer.
// The draft measurement is the base load before adding lanes or widening.
const TestStudio = struct {
    const working = 83_494_174_720;
    const target = 31_261_493_364;
    const context = 256 * 1024;
    const full_batch = qwen4.Model.batchBytes(context, 8);
    const draft = 798_747_488 + Spec.scratch_reserve + multi.Batch.bytes(8) + multi.Batch.wider_bytes;

    fn floor() !CachePlan {
        return CachePlan.init(working - target - full_batch, null, context);
    }

    fn plan() !CachePlan {
        var p = try floor();
        try p.finish(draft, true, false);
        return p;
    }
};

test "a repeat of a large standby hit keeps the other sessions in RAM" {
    const a = std.testing.allocator;
    const ids = try a.alloc(u32, 102400);
    defer a.free(ids);
    @memset(ids, 1);
    var cache = PrefixCache{ .budget = 151552 };
    defer cache.deinit(a);
    for ([_]usize{ 6144, 30720, 63488, 36864 }) |n| try insertTestSnapshot(&cache, ids[0..n]);
    const growth: PrefixCache.Plan = .{ .replace = true, .tail = 88064 };
    try std.testing.expect(cache.redundantGrowth(growth, 36864, 88064));
    try std.testing.expect(!cache.redundantGrowth(growth, 36864, 36864));
    cache.budget = 200704;
    try std.testing.expect(!cache.redundantGrowth(growth, 36864, 88064));
    cache.byte_limit = CachePlan.cost(188416, 3);
    try std.testing.expect(cache.redundantGrowth(growth, 36864, 88064));
}

test "automatic standby uses the idle stream and charges its key without reducing admission" {
    var p = try TestStudio.plan();
    const bytes = p.bytes + p.remaining;
    const tokens = p.tokens;
    const context = p.reserveStandby();
    try std.testing.expectEqual(TestStudio.context, context);
    // Even at 1M the second idle key fits in the peer's spare rolling
    // allocation. The other two slots cover ordinary decode + a hold.
    const cap = inventory.max_context_tokens;
    const rolling = qwen4.State.snapshotBytes(0);
    const used = 2 * qwen4.State.sizeFor(cap) + rolling * 2 + cap * @sizeOf(u32);
    try std.testing.expect(cap * @sizeOf(u32) <= rolling);
    try std.testing.expect(used <= 3 * (qwen4.State.sizeFor(cap) + rolling));
    // At least four slots for terminal segments. Bound both tails even
    // against the minimum context that could hold an aligned checkpoint.
    const small = qwen4.State.sizeFor(qwen4.snapshot_step) + rolling;
    const tip = qwen4.PrefillTail.maxBytes() + qwen4.snapshot_step * @sizeOf(u32);
    // Even while growing an idle slot, one more state still fits.
    try std.testing.expect(2 * small + 2 * tip + cap * @sizeOf(u32) + qwen4.State.sizeFor(qwen4.snapshot_step) <= 4 * small);
    try std.testing.expectEqual(tokens, p.tokens);
    try std.testing.expect(p.bytes >= CachePlan.cost(tokens, 1));
    try std.testing.expect(p.remaining >= CachePlan.fixed);
    try std.testing.expect(p.bytes + p.remaining + context * @sizeOf(u32) <= bytes);
    p.automatic = false;
    try std.testing.expectEqual(0, p.reserveStandby());
    p.automatic = true;
    p.bytes = CachePlan.cost(tokens, 1);
    p.remaining = CachePlan.fixed;
    try std.testing.expectEqual(0, p.reserveStandby());
}

test "Qwen4 cache protects three live peers while writing a fourth full tail" {
    const step = qwen4.snapshot_step;
    const a = std.testing.allocator;
    const p = try TestStudio.plan();
    try std.testing.expectEqual(151_552, p.tokens);
    try std.testing.expectEqual(3_287_060_784, p.bytes);
    try std.testing.expect(p.answers);
    try std.testing.expectEqual(4, p.decisions.headers);
    try std.testing.expectEqual(0, p.decisions.document);
    try std.testing.expectEqual(CachePlan.fixed, p.remaining);

    var c: PrefixCache = .{ .budget = p.tokens, .byte_limit = p.bytes };
    defer c.deinit(a);
    const ids = try a.alloc(u32, p.tokens + 1);
    defer a.free(ids);
    @memset(ids, 0);
    for (0..4) |i| {
        ids[0] = @intCast(i);
        try putTestSnapshot(&c, ids[0..step], false);
    }

    // A token-only limit would evict two recent peers on this growth.
    const grow = c.plan(ids, c.lookup(ids).?.pos);
    try std.testing.expect(grow.replace);
    try std.testing.expectEqual(67 * step, grow.tail);
    try c.makeRoom(a, grow.tail, 0, true, {});
    try std.testing.expectEqual(3, c.entries.items.len);
    try std.testing.expectEqual(0, c.evictions);

    // The superseded entry has retired. All other old snapshots, keys
    // and the staged write coexist, with every inference slot reserved.
    const used = c.tokens + grow.tail;
    const charge = CachePlan.cost(used, 4);
    try std.testing.expect(used + step <= p.tokens);
    try std.testing.expect(charge <= p.bytes and CachePlan.cost(used + step, 4) > p.bytes);
    const payload = 3 * qwen4.State.snapshotBytes(step) + qwen4.State.snapshotBytes(@intCast(grow.tail));
    try std.testing.expect(payload + 4 * @sizeOf(PrefixCache.Entry) + used * @sizeOf(u32) <= charge);
    const states = 4 * qwen4.State.sizeFor(CachePlan.header_capacity);
    try std.testing.expect(states <= p.state_bytes);
    const total = TestStudio.target + TestStudio.full_batch + TestStudio.draft +
        @import("decision_cache.zig").bytes + p.state_bytes + p.bytes + CachePlan.fixed;
    try std.testing.expectEqual(TestStudio.working, total);
    try std.testing.expectError(error.PrefixCacheTooLarge, c.makeRoom(a, p.tokens - step, step, false, {}));
    try std.testing.expectEqual(3, c.entries.items.len);
}

test "Qwen4 cache replaces a shared header when bytes cannot hold the next boundary" {
    const step = qwen4.snapshot_step;
    const n = 3 * step;
    var ids = [_]u32{17} ** (7 * step + 1);
    ids[n] = 248045;
    const capacity = 7 * step;
    var c: PrefixCache = .{ .budget = capacity, .byte_limit = CachePlan.cost(capacity, 2) - 1 };
    defer c.deinit(std.testing.allocator);
    try putTestSnapshot(&c, ids[0..n], false);
    const grow = c.plan(&ids, c.lookup(&ids).?.pos);
    try std.testing.expect(grow.replace);
    try std.testing.expectEqual(capacity, grow.tail);
    try putTestSnapshot(&c, ids[0..grow.tail], true);
    try std.testing.expectEqual(capacity, c.lookup(&ids).?.pos);
}

test "Qwen4 cache only offers an extra system snapshot if four tails fit in bytes" {
    const step = qwen4.snapshot_step;
    var ids = [_]u32{17} ** (3 * step + 1);
    ids[step] = 248045;
    const capacity = 13 * step;
    var c: PrefixCache = .{ .budget = capacity, .byte_limit = CachePlan.cost(capacity, 5) - 1 };
    try std.testing.expectEqual(0, c.plan(&ids, 0).shared);
    c.byte_limit += 1;
    try std.testing.expectEqual(step, c.plan(&ids, 0).shared);
}

/// Every increasing length extends the previous prompt. A shorter length
/// starts a new history. Synthetic IDs model only the common prefix length.
fn replayLengths(p: CachePlan, lengths: []const u32, first_overlap: usize) !usize {
    const step = qwen4.snapshot_step;
    const header = 3 * step;
    const a = std.testing.allocator;
    const ids = try a.alloc(u32, TestStudio.context);
    defer a.free(ids);
    @memset(ids, 17);
    ids[header + 1] = 248045;
    var c: PrefixCache = .{ .budget = p.tokens, .byte_limit = p.bytes };
    defer c.deinit(a);
    var previous: usize = 0;
    var overlap = first_overlap;
    var total: usize = 0;
    for (lengths) |n| {
        if (n < previous) {
            ids[overlap] += 1;
            overlap = header - 1;
            previous = 0;
        }
        const prompt = ids[0..n];
        const cached = if (c.lookup(prompt)) |snap| snap.pos else 0;
        const expected = @min(p.tokens, (previous -| 1) / step * step);
        try std.testing.expectEqual(expected, cached);
        total += cached;
        previous = n;
        const plan = c.plan(prompt, cached);
        const marks = [_]usize{ plan.shared, plan.tail };
        var staged: usize = 0;
        for (marks) |pos| {
            if (pos == 0) continue;
            try std.testing.expect(pos % step == 0 and pos < n);
            try c.makeRoom(a, pos, staged, plan.replace, {});
            staged += pos;
        }
        for (marks) |pos| if (pos != 0) try insertTestSnapshot(&c, prompt[0..pos]);
        try std.testing.expect(c.tokens <= c.budget);
        try std.testing.expect(CachePlan.cost(c.tokens, c.entries.items.len) <= c.byte_limit);
    }
    return total;
}

test "Qwen4 cache replays 205 agent prompt lengths without regressing a turn" {
    // No original token IDs. Resets share 6,143 tokens, except the first
    // T5 reset which keeps one more, exactly a full header.
    const t4 = [140]u32{
        6483,   8000,   9117,   11593,  15396,  18701,  28799,  30196,  37598,  38319,
        40236,  41344,  42535,  46253,  52224,  54909,  55423,  68131,  68336,  69609,
        82788,  95806,  101356, 114144, 127480, 128490, 129002, 129488, 129705, 130025,
        143030, 144564, 10741,  16711,  18672,  19315,  20283,  31656,  33603,  46611,
        48947,  62453,  65794,  78544,  79189,  79619,  80028,  81063,  81361,  81584,
        94430,  109267, 109721, 113135, 114815, 116792, 127289, 130989, 143578, 150009,
        10274,  12542,  14871,  21914,  22952,  23802,  25403,  39901,  47151,  48636,
        53274,  57255,  61812,  62296,  69863,  77572,  81307,  95958,  108906, 122308,
        135697, 141514, 145287, 10751,  12906,  16525,  19197,  32736,  39828,  41976,
        56037,  70800,  83611,  98262,  111694, 112479, 125207, 132516, 138201, 143007,
        149739, 10795,  14149,  16477,  28872,  39791,  41249,  57185,  59145,  59558,
        72400,  85847,  99831,  114642, 128200, 130276, 145131, 151328, 155767, 160280,
        163672, 10293,  11247,  13205,  16797,  22194,  26738,  40608,  51017,  63824,
        65019,  73187,  84003,  84403,  92181,  97201,  100664, 109507, 112648, 112907,
    };
    const t5 = [65]u32{
        6509,   7281,   8268,   8926,   9141,   9622,   10889, 14468, 18140, 21033,
        23351,  24258,  26711,  28382,  29510,  31315,  33945, 35051, 36748, 42164,
        47044,  48698,  51319,  54629,  63645,  65597,  66828, 81352, 96702, 97333,
        112670, 127522, 142743, 143935, 144778, 10144,  11000, 11976, 15725, 19696,
        22751,  35896,  38480,  52698,  53866,  54784,  70364, 70679, 82781, 91786,
        106992, 122596, 137455, 138572, 141336, 143576, 10364, 14753, 16119, 18132,
        20954,  24072,  30123,  30914,  32572,
    };
    const floor = try TestStudio.floor();
    const deep = try TestStudio.plan();
    try std.testing.expectEqual(8_568_832, try replayLengths(floor, &t4, 6143));
    try std.testing.expectEqual(9_136_128, try replayLengths(deep, &t4, 6143));
    try std.testing.expectEqual(2_844_672, try replayLengths(floor, &t5, 6144));
    try std.testing.expectEqual(3_020_800, try replayLengths(deep, &t5, 6144));
}

test "PrefixCache returns the longest continued prefix and evicts the least recently used" {
    const gpa = std.testing.allocator;
    var cache: PrefixCache = .{ .budget = 6 };
    defer cache.deinit(gpa);
    const put = putTestSnapshot;
    try put(&cache, &.{ 1, 2 }, false);
    try put(&cache, &.{ 1, 2, 3, 4 }, false);
    // A prompt must continue past a snapshot by at least its last token.
    try std.testing.expectEqual(@as(u32, 2), cache.lookup(&.{ 1, 2, 3, 4 }).?.pos);
    try std.testing.expectEqual(@as(u32, 4), cache.lookup(&.{ 1, 2, 3, 4, 5 }).?.pos);
    try std.testing.expect(cache.lookup(&.{ 1, 9, 3 }) == null);
    // {1,2} was used last; fitting 3 more tokens evicts {1,2,3,4}.
    _ = cache.lookup(&.{ 1, 2, 7 });
    try put(&cache, &.{ 5, 6, 7 }, false);
    try std.testing.expectEqual(@as(usize, 5), cache.tokens);
    try std.testing.expectEqual(@as(u32, 2), cache.lookup(&.{ 1, 2, 3, 4, 5 }).?.pos);
    // Replacing the most recently used entry evicts nothing else.
    _ = cache.lookup(&.{ 5, 6, 7, 8 });
    try put(&cache, &.{ 5, 6, 7, 8 }, true);
    try std.testing.expectEqual(@as(usize, 6), cache.tokens);
    try std.testing.expectEqual(@as(u32, 2), cache.lookup(&.{ 1, 2, 3 }).?.pos);
    try std.testing.expect(cache.lookup(&.{ 5, 6, 7, 9 }) == null);
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
}

test "Qwen4 cache charges each recurrent copy and the staged shared header" {
    const step = qwen4.snapshot_step;
    var ids = [_]u32{0} ** (step + 1);
    var c: PrefixCache = .{ .budget = 16 * step, .byte_limit = 5 * CachePlan.step_bytes };
    defer c.deinit(std.testing.allocator);
    for (0..6) |i| {
        ids[0] = @intCast(i);
        try putTestSnapshot(&c, ids[0..step], false);
    }
    try std.testing.expectEqual(5 * step, c.tokens);
    ids[0] = 0;
    try std.testing.expect(c.lookup(&ids) == null);
    try c.makeRoom(std.testing.allocator, step, step, false, {});
    try std.testing.expectEqual(3 * step, c.tokens);
}

test "Qwen4 cache plans complete chunks up to the last prefill token or budget" {
    const ids = [_]u32{1} ** 26_625;
    const step = qwen4.snapshot_step;
    var cache: PrefixCache = .{ .budget = 24 * 1024 + 17 };
    try std.testing.expectEqual(0, cache.plan(ids[0..step], 0).tail);
    try std.testing.expectEqual(step, cache.plan(ids[0 .. step + 1], 0).tail);
    try std.testing.expectEqual(24 * 1024, cache.plan(&ids, 0).tail);
    cache.budget = step - 1;
    try std.testing.expectEqual(0, cache.plan(&ids, 0).tail);
    cache.budget = 26_625;
    try std.testing.expectEqual(24 * 1024, cache.plan(ids[0..26_624], 0).tail);
    try std.testing.expectEqual(26_624, cache.plan(&ids, 0).tail);
}

test "Qwen4 cache keeps a shared system and tools prefix only with room for private tails" {
    var ids = [_]u32{1} ** 8193;
    for ([_]usize{ 0, 2400, 4564 }) |i| {
        ids[i] = 248045;
        ids[i + 1] = if (i == 4564) 846 else 8678;
    }
    var cache: PrefixCache = .{ .budget = 4096 + 4 * 8192 };
    const first = cache.plan(&ids, 0);
    try std.testing.expectEqual(4096, first.shared);
    try std.testing.expectEqual(8192, first.tail);
    cache.budget -= 1;
    try std.testing.expectEqual(0, cache.plan(&ids, 0).shared);
    defer cache.deinit(std.testing.allocator);
    try putTestSnapshot(&cache, ids[0..4096], false);
    const next = cache.plan(&ids, 4096);
    try std.testing.expect(!next.replace);
    try std.testing.expectEqual(0, next.shared);
    try std.testing.expectEqual(8192, next.tail);
}

test "Qwen4 interrupted admissions do not age peers out of the cache" {
    const step = qwen4.snapshot_step;
    var cache: PrefixCache = .{ .budget = 4 * step };
    defer cache.deinit(std.testing.allocator);
    var ids = [_]u32{17} ** (3 * step + 1);
    for (1..4) |turn| {
        ids[0] = @intCast(turn);
        cache.turn = turn;
        try insertTestSnapshot(&cache, ids[0..step]);
    }
    const before = cache.turn;
    _ = cache.plan(&.{1}, 0);
    cache.rollbackTurn(before, 0);
    const growth = cache.plan(&ids, cache.lookup(&ids).?.pos);
    try std.testing.expectEqual(2 * step, growth.tail);
    cache.rollbackTurn(before, 3);
    try std.testing.expectEqual(before, cache.turn);
    try std.testing.expectEqual(before, cache.entries.items[2].last_used);
}

test "Qwen4 cache can grow past a header as large as a new session's share" {
    const step = qwen4.snapshot_step;
    const header = 3 * step;
    var ids = [_]u32{17} ** (6 * step + 1);
    ids[0] = 248045;
    ids[1] = 8678;
    ids[header] = 248045;
    ids[header + 1] = 872;
    for ([_]usize{ 12 * step, 6 * step }) |budget| {
        var cache: PrefixCache = .{ .budget = budget };
        defer cache.deinit(std.testing.allocator);
        try putTestSnapshot(&cache, ids[0..header], false);
        const plan = cache.plan(&ids, cache.lookup(&ids).?.pos);
        try std.testing.expect(plan.tail > header);
        try std.testing.expectEqual(budget < 2 * header + step, plan.replace);
        try putTestSnapshot(&cache, ids[0..plan.tail], plan.replace);
        try std.testing.expectEqual(plan.tail, cache.lookup(&ids).?.pos);
    }
}

test "Qwen4 cache grows through stale entries and preserves three recent peers" {
    const step = qwen4.snapshot_step;
    var ids = [_]u32{0} ** 29_021;
    var cache: PrefixCache = .{ .budget = 12 * step };
    defer cache.deinit(std.testing.allocator);
    for (0..6) |i| {
        ids[0] = @intCast(i);
        try putTestSnapshot(&cache, ids[0 .. 2 * step], false);
    }
    try std.testing.expectEqual(cache.budget, cache.tokens);
    ids[0] = 6;
    try std.testing.expectEqual(3 * step, cache.plan(&ids, 0).tail);
    ids[0] = 5;
    const growth = cache.plan(&ids, cache.lookup(&ids).?.pos);
    try std.testing.expect(growth.replace);
    try std.testing.expectEqual(6 * step, growth.tail);
    try putTestSnapshot(&cache, ids[0..growth.tail], growth.replace);
    try std.testing.expectEqual(cache.budget, cache.tokens);
    try std.testing.expectEqual(0, cache.plan(&ids, growth.tail).tail);
    ids[0] = 0;
    try std.testing.expect(cache.lookup(&ids) == null);
    for (2..5) |i| {
        ids[0] = @intCast(i);
        try std.testing.expectEqual(2 * step, cache.lookup(&ids).?.pos);
    }
}

test "Qwen4 cache escapes a full cache of shared headers and a stale long prompt" {
    const gpa = std.testing.allocator;
    var cache: PrefixCache = .{ .budget = 110_592, .evictions = 20 };
    defer cache.deinit(gpa);
    const header = 6144;
    const ids = try gpa.alloc(u32, 92_160);
    defer gpa.free(ids);
    @memset(ids, 17);
    ids[0] = 248045;
    ids[1] = 8678;
    ids[header] = 248045;
    ids[header + 1] = 872;
    ids[2] = 0;
    try putTestSnapshot(&cache, ids[0..header], false);
    ids[2] = 1;
    try putTestSnapshot(&cache, ids, false);
    try putTestSnapshot(&cache, ids[0..header], false);
    ids[2] = 2;
    try putTestSnapshot(&cache, ids[0..header], false);
    const before = cache.snapshot();
    try std.testing.expectEqual(4, before.resident_entries);
    try std.testing.expectEqual(110_592, before.cached_tokens);
    try std.testing.expectEqual(before.max_cache_tokens, before.cached_tokens);
    try std.testing.expectEqual(20, before.evictions_total);

    // The long prompt rolled over. Reconstruct two growing conversations
    // using the prompt lengths from requests 846–852 and synthetic IDs.
    ids[header + 2] = 18;
    const lengths = [_]usize{ 32_539, 36_197, 10_221, 38_206, 14_489, 41_028, 17_834 };
    for (lengths, 0..) |len, i| {
        ids[2] = if (i == 2 or i == 4 or i == 6) 2 else 1;
        const prompt = ids[0..len];
        const cached = cache.lookup(prompt).?.pos;
        if (i == 0) try std.testing.expectEqual(header, cached);
        if (i == 5) try std.testing.expectEqual(26_624, cached);
        if (i == 6) try std.testing.expectEqual(14_336, cached);
        const plan = cache.plan(prompt, cached);
        if (plan.tail > 0) try putTestSnapshot(&cache, prompt[0..plan.tail], plan.replace);
        try std.testing.expect(cache.tokens <= cache.budget);
    }
    try std.testing.expectEqual(22, cache.snapshot().evictions_total);
}

test "Qwen4 cache grows a returning session when its peers go idle" {
    const gpa = std.testing.allocator;
    var cache: PrefixCache = .{ .budget = 110_592 };
    defer cache.deinit(gpa);
    const ids = try gpa.alloc(u32, 112_563);
    defer gpa.free(ids);
    @memset(ids, 17);
    for ([_]usize{ 6144, 6144, 53_248, 45_056 }, 0..) |len, i| {
        ids[0] = @intCast(i);
        try putTestSnapshot(&cache, ids[0..len], false);
    }
    try std.testing.expectEqual(cache.budget, cache.tokens);
    // Four active peers must not evict one another, even at full capacity.
    for (0..12) |i| {
        ids[0] = @intCast(i % 4);
        const cached = cache.lookup(ids).?.pos;
        try std.testing.expectEqual(0, cache.plan(ids, cached).tail);
    }
    for ([_]usize{ 92_221, 97_287, 102_367, 107_461 }) |len| {
        const cached = cache.lookup(ids[0..len]).?.pos;
        const plan = cache.plan(ids[0..len], cached);
        if (plan.tail > 0) {
            try std.testing.expect(plan.replace);
            try putTestSnapshot(&cache, ids[0..plan.tail], true);
        }
    }
    try std.testing.expect(cache.lookup(ids).?.pos > 45_056);
}

test "Qwen4 cache admits a long newcomer without evicting every other entry" {
    const step = qwen4.snapshot_step;
    var ids = [_]u32{0} ** 29_021;
    var cache: PrefixCache = .{ .budget = 12 * step };
    defer cache.deinit(std.testing.allocator);
    try putTestSnapshot(&cache, ids[0..step], false);
    ids[0] = 1;
    try putTestSnapshot(&cache, ids[0 .. 11 * step], false);
    ids[0] = 2;
    const newcomer = cache.plan(&ids, 0);
    try std.testing.expectEqual(step, newcomer.tail);
    try putTestSnapshot(&cache, ids[0..newcomer.tail], false);
    try std.testing.expectEqual(step, cache.lookup(&ids).?.pos);
    ids[0] = 1;
    try std.testing.expectEqual(11 * step, cache.lookup(&ids).?.pos);
}

// Stand in for the weight-dependent kernels only. Empty commands still use
// the real workspace, stream commit/accept, sampling and slot retirement.
const TestDecode = struct {
    const Preparation = enum { normal, one_row, fail_pair, fail_retry };

    preparation: Preparation,
    first: Request = undefined,
    second: Request = undefined,
    attempts: usize = 0,
    ahead: bool = false,
    repacked: bool = false,

    fn prepareBatch(self: *TestDecode, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, streams: []const *qwen4.DecodeStream) @TypeOf(self.first.engine.model.prepareBatch(device, queue, pool, streams)) {
        self.attempts += 1;
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(device, queue, pool);
        errdefer ws.abort();
        const successor = pool == &self.first.engine.pools[1];
        if (self.attempts == 2) {
            self.ahead = successor and streams.len == 2 and self.first.produced == 0 and self.second.produced == 0;
            if (self.preparation == .fail_pair) return error.DispatchFailed;
        } else if (self.attempts == 3) {
            self.repacked = successor and self.first.done and streams.len == 1 and
                streams[0].pending == 0 and streams[0].state.next.slice(u32)[0] == 9;
            if (self.preparation == .fail_retry) return error.DispatchFailed;
        }
        // Make only one row fit in the second pool, including on retry.
        if (successor and (self.preparation == .one_row or self.preparation == .fail_retry)) ws.limitScratch(@sizeOf(u32));
        _ = try ws.scratch(streams.len * @sizeOf(u32));
        return .{ .ws = ws, .streams = streams };
    }

    fn publishAndCancel(context: *anyopaque, ids: []const u32) !void {
        const second: *Request = @ptrCast(@alignCast(context));
        const self: *TestDecode = @fieldParentPtr("second", second);
        try Request.publish(second, ids);
        // The first row's worker stop check already returned false. Model
        // the connection setting cancelled in close() while B publishes.
        if (ids.len == 1) self.first.cancelled = true;
    }
};

fn checkSampledSuccessor(first: enum { stop, cancel, keep }, preparation: TestDecode.Preparation) !void {
    const gpa = std.testing.allocator;
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    const model: qwen4.Model = .{
        .weights = &.{ .owned = .empty, .lm_head = undefined, .final_mixer = undefined, .layers = undefined },
        .embed = undefined,
        .tables = undefined,
        .pipelines = undefined,
    };
    const engine = try gpa.create(Engine);
    defer gpa.destroy(engine);
    engine.* = Engine.init(std.testing.io, gpa, &device, &queue, &model, 0, 8);
    defer for (&engine.pools) |*pool| pool.deinit();
    var decode: TestDecode = .{ .preparation = preparation };
    const a = &decode.first;
    const b = &decode.second;
    var early = try Sampler.init(gpa, std.testing.io, .{ .seed = 17, .temperature = 1, .top_k = 2, .frequency_penalty = 0.5 }, inventory.vocab, &.{});
    defer early.deinit(gpa);
    var late = try Sampler.init(gpa, std.testing.io, early.options, inventory.vocab, &.{});
    defer late.deinit(gpa);
    var replies: [2][2]u32 = undefined;
    var slots: [2]?Slot = @splat(null);
    var rounds: Rounds = .{ .engine = engine, .active = &slots };
    defer {
        rounds.drain();
        for (&slots) |*entry| if (entry.*) |*s| s.release();
    }
    for ([_]*Request{ a, b }, [_]*Sampler{ &early, &late }, &slots, &replies, [_]u32{ 7, 9 }) |job, sampler, *entry, *out, id| {
        job.* = .{ .engine = engine, .socket = -1, .ids = &.{1}, .out = out, .stop_tokens = &.{}, .selection = .{ .sampler = sampler } };
        entry.* = .{
            .job = job,
            .seq = .{ .state = try model.initState(&device, 3), .last = 1 },
            .gen = .{ .out = out, .stop_tokens = &.{}, .sink = job.sinkForWorker() },
        };
        const s = &entry.*.?;
        s.stream = try qwen4.DecodeStream.initTerminal(&device, &s.seq.state, 1, engine.batch_limit);
        // One dominant BF16 logit per alternating buffer, distinct from
        // the zero greedy word. Continue a wide stream's deferred cycle.
        s.stream.?.other.logits.slice(u16)[id] = 0x42c8;
        s.seq.state.logits.slice(u16)[11] = 0x42c8;
        s.stream.?.updates.?.phase = 1;
        job.admit(0);
    }
    switch (first) {
        .stop => slots[0].?.gen.stop_tokens = &.{&.{7}},
        .cancel => slots[1].?.gen.sink.emit = TestDecode.publishAndCancel,
        .keep => {},
    }

    var rng = early.rng;
    rounds.stepOrdinary(&decode);
    try std.testing.expect(rounds.pending != null and rounds.pending.?.count == 2);
    rounds.stepOrdinary(&decode);
    try std.testing.expect(decode.ahead);
    _ = rng.next();
    try std.testing.expectEqual(rng, early.rng);
    try std.testing.expectEqual(rng, late.rng);
    try std.testing.expectEqualSlices(u32, &.{7}, a.out[0..a.produced]);
    try std.testing.expectEqualSlices(u32, &.{9}, b.out[0..b.produced]);
    try std.testing.expectEqual(1, late.counts[9]);
    try std.testing.expect(a.done and slots[0] == null);
    if (first == .keep) {
        try std.testing.expectEqual(2, decode.attempts);
        try std.testing.expectEqual(@as(?anyerror, error.BufferCreateFailed), a.failure);
        try std.testing.expectEqual(@as(?anyerror, error.BufferCreateFailed), b.failure);
        try std.testing.expect(b.done and rounds.pending == null and engine.turn == 1);
        return;
    }
    try std.testing.expectEqual(null, a.failure);
    if (preparation == .fail_pair or preparation == .fail_retry) {
        try std.testing.expectEqual(@as(?anyerror, error.DispatchFailed), b.failure);
        try std.testing.expectEqual(@as(usize, if (preparation == .fail_pair) 2 else 3), decode.attempts);
        try std.testing.expect(b.done and rounds.pending == null and engine.turn == 1);
        return;
    }
    try std.testing.expectEqual(null, b.failure);
    try std.testing.expectEqual(3, decode.attempts);
    try std.testing.expect(decode.repacked);
    try std.testing.expect(rounds.pending != null and rounds.pending.?.count == 1);
    try std.testing.expect(rounds.pending.?.slots[0].job == b and engine.turn == 0);
    const stream = &slots[1].?.stream.?;
    try std.testing.expect(stream.pending == 1 and stream.other.pos == 2 and stream.updates.?.phase == 3);
    rounds.drain();
    _ = rng.next();
    try std.testing.expectEqual(rng, late.rng);
    try std.testing.expectEqual(1, late.counts[11]);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11 }, b.out[0..b.produced]);
    try std.testing.expect(b.done and b.failure == null and !rounds.hasStreams());
}

test "sampled successor retries a smaller batch after a stop under allocation pressure" {
    try checkSampledSuccessor(.stop, .one_row);
}

test "sampled successor drops a cancellation during publication of a later row" {
    try checkSampledSuccessor(.cancel, .normal);
}

test "sampled successor rechecks cancellation even after a failed preparation" {
    try checkSampledSuccessor(.cancel, .one_row);
}

test "sampled successor propagates a preparation error without retrying an unchanged batch" {
    try checkSampledSuccessor(.keep, .one_row);
}

test "sampled successor reports the reduced batch's own error" {
    try checkSampledSuccessor(.stop, .fail_retry);
}

test "sampled successor never retries a dispatch failure after a stop" {
    try checkSampledSuccessor(.stop, .fail_pair);
}

test "sampled successor reports a dispatch failure only to rows that did not cancel" {
    try checkSampledSuccessor(.cancel, .fail_pair);
}

// Use the native model already loaded for the follow-up test. A burst over
// HTTP alone cannot distinguish a packed admission from a serial retry.
fn checkShortAdmission(model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, ids: []u32) !void {
    if (!model.canPack(33)) return;
    const gpa = std.testing.allocator;
    const engine = try gpa.create(Engine);
    defer gpa.destroy(engine);
    engine.* = Engine.init(std.testing.io, gpa, device, queue, model, 0, 33);
    defer for (&engine.pools) |*pool| pool.deinit();
    const slots = try gpa.alloc(?Slot, engine.limit());
    defer gpa.free(slots);
    @memset(slots, null);
    var rounds: Rounds = .{ .engine = engine, .active = slots };
    var scratch: metal.ScratchPool = .{};
    defer scratch.deinit();
    var requests: [6]Request = undefined;
    var replies: [requests.len][5]u32 = undefined;
    var early = try Sampler.init(gpa, std.testing.io, .{ .seed = 17, .temperature = 2, .top_k = 250, .frequency_penalty = 0.5 }, inventory.vocab, &.{});
    defer early.deinit(gpa);
    var late = try Sampler.init(gpa, std.testing.io, .{ .seed = 219, .temperature = 2, .top_p = 0.95 }, inventory.vocab, &.{});
    defer late.deinit(gpa);
    defer {
        rounds.drain();
        for (slots) |*entry| if (entry.*) |*slot| slot.release();
    }
    for (&requests, &replies, [_]usize{ 33, 74, 128, 65, 100, 34 }, 0..) |*job, *out, n, i| {
        job.* = .{
            .engine = engine,
            .socket = -1,
            .ids = ids[i * 128 ..][0..n],
            .out = if (i == 5) out else out[0..3],
            .stop_tokens = &.{},
            .next = if (i + 1 < requests.len) &requests[i + 1] else null,
        };
    }
    // Stop the penalized shortlist after two tokens. The unlimited nucleus
    // must survive the repack, then discard its last row on cancellation.
    requests[4].selection.sampler = &early;
    requests[5].selection.sampler = &late;
    var reference: @TypeOf(replies) = undefined;
    var expected: [requests.len][]const u32 = undefined;
    for (&requests, &reference, &expected) |*job, *tokens, *want| {
        var state = try model.initState(device, @intCast(job.ids.len + job.out.len));
        defer state.deinit();
        try model.prefill(device, queue, &state, job.ids);
        var token = job.ids[job.ids.len - 1];
        const limit = job.out.len - @intFromBool(job.selection.sampler != null);
        var n: usize = 0;
        while (n < limit) : (n += 1) {
            token = try model.step(device, queue, &engine.pools[0], &state, token);
            if (job.selection.sampler) |s| token = s.next(state.logits.slice(u16));
            if (std.mem.indexOfScalar(u32, &eos, token) != null) break;
            tokens[n] = token;
        }
        want.* = tokens[0..n];
    }
    const early_rng = early.rng;
    const late_rng = late.rng;
    const early_counts = try gpa.dupe(u32, early.counts);
    defer gpa.free(early_counts);
    early.reset(requests[4].ids, &.{});
    late.reset(requests[5].ids, &.{});
    try std.testing.expectEqual(2, expected[4].len);
    requests[4].stop_tokens = expected[4..5];
    engine.head = &requests[0];
    engine.tail = &requests[requests.len - 1];
    // Fail after allocating two states. No request may have been admitted.
    const first = engine.take(false, &scratch).?;
    try std.testing.expect(rounds.groupShortPrompt(first.ids.len));
    const before = device.memory.current;
    const bad = &ids[3 * 128 - 1];
    const saved = bad.*;
    bad.* = inventory.vocab;
    const result = engine.admitShort(first, &rounds, &scratch, true);
    bad.* = saved;
    try std.testing.expect(result == null);
    try std.testing.expectEqual(before, device.memory.current);
    for (&requests) |*job| try std.testing.expect(job.cached == null and !job.done);
    try std.testing.expect(engine.head == &requests[1] and requests[1].next == &requests[2] and
        requests[2].next == &requests[3] and requests[3].next == &requests[4]);
    engine.putBack(&.{first});
    rounds.step();
    // Admit four, then two while the first four have a decode in flight.
    for ([_]usize{ 0, 4 }) |i| {
        const job = engine.take(i != 0, &scratch).?;
        try std.testing.expect(job == &requests[i] and rounds.groupShortPrompt(job.ids.len));
        try std.testing.expectEqual(@as(?bool, false), engine.admitShort(job, &rounds, &scratch, false));
        try std.testing.expect(rounds.pending == null);
        const end = @min(i + qwen4.max_prompts, requests.len);
        try std.testing.expectEqual(end, engine.snapshot().active_streams);
        for (requests[i..end]) |r| try std.testing.expect(r.cached == 0 and r.produced == 0);
        rounds.step();
        try std.testing.expect(rounds.pending != null);
    }
    try std.testing.expect(engine.head == null and engine.tail == null);
    for (0..requests[5].out.len - 1) |i| {
        rounds.step();
        if (i == 0) continue;
        try std.testing.expect(requests[4].done and rounds.pending != null);
        try std.testing.expectEqual(1, rounds.pending.?.count);
        try std.testing.expect(rounds.pending.?.slots[0].job == &requests[5]);
    }
    // A prefill may drain that last command without a new scheduler scan.
    requests[5].cancelled = true;
    rounds.drain();
    try std.testing.expect(!rounds.hasStreams() and rounds.pending == null);
    try std.testing.expectEqual(0, engine.snapshot().active_streams);
    try std.testing.expectEqual(requests.len, engine.snapshot().stats.misses);
    try std.testing.expectEqual(early_rng, early.rng);
    try std.testing.expectEqualSlices(u32, early_counts, early.counts);
    try std.testing.expectEqual(late_rng, late.rng);
    for (&requests, expected) |*job, want| {
        try std.testing.expect(job.done and job.failure == null);
        try std.testing.expectEqual(requests.len, job.peak_batch);
        try std.testing.expectEqualSlices(u32, want, job.out[0..job.produced]);
    }
    std.debug.print("Qwen4 packed admission: FIFO rollback, overlapping groups and six isolated replies verified\n", .{});
}

/// Compare the actual saved state, draft features and next logits, not
/// just argmax. Reuse one model load with the long-session test below.
fn checkResumedChunk(model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, library: metal.Library, ids: []const u32) !void {
    const gpa = std.testing.allocator;
    const step = qwen4.snapshot_step;
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    var state = try model.initState(device, 12288);
    defer state.deinit();
    var pipeline = try device.createPipeline(library, "df_tap");
    defer pipeline.destroy();
    var taps = try device.createSharedBuffer(step * inventory.hidden * 5 * 2);
    defer taps.destroy();
    const capture: qwen4.Capture = .{ .pipeline = pipeline, .buffer = taps, .origin = step };
    try model.prefill(device, queue, &state, ids[0 .. step + 1]);
    var anchor = try state.snapshotRolling(gpa);
    defer anchor.deinit(gpa);
    state.capture = capture;
    try model.prefill(device, queue, &state, ids[step .. 2 * step + 1]);
    const draft = try gpa.dupe(u8, taps.slice(u8));
    defer gpa.free(draft);
    var cold = try state.snapshot(gpa);
    defer cold.deinit(gpa);
    state.capture = null;
    _ = try model.step(device, queue, &pool, &state, ids[2 * step]);
    const logits = try gpa.dupe(u8, state.logits.slice(u8));
    defer gpa.free(logits);

    try std.testing.expect(!model.canFinishChunk(1024, step));
    try std.testing.expect(!model.canFinishChunk(2047, step));
    // Exercise the expert tile switch, unpooled index keys and the
    // minimum suffix. Rewind after a full wrap of the 4096-key ring.
    for ([_]u32{ 1025, 1535, 1536, 1537, 2031, 2040, 2046 }) |cut| {
        state.rewind(step, &anchor);
        state.capture = capture;
        try model.prefill(device, queue, &state, ids[step .. step + cut + 1]);
        var tail = try Standby.Tail.save(gpa, &state, ids[step .. step + cut + 1]);
        defer tail.deinit(gpa);
        state.capture = null;
        if (cut == 1535) try model.prefill(device, queue, &state, ids[state.pos .. state.pos + 6145]);
        state.rewind(step, &anchor);
        if (cut == 1535) try model.growIdle(device, queue, &state, 16384, tail.saved.end);
        @memset(taps.slice(u8), 0xab);
        state.capture = capture;
        if (cut == 1025) {
            // Two continuations, the first ending within the chunk.
            try std.testing.expectEqual(step + cut, try tail.resumeChunk(&state, model, device, queue, &pool, ids[0 .. step + 1423 + 1], {}));
            var middle = try Standby.Tail.save(gpa, &state, ids[step .. step + 1423 + 1]);
            defer middle.deinit(gpa);
            state.rewind(step, &anchor);
            @memset(taps.slice(u8), 0xab);
            state.capture = capture;
            try std.testing.expectEqual(step + 1423, try middle.resumeChunk(&state, model, device, queue, &pool, ids[0 .. 2 * step + 1], {}));
        } else try std.testing.expectEqual(step + cut, try tail.resumeChunk(&state, model, device, queue, &pool, ids[0 .. 2 * step + 1], {}));
        try std.testing.expectEqual(2 * step, state.pos);
        try std.testing.expectEqualSlices(u8, draft, taps.slice(u8));
        state.capture = null;
        var actual = try state.snapshot(gpa);
        defer actual.deinit(gpa);
        try std.testing.expectEqual(cold.history, actual.history);
        try std.testing.expectEqualSlices(u8, cold.bytes, actual.bytes);
        _ = try model.step(device, queue, &pool, &state, ids[2 * step]);
        try std.testing.expectEqualSlices(u8, logits, state.logits.slice(u8));
    }
    std.debug.print("Qwen4 resumed prefill: state, draft taps and all logits match cold at seven cuts\n", .{});
}

test "Qwen4 packed admission and follow-up past 26,625 tokens match isolated execution" {
    const dir = std.mem.span(std.c.getenv("PEREGRINE_QWEN4_DIR") orelse return error.SkipZigTest);
    const gpa = std.testing.allocator;
    var repo = try @import("../model/safetensors.zig").Repository.open(gpa, std.testing.io, dir);
    defer repo.deinit();
    try inventory.validate(&repo);
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var w = try @import("../model/qwen4/weights.zig").Weights.upload(gpa, &device, &queue, &repo);
    defer w.deinit(gpa);
    var model = try qwen4.Model.init(&device, library, &w, &repo, 65536);
    defer model.deinit();
    if (!model.pipelines.linear.family.m5Ultra()) return error.SkipZigTest;

    const ids = try gpa.alloc(u32, 29_021);
    defer gpa.free(ids);
    var input: @import("../model/qwen4/test_inputs.zig").Stream = .{ .s = 42 };
    for (ids) |*id| id.* = @intCast(input.next() % 32000);
    try checkShortAdmission(&model, &device, &queue, ids);
    if (model.resident != null) try checkResumedChunk(&model, &device, &queue, library, ids);
    const steps = 16;
    var cache: PrefixCache = .{ .budget = 24 * 1024 };
    defer cache.deinit(gpa);
    {
        var first = try Sequence.start(gpa, &model, &device, &queue, &cache, ids[0..27_001], steps);
        defer first.deinit();
        try std.testing.expectEqual(0, first.cached);
    }
    const original = cache.lookup(ids).?.kv.items[0].ptr;
    // Let this turn extend the 24K checkpoint. It should adopt the
    // existing KV allocation, then restore both extents into a new slot.
    cache.budget = 32 * 1024;
    var warm = try Sequence.start(gpa, &model, &device, &queue, &cache, ids, steps);
    defer warm.deinit();
    try std.testing.expectEqual(24 * 1024, warm.cached);
    const extended = cache.lookup(ids).?;
    try std.testing.expectEqual(2, extended.kv.items.len);
    try std.testing.expectEqual(original, extended.kv.items[0].ptr);
    try std.testing.expectEqual(4096 * qwen4.State.snapshot_per_token, extended.kv.items[1].len);
    var resumed = try Sequence.start(gpa, &model, &device, &queue, &cache, ids, steps);
    defer resumed.deinit();
    try std.testing.expectEqual(28 * 1024, resumed.cached);
    var cold = try model.initState(&device, @intCast(ids.len + steps));
    defer cold.deinit();
    try model.prefill(&device, &queue, &cold, ids);
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    var token = warm.last;
    for (0..steps) |_| {
        const expected = try model.step(&device, &queue, &pool, &cold, token);
        try std.testing.expectEqual(expected, try model.step(&device, &queue, &pool, &resumed.state, token));
        try std.testing.expectEqualSlices(u8, cold.logits.slice(u8), resumed.state.logits.slice(u8));
        token = try model.step(&device, &queue, &pool, &warm.state, token);
        try std.testing.expectEqual(expected, token);
        try std.testing.expectEqualSlices(u8, cold.logits.slice(u8), warm.state.logits.slice(u8));
    }
    std.debug.print("Qwen4 long follow-up: {d} cached, extended to 28672, {d} tokens and all logits match cold\n", .{ warm.cached, steps });
}

test "Qwen4 SSD uses an evicted checkpoint beyond the RAM budget and restores every logit" {
    const dir = std.mem.span(std.c.getenv("PEREGRINE_QWEN4_DIR") orelse return error.SkipZigTest);
    const size = std.c.getenv("PEREGRINE_QWEN4_SSD_TOKENS");
    const capacity = if (size) |n| try std.fmt.parseInt(u32, std.mem.span(n), 10) else 8192;
    if (capacity < 8192 or capacity > inventory.max_context_tokens) return error.InvalidContextLength;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var repo = try @import("../model/safetensors.zig").Repository.open(gpa, io, dir);
    defer repo.deinit();
    try inventory.validate(&repo);
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var w = try @import("../model/qwen4/weights.zig").Weights.upload(gpa, &device, &queue, &repo);
    defer w.deinit(gpa);
    var model = try qwen4.Model.init(&device, library, &w, &repo, capacity);
    defer model.deinit();
    if (!model.pipelines.linear.family.m5Ultra()) return error.SkipZigTest;

    const ids = try gpa.alloc(u32, capacity - ssd_steps);
    defer gpa.free(ids);
    // When the caller selects a long context, exercise each matching
    // native case through all three paths, including real chat prompts.
    if (capacity > 8192) {
        if (std.c.getenv("PEREGRINE_QWEN4_PARITY")) |path| {
            const bytes = try Io.Dir.cwd().readFileAlloc(io, std.mem.span(path), gpa, .limited(32 << 20));
            defer gpa.free(bytes);
            var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
            defer parsed.deinit();
            var cases = parsed.value.object.iterator();
            var matched = false;
            while (cases.next()) |entry| {
                const name = entry.key_ptr.*;
                if (std.mem.startsWith(u8, name, "_")) continue;
                const fields = entry.value_ptr.object;
                const prompt = fields.get("prompt_ids").?.array.items;
                const greedy = fields.get("greedy").?.array.items;
                if (prompt.len != ids.len or greedy.len != ssd_steps) continue;
                for (ids, prompt) |*id, token| id.* = @intCast(token.integer);
                const actual = try checkDiskCase(&model, &device, &queue, ids);
                for (actual.greedy, greedy) |id, token| try std.testing.expectEqual(token.integer, id);
                try std.testing.expectEqualStrings(fields.get("logits_sha256").?.string, &actual.digest);
                std.debug.print("Qwen4 SSD {s}: cold, parked and restored IDs and logits match MLX\n", .{name});
                matched = true;
            }
            if (matched) return;
        }
    }
    var input: @import("../model/qwen4/test_inputs.zig").Stream = .{ .s = 42 };
    for (ids) |*id| id.* = @intCast(input.next() % 32000);
    _ = try checkDiskCase(&model, &device, &queue, ids);
}

const ssd_steps = 32;
const SsdResult = struct { greedy: [ssd_steps]u32, digest: [64]u8 };

fn checkDiskCase(model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, ids: []u32) !SsdResult {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const step = qwen4.snapshot_step;
    const steps = ssd_steps;
    const capacity: u32 = @intCast(ids.len + steps);
    const pos: u32 = @intCast((ids.len - 1) / step * step);
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var disk = Disk{ .gpa = gpa, .io = io, .dir = tmp.dir, .limit = qwen4.State.snapshotBytes(pos), .context = capacity };
    defer disk.deinit();
    var cache: PrefixCache = .{ .budget = step, .disk = &disk };
    defer cache.deinit(gpa);
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    const row = inventory.vocab * 2;
    const reference = try gpa.alloc(u8, (steps + 1) * row);
    defer gpa.free(reference);
    var greedy: [steps + 1]u32 = undefined;

    // Cold, reused while idle, then restored after displacement by another
    // request. On the small fixture also corrupt the last byte, then
    // force an idle slot to grow beyond its original KV head stride.
    if (capacity == 8192) {
        // Ordinary host copies below the budget also spill only on
        // pressure. Alternate two independent prompts in a one-entry LRU.
        var small = Disk{ .gpa = gpa, .io = io, .dir = tmp.dir, .limit = qwen4.State.snapshotBytes(step), .context = capacity };
        defer small.deinit();
        var one: PrefixCache = .{ .budget = step, .disk = &small };
        defer one.deinit(gpa);
        const first = ids[0];
        for ([_]u32{ first, first, first + 1, first, first }, 0..) |id, i| {
            ids[0] = id;
            var seq = try Sequence.start(gpa, model, device, queue, &one, ids[0 .. step + 1], @intCast(steps + i));
            defer seq.deinit();
            try std.testing.expectEqual(if (i == 0 or i == 2) @as(u32, 0) else step, seq.cached);
            try std.testing.expectEqual(id, one.entries.items[0].ids[0]); // promote an SSD hit
            if (i >= 3) try std.testing.expectEqual(first + 1, small.files.items[0].ids[0]);
            try std.testing.expectEqual(@intFromBool(i >= 2), small.files.items.len);
            _ = try model.step(device, queue, &pool, &seq.state, seq.last);
            const logits = seq.state.logits.slice(u8)[0..row];
            if (i == 0) @memcpy(reference[0..row], logits);
            if (seq.cached > 0) try std.testing.expectEqualSlices(u8, reference[0..row], logits);
        }
    }
    const trials: usize = if (capacity == 8192) 5 else 3;
    var digest: [32]u8 = undefined;
    for (0..trials) |trial| {
        if (trial == 2 or trial == 3) {
            var other = try Sequence.start(gpa, model, device, queue, &cache, &.{1}, 1);
            defer other.deinit();
            try std.testing.expectEqual(1, disk.files.items.len);
            try std.testing.expectEqual(disk.limit, disk.used);
            var it = tmp.dir.iterate();
            try std.testing.expect(try it.next(io) == null);
            if (trial == 3) {
                const file = disk.files.items[0].file;
                var byte: [1]u8 = undefined;
                try std.testing.expectEqual(1, try file.readPositionalAll(io, &byte, disk.used - 1));
                byte[0] ^= 1;
                try file.writePositionalAll(io, &byte, disk.used - 1);
            }
        }
        const grow = trial == 4;
        if (grow) disk.context = 2 * capacity;
        const start = Io.Timestamp.now(io, .awake);
        var seq = try Sequence.start(gpa, model, device, queue, &cache, ids, steps + @as(u32, @intFromBool(grow)));
        defer seq.deinit();
        const elapsed = start.durationTo(.now(io, .awake)).toMilliseconds();
        try std.testing.expectEqual(switch (trial) {
            0 => 0,
            3 => step,
            else => pos,
        }, seq.cached);
        try std.testing.expectEqual(@intFromBool(trial == 2 or grow), disk.files.items.len);
        if (grow) try std.testing.expectEqual(2 * capacity, seq.state.capacity);
        var token = seq.last;
        for (0..steps + 1) |i| {
            token = try model.step(device, queue, &pool, &seq.state, token);
            const actual = seq.state.logits.slice(u8)[0..row];
            const expected = reference[i * row ..][0..row];
            if (trial == 0) {
                greedy[i] = token;
                @memcpy(expected, actual);
            } else {
                try std.testing.expectEqual(greedy[i], token);
                try std.testing.expectEqualSlices(u8, expected, actual);
            }
        }
        if (trial == 0) std.crypto.hash.sha2.Sha256.hash(reference, &digest, .{});
        std.debug.print("Qwen4 SSD trial {d}, context {d}, cached {d}, {d} ms, 33 logit rows {x}\n", .{ trial, capacity, seq.cached, elapsed, &digest });
    }
    if (capacity == 8192) try checkParkedSlots(model, device, queue, tmp.dir, ids, reference);
    return .{ .greedy = greedy[0..steps].*, .digest = std.fmt.bytesToHex(digest, .lower) };
}

/// Drive the real admission and GPU paths with deterministic disconnects.
/// The same prompt and cold logits are shared with the SSD test above.
fn checkParkedSlots(model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, dir: Io.Dir, ids: []const u32, reference: []const u8) !void {
    const step = qwen4.snapshot_step;
    const gpa = std.testing.allocator;
    var disk = Disk{ .gpa = gpa, .io = std.testing.io, .dir = dir, .limit = qwen4.State.snapshotBytes(3 * step), .context = 4 * step };
    defer disk.deinit();
    var cache: PrefixCache = .{ .budget = 4 * step, .disk = &disk };
    defer cache.deinit(gpa);
    var scratch: metal.ScratchPool = .{};
    defer scratch.deinit();
    const Progress = struct {
        stop: enum { none, transfer, suffix } = .none,
        fn idleSlots(_: @This()) usize {
            return 2;
        }
        pub fn afterCacheCopy(p: @This(), _: usize, after: usize) !void {
            if (p.stop == .transfer and after >= 32 << 20) return error.ConnectionResetByPeer;
        }
        pub fn afterPrefillGroup(p: @This(), rows: u32, done: usize, _: usize) !void {
            // Stop part way through the suffix after staging a longer tail.
            if (p.stop == .suffix and rows < step and done == 2) return error.ConnectionResetByPeer;
        }
        pub fn afterPrefillChunk(_: @This()) !void {}
    };
    const peer = try gpa.dupe(u32, ids[0 .. 2 * step + 1]);
    defer gpa.free(peer);
    // Occupy one RAM block. The next two prompts each have room for
    // only one RAM block despite being shorter than the total budget.
    peer[0] += 1;
    {
        var seed = try Sequence.start(gpa, model, device, queue, &cache, peer[0 .. step + 1], 1);
        defer seed.deinit();
    }
    peer[0] += 1;
    for ([_][]const u32{ ids[0..peer.len], peer }) |prompt| {
        var s = try Sequence.startInterleaved(gpa, model, device, queue, &scratch, &cache, prompt, 32, null, Progress{});
        defer s.deinit();
        try std.testing.expectEqual(step, cache.lookup(prompt).?.pos);
        try std.testing.expectEqual(2 * step, s.hold.?.ids.len);
    }
    try std.testing.expectEqual(2, disk.parked.items.len);
    try std.testing.expectEqual(0, disk.used);
    // A different prompt must displace the oldest slot. Interrupt its
    // write, then interrupt an extension that borrows that same slot.
    const reset = error.ConnectionResetByPeer;
    try std.testing.expectError(reset, Sequence.startInterleaved(gpa, model, device, queue, &scratch, &cache, &.{1}, 1, null, Progress{ .stop = .transfer }));
    try std.testing.expectError(reset, Sequence.startInterleaved(gpa, model, device, queue, &scratch, &cache, ids, 32, null, Progress{ .stop = .suffix }));
    try std.testing.expectEqual(2, disk.parked.items.len);
    try std.testing.expectEqual(0, disk.used);
    {
        var s = try Sequence.startInterleaved(gpa, model, device, queue, &scratch, &cache, ids, 32, null, Progress{});
        defer s.deinit();
        try std.testing.expectEqual(2 * step, s.cached);
        var token = s.last;
        const row = inventory.vocab * 2;
        for (0..reference.len / row) |i| {
            token = try model.step(device, queue, &scratch, &s.state, token);
            try std.testing.expectEqualSlices(u8, reference[i * row ..][0..row], s.state.logits.slice(u8)[0..row]);
        }
    }
    // Fill the last slot, then restore the peer with only one idle slot.
    // Evicting the long turn would overwrite the file we need to read.
    var busy = try Sequence.startInterleaved(gpa, model, device, queue, &scratch, &cache, &.{1}, 1, null, Progress{});
    defer busy.deinit();
    try std.testing.expectEqual(1, disk.files.items.len);
    var hit = try Sequence.start(gpa, model, device, queue, &cache, peer, 32);
    defer hit.deinit();
    try std.testing.expectEqual(2 * step, hit.cached);
    std.debug.print("Qwen4 shared RAM, spare slots, cancelled eviction and admission: 33 logit rows match cold\n", .{});
}
