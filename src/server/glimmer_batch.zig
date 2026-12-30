//! The connection thread owns one stream until it finishes sending. A
//! ticket grants the shared GPU queue for one prompt chunk or one group
//! of decode steps. No thread holds the GPU during an HTTP write.
const std = @import("std");
const Io = std.Io;
const c = @import("../model/glimmer/config.zig");
const gen = @import("../model/glimmer/generate.zig");
const State = @import("../model/glimmer/state.zig").State;
const PendingPrefix = State.PendingPrefix;
const Self = @This();
const now = @import("../runtime/time.zig").monotonicNowNs;
const Preview = @import("glimmer_vision.zig").Preview;
const format = @import("../model/glimmer/format.zig");
const ImageRegistry = @import("../model/glimmer/image.zig").Registry;

// Darwin reports a read half-close on a socket even when the client
// still expects a response. Observe the write side without consuming data.
pub fn connected(socket: std.posix.fd_t) bool {
    const P = std.posix.POLL;
    var fds = [_]std.posix.pollfd{.{ .fd = socket, .events = P.OUT, .revents = 0 }};
    _ = std.posix.poll(&fds, 0) catch return true;
    return fds[0].revents & (P.ERR | P.NVAL | P.HUP) == 0;
}

pub const Slot = struct {
    stream: gen.Stream,
    busy: bool = false,
    decoding: bool = false,
    // The single replaceable preview may also serve the question about
    // its frame. An unrelated foreground prompt makes it private again.
    preview: ?u32 = null,
    // Full logical grant. state.reserved is the smaller physical coverage.
    reserved: usize = 0,
    last: u64 = 0,
    // Borrowed only across layer yields, under the queue mutex. The
    // owning connection withdraws it before releasing its prompt.
    filling: ?PendingPrefix = null,
    fill_ticket: u64 = 0,
    // Only updated under Context.publication, never read in choose().
    published: u32 = 0,
    published_logits: bool = false,

    // Called between finished GPU turns, never on a failed command
    // buffer. Only state saved by a completed prefill is restorable.
    // A layer yield may leave newer live rows beyond this checkpoint.
    pub fn retainPreview(self: *Slot, keys: []const u32, tag_index: usize) bool {
        const state = &self.stream.state;
        const n = state.resident();
        if (n <= tag_index or n > keys.len or !std.mem.eql(u32, state.prefix[0..n], keys[0..n])) return false;
        self.preview = keys[tag_index];
        return true;
    }
};

const Ticket = struct {
    step: gen.Step,
    err: ?anyerror = null,
    done: bool = false,
};

io: Io,
slots: []Slot,
policy: gen.BatchPolicy = .independent,
mutex: Io.Mutex = .init,
available: Io.Condition = .init,
changed: Io.Condition = .init,
active: u32 = 0,
// One background lease. It never joins the decoder rendezvous or
// queues a ticket in front of a foreground operation.
warming: ?*Slot = null,
// Borrowed under mutex only while take() waits for warming to be
// released. The preview thread never keeps the caller's ID slice.
waiting_chat: ?struct { ids: []const u32, socket: std.posix.fd_t } = null,
preview_interrupted: bool = false,
preview_arrival: Io.Event = .unset,
preview_start: ?u64 = null,
preview_due: u64 = 0,
preview_waiting: bool = false,
preview_woke: Io.Event = .unset,
// Measured in 2,048-token stripes. Zero keeps dense admission unchanged.
pool: usize = 0,
reserved: usize = 0,
// A preview does not queue for a GPU ticket before selecting its slot.
// Exclude it between a reclaim plan and the last mapping fence.
reclaiming: bool = false,
decoders: usize = 0,
stamp: u64 = 0,
serving: u64 = 0,
issued: u64 = 0,
pending: [c.max_streams]*Ticket = undefined,
count: usize = 0,
ready: Io.Event = .unset,

// The fine checkpoint tile containing the system terminator may also
// include the opening words of the first user message. A complete user
// turn, or another full tile after the system turn, has genuine affinity.
fn sharedHeader(prefix: []const u32) bool {
    const end = std.mem.indexOfScalar(u32, prefix, format.eot) orelse return true;
    const opening = prefix[end + 1 ..];
    return opening.len == 0 or (opening.len < State.retry_stride and opening[0] == format.start and
        std.mem.indexOfScalar(u32, opening, format.eot) == null);
}

/// Prefer a free session with the longest matching checkpoint. A miss
/// goes to the least recently used idle slot before evicting a hot one.
fn choose(slots: []Slot, ids: []const u32) ?*Slot {
    var best: ?*Slot = null;
    var empty: ?*Slot = null;
    var longest: usize = 0;
    for (slots) |*s| {
        if (s.busy) continue;
        const n = s.stream.state.reusable(ids);
        if (n == 0 and s.preview == null and s.stream.state.resident() == 0 and
            (empty == null or s.last < empty.?.last)) empty = s;
        // With no affinity, reclaim a disposable preview before a
        // conversational checkpoint. Never skip a longer real prefix.
        if (best == null or n > longest or (n == longest and s.last < best.?.last)) {
            best = s;
            longest = n;
        }
    }
    // Different Glimmer chats share the built-in system instructions.
    // A small match ending on that header tile used to overwrite the
    // only saved conversation on every turn, even with empty slots.
    // Keep extensions, local edits and image placement on the usual path.
    if (empty != null and longest != 0 and longest < c.chunk and best.?.preview == null and ids[0] == format.bos) {
        const saved = &best.?.stream.state;
        const half = @min(saved.resident(), ids.len) / 2;
        if (longest < half and sharedHeader(ids[0..longest]) and
            !std.mem.eql(u32, ids[0..half], saved.prefix[0..half]) and
            std.mem.indexOfScalar(u32, ids, @import("../model/glimmer/image.zig").start_id) == null)
            return empty;
    }
    return best;
}

// When a disposable preview wins a header tie, keep it for its own
// question. Before falling back to an empty slot, look for a previous
// screen with exactly the same instructions up to the changed image.
// A text session sharing just the aligned header is not a replacement.
fn previousFrame(slots: []Slot, ids: []const u32, matched: usize) ?*Slot {
    if (matched == 0 or matched >= ids.len) return null;
    var best: ?*Slot = null;
    for (slots) |*slot| {
        if (slot.busy or slot.preview != null) continue;
        if (best) |prior| if (slot.last >= prior.last) continue;
        const state = &slot.stream.state;
        const end = @min(ids.len, state.checkpoint);
        if (matched >= end or state.reusable(ids) != matched) continue;
        const suffix = ids[matched..end];
        const saved = state.prefix[matched..end];
        const diff = std.mem.findDiff(u32, suffix, saved) orelse continue;
        if (suffix[diff] >= ImageRegistry.first_tag and saved[diff] >= ImageRegistry.first_tag) best = slot;
    }
    return best;
}

fn acquire(self: *Self, ids: []const u32) *Slot {
    std.debug.assert(self.pool == 0);
    return self.take(ids, 0, null);
}

fn take(self: *Self, ids: []const u32, need: usize, client: ?std.posix.fd_t) *Slot {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    std.debug.assert(need <= self.pool);
    if (self.warming) |warm| {
        if (client) |socket| {
            if (self.reserved - warm.reserved + need <= self.pool)
                self.waiting_chat = .{ .ids = ids, .socket = socket };
        }
    }
    self.interruptPreview();
    while (true) {
        // A foreground request is already counted in Status. The
        // preview observes it at the next bounded GPU yield. Wait for
        // that slot instead of evicting a different worker's checkpoint.
        if (self.warming == null and self.active < self.slots.len and self.reserved + need <= self.pool) {
            // A decoder may reclaim idle pages on its way to the next
            // stripe. Pick the slot only after that ticket has finished.
            // A preview can arrive while we wait. Yield it the queue and
            // retry after cancellation as for an already active preview.
            if (need != 0) {
                self.enter();
                if (self.warming != null) {
                    self.advance();
                    self.interruptPreview();
                    continue;
                }
            }
            const winner = choose(self.slots, ids).?;
            var s = winner;
            if (winner.preview) |tag| {
                if (std.mem.indexOfScalar(u32, ids, tag) == null) {
                    // Even a header-only match can win over an empty
                    // slot. Keep the early frame while space is free.
                    for (self.slots) |*idle| {
                        if (idle != winner and !idle.busy and idle.stream.state.resident() == 0) {
                            s = previousFrame(self.slots, ids, winner.stream.state.reusable(ids)) orelse idle;
                            break;
                        }
                    }
                    if (s == winner) s.preview = null;
                }
            }
            s.busy = true;
            s.reserved = need;
            self.reserved += need;
            self.active += 1;
            return s;
        }
        self.available.waitUncancelable(self.io, &self.mutex);
    }
}

/// Background work is opportunistic. Do not claim a busy slot, evict an
/// unrelated checkpoint or trim anyone's mapped stripes to make room.
/// Only already admitted decoders can coexist with a preview. Exclude
/// parsing, sparse trimming, prompt loans and decisions. Arrivals after
/// admission invalidate the preview at its next yield, before take().
pub fn tryPreview(self: *Self, length: usize, foreground: u64) !*Slot {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    if (self.reclaiming or self.warming != null or self.active != self.decoders or self.active != foreground or
        (self.active == 0 and self.issued != self.serving)) return error.PreviewBusy;
    if (self.active == self.slots.len) return error.PreviewBusy;
    var spare: ?*Slot = null;
    var committed: usize = 0;
    for (self.slots) |*s| {
        const state = &s.stream.state;
        // A running stream may grow to its full reservation between
        // preview turns. Idle physical pages also stay charged.
        if (self.pool != 0) committed += @max(s.reserved, state.mapped.load(.monotonic));
        if (s.busy or length > state.limit) continue;
        if (s.preview != null or (spare == null and state.resident() == 0)) spare = s;
    }
    const slot = spare orelse return error.PreviewNoSpace;
    const state = &slot.stream.state;
    if (self.pool != 0) {
        const have = state.mapped.load(.monotonic);
        const need = @max(have, c.stripes(length));
        if (committed - have + need > self.pool) return error.PreviewNoSpace;
        slot.reserved = need;
        state.reserved = need;
        self.reserved += need;
    }
    // A previously prepared frame may now be a live conversation.
    // Only the new background slot can be disposable after it finishes.
    for (self.slots) |*s| {
        if (s.busy) s.preview = null;
    }
    self.warming = slot;
    self.preview_arrival.reset();
    self.preview_interrupted = false;
    self.preview_due = 0;
    self.active += 1;
    slot.busy = true;
    return slot;
}

const Charge = struct {
    mapped: usize,
    checkpoint: usize,
    spill: bool = false,
    reserved: usize,
    last: u64,
};

/// The caller just reserved a slot. Only it can have more physical backing
/// than its reservation. Keep idle checkpoints whole, evict oldest first.
/// The returned lengths never grow a mapping. Growth happens on first write.
fn retained(charges: []const Charge, pool: usize) ![c.max_streams]usize {
    var keep = [_]usize{0} ** c.max_streams;
    var total: usize = 0;
    for (charges, 0..) |slot, i| {
        if (slot.checkpoint > slot.mapped) return error.InvalidKvCheckpoint;
        if (slot.reserved > 0) {
            keep[i] = @min(slot.reserved, slot.mapped);
            total += slot.reserved;
        } else {
            keep[i] = slot.checkpoint;
            total += slot.checkpoint;
        }
    }
    while (total > pool) {
        var victim: ?usize = null;
        for (charges, 0..) |slot, i| {
            if (slot.reserved != 0 or keep[i] == 0) continue;
            if (victim == null or slot.last < charges[victim.?].last) victim = i;
        }
        const i = victim orelse return error.KvReservationExceeded;
        total -= keep[i];
        keep[i] = 0;
    }
    // Undo data is expendable. Keep it in already mapped pages if this
    // does not cost any prompt checkpoint or active write.
    for (charges, 0..) |slot, i| {
        if (!slot.spill or slot.reserved != 0 or keep[i] == 0) continue;
        const extra = slot.mapped - keep[i];
        if (extra <= pool - total) {
            keep[i] = slot.mapped;
            total += extra;
        }
    }
    return keep;
}

/// Call under Context.admission. Wait without holding a GPU turn, so peers
/// can finish and return their reservations even when the pool is full.
/// With a sparse pool, leave() after covering the prompt and release()
/// after the reply. Dense requests never take a ticket here.
pub fn reserveTurn(self: *Self, ids: []const u32, cap: usize, client: ?std.posix.fd_t) !*Slot {
    if (self.pool == 0) return self.take(ids, 0, client);
    const need = c.stripes(try std.math.add(usize, ids.len, cap));
    if (ids.len == 0 or need > self.pool) return error.KvReservationExceeded;
    const slot = self.take(ids, need, client);
    slot.stream.state.reserved = c.stripes(ids.len);
    return slot;
}

fn reserve(self: *Self, ids: []const u32, cap: usize) !*Slot {
    const slot = try self.reserveTurn(ids, cap, null);
    if (self.pool != 0) self.leave();
    return slot;
}

const Plan = struct { keep: [c.max_streams]usize, through: usize };

/// Called on a GPU turn before prefill or a verifier crosses a stripe.
/// A racing release can only leave an idle slot temporarily overpaid.
/// Other owners must take a ticket before choosing a slot.
pub fn plan(self: *Self, owner: *Slot, through: usize, preferred: usize) !Plan {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    if (!owner.busy or through == 0 or through < owner.stream.state.reserved or through > owner.reserved)
        return error.KvReservationExceeded;
    var charges: [c.max_streams]Charge = undefined;
    var peers: usize = 0;
    var at: ?usize = null;
    for (self.slots, 0..) |*s, i| {
        const state = &s.stream.state;
        const g = state.sparse orelse return error.InvalidSparseLayout;
        if (g.poisoned) return error.MappingTimeout;
        const charge = if (s == owner) through else if (s.busy) state.reserved else 0;
        if (s.busy and (charge == 0 or charge > s.reserved or (s != owner and g.count > charge)))
            return error.KvReservationExceeded;
        // Only the owner and idle slots can be trimmed. A busy peer
        // may be cleaning up a disconnected preview outside this turn.
        const inspect = s == owner or !s.busy;
        const checkpoint = if (inspect) c.stripes(state.resident()) else 0;
        if (s == owner) at = i else peers += if (s.busy) charge else checkpoint;
        charges[i] = .{
            .mapped = g.count,
            .checkpoint = checkpoint,
            .spill = !s.busy and state.retry != null and state.retry.?.spill_at != null,
            .reserved = charge,
            .last = s.last,
        };
    }
    const covered = @max(through, @min(owner.reserved, preferred, self.pool -| peers));
    charges[at orelse return error.KvReservationExceeded].reserved = covered;
    const keep = try retained(charges[0..self.slots.len], self.pool);
    self.reclaiming = true;
    return .{ .keep = keep, .through = covered };
}

pub fn poolUsage(self: *Self) ?@import("metrics.zig").Live.Pool {
    if (self.pool == 0) return null;
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    var mapped: usize = 0;
    for (self.slots) |*s| mapped += s.stream.state.mapped.load(.monotonic);
    return .{ .capacity = self.pool * c.chunk, .reserved = self.reserved * c.chunk, .mapped = mapped * c.chunk };
}

pub fn activeStreams(self: *Self) u32 {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    return self.active - @as(u32, @intFromBool(self.warming != null));
}

pub fn beginDecode(self: *Self, slot: *Slot) gen.Driver {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    std.debug.assert(slot.busy and !slot.decoding);
    slot.decoding = true;
    self.decoders += 1;
    return .{ .context = self, .submit = submit };
}

pub fn release(self: *Self, slot: *Slot) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    std.debug.assert(slot.busy and slot.filling == null);
    self.active -= 1;
    self.reserved -= slot.reserved;
    slot.reserved = 0;
    self.stamp +%= 1;
    // Losing a speculative slot to an unrelated request is cheaper
    // than evicting a retained worker, including under sparse pressure.
    slot.last = if (slot.preview != null) 0 else self.stamp;
    slot.busy = false;
    if (slot.decoding) {
        slot.decoding = false;
        self.decoders -= 1;
        if (self.count > 0 and self.count >= self.decoders) self.ready.set(self.io);
    }
    if (self.warming == slot) {
        std.debug.assert(self.preview_start == null);
        self.waiting_chat = null;
        self.warming = null;
        self.available.broadcast(self.io);
    } else self.available.signal(self.io);
}

fn enter(self: *Self) void {
    const ticket = self.issued;
    self.issued +%= 1;
    while (self.serving != ticket) self.changed.waitUncancelable(self.io, &self.mutex);
}

// A foreground producer reaching the scheduler always wins, even if
// its request counter was already visible when the preview started.
fn interruptPreview(self: *Self) void {
    if (self.warming == null) return;
    if (!self.preview_interrupted) self.preview_arrival.set(self.io);
    self.preview_interrupted = true;
    self.changed.broadcast(self.io);
}

/// Finish just the current chunk for a matching question if it will
/// save more than the remaining forward plus one 64-row tile. The
/// published checkpoint will be checked again by normal slot admission.
pub fn finishFor(self: *Self, keys: []const u32, tag: usize, from: usize, layer: usize, shared: usize) ?std.posix.fd_t {
    std.debug.assert(keys.len > 1 and layer < c.layers);
    const end = @min(c.chunk, keys.len - 1);
    // Only the first chunk, with a save point and a real image in it.
    if (keys.len > 2 * c.chunk or tag >= end or from >= end or layer == 0 or keys[tag] < ImageRegistry.first_tag) return null;

    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    // The foreground count changes before parsing. Give that one client
    // a short chance to register its keys. No GPU ticket or mutex held.
    // Any arriving request wakes us, even if it cannot use this slot.
    if (self.warming != null and !self.preview_interrupted) {
        self.mutex.unlock(self.io);
        self.preview_arrival.waitTimeout(self.io, .{ .duration = .{ .clock = .awake, .raw = .fromNanoseconds(2 * std.time.ns_per_ms) } }) catch {};
        self.mutex.lockUncancelable(self.io);
    }
    const chat = self.waiting_chat orelse return null;
    if (chat.ids.len <= tag or keys[tag] != chat.ids[tag]) return null;
    const rows = State.commonDecisionRows(keys[0..end], chat.ids[0..@min(c.chunk, chat.ids.len - 1)]);
    if (rows <= tag or (end == c.chunk and rows < end)) return null;
    const best = if (choose(self.slots, chat.ids)) |other| other.stream.state.reusable(chat.ids) else 0;
    // Restoring a local first chunk consumed its checkpoint. Abandoning
    // it loses those rows. An imported header can still be borrowed.
    // Between groups of four layers we need extra turns to yield to
    // decoders. Require a saving even without counting the old header.
    const fallback = if (self.decoders != 0 and layer % 4 != 0) from else shared;
    const saved = rows -| @max(best, fallback);
    const cost = (end - from) * (c.layers - layer);
    if (saved * c.layers <= cost + 64 * c.layers) return null;
    return chat.socket;
}

/// A foreground producer can have been counted before the preview
/// started but only now reach the queue. Recheck between grouped stages.
pub fn checkPreview(self: *Self) !void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    if (self.preview_interrupted) return error.PreviewBusy;
}

/// Claim only an empty queue. A preview waiting for a gap never owns a
/// ticket. Check cancellation on every turn, including while throttled.
/// Leave about two units of time for decode per unit of background work.
/// A running kernel can finish, but a queued request always runs first.
pub fn beginPreview(self: *Self, job: Preview, socket: std.posix.fd_t) !void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    while (true) {
        if (self.preview_interrupted) return error.PreviewBusy;
        try job.check();
        if (!connected(socket)) return error.Canceled;
        std.debug.assert(self.warming != null);
        if (self.issued != self.serving) {
            self.preview_waiting = job.compact;
            self.changed.waitUncancelable(self.io, &self.mutex);
            self.preview_waiting = false;
            if (job.compact) self.preview_woke.set(self.io);
            continue;
        }
        const start = now();
        if (self.decoders == 0 or start >= self.preview_due) {
            self.issued +%= 1;
            self.preview_start = start;
            return;
        }
        // A decoder can be blocked writing its response. Don't wait for
        // its next submission and don't sleep while holding the mutex.
        const ns = @min(self.preview_due - start, 2 * std.time.ns_per_ms);
        self.mutex.unlock(self.io);
        defer self.mutex.lockUncancelable(self.io);
        try self.io.sleep(.fromNanoseconds(ns), .awake);
    }
}

/// A decoder crossing a stripe is already admitted. A preview has
/// budgeted for the whole grant and can continue after this fence.
pub fn beginGrowth(self: *Self) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    self.enter();
}

pub fn beginChunk(self: *Self) void {
    _ = self.beginPrompt();
}

/// Recheck after obtaining the ticket. A decoder can finish or start
/// while this prompt waits. Admission and standby also take tickets.
pub fn beginPrompt(self: *Self) bool {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    self.interruptPreview();
    self.enter();
    return self.decoders != 0;
}

/// Take a ticket at a chunk boundary. A producer that has already
/// advanced through some layers must never wait for another producer.
/// A follower gives back the GPU *before* waiting, then reacquires its
/// own ticket. Even a disconnect only causes a fresh checkpoint lookup.
pub fn joinPrompt(self: *Self, slot: *Slot, ids: []const u32, first: bool) bool {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    self.enter();
    std.debug.assert(slot.filling == null);
    const state = &slot.stream.state;
    var existing: ?usize = null;
    for (self.slots) |*other| {
        const pending = other.filling orelse continue;
        if (existing == null) existing = if (first) state.reusable(ids) else state.pos.length;
        if (!pending.helps(ids, existing.?, state.limit)) continue;
        const ticket = other.fill_ticket;
        self.advance();
        while (other.filling != null and other.fill_ticket == ticket)
            self.changed.waitUncancelable(self.io, &self.mutex);
        self.enter();
        break;
    }
    return self.decoders != 0;
}

/// Called on every exit from a prompt turn, including failed and
/// canceled ones. A new chunk in the same slot has a different ticket.
pub fn leavePrompt(self: *Self, slot: *Slot, pending: ?PendingPrefix) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    if (pending != null and slot.filling == null) slot.fill_ticket = self.serving;
    slot.filling = pending;
    self.advance();
}

pub fn tryStandby(self: *Self) bool {
    if (!self.mutex.tryLock()) return false;
    defer self.mutex.unlock(self.io);
    if (self.active != 0 or self.serving != self.issued) return false;
    self.issued +%= 1;
    return true;
}

pub fn leave(self: *Self) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    self.advance();
}

/// Finishing a decode round can take us past the preview deadline.
/// Count that extra time once, up to the duration of this turn. This
/// leaves at least one turn's worth of time between background operations
/// and two on average. A long idle period never authorizes a burst.
fn previewDeadline(previous: u64, start: u64, end: u64) u64 {
    const cost = end -| start;
    const credit = if (previous == 0) 0 else @min(cost, start -| previous);
    return end +| ((cost *| 2) -| credit);
}

fn advance(self: *Self) void {
    self.reclaiming = false;
    if (self.preview_start) |start| {
        const end = now();
        self.preview_due = previewDeadline(self.preview_due, start, end);
        self.preview_start = null;
    }
    self.serving +%= 1;
    self.changed.broadcast(self.io);
}

// Only the decoder that collects a batch may wait, and a preview
// can have only one waiter because preparation holds preview_lock.
// A decoder with no host gap can repeatedly take the next turn
// before the preview woken by advance() can reacquire the mutex.
// Allow one bounded wake-up only at an empty queue, after pacing.
// The preview still owns no ticket and must recheck cancellation.
fn yieldToPreview(self: *Self) void {
    if (!self.preview_waiting or self.preview_interrupted or self.issued != self.serving or now() < self.preview_due) return;
    self.preview_woke.reset();
    self.mutex.unlock(self.io);
    defer self.mutex.lockUncancelable(self.io);
    self.preview_woke.waitTimeout(self.io, .{ .duration = .{ .clock = .awake, .raw = .fromMicroseconds(300) } }) catch {};
}

fn submit(ptr: *anyopaque, step: gen.Step) anyerror!void {
    const self: *Self = @ptrCast(@alignCast(ptr));
    return self.submitWith(step, gen.batchWithPolicy);
}

fn submitWith(self: *Self, step: gen.Step, comptime run: fn ([]const gen.Step, gen.BatchPolicy) anyerror!void) !void {
    var item = Ticket{ .step = step };
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    std.debug.assert(self.count < c.max_streams);
    self.pending[self.count] = &item;
    self.count += 1;
    if (self.count >= self.decoders) self.ready.set(self.io);
    if (self.count != 1) {
        // Stay here even on a disconnect. The leader borrows this stack
        // frame and owns the stream's model state until the GPU finishes.
        while (!item.done) self.changed.waitUncancelable(self.io, &self.mutex);
    } else {
        self.yieldToPreview();
        self.enter();
        if (self.count < self.decoders) {
            // Peers may still be emitting a previous block. Bound the
            // rendezvous, and never wait for an absent or prefilling peer.
            self.mutex.unlock(self.io);
            self.ready.waitTimeout(self.io, .{ .duration = .{ .clock = .awake, .raw = .fromMicroseconds(300) } }) catch {};
            self.mutex.lockUncancelable(self.io);
        }
        const n = self.count;
        var group: [c.max_streams]*Ticket = undefined;
        var work: [c.max_streams]gen.Step = undefined;
        for (self.pending[0..n], 0..) |t, i| {
            group[i] = t;
            work[i] = t.step;
        }
        self.count = 0;
        self.ready.reset();
        self.mutex.unlock(self.io);
        const err: ?anyerror = if (run(work[0..n], self.policy)) |_| null else |e| e;
        self.mutex.lockUncancelable(self.io);
        for (group[0..n]) |t| {
            t.err = err;
            t.done = true;
        }
        self.advance();
    }
    if (item.err) |err| return err;
}

test "a first-tile Glimmer system header cannot monopolize empty chat slots" {
    const t = std.testing;
    var sessions: [4][4016]u32 = undefined;
    var slots: [4]Slot = @splat(.{ .stream = undefined });
    for (&slots, &sessions, 0..) |*s, *ids, i| {
        const state = &s.stream.state;
        state.checkpoint = 0;
        state.retry = .{};
        state.prefix = ids;
        @memset(ids, 29);
        ids[0] = format.bos;
        ids[145] = format.eot;
        ids[150] = @intCast(42 + i);
    }
    // This is the aligned reuse observed when a new user message differs
    // at row 150. Treat a complete retry as stronger than the header.
    for (&slots, &sessions, 0..) |*s, *ids, i| {
        if (i > 0) try t.expectEqual(128, slots[0].stream.state.reusable(ids));
        try t.expect(choose(&slots, ids) == s);
        s.stream.state.checkpoint = ids.len - 1;
        s.stream.state.retry = .{
            .previous_gap = 0,
            .terminal = .{ .pos = .{ .length = ids.len }, .best = 47 },
        };
        s.last = i + 1;
        try t.expect(choose(&slots, ids) == s);
    }
    for (&slots, &sessions) |*s, *ids| try t.expect(choose(&slots, ids) == s);
    // No spare slot. The equal header hits still use the least recent.
    var next = sessions[3];
    next[150] = 99;
    try t.expect(choose(&slots, &next) == &slots[0]);
    slots[2].stream.state.invalidate();
    slots[2].busy = true;
    try t.expect(choose(&slots, &next) == &slots[0]);
    slots[2].busy = false;
    try t.expect(choose(&slots, &next) == &slots[2]);
    next[150] = sessions[3][150];
    next[3521] = 18;
    try t.expect(choose(&slots, &next) == &slots[3]);
    // Once a reusable tile includes a user message it has real affinity.
    next[150] = 99;
    next[145] = 29;
    next[100] = format.eot;
    for (&sessions) |*ids| {
        ids[100] = format.eot;
        ids[145] = 29;
    }
    try t.expect(choose(&slots, &next) == &slots[0]);
}

test "a tile spanning the first user opening leaves matching chats intact" {
    const t = std.testing;
    var sent = [_]u32{29} ** 2026;
    sent[0] = format.bos;
    sent[145] = format.eot;
    sent[146] = format.start;
    sent[148] = format.message;
    var slots = [_]Slot{.{ .stream = undefined }} ** 2;
    for (&slots, 0..) |*slot, i| {
        const state = &slot.stream.state;
        state.checkpoint = if (i == 0) sent.len - 1 else 0;
        state.prefix = &sent;
        state.retry = .{};
    }
    // The first different worker name is row 163 in a 2,026-row log.
    var next = sent;
    next[163] = 30;
    try t.expectEqual(160, slots[0].stream.state.reusable(&next));
    try t.expect(choose(&slots, &next) == &slots[1]);
    next[163] = 29;
    next[201] = 30;
    try t.expect(choose(&slots, &next) == &slots[0]);
    // Even a short complete first question is more than the template.
    sent[155] = format.eot;
    next[155] = format.eot;
    next[163] = 30;
    try t.expect(choose(&slots, &next) == &slots[0]);
    // A follow-up extending the same conversation keeps that slot.
    const extended = sent ++ [_]u32{ 21, 8 };
    try t.expect(choose(&slots, &extended) == &slots[0]);
    try t.expect(sharedHeader(&.{ format.bos, format.eot }));
}

test "Glimmer scheduling finds the longest idle checkpoint, then the least recent idle slot" {
    var slots: [3]Slot = undefined;
    var prefix = [_]u32{11} ** 4097;
    for (&slots, 0..) |*slot, i| {
        slot.* = .{ .stream = undefined, .last = i + 10 };
        slot.stream.state.prefix = &prefix;
        slot.stream.state.retry = null;
        slot.stream.state.checkpoint = i * 2048;
    }
    var q = Self{ .io = std.testing.io, .slots = &slots, .stamp = 13 };
    try std.testing.expect(q.tryStandby());
    q.leave();
    const longest = q.acquire(&prefix);
    try std.testing.expect(longest == &slots[2] and !q.tryStandby());
    const next = q.acquire(&prefix);
    try std.testing.expect(next == &slots[1]);
    q.release(longest);
    const fresh = q.acquire(&.{99});
    try std.testing.expect(fresh == &slots[0]);
    q.release(next);
    q.release(fresh);
    try std.testing.expectEqual(0, q.activeStreams());
}

test "finishing a preview needs a compatible frame and must beat the best idle checkpoint" {
    const t = std.testing;
    var frame = [_]u32{17} ** 680;
    const tag = 141;
    frame[tag] = ImageRegistry.first_tag;
    var request = [_]u32{18} ** 708;
    @memcpy(request[0..652], frame[0..652]);
    var others: [1]Slot = @splat(.{ .stream = undefined });
    const peer = &others[0];
    peer.stream.state.prefix = &request;
    peer.stream.state.checkpoint = 0;
    peer.stream.state.retry = .{};
    var q = Self{ .io = t.io, .slots = &others };
    try t.expect(q.finishFor(&frame, tag, 128, 40, 0) == null);
    q.waiting_chat = .{ .ids = &request, .socket = 123 };
    try t.expectEqual(123, q.finishFor(&frame, tag, 128, 40, 0));
    try t.expect(q.finishFor(&frame, tag, 128, 0, 0) == null);
    try t.expect(q.finishFor(&frame, tag, 0, 4, 0) == null);
    try t.expect(q.finishFor(&frame, tag, 128, 4, 128) == null);
    q.decoders = 1;
    try t.expect(q.finishFor(&frame, tag, 128, 3, 0) == null);
    q.decoders = 0;
    peer.stream.state.checkpoint = 650;
    try t.expect(q.finishFor(&frame, tag, 128, 40, 0) == null);
    peer.stream.state.checkpoint = 0;
    for ([_]usize{ 5, tag }) |i| {
        request[i] ^= 1;
        try t.expect(q.finishFor(&frame, tag, 128, 51, 0) == null);
        request[i] ^= 1;
    }
    var long = [_]u32{19} ** 2700;
    @memcpy(long[0..652], frame[0..652]);
    q.waiting_chat.?.ids = &long;
    // Even with a matching image, short and long projections use different splits.
    try t.expect(q.finishFor(&frame, tag, 0, 51, 0) == null);
    long[tag] = 17;
    long[1650] = ImageRegistry.first_tag;
    var wide = long;
    wide[c.chunk] += 1;
    try t.expectEqual(123, q.finishFor(wide[0..2198], 1650, 1632, 28, 0));
    try t.expect(q.finishFor(wide[0..2198], 1650, 2048, 28, 0) == null);
    wide[c.chunk - 1] += 1;
    try t.expect(q.finishFor(wide[0..2198], 1650, 1632, 51, 0) == null);
}

test "abandoning the only copy of a restored header would make the question cold" {
    const t = std.testing;
    var warm = [_]u32{11} ** 2165;
    warm[1647] = ImageRegistry.first_tag;
    var prompt = [_]u32{17} ** 2635;
    @memcpy(prompt[0..2159], warm[0..2159]);
    var slots: [8]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*s| s.busy = true;
    var q = Self{ .io = t.io, .slots = &slots, .decoders = 7 };
    q.waiting_chat = .{ .ids = &prompt, .socket = 123 };
    // Restoring a partial first chunk consumes its checkpoint. If we
    // give up at layer four, the other slots cannot serve this header.
    try t.expectEqual(123, q.finishFor(&warm, 1647, 1632, 4, 0));
    try t.expect(q.finishFor(&warm, 1647, 1632, 4, 1632) == null);

    // An idle slot with the prior frame still has all 1,632 rows.
    var previous = prompt;
    previous[1647] += 1;
    slots[0].busy = false;
    slots[0].stream.state.retry = .{ .previous_gap = 0 };
    slots[0].stream.state.prefix = &previous;
    slots[0].stream.state.checkpoint = previous.len - 1;
    try t.expectEqual(1632, slots[0].stream.state.reusable(&prompt));
    try t.expect(q.finishFor(&warm, 1647, 1632, 4, 0) == null);
}

test "a question arriving just after a preview grant gets the normal handoff check" {
    const t = std.testing;
    const ImageCache = @import("glimmer_vision.zig");
    const Status = @import("status.zig");
    var cache: ImageCache = .{ .io = t.io, .a = t.allocator };
    var status: Status = .{ .settings = undefined, .started = 0 };
    var job = cache.preview(&status);
    job.transfer = true;
    var fds: [2]std.posix.fd_t = undefined;
    try t.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    defer _ = std.c.close(fds[0]);
    defer _ = std.c.close(fds[1]);
    var slots: [1]Slot = @splat(.{ .stream = undefined });
    const state = &slots[0].stream.state;
    state.limit = 4096;
    state.checkpoint = 0;
    state.retry = .{};
    var q = Self{ .io = t.io, .slots = &slots };
    const slot = try q.tryPreview(2165, 0);
    defer q.release(slot);
    try q.beginPreview(job, fds[1]);
    {
        defer q.leavePrompt(slot, null);
        try t.expect(!try job.yieldToQuestion(4));
        status.begin(false);
        try t.expect(try job.yieldToQuestion(4));
        try t.expectError(error.PreviewBusy, job.yieldToQuestion(0));
    }
    defer status.end();
    try t.expectError(error.PreviewBusy, q.beginPreview(job, fds[1]));
    try t.expectEqual(q.issued, q.serving);
    try t.expect(q.preview_start == null);
    status.begin(false);
    defer status.end();
    try t.expectError(error.PreviewBusy, job.yieldToQuestion(4));
}

test "a waiting chat lends its comparison keys only until preview release" {
    const t = std.testing;
    const ImageCache = @import("glimmer_vision.zig");
    const Status = @import("status.zig");
    var cache: ImageCache = .{ .io = t.io, .a = t.allocator };
    var status: Status = .{ .settings = undefined, .started = 0 };
    var slots: [1]Slot = @splat(.{ .stream = undefined });
    const state = &slots[0].stream.state;
    state.limit = 2 * c.chunk;
    state.mapped = .init(0);
    state.checkpoint = 0;
    state.retry = .{};
    var q = Self{ .io = t.io, .slots = &slots, .pool = 4 };
    var job = cache.preview(&status);
    job.transfer = true;
    const warm = try q.tryPreview(672, 0);
    var frame = [_]u32{19} ** 704;
    frame[143] = ImageRegistry.first_tag;
    const Client = struct {
        fn run(batch: *Self, keys: []const u32) void {
            const slot = batch.reserveTurn(keys, 64, 111) catch unreachable;
            batch.leave();
            batch.release(slot);
        }
    };
    status.begin(false);
    defer status.end();
    try t.expect(job.oneQuestion());
    const client = try std.Thread.spawn(.{}, Client.run, .{ &q, &frame });
    {
        defer client.join();
        defer q.release(warm);
        q.mutex.lockUncancelable(q.io);
        while (!q.preview_interrupted) q.changed.waitUncancelable(q.io, &q.mutex);
        q.mutex.unlock(q.io);
        try t.expect(q.preview_arrival.isSet());
        try t.expectEqual(111, q.finishFor(frame[0..672], 143, 128, 40, 0));
        status.begin(true);
        try t.expect(!job.oneQuestion());
        status.end();
        status.begin(false);
        try t.expect(!job.oneQuestion());
        status.end();
    }
    try t.expect(q.waiting_chat == null and q.warming == null and q.reserved == 0);
    const next = try q.tryPreview(672, 0);
    defer q.release(next);
    try t.expect(!q.preview_arrival.isSet());
    // A request rejected while parsing never enters take().
    try t.expect(q.finishFor(frame[0..672], 143, 128, 40, 0) == null);
    try t.expectEqual(q.issued, q.serving);
}

test "an interrupted frame exposes only its own completed prompt checkpoint" {
    const t = std.testing;
    const i = 1647;
    var keys = [_]u32{11} ** (c.chunk + 230);
    keys[i] = ImageRegistry.first_tag;
    @memset(keys[i + 1 ..][0..504], @import("../model/glimmer/image.zig").patch_id);
    var saved = keys;
    var slot: Slot = .{ .stream = undefined };
    const state = &slot.stream.state;
    state.prefix = &saved;
    state.retry = .{};
    state.checkpoint = 0;
    state.pos = .{ .length = 1632 };
    try t.expect(!slot.retainPreview(&keys, i));
    try t.expect(slot.preview == null);
    state.checkpoint = c.chunk;
    state.pos = .{ .length = c.chunk };
    // Later layers may already have touched the live rows, but the
    // next question can only restore the frozen, committed chunk.
    saved[c.chunk + 1] += 1;
    try t.expect(slot.retainPreview(&keys, i));
    try t.expectEqual(keys[i], slot.preview);
    try t.expectEqual(c.chunk, state.reusable(&keys));
    try t.expect(!slot.retainPreview(keys[0 .. c.chunk - 1], i));
    try t.expect(!slot.retainPreview(&keys, c.chunk));
    keys[i] += 2;
    try t.expect(!slot.retainPreview(&keys, i));
    try t.expectEqual(0, state.reusable(&keys));
}

test "image warm-up never displaces a worker and yields its slot on an unrelated miss" {
    const t = std.testing;
    const tag = 0x8000_0013;
    var ordinary = [_]u32{11} ** 2049;
    var preview = ordinary;
    preview[22] = tag;
    var slots: [8]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*slot| {
        const state = &slot.stream.state;
        state.retry = null;
        state.limit = 8192;
        state.prefix = &ordinary;
        state.checkpoint = 2048;
        slot.last = 1; // Previously served. Zero denotes unused or disposable.
    }
    var q = Self{ .io = t.io, .slots = &slots, .stamp = 1 };
    try t.expectError(error.PreviewNoSpace, q.tryPreview(2049, 0));
    slots[7].stream.state.checkpoint = 0;
    try t.expectError(error.PreviewNoSpace, q.tryPreview(8193, 0));
    try t.expect(q.tryStandby());
    try t.expectError(error.PreviewBusy, q.tryPreview(2049, 0));
    q.leave();
    const warm = try q.tryPreview(2049, 0);
    try t.expect(warm == &slots[7] and !q.tryStandby());
    try t.expectError(error.PreviewBusy, q.tryPreview(2049, 0));
    warm.preview = tag;
    warm.stream.state.prefix = &preview;
    warm.stream.state.checkpoint = 2048;
    q.release(warm);
    const original = q.acquire(&ordinary);
    try t.expect(original != warm);
    try t.expectError(error.PreviewBusy, q.tryPreview(2049, 0));
    q.release(original);
    const question = q.acquire(&preview);
    try t.expect(question == warm and question.preview == tag);
    q.release(question);
    const next = try q.tryPreview(2049, 0);
    try t.expect(next == warm);
    q.release(next);
    const unrelated = q.acquire(&.{99});
    try t.expect(unrelated == warm and unrelated.preview == null);
    q.release(unrelated);
    for (slots[0..7]) |s| try t.expectEqual(2048, s.stream.state.resident());
    try t.expectEqual(0, q.activeStreams());
    try t.expectError(error.PreviewNoSpace, q.tryPreview(2049, 0));
}

test "another compact frame uses an equally good image header without losing the prepared frame" {
    const t = std.testing;
    // 149 header tokens, then the per-image tag and 510 patches.
    var frame = [_]u32{17} ** 682;
    frame[149] = 0x8000_0001;
    @memset(frame[150..660], @import("../model/glimmer/image.zig").patch_id);
    var older = frame;
    older[149] += 1;
    var incoming = frame;
    incoming[149] += 2;
    var question = frame;
    question[667] += 1;
    var text = [_]u32{17} ** 682;
    text[149] = 11;

    var slots: [4]Slot = @splat(.{ .stream = undefined });
    for (&slots, 0..) |*s, i| {
        s.stream.state.retry = .{};
        s.stream.state.limit = 4096;
        s.stream.state.checkpoint = if (i == 3) 0 else frame.len - 1;
        s.last = i;
    }
    slots[0].preview = frame[149];
    slots[0].stream.state.prefix = &frame;
    slots[1].stream.state.prefix = &text;
    slots[2].stream.state.prefix = &older;
    var q = Self{ .io = t.io, .slots = &slots, .stamp = 10 };
    for (slots[0..3]) |*s| try t.expectEqual(128, s.stream.state.reusable(&incoming));
    const replacement = q.acquire(&incoming);
    try t.expect(replacement == &slots[2]);
    try t.expectEqual(128, replacement.stream.state.reusable(&incoming));
    // With the matching image checkpoint busy, keep the unrelated
    // text conversation and let the fourth slot handle a new screen.
    const spare = q.acquire(&incoming);
    try t.expect(spare == &slots[3]);
    const same = q.acquire(&question);
    try t.expect(same == &slots[0] and same.preview == frame[149]);
    try t.expectEqual(640, same.stream.state.reusable(&question));
    q.release(same);
    q.release(replacement);

    // No empty slot remains. The disposable preview still goes first.
    const full = q.acquire(&incoming);
    try t.expect(full == &slots[0] and full.preview == null);
    try t.expectEqual(128, full.stream.state.reusable(&incoming));
    q.release(full);
    q.release(spare);
    try t.expectEqual(0, q.activeStreams());
}

test "seven newly arriving text streams leave the prepared eighth slot for its matching question" {
    const t = std.testing;
    const tag = 0x8000_0021;
    var frame = [_]u32{13} ** 2860;
    // All prompts have the same 149-token header, then diverge.
    var chat = [_]u32{13} ** 214;
    frame[149] = tag;
    var slots: [8]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*s| {
        s.stream.state.checkpoint = 0;
        s.stream.state.retry = null;
        s.stream.state.limit = 8192;
    }
    var q = Self{ .io = t.io, .slots = &slots };
    const warm = try q.tryPreview(2845, 0);
    warm.preview = tag;
    warm.stream.state.prefix = &frame;
    warm.stream.state.checkpoint = 2844;
    warm.stream.state.retry = .{};
    q.release(warm);
    var workers: [7]*Slot = undefined;
    for (&workers) |*w| {
        chat[149] += 1;
        w.* = q.acquire(&chat);
        try t.expect(w.* != warm);
    }
    const answer = q.acquire(&frame);
    try t.expect(answer == warm and answer.preview == tag);
    try t.expectEqual(2816, answer.stream.state.reusable(&frame));
    q.release(answer);
    for (workers) |w| q.release(w);
}

test "image warm-up sparse admission respects every mapped stripe and releases its lease" {
    const t = std.testing;
    var slots: [2]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*slot| {
        const state = &slot.stream.state;
        state.retry = null;
        state.limit = 64 * c.chunk;
        state.mapped = .init(1);
        state.checkpoint = 0;
    }
    slots[0].stream.state.mapped = .init(10);
    slots[0].stream.state.checkpoint = 2 * c.chunk;
    var q = Self{ .io = t.io, .slots = &slots, .pool = 12 };
    try t.expectError(error.PreviewNoSpace, q.tryPreview(2 * c.chunk + 1, 0));
    const warm = try q.tryPreview(c.chunk + 1, 0);
    try t.expect(warm == &slots[1] and q.reserved == 2 and warm.stream.state.reserved == 2);
    q.release(warm);
    try t.expectEqual(0, q.reserved);
    try t.expectEqual(10, slots[0].stream.state.mapped.load(.monotonic));
    slots[1].stream.state.mapped = .init(2);
    const smaller = try q.tryPreview(c.chunk - 1, 0);
    try t.expectEqual(2, q.reserved);
    q.release(smaller);
}

test "preview pacing counts an overlong decode round only once and never banks idle time" {
    const expect = std.testing.expect;
    try std.testing.expectEqual(160, previewDeadline(0, 100, 120));
    try std.testing.expectEqual(220, previewDeadline(160, 167, 187));
    try std.testing.expectEqual(1040, previewDeadline(220, 1000, 1020));
    try std.testing.expectEqual(1100, previewDeadline(1040, 1040, 1060));
    // If there is always a peer, the deadline after n turns must allow
    // at least twice their cumulative runtime outside the background.
    const origin = 100;
    var due: u64 = 0;
    var total: u64 = 0;
    for (1..512) |i| {
        const start = if (due == 0) origin else due + i * 37 % 41;
        const cost = 1 + i * 17 % 53;
        total += cost;
        const end = start + cost;
        due = previewDeadline(due, start, end);
        try expect(due >= end + cost);
        try expect(due >= origin + total * 3);
    }
    try std.testing.expectEqual(std.math.maxInt(u64), previewDeadline(1, 2, std.math.maxInt(u64)));
}

test "a preview adds to seven full stream reservations without touching any active state" {
    const t = std.testing;
    var slots: [8]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*slot| {
        const state = &slot.stream.state;
        state.mapped = .init(1);
        state.limit = 8 * c.chunk;
        state.retry = null;
        state.checkpoint = 0;
    }
    var q = Self{ .io = t.io, .slots = &slots, .pool = 15 };
    var workers: [7]*Slot = undefined;
    for (&workers, 0..) |*worker, i| {
        worker.* = try q.reserve(&.{17}, 2 * c.chunk - 1);
        try t.expectError(error.PreviewBusy, q.tryPreview(c.chunk, i + 1));
        _ = q.beginDecode(worker.*);
    }
    try t.expectEqual(14, q.reserved);
    try t.expectError(error.PreviewBusy, q.tryPreview(2800, 8)); // admission or decision
    try t.expectError(error.PreviewNoSpace, q.tryPreview(2800, 7)); // mapped fits, future growth does not
    try t.expectEqual(14, q.reserved);
    q.pool += 1;
    const warm = try q.tryPreview(2800, 7);
    try t.expect(warm == &slots[7] and q.warming == warm);
    try t.expectEqual(7, q.activeStreams());
    try t.expectEqual(16, q.poolUsage().?.reserved / c.chunk);
    for (workers) |w| {
        try t.expectEqual(2, w.reserved); // Includes the full reply.
        try t.expectEqual(1, w.stream.state.reserved); // Only the prompt is covered.
        try t.expect(w.busy and w.decoding);
        try t.expectEqual(1, w.stream.state.mapped.load(.monotonic));
    }
    q.beginGrowth();
    q.leave();
    try q.checkPreview();
    // A chat can leave before the preview. Its release must neither
    // wake a new owner into the lease nor clear another slot's charge.
    q.release(workers[0]);
    try t.expectEqual(14, q.reserved);
    try t.expectEqual(6, q.activeStreams());
    try t.expect(q.warming == warm);
    try t.expectError(error.PreviewBusy, q.tryPreview(2800, 6));
    q.release(warm);
    try t.expect(q.warming == null);
    try t.expectEqual(12, q.reserved);
    for (workers[1..]) |worker| q.release(worker);
    try t.expectEqual(0, q.reserved);
    try t.expectEqual(0, q.active);
}

test "a preview cannot borrow a saved worker or any of eight decoding slots" {
    const t = std.testing;
    var slots: [8]Slot = @splat(.{ .stream = undefined });
    var ids = [_]u32{42} ** (c.chunk + 1);
    for (&slots) |*s| {
        s.stream.state.limit = 2 * c.chunk;
        s.stream.state.checkpoint = c.chunk;
        s.stream.state.retry = null;
        s.stream.state.prefix = &ids;
    }
    var q = Self{ .io = t.io, .slots = &slots };
    var workers: [8]*Slot = undefined;
    for (&workers, 0..) |*w, i| {
        try t.expectError(error.PreviewNoSpace, q.tryPreview(c.chunk, i));
        w.* = q.acquire(&ids);
        _ = q.beginDecode(w.*);
    }
    try t.expectError(error.PreviewBusy, q.tryPreview(2000, 8));
    for (workers) |w| {
        q.release(w);
        try t.expectEqual(c.chunk, w.stream.state.resident());
    }
}

test "a decode group yields once only to a due compact preview on an empty queue" {
    const t = std.testing;
    const Fake = struct {
        fn decode(items: []const gen.Step, _: gen.BatchPolicy) !void {
            try t.expectEqual(1, items.len);
        }
    };
    var q = Self{ .io = t.io, .slots = &.{}, .decoders = 1 };
    // A stale wake from the previous turn must survive all of these
    // skips, but cannot satisfy the next eligible wait.
    q.preview_woke.set(q.io);
    {
        q.mutex.lockUncancelable(q.io);
        defer q.mutex.unlock(q.io);
        q.yieldToPreview();
        try t.expect(q.preview_woke.isSet());
        q.preview_waiting = true;
        q.preview_interrupted = true;
        q.yieldToPreview();
        try t.expect(q.preview_woke.isSet());
        q.preview_interrupted = false;
        q.issued = 1;
        q.yieldToPreview();
        try t.expect(q.preview_woke.isSet());
        q.serving = 1;
        q.preview_due = std.math.maxInt(u64);
        q.yieldToPreview();
        try t.expect(q.preview_woke.isSet());
        q.preview_due = 0;
    }
    // An unscheduled waiter cannot stall decode indefinitely.
    try q.submitWith(.{ .seq = undefined, .wanted = 1 }, Fake.decode);
    try t.expect(!q.preview_woke.isSet());
    try t.expectEqual(2, q.issued);
    try t.expectEqual(q.issued, q.serving);
    try t.expectEqual(0, q.count);
}

test "foreground arrivals supersede waiting previews even if the active count stays constant" {
    const t = std.testing;
    const ImageCache = @import("glimmer_vision.zig");
    const Status = @import("status.zig");
    var cache: ImageCache = .{ .io = t.io, .a = t.allocator };
    var status: Status = .{ .settings = undefined, .started = 0 };
    var slots: [2]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*s| {
        s.stream.state.limit = 2 * c.chunk;
        s.stream.state.checkpoint = 0;
        s.stream.state.retry = null;
    }
    var q = Self{ .io = t.io, .slots = &slots };
    var pair: [2]std.posix.fd_t = undefined;
    try t.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &pair));
    defer _ = std.c.close(pair[0]);
    defer _ = std.c.close(pair[1]);

    status.begin(false);
    const worker = q.acquire(&.{7});
    _ = q.beginDecode(worker);
    q.beginChunk();
    var job = cache.preview(&status);
    job.compact = true;
    const warm = try q.tryPreview(680, 1);
    const Waiting = struct {
        batch: *Self,
        job: Preview,
        socket: std.posix.fd_t,
        rejected: bool = false,
        fn run(self: *@This()) void {
            self.batch.beginPreview(self.job, self.socket) catch |err| {
                self.rejected = err == error.PreviewBusy;
                return;
            };
            self.batch.leave();
        }
    };
    var waiter = Waiting{ .batch = &q, .job = job, .socket = pair[0] };
    const thread = try std.Thread.spawn(.{}, Waiting.run, .{&waiter});
    // Hold the ticket until the preview is actually asleep. Starting
    // its thread alone does not exercise the wake and recheck.
    const deadline = now() + 5 * std.time.ns_per_s;
    var waiting = false;
    while (!waiting and now() < deadline) {
        q.mutex.lockUncancelable(t.io);
        waiting = q.preview_waiting;
        q.mutex.unlock(t.io);
        if (!waiting) std.Thread.yield() catch {};
    }
    status.end();
    status.begin(true);
    q.leave();
    thread.join();
    try t.expect(waiting and waiter.rejected);
    try t.expect(!q.preview_waiting and q.preview_woke.isSet());
    try t.expectEqual(1, q.issued);
    try t.expectEqual(q.serving, q.issued);
    q.release(warm);
    q.release(worker);
    status.end();

    status.begin(false);
    const next = q.acquire(&.{8});
    _ = q.beginDecode(next);
    const second = cache.preview(&status);
    const spare = try q.tryPreview(2800, 1);
    try q.beginPreview(second, pair[1]);
    q.leave();
    q.release(next);
    status.end();
    try second.check(); // Completion alone is not a new request.
    try q.beginPreview(second, pair[1]);
    q.leavePrompt(spare, null);
    status.begin(false);
    try t.expectError(error.PreviewBusy, q.beginPreview(second, pair[1]));
    q.release(spare);
    status.end();

    // Even an arrival already counted by Status must preempt if it
    // takes a foreground ticket while the preview is running.
    const idle = cache.preview(&status);
    const last = try q.tryPreview(2800, 0);
    q.beginChunk();
    q.leave();
    try idle.check();
    try t.expectError(error.PreviewBusy, q.beginPreview(idle, pair[1]));
    q.release(last);
    try t.expect(q.tryStandby());
    q.leave();
    try t.expectEqual(q.serving, q.issued);
}

test "a foreground chat waiting on a preview preempts it without taking a retained checkpoint" {
    const t = std.testing;
    var slots: [3]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*s| {
        s.stream.state.limit = 2 * c.chunk;
        s.stream.state.retry = null;
        s.stream.state.checkpoint = 0;
    }
    var q = Self{ .io = t.io, .slots = &slots, .stamp = 7 };
    const next = struct {
        fn run(batch: *Self, result: **Slot) void {
            result.* = batch.acquire(&.{9});
        }
    };
    const worker = q.acquire(&.{7});
    worker.preview = 0x8000_0001;
    _ = q.beginDecode(worker);
    var prior_ids = [_]u32{5} ** c.chunk;
    slots[1].stream.state.prefix = &prior_ids;
    slots[1].stream.state.checkpoint = c.chunk;
    slots[1].last = 1;
    const frame = try q.tryPreview(2800, 1);
    try t.expect(frame == &slots[2]);
    try t.expect(worker.preview == null);
    frame.preview = 0x8000_0002;
    try q.checkPreview();

    var owner: *Slot = undefined;
    const chat = try std.Thread.spawn(.{}, next.run, .{ &q, &owner });
    q.mutex.lockUncancelable(t.io);
    while (!q.preview_interrupted) q.changed.waitUncancelable(t.io, &q.mutex);
    q.mutex.unlock(t.io);
    try t.expectError(error.PreviewBusy, q.checkPreview());
    q.release(frame);
    chat.join();
    try t.expect(owner == frame and owner.preview == null);
    try t.expectEqual(c.chunk, slots[1].stream.state.checkpoint);
    try t.expectEqual(1, slots[1].last);
    try t.expectEqual(2, q.activeStreams());
    q.release(worker);
    q.release(owner);
    try t.expectEqual(0, q.activeStreams());
}

test "prefill only yields for peers that have entered decoding" {
    var slots: [2]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*s| {
        s.stream.state.retry = null;
        s.stream.state.checkpoint = 0;
    }
    var q = Self{ .io = std.testing.io, .slots = &slots };
    const prompt = q.acquire(&.{1});
    defer q.release(prompt);
    const peer = q.acquire(&.{2});
    try std.testing.expect(!q.beginPrompt());
    q.leave();
    _ = q.beginDecode(peer);
    try std.testing.expect(q.beginPrompt());
    q.leave();
    q.release(peer);
    try std.testing.expect(!q.beginPrompt());
    q.leave();
    try std.testing.expectEqual(q.issued, q.serving);
}

test "Glimmer join wakes every peer on failure and can immediately submit another batch" {
    const Worker = struct {
        q: *Self,
        which: usize,
        result: ?anyerror = null,

        fn check(steps: []const gen.Step, policy: gen.BatchPolicy) !void {
            try std.testing.expectEqual(gen.BatchPolicy.combined, policy);
            if (steps.len != c.max_streams) return error.WrongBatch;
            var seen = [_]bool{false} ** c.max_streams;
            for (steps) |s| {
                if (seen[s.wanted]) return error.Duplicate;
                seen[s.wanted] = true;
            }
            return error.ExampleFailure;
        }
        fn start(self: *@This()) void {
            self.q.submitWith(.{ .seq = undefined, .wanted = self.which }, check) catch |e| {
                self.result = e;
            };
        }
        fn single(steps: []const gen.Step, policy: gen.BatchPolicy) !void {
            try std.testing.expectEqual(gen.BatchPolicy.combined, policy);
            try std.testing.expectEqual(1, steps.len);
        }
    };
    var q = Self{ .io = std.testing.io, .slots = &.{}, .decoders = c.max_streams, .policy = .combined };
    var threads: [c.max_streams]std.Thread = undefined;
    var workers: [c.max_streams]Worker = undefined;
    q.beginChunk();
    var started: usize = 0;
    {
        defer {
            q.leave();
            for (threads[0..started]) |t| t.join();
        }
        for (&threads, &workers, 0..) |*t, *w, i| {
            w.* = .{ .q = &q, .which = i };
            t.* = try std.Thread.spawn(.{}, Worker.start, .{w});
            started += 1;
        }
        try q.ready.waitTimeout(q.io, .{ .duration = .{ .clock = .awake, .raw = .fromSeconds(5) } });
    }
    for (workers) |w| try std.testing.expectEqual(error.ExampleFailure, w.result.?);
    q.decoders = 1;
    try q.submitWith(.{ .seq = undefined, .wanted = 1 }, Worker.single);
    try std.testing.expect(q.tryStandby());
    q.leave();
}

test "Glimmer tail checkpoint two-worker affinity uses common IDs and excludes live state" {
    var a = [_]u32{32} ** 6600;
    var b = a;
    b[4096 + 79] = 874;
    var slots: [2]Slot = undefined;
    for (&slots, 0..) |*s, i| {
        s.* = .{ .stream = undefined, .last = i + 1 };
        s.stream.state.retry = null;
        s.stream.state.checkpoint = 4096 + 1554;
        s.stream.state.prefix = if (i == 0) &a else &b;
    }
    var q = Self{ .io = std.testing.io, .slots = &slots, .stamp = 2 };
    const one = q.acquire(&b);
    try std.testing.expect(one == &slots[1]);
    try std.testing.expectEqual(4096 + 1536, one.stream.state.reusable(&b));
    try std.testing.expectEqual(4096 + 64, slots[0].stream.state.reusable(&b));
    try std.testing.expect(choose(&slots, &b) == &slots[0]);
    const two = q.acquire(&a);
    try std.testing.expect(two == &slots[0] and choose(&slots, &b) == null);
    try std.testing.expectEqual(2, q.activeStreams());
    q.release(two);
    try std.testing.expect(choose(&slots, &b) == &slots[0]);
    q.release(one);
    try std.testing.expectEqual(0, q.activeStreams());
    // A short request crosses the split. Both slots expose only the
    // common 4096 and the least recent idle one wins.
    try std.testing.expect(choose(&slots, b[0..5050]) == &slots[0]);
    // A forked conversation diverges within both saved prefixes.
    var changed = b;
    changed[4096 + 700] += 1;
    try std.testing.expect(choose(&slots, &changed) == &slots[1]);
    try std.testing.expectEqual(4096 + 640, slots[1].stream.state.reusable(&changed));
    changed[1024] += 1;
    try std.testing.expect(choose(&slots, &changed) == &slots[0]);
    try std.testing.expectEqual(0, slots[0].stream.state.reusable(&changed));
    try std.testing.expectEqual(0, slots[1].stream.state.reusable(&changed));
}

test "Glimmer image keys isolate slot affinity, checkpoints, in-flight joins and terminal loans" {
    const image = @import("../model/glimmer/image.zig");
    const t = std.testing;
    var cache: image.Registry = .{};
    var starts: [1]usize = undefined;
    var ids = [_]u32{26} ** 4100;
    // This image crosses a checkpoint. Both screenshots have identical
    // model input IDs and dimensions. Only their content hashes differ.
    ids[1] = image.start_id;
    @memset(ids[2..2050], image.patch_id);
    ids[2050] = image.end_id;
    var im: image.Image = .{ .bytes = "", .kind = .png, .key = .{
        .digest = @splat(13),
        .grid = .{ .width = 1792, .height = 896, .cols = 64, .rows = 32 },
    } };
    var a = ids;
    var b = ids;
    var retry = ids;
    try cache.bind(&a, &.{im}, &starts);
    im.key.digest[31] += 1;
    try cache.bind(&b, &.{im}, &starts);
    im.key.digest[31] -= 1;
    try cache.bind(&retry, &.{im}, &starts);
    var slots: [2]Slot = undefined;
    for (&slots, 0..) |*slot, i| {
        slot.* = .{ .stream = undefined, .last = i };
        const state = &slot.stream.state;
        state.prefix = if (i == 0) &a else &b;
        state.limit = ids.len;
        state.pos = .{};
        state.retry = .{};
        state.checkpoint = c.chunk;
    }
    const first = &slots[0].stream.state;
    const other = &slots[1].stream.state;
    try t.expectEqual(c.chunk, first.reusable(&retry));
    try t.expectEqual(0, first.reusable(&b));
    const pending = first.pendingPrefix(&a).?;
    try t.expect(pending.helps(&retry, 0, first.limit));
    try t.expect(!pending.helps(&b, 0, first.limit));
    first.retry.?.terminal = .{ .pos = .{ .length = ids.len }, .best = 29 };
    try t.expectEqual(ids.len, first.reusable(&retry));
    try t.expectEqual(0, first.reusable(&b));
    try t.expect(choose(&slots, &retry).? == &slots[0]);
    try t.expect(choose(&slots, &b).? == &slots[1]);
    other.checkpoint = 0;
    const peers = [_]*const State{first};
    try t.expect(other.bestPeer(&retry, true, &peers).?.terminal);
    try t.expectEqual(null, other.bestPeer(&b, true, &peers));
    try t.expectEqual(null, other.bestPeer(&ids, true, &peers));
}

test "an early 1080p frame restores the aligned image tail, never its answer logits" {
    const t = std.testing;
    const image = @import("../model/glimmer/image.zig");
    // scripts/check-glimmer-inputs renders these dimensions against the
    // pinned template. The low-effort question arrives after the image.
    var preview = [_]u32{17} ** 2845;
    preview[149] = 0x8000_0016;
    @memset(preview[150..2841], image.patch_id);
    preview[2841] = image.end_id;
    var question = [_]u32{23} ** 2860;
    @memcpy(question[0..2842], preview[0..2842]);
    var slot = Slot{ .stream = undefined };
    const state = &slot.stream.state;
    state.prefix = &preview;
    state.checkpoint = preview.len - 1;
    state.retry = .{};
    state.retry.?.terminal = .{ .pos = .{ .length = preview.len }, .best = 42 };
    try t.expectEqual(preview.len, state.reusable(&preview));
    try t.expectEqual(2816, state.reusable(&question));
    question[149] += 1;
    try t.expectEqual(0, state.reusable(&question));
}

test "Glimmer scheduling prefers a full retry to an older matching prefill window" {
    var ids = [_]u32{93} ** 3900;
    var slots: [2]Slot = undefined;
    for (&slots, 0..) |*slot, i| {
        slot.* = .{ .stream = undefined, .last = i };
        slot.stream.state.checkpoint = ids.len - 1;
        slot.stream.state.prefix = &ids;
        slot.stream.state.retry = .{};
    }
    slots[1].stream.state.retry.?.terminal = .{ .pos = .{ .length = ids.len }, .best = 27 };
    try std.testing.expect(choose(&slots, &ids).? == &slots[1]);
    slots[1].busy = true;
    try std.testing.expect(choose(&slots, &ids).? == &slots[0]);
    slots[1].busy = false;
    try std.testing.expect(choose(&slots, ids[0 .. ids.len - 1]).? == &slots[0]);
}

test "pooled KV trims work past the checkpoint then evicts only whole idle windows" {
    var slots = [_]Charge{
        .{ .mapped = 27, .checkpoint = 26, .reserved = 42, .last = 2 },
        .{ .mapped = 45, .checkpoint = 44, .reserved = 0, .last = 3 },
        .{ .mapped = 18, .checkpoint = 16, .reserved = 0, .last = 4 },
        .{ .mapped = 7, .checkpoint = 5, .reserved = 2, .last = 1 },
    };
    var plan_all = try retained(&slots, 104);
    try std.testing.expectEqualSlices(usize, &.{ 27, 44, 16, 2 }, plan_all[0..4]);
    plan_all = try retained(&slots, 60);
    try std.testing.expectEqualSlices(usize, &.{ 27, 0, 16, 2 }, plan_all[0..4]);
    plan_all = try retained(&slots, 59);
    try std.testing.expectEqualSlices(usize, &.{ 27, 0, 0, 2 }, plan_all[0..4]);
    try std.testing.expectError(error.KvReservationExceeded, retained(&slots, 43));
    slots[2].checkpoint = 19;
    try std.testing.expectError(error.InvalidKvCheckpoint, retained(&slots, 200));
}

test "pooled reclaim keeps a spare edit window only after all prompt windows fit" {
    const slots = [_]Charge{
        .{ .mapped = 5, .checkpoint = 5, .reserved = 5, .last = 3 },
        .{ .mapped = 13, .checkpoint = 4, .reserved = 0, .last = 2, .spill = true },
        .{ .mapped = 4, .checkpoint = 4, .reserved = 0, .last = 1 },
    };
    const spacious = try retained(&slots, 22);
    try std.testing.expectEqualSlices(usize, &.{ 5, 13, 4 }, spacious[0..3]);
    const snug = try retained(&slots, 13);
    try std.testing.expectEqualSlices(usize, &.{ 5, 4, 4 }, snug[0..3]);
    const full = try retained(&slots, 12);
    try std.testing.expectEqualSlices(usize, &.{ 5, 4, 0 }, full[0..3]);
}

test "four 80K sessions keep all eight returns in a 320K pool despite 32K output grants" {
    const t = std.testing;
    var slots: [4]Slot = @splat(.{ .stream = undefined });
    const prefixes = try t.allocator.create([4][40 * c.chunk]u32);
    defer t.allocator.destroy(prefixes);
    for (&slots, prefixes, 0..) |*s, *ids, i| {
        @memset(ids, @intCast(i + 1));
        const state = &s.stream.state;
        state.sparse = .{ .handle = undefined, .device = undefined, .stripe_bytes = 0, .limit = 136, .count = 40 };
        state.checkpoint = ids.len - 1;
        state.prefix = ids;
        state.limit = 136 * c.chunk;
        state.features = @as(@import("../runtime/metal.zig").Buffer, undefined);
        state.retry = .{ .terminal = .{ .pos = .{ .length = ids.len }, .best = 51 } };
        s.last = i + 1;
    }
    var q = Self{ .io = t.io, .slots = &slots, .pool = 160, .stamp = 4 };
    for (0..8) |i| {
        const ids = &prefixes[i % 4];
        const slot = try q.reserveTurn(ids, 16 * c.chunk, null);
        defer q.release(slot);
        defer q.leave();
        const state = &slot.stream.state;
        try t.expectEqual(ids.len, state.reusable(ids));
        try t.expectEqual(56, q.reserved);
        const keep = try q.plan(slot, state.reserved, state.prefillStripes(ids.len));
        try t.expectEqual(40, keep.through);
        try t.expectEqualSlices(usize, &.{ 40, 40, 40, 40 }, keep.keep[0..4]);
    }
    try t.expectEqual(q.serving, q.issued);
    try t.expectEqual(0, q.reserved);
    try t.expect(!q.reclaiming);
}

test "pooled replies can grow to both caps while borrowing only idle stripes" {
    // A and B have room for 32K output each. Their next writes still
    // fit alongside C and D, even though their full grants would not.
    var slots: [4]Slot = @splat(.{ .stream = undefined });
    for (&slots, [_]usize{ 40, 30, 29, 35 }, 0..) |*slot, count, i| {
        slot.busy = i < 2;
        slot.reserved = if (slot.busy) count + 16 else 0;
        slot.last = i;
        const st = &slot.stream.state;
        st.sparse = .{ .handle = undefined, .device = undefined, .stripe_bytes = 0, .limit = 136, .count = count };
        st.reserved = count;
        st.retry = null;
        st.checkpoint = count * c.chunk;
    }
    var q = Self{ .io = std.testing.io, .slots = &slots, .pool = 136, .active = 2, .reserved = 102 };
    const a = &slots[0];
    const b = &slots[1];
    const first = try q.plan(a, 42, 56);
    try std.testing.expectEqual(42, first.through);
    try std.testing.expect(q.reclaiming);
    try std.testing.expectError(error.PreviewBusy, q.tryPreview(1, 2));
    try std.testing.expectEqualSlices(usize, &.{ 40, 30, 29, 35 }, first.keep[0..4]);
    // A now owns its next two stripes, even before the first write.
    a.stream.state.reserved = 42;
    const second = try q.plan(b, 31, 31);
    try std.testing.expectEqualSlices(usize, &.{ 40, 30, 0, 35 }, second.keep[0..4]);
    slots[2].stream.state.invalidate();
    slots[2].stream.state.sparse.?.count = 0;
    a.stream.state.sparse.?.count = 42;
    b.stream.state.reserved = 46;
    b.stream.state.sparse.?.count = 46;
    const last = try q.plan(a, 56, 56);
    try std.testing.expectEqualSlices(usize, &.{ 42, 46, 0, 0 }, last.keep[0..4]);
    try std.testing.expectEqual(102, q.reserved);
    try std.testing.expectError(error.KvReservationExceeded, q.plan(a, 57, 57));
    try std.testing.expectError(error.KvReservationExceeded, q.plan(a, 41, 41));
    try std.testing.expectError(error.KvReservationExceeded, q.plan(&slots[3], 35, 35));
    b.stream.state.sparse.?.poisoned = true;
    try std.testing.expectError(error.MappingTimeout, q.plan(a, 56, 56));
    try std.testing.expectEqual(42, a.stream.state.reserved);
}

test "a new pooled request chooses a slot after a pending reclaim" {
    const Waiter = struct {
        q: *Self,
        ids: []const u32,
        result: ?*Slot = null,
        fn run(self: *@This()) void {
            self.result = self.q.reserveTurn(self.ids, 1, null) catch return;
            self.q.leave();
        }
    };
    var ids = [_]u32{1} ** (c.chunk + 1);
    var slots: [2]Slot = @splat(.{ .stream = undefined });
    for (&slots) |*slot| {
        slot.stream.state.retry = null;
        slot.stream.state.checkpoint = 0;
    }
    slots[1].last = 1;
    slots[1].stream.state.prefix = &ids;
    slots[1].stream.state.checkpoint = c.chunk;
    var q = Self{ .io = std.testing.io, .slots = &slots, .pool = 4 };
    try std.testing.expect(choose(&slots, &ids) == &slots[1]);
    q.beginChunk();
    var waiter = Waiter{ .q = &q, .ids = &ids };
    const thread = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
    {
        defer thread.join();
        defer q.leave();
        while (true) {
            q.mutex.lockUncancelable(q.io);
            const queued = q.issued == 2;
            q.mutex.unlock(q.io);
            if (queued) break;
            std.Thread.yield() catch {};
        }
        try std.testing.expectEqual(0, q.activeStreams());
        slots[1].stream.state.invalidate();
    }
    const slot = waiter.result orelse return error.MissingReservation;
    defer q.release(slot);
    try std.testing.expect(slot == &slots[0]);
    try std.testing.expectEqual(q.issued, q.serving);
}

test "pooled KV reservations count output room and return it on release" {
    var slots = [_]Slot{.{ .stream = undefined }} ** 2;
    for (&slots) |*slot| {
        slot.stream.state.retry = null;
        slot.stream.state.checkpoint = 0;
    }
    var q = Self{ .io = std.testing.io, .slots = &slots, .pool = 3 };
    const first = try q.reserve(&.{ 1, 2 }, 2047);
    const second = try q.reserve(&.{1}, 2047);
    try std.testing.expectEqual(3, q.reserved);
    try std.testing.expectEqual(2, first.reserved);
    try std.testing.expectEqual(1, first.stream.state.reserved);
    try std.testing.expectEqual(1, second.stream.state.reserved);
    try std.testing.expectError(error.KvReservationExceeded, q.reserve(&.{1}, 6144));
    q.release(first);
    try std.testing.expectEqual(1, q.reserved);
    q.release(second);
    try std.testing.expectEqual(0, q.reserved);
}

test "KV pressure does not block existing decoders from finishing" {
    const Waiter = struct {
        scheduler: *Self,
        entered: Io.Event = .unset,
        result: ?*Slot = null,
        fn run(self: *@This()) void {
            self.entered.set(self.scheduler.io);
            self.result = self.scheduler.reserve(&.{42}, 6143) catch return;
        }
    };
    var slots = [_]Slot{.{ .stream = undefined }} ** 2;
    for (&slots) |*slot| {
        slot.stream.state.retry = null;
        slot.stream.state.checkpoint = 0;
    }
    var q = Self{ .io = std.testing.io, .slots = &slots, .pool = 3 };
    const first = try q.reserve(&.{1}, 2047);
    var waiter = Waiter{ .scheduler = &q };
    const thread = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
    {
        defer thread.join();
        defer q.release(first);
        waiter.entered.waitUncancelable(q.io);
        q.beginChunk();
        defer q.leave();
        try std.testing.expectEqual(1, q.activeStreams());
    }
    const second = waiter.result orelse return error.MissingReservation;
    try std.testing.expectEqual(3, q.reserved);
    q.release(second);
    try std.testing.expectEqual(0, q.reserved);
}

test "mixed KV grants preserve active stripes and never exceed the pool" {
    var prng = std.Random.DefaultPrng.init(0x474c494d);
    const rand = prng.random();
    var slots: [c.max_streams]Charge = undefined;
    for (0..8192) |trial| {
        const n = 1 + trial % c.max_streams;
        const capacity = rand.intRangeAtMost(usize, 1, 136 * n);
        var remaining = capacity;
        const owner = rand.uintLessThan(usize, n);
        for (slots[0..n], 0..) |*slot, i| {
            const active = i == owner or (remaining > 1 and rand.boolean());
            const need = if (active) rand.intRangeAtMost(usize, 1, @min(136, remaining - @intFromBool(owner > i))) else 0;
            remaining -= need;
            const have = rand.intRangeAtMost(usize, 0, if (active and i != owner) need else 136);
            slot.* = .{ .mapped = have, .checkpoint = rand.intRangeAtMost(usize, 0, have), .reserved = need, .last = i };
        }
        const keep = try retained(slots[0..n], capacity);
        var use: usize = 0;
        var retained_peer = false;
        for (slots[0..n], keep[0..n]) |slot, k| {
            try std.testing.expect(k <= slot.mapped);
            if (slot.reserved > 0) {
                try std.testing.expectEqual(@min(slot.mapped, slot.reserved), k);
                use += slot.reserved;
            } else if (slot.checkpoint > 0) {
                // Last-use stamps increase monotonically here. An idle checkpoint
                // can only be evicted if every older idle checkpoint also went.
                try std.testing.expect(k == slot.checkpoint or (k == 0 and !retained_peer));
                if (k != 0) retained_peer = true;
                use += k;
            }
        }
        try std.testing.expect(use <= capacity);
    }
}

test "a matching Glimmer prefill surrenders its turn until a whole chunk is published or canceled" {
    const Waiter = struct {
        q: *Self,
        slot: *Slot,
        ids: []const u32,
        result: ?usize = null,

        fn run(self: *@This()) void {
            _ = self.q.joinPrompt(self.slot, self.ids, true);
            defer self.q.leavePrompt(self.slot, null);
            // The same check as prefillTurn, after regaining the queue.
            // No pending work is ever itself sufficient to restore.
            const producer = &self.q.slots[0].stream.state;
            self.result = if (self.slot.stream.state.bestPeer(self.ids, true, &.{producer})) |loan| loan.through else 0;
        }

        fn decodeHere(steps: []const gen.Step, _: gen.BatchPolicy) !void {
            try std.testing.expectEqual(1, steps.len);
        }
    };

    var ids = [_]u32{71} ** 2305;
    for ([_]bool{ true, false }) |complete| {
        var slots = [_]Slot{.{ .stream = undefined }} ** c.max_streams;
        for (&slots) |*s| {
            s.stream.state.pos = .{};
            s.stream.state.prefix = &ids;
            s.stream.state.checkpoint = 0;
            s.stream.state.limit = ids.len;
            s.stream.state.retry = null;
        }
        var q = Self{ .io = std.testing.io, .slots = &slots, .decoders = 1 };
        const owner = &slots[0];
        _ = q.joinPrompt(owner, &ids, true);
        const offer = owner.stream.state.pendingPrefix(&ids).?;
        q.leavePrompt(owner, offer);
        var workers: [c.max_streams - 2]Waiter = undefined;
        var threads: [workers.len]std.Thread = undefined;
        var started: usize = 0;
        {
            defer {
                _ = q.beginPrompt();
                if (complete) owner.stream.state.checkpoint = c.chunk;
                q.leavePrompt(owner, null);
                for (threads[0..started]) |t| t.join();
            }
            for (&workers, &threads, 1..) |*w, *t, i| {
                w.* = .{ .q = &q, .slot = &slots[i], .ids = &ids };
                t.* = try std.Thread.spawn(.{}, Waiter.run, .{w});
                started += 1;
            }
            {
                q.mutex.lockUncancelable(q.io);
                defer q.mutex.unlock(q.io);
                while (q.serving < 1 + workers.len) q.changed.waitUncancelable(q.io, &q.mutex);
            }
            // The decoder can run between layers while all followers
            // wait. No new ticket should be issued by a sleeping waiter.
            try q.submitWith(.{ .seq = undefined, .wanted = 1 }, Waiter.decodeHere);
            _ = q.beginPrompt();
            q.leavePrompt(owner, offer);
            q.mutex.lockUncancelable(q.io);
            defer q.mutex.unlock(q.io);
            try std.testing.expectEqual(1 + workers.len + 2, q.issued);
            for (workers) |w| try std.testing.expectEqual(null, w.result);
        }
        for (workers) |w| try std.testing.expectEqual(if (complete) @as(usize, c.chunk) else 0, w.result.?);
        try std.testing.expectEqual(q.issued, q.serving);
    }
}

test "an unrelated prompt, a full private hit and a different tail shape never wait" {
    const expect = std.testing.expect;
    var source = [_]u32{11} ** 6657;
    var ids = source;
    var slots = [_]Slot{.{ .stream = undefined }} ** 2;
    const state = &slots[0].stream.state;
    state.pos = .{};
    state.checkpoint = 0;
    state.limit = ids.len;
    state.retry = null;
    const chunk = state.pendingPrefix(&source).?;
    try expect(chunk.helps(&ids, 0, ids.len));
    try expect(!chunk.helps(&ids, 2048, ids.len));
    try expect(!chunk.helps(&ids, 0, 2047));
    try expect(!chunk.helps(ids[0..2048], 0, ids.len));
    ids[4] += 1;
    try expect(!chunk.helps(&ids, 0, ids.len));
    ids[4] -= 1;
    state.pos = .{ .length = 6144 };
    const tail = state.pendingPrefix(&source).?;
    try std.testing.expectEqual(6464, tail.prefix.len);
    try expect(tail.helps(&ids, 6144, ids.len));
    try expect(!tail.helps(ids[0..6656], 6144, ids.len));
    state.pos.length = 6464;
    try expect(state.pendingPrefix(&source) == null);
    state.pos.length = 6144;
    state.limit = 6144;
    try expect(state.pendingPrefix(&source) == null);
}

test "Glimmer decision and chat connections still accept a reply after a client write half-close" {
    var pair: [2]std.posix.fd_t = undefined;
    try std.testing.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &pair));
    defer _ = std.c.close(pair[0]);
    {
        defer _ = std.c.close(pair[1]);
        try std.testing.expect(connected(pair[0]));
        try std.testing.expectEqual(0, std.c.shutdown(pair[1], std.c.SHUT.WR));
        try std.testing.expect(connected(pair[0]));
    }
    try std.testing.expect(!connected(pair[0]));
}
