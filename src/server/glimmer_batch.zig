//! The connection thread owns one stream until it finishes sending. A
//! ticket grants the shared GPU queue for one prompt chunk or one group
//! of decode steps. No thread holds the GPU during an HTTP write.
const std = @import("std");
const Io = std.Io;
const c = @import("../model/glimmer/config.zig");
const gen = @import("../model/glimmer/generate.zig");
const Self = @This();

pub const Slot = struct {
    stream: gen.Stream,
    busy: bool = false,
    decoding: bool = false,
    last: u64 = 0,
    // Only updated under Context.publication, never read in choose().
    published: u32 = 0,
};

const Ticket = struct {
    step: gen.Step,
    err: ?anyerror = null,
    done: bool = false,
};

io: Io,
slots: []Slot,
mutex: Io.Mutex = .init,
available: Io.Condition = .init,
changed: Io.Condition = .init,
active: u32 = 0,
decoders: usize = 0,
stamp: u64 = 0,
serving: u64 = 0,
issued: u64 = 0,
pending: [c.max_streams]*Ticket = undefined,
count: usize = 0,
ready: Io.Event = .unset,

/// Prefer a free session with the longest matching checkpoint. A miss
/// goes to the least recently used idle slot before evicting a hot one.
fn choose(slots: []Slot, ids: []const u32) ?*Slot {
    var best: ?*Slot = null;
    var longest: usize = 0;
    for (slots) |*s| {
        if (s.busy) continue;
        const n = s.stream.state.restorePoint(ids);
        if (best == null or n > longest or (n == longest and s.last < best.?.last)) {
            best = s;
            longest = n;
        }
    }
    return best;
}

pub fn acquire(self: *Self, ids: []const u32) *Slot {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    while (true) {
        if (choose(self.slots, ids)) |s| {
            s.busy = true;
            self.active += 1;
            return s;
        }
        self.available.waitUncancelable(self.io, &self.mutex);
    }
}

pub fn activeStreams(self: *Self) u32 {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    return self.active;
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
    std.debug.assert(slot.busy);
    self.active -= 1;
    self.stamp +%= 1;
    slot.last = self.stamp;
    slot.busy = false;
    if (slot.decoding) {
        slot.decoding = false;
        self.decoders -= 1;
        if (self.count > 0 and self.count >= self.decoders) self.ready.set(self.io);
    }
    self.available.signal(self.io);
}

fn enter(self: *Self) void {
    const ticket = self.issued;
    self.issued +%= 1;
    while (self.serving != ticket) self.changed.waitUncancelable(self.io, &self.mutex);
}

pub fn beginChunk(self: *Self) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    self.enter();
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
    self.serving +%= 1;
    self.changed.broadcast(self.io);
}

fn submit(ptr: *anyopaque, step: gen.Step) anyerror!void {
    const self: *Self = @ptrCast(@alignCast(ptr));
    return self.submitWith(step, gen.batch);
}

fn submitWith(self: *Self, step: gen.Step, comptime run: fn ([]const gen.Step) anyerror!void) !void {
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
        const err: ?anyerror = if (run(work[0..n])) |_| null else |e| e;
        self.mutex.lockUncancelable(self.io);
        for (group[0..n]) |t| {
            t.err = err;
            t.done = true;
        }
        self.serving +%= 1;
        self.changed.broadcast(self.io);
    }
    if (item.err) |err| return err;
}

test "Glimmer scheduling finds the longest idle checkpoint, then the least recent idle slot" {
    var slots: [3]Slot = undefined;
    var prefix = [_]u32{ 11, 12, 13, 14 };
    for (&slots, 0..) |*slot, i| {
        slot.* = .{ .stream = undefined, .last = i + 10 };
        slot.stream.state.prefix = &prefix;
        slot.stream.state.checkpoint = i;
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

test "Glimmer join wakes every peer on failure and can immediately submit another batch" {
    const Worker = struct {
        q: *Self,
        which: usize,
        result: ?anyerror = null,

        fn check(steps: []const gen.Step) !void {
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
        fn single(steps: []const gen.Step) !void {
            try std.testing.expectEqual(1, steps.len);
        }
    };
    var q = Self{ .io = std.testing.io, .slots = &.{}, .decoders = c.max_streams };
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
