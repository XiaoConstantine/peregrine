//! Retain up to two idle Qwen4 slots across consecutive requests. KV and
//! completed index blocks are append-only. A hold saves the rolling state
//! at a complete chunk, plus an optional final segment for that slot.
const std = @import("std");
const q = @import("../model/qwen4/model.zig");
const metal = @import("../runtime/metal.zig");
const Allocator = std.mem.Allocator;
const Standby = @This();

context: u32 = 0,
// MRU first. Only an isolated prefill can borrow a second idle slot.
slots: [2]?Entry = @splat(null),

const Entry = struct {
    ids: []u32,
    state: q.State,
    tail: ?Tail,

    fn key(self: *const Entry) Key {
        return .{ .ids = self.ids, .capacity = self.state.capacity };
    }
};

pub fn count(self: *const Standby) usize {
    return if (self.slots[1] != null) 2 else @intFromBool(self.slots[0] != null);
}

fn remove(self: *Standby, gpa: Allocator, i: usize, take_tail: ?*?Tail) q.State {
    var old = self.slots[i].?;
    gpa.free(old.ids);
    if (take_tail) |out| {
        out.* = old.tail;
    } else if (old.tail) |*t| t.deinit(gpa);
    if (i == 0) self.slots[0] = self.slots[1];
    self.slots[1] = null;
    return old.state;
}

fn trim(self: *Standby, gpa: Allocator, limit: usize) void {
    while (self.count() > limit) {
        var old = self.remove(gpa, self.count() - 1, null);
        old.deinit();
    }
}

pub fn clear(self: *Standby, gpa: Allocator) void {
    self.trim(gpa, 0);
}

const Key = struct { ids: []const u32, capacity: u32 };
const Choice = struct { index: usize, reuse: bool };

fn choose(keys: [2]?Key, ids: []const u32, need: u32, ram: usize) ?Choice {
    var best: ?Choice = null;
    for (keys, 0..) |maybe, i| {
        const key = maybe orelse break;
        if (key.ids.len >= ids.len or !std.mem.startsWith(u32, ids, key.ids)) continue;
        const reuse = key.capacity >= need and key.ids.len >= ram;
        if (best) |old| {
            if (old.reuse and !reuse) continue;
            if (old.reuse == reuse and keys[old.index].?.ids.len >= key.ids.len) continue;
        }
        best = .{ .index = i, .reuse = reuse };
    }
    return best;
}

/// Prefer the longest exact hit. A caller with room for a larger slot
/// can accept any capacity. Otherwise retire an outgrown slot first.
pub fn take(self: *Standby, gpa: Allocator, ids: []const u32, min_capacity: u32, ram: usize, keep_peer: bool, saved: *?Tail) ?q.State {
    if (self.count() == 0) return null;
    defer self.trim(gpa, @intFromBool(keep_peer));
    const hit = choose(.{ self.slots[0].?.key(), if (self.slots[1]) |*s| s.key() else null }, ids, min_capacity, ram) orelse return null;
    var state = self.remove(gpa, hit.index, if (hit.reuse) saved else null);
    if (hit.reuse) return state;
    state.deinit();
    return null;
}

/// Replaying a thought must not lose a deep prompt checkpoint if the
/// shared RAM cache only has a shorter prefix. Otherwise the retry's own
/// prefill can extend the reusable boundary when the client replays it.
pub fn boundary(prompt: usize, total: usize, ram: usize, replay: bool) usize {
    const step = q.snapshot_step;
    const original = (prompt - 1) / step * step;
    if (total == prompt or !replay or ram < original) return original;
    return (total - 1) / step * step;
}

/// The key covers only the last part of the prompt, including the final
/// input ID. take() has already checked every earlier token.
pub const Tail = struct {
    ids: []u32,
    saved: q.PrefillTail,

    pub fn deinit(self: *Tail, gpa: Allocator) void {
        gpa.free(self.ids);
        self.saved.deinit(gpa);
    }

    pub fn save(gpa: Allocator, state: *const q.State, ids: []const u32) !Tail {
        std.debug.assert(ids.len == state.pos % q.snapshot_step + 1);
        const key = try gpa.dupe(u32, ids);
        errdefer gpa.free(key);
        return .{ .ids = key, .saved = try .save(gpa, state) };
    }

    /// Finish just this chunk before returning to normal aligned prefill.
    /// Exact repeats have no new rows and need no projection at all.
    pub fn resumeChunk(self: *const Tail, state: *q.State, model: *const q.Model, device: *metal.Device, queue: *metal.Queue, scratch: *metal.ScratchPool, ids: []const u32, progress: anytype) !u32 {
        const base = state.pos;
        if (!std.mem.startsWith(u32, ids[base..], self.ids)) return base;
        const prefix = self.saved.end - base;
        const full: u32 = @intCast(@min(q.snapshot_step, ids.len - 1 - base));
        if (prefix != full and !model.canFinishChunk(prefix, full)) return base;
        if (!self.saved.restore(state)) return base;
        if (prefix != full)
            try model.finishChunk(device, queue, scratch, state, ids[state.pos .. base + full + 1], progress);
        return self.saved.end;
    }
};

pub const Hold = struct {
    owner: *Standby,
    gpa: Allocator,
    ids: []u32,
    rolling: q.Snapshot,
    tail: ?Tail = null,

    pub fn cancel(self: *Hold) void {
        if (self.tail) |*t| t.deinit(self.gpa);
        self.rolling.deinit(self.gpa);
        self.gpa.free(self.ids);
    }

    pub fn finish(self: *Hold, state: *q.State) void {
        self.owner.trim(self.gpa, 1);
        state.rewind(@intCast(self.ids.len), &self.rolling);
        self.rolling.deinit(self.gpa);
        self.owner.slots[1] = self.owner.slots[0];
        self.owner.slots[0] = .{ .ids = self.ids, .state = state.*, .tail = self.tail };
    }
};

pub fn hold(self: *Standby, gpa: Allocator, ids: []const u32, state: *const q.State) ?Hold {
    std.debug.assert(state.pos == ids.len and state.pos % q.snapshot_step == 0);
    const key = gpa.dupe(u32, ids) catch return null;
    const rolling = state.snapshotRolling(gpa) catch {
        gpa.free(key);
        return null;
    };
    return .{ .owner = self, .gpa = gpa, .ids = key, .rolling = rolling };
}

test "prefer the longest standby prefix, displace only the outgrown session" {
    const ids = [_]u32{ 1, 2, 3, 4, 5 };
    const short: Key = .{ .ids = ids[0..2], .capacity = 12 };
    const deep: Key = .{ .ids = ids[0..4], .capacity = 10 };
    const other: Key = .{ .ids = &.{ 1, 2, 6, 4 }, .capacity = 10 };
    try std.testing.expectEqual(Choice{ .index = 1, .reuse = true }, choose(.{ short, deep }, &ids, 9, 0).?);
    try std.testing.expectEqual(Choice{ .index = 0, .reuse = true }, choose(.{ deep, short }, &ids, 9, 4).?);
    try std.testing.expectEqual(Choice{ .index = 0, .reuse = true }, choose(.{ short, deep }, &ids, 11, 2).?);
    try std.testing.expectEqual(Choice{ .index = 1, .reuse = true }, choose(.{ short, deep }, &ids, 0, 2).?);
    try std.testing.expectEqual(Choice{ .index = 0, .reuse = false }, choose(.{ deep, other }, &ids, 11, 4).?);
    try std.testing.expectEqual(Choice{ .index = 1, .reuse = false }, choose(.{ other, deep }, &ids, 9, 5).?);
    try std.testing.expectEqual(null, choose(.{ deep, other }, deep.ids, 9, 0));
    try std.testing.expectEqual(null, choose(.{ other, null }, &ids, 9, 0));
}

test "a complete prompt survives a shallow retry and a returned thought can extend a full one" {
    try std.testing.expectEqual(122880, boundary(124921, 124921, 36864, true));
    try std.testing.expectEqual(88064, boundary(89909, 91223, 36864, true));
    try std.testing.expectEqual(90112, boundary(89909, 91223, 88064, true));
    try std.testing.expectEqual(88064, boundary(89909, 91223, 88064, false));
    try std.testing.expectEqual(4096, boundary(2050, 6144, 2048, true));
}
