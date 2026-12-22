//! Retain up to two idle Qwen4 slots across consecutive requests. KV and
//! completed index blocks are append-only. Only the recurrent state needs
//! a copy, and it fits in the slot's unused second decode state.
const std = @import("std");
const q = @import("../model/qwen4/model.zig");
const Allocator = std.mem.Allocator;
const Standby = @This();

context: u32 = 0,
// MRU first. Only an isolated prefill can borrow a second idle slot.
slots: [2]?Entry = @splat(null),

const Entry = struct {
    ids: []u32,
    state: q.State,

    fn key(self: *const Entry) Key {
        return .{ .ids = self.ids, .capacity = self.state.capacity };
    }
};

pub fn count(self: *const Standby) usize {
    return if (self.slots[1] != null) 2 else @intFromBool(self.slots[0] != null);
}

fn remove(self: *Standby, gpa: Allocator, i: usize) q.State {
    const old = self.slots[i].?;
    gpa.free(old.ids);
    if (i == 0) self.slots[0] = self.slots[1];
    self.slots[1] = null;
    return old.state;
}

fn trim(self: *Standby, gpa: Allocator, limit: usize) void {
    while (self.count() > limit) {
        var old = self.remove(gpa, self.count() - 1);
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

/// Prefer the longest exact hit. If a session outgrew its slot, retire
/// that slot first so an unrelated session keeps its place.
pub fn take(self: *Standby, gpa: Allocator, ids: []const u32, need: u32, ram: usize, keep_peer: bool) ?q.State {
    if (self.count() == 0) return null;
    defer self.trim(gpa, @intFromBool(keep_peer));
    const hit = choose(.{ self.slots[0].?.key(), if (self.slots[1]) |*s| s.key() else null }, ids, need, ram) orelse return null;
    var state = self.remove(gpa, hit.index);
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

pub const Hold = struct {
    owner: *Standby,
    gpa: Allocator,
    ids: []u32,
    rolling: q.Snapshot,

    pub fn cancel(self: *Hold) void {
        self.rolling.deinit(self.gpa);
        self.gpa.free(self.ids);
    }

    pub fn finish(self: *Hold, state: *q.State) void {
        self.owner.trim(self.gpa, 1);
        state.rewind(@intCast(self.ids.len), &self.rolling);
        self.rolling.deinit(self.gpa);
        self.owner.slots[1] = self.owner.slots[0];
        self.owner.slots[0] = .{ .ids = self.ids, .state = state.* };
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
