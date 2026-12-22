//! Retain the last idle Qwen4 slot across consecutive requests. KV and
//! completed index blocks are append-only. Only the recurrent state needs
//! a copy, and it fits in the slot's unused second decode state.
const std = @import("std");
const q = @import("../model/qwen4/model.zig");
const Allocator = std.mem.Allocator;
const Standby = @This();

context: u32 = 0,
parked: ?struct { ids: []u32, state: q.State } = null,

pub fn clear(self: *Standby, gpa: Allocator) void {
    if (self.parked) |*old| {
        gpa.free(old.ids);
        old.state.deinit();
        self.parked = null;
    }
}

fn matches(key: []const u32, ids: []const u32, capacity: u32, need: u32, ram: usize) bool {
    return capacity >= need and key.len >= ram and key.len < ids.len and std.mem.startsWith(u32, ids, key);
}

/// Take the slot or free it before allocating any other sequence. Only
/// the caller's exact prefix may hit, even after a tool-history edit.
pub fn take(self: *Standby, gpa: Allocator, ids: []const u32, need: u32, ram: usize) ?q.State {
    const old = self.parked orelse return null;
    self.parked = null;
    defer gpa.free(old.ids);
    if (matches(old.ids, ids, old.state.capacity, need, ram)) return old.state;
    var state = old.state;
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
        std.debug.assert(self.owner.parked == null);
        state.rewind(@intCast(self.ids.len), &self.rolling);
        self.rolling.deinit(self.gpa);
        self.owner.parked = .{ .ids = self.ids, .state = state.* };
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

test "reuse needs a strict, unmodified token prefix and available capacity" {
    const ids = [_]u32{ 1, 2, 3, 4, 5 };
    const key = ids[0..4];
    try std.testing.expect(matches(key, &ids, 10, 9, 4));
    try std.testing.expect(!matches(key, key, 10, 9, 4));
    try std.testing.expect(!matches(key, &ids, 10, 11, 4));
    try std.testing.expect(!matches(key, &ids, 10, 9, 5));
    try std.testing.expect(!matches(key, &.{ 1, 2, 6, 4, 5 }, 10, 9, 0));
}

test "a complete prompt survives a shallow retry and a returned thought can extend a full one" {
    try std.testing.expectEqual(122880, boundary(124921, 124921, 36864, true));
    try std.testing.expectEqual(88064, boundary(89909, 91223, 36864, true));
    try std.testing.expectEqual(90112, boundary(89909, 91223, 88064, true));
    try std.testing.expectEqual(88064, boundary(89909, 91223, 88064, false));
    try std.testing.expectEqual(4096, boundary(2050, 6144, 2048, true));
}
