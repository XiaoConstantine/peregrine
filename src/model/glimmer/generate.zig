//! One caller-visible token per next(). Only the target samples. An
//! unexamined or rejected proposal never advances the sampler or KV cursor.
const std = @import("std");
const gl = @import("model.zig");
const gpu = @import("kernels.zig");
const c = @import("config.zig");
const proposal = @import("draft.zig");
const Sampler = gl.sampling.Sampler;
pub const Draft = proposal.Draft;

pub const Stats = struct {
    steps: usize = 0,
    drafted: usize = 0,
    accepted: usize = 0,
    rounds: usize = 0,
};

/// Adapt to the actual run of tokens, not the task label. Fixed widths
/// are also useful for measuring the crossover on a new GPU.
const Policy = struct {
    width: usize = 8,
    rounds: usize = 0,
    emitted: usize = 0,
    full: usize = 0,
    pause: usize = 0,

    fn record(self: *Policy, rows: usize, used: usize) void {
        if (rows == 1) {
            self.pause -|= 1;
            return;
        }
        self.rounds += 1;
        self.emitted += used;
        self.full += @intFromBool(used == rows);
        if (self.rounds < 8) return;
        if (self.emitted < 12) {
            self.pause = 24;
            self.width = 4;
        } else if (self.full >= 4) {
            self.width = @min(c.proposals, 2 * self.width);
        } else if (self.emitted < 3 * self.rounds or (self.width > 8 and self.full == 0)) {
            self.width = @max(4, self.width / 2);
        } else if (self.width == 4 and self.emitted >= 24) self.width = 8;
        self.rounds = 0;
        self.emitted = 0;
        self.full = 0;
    }
};

const Block = struct {
    origin: gl.Position,
    ids: []const u32,
    at: usize = 0,

    fn consume(self: *Block, id: u32, state: *gl.State, stats: *Stats) bool {
        self.at += 1;
        state.pos = self.origin.advanced(self.at, .verify);
        const match = self.at < self.ids.len and self.ids[self.at] == id;
        stats.accepted += @intFromBool(match);
        return match;
    }
};

pub const Generation = struct {
    model: *gl.Model,
    state: *gl.State,
    draft: ?*Draft = null,
    sampler: ?*Sampler = null,
    // Zero adapts to observed acceptance. One is ordinary decode.
    width: usize = 0,
    policy: Policy = .{},
    stats: Stats = .{},
    anchor: ?u32 = null,
    active: ?Block = null,
    scalar: [1]u32 = undefined,
    last_row: usize = 0,

    fn pick(self: *Generation, i: usize) u32 {
        self.last_row = i;
        if (self.sampler) |s| return s.next(self.state.row(i));
        return self.state.greedy(i);
    }

    fn start(self: *Generation, budget: usize) !void {
        const anchor = self.anchor.?;
        var n = if (self.width == 0) self.policy.width else self.width;
        n = gpu.verifyWidth(self.state.pos.length, @min(n, budget, c.proposals, self.state.capacity - self.state.pos.length));
        if (n == 0) return error.ContextExceeded;
        if (self.draft == null or (self.width == 0 and (self.policy.pause != 0 or n < 3))) n = 1;
        if (n == 1) {
            self.scalar[0] = anchor;
            self.active = .{ .origin = try self.model.verify(self.state, &self.scalar), .ids = &self.scalar };
        } else {
            const block = try self.draft.?.round(self.model, self.state, anchor, n);
            self.active = .{ .origin = block.pos, .ids = block.ids };
            self.stats.drafted += n - 1;
            self.stats.rounds += 1;
        }
        self.stats.steps += 1;
    }

    /// budget includes the token about to be selected. An override is an
    /// injected model control token and never a sampled proposal. Consume
    /// one draw even then, and reset penalties once insertion is complete.
    pub fn next(self: *Generation, budget: usize, override: ?u32) !u32 {
        if (budget == 0) return error.ContextExceeded;
        if (override) |id| if (id >= c.vocab) return error.InvalidToken;
        if (self.anchor == null) {
            const sampled = self.pick(0);
            self.anchor = override orelse sampled;
            return self.anchor.?;
        }
        if (self.active == null) try self.start(if (override == null) budget else 1);
        const block = &self.active.?;
        const sampled = self.pick(block.at);
        const token = override orelse sampled;
        if (!block.consume(token, self.state, &self.stats)) {
            self.policy.record(block.ids.len, block.at);
            self.active = null;
        }
        self.anchor = token;
        return token;
    }
};

test "Glimmer proposal rejection commits only the anchor and the matching prefix" {
    const ids = [_]u32{ 1, 2, 3, 4 };
    var state: gl.State = undefined;
    var stats: Stats = .{};
    var block = Block{ .origin = .{ .length = 2500, .cursor = 2500 }, .ids = &ids };
    try std.testing.expect(block.consume(2, &state, &stats));
    try std.testing.expect(block.consume(3, &state, &stats));
    try std.testing.expect(!block.consume(91, &state, &stats));
    try std.testing.expectEqual(2503, state.pos.length);
    try std.testing.expectEqual(2503, state.pos.cursor);
    try std.testing.expectEqual(2, stats.accepted);
}

test "Glimmer speculation can re-probe after low acceptance" {
    var p: Policy = .{};
    for (0..8) |_| p.record(8, 1);
    try std.testing.expect(p.pause > 0);
    for (0..24) |_| p.record(1, 1);
    try std.testing.expectEqual(0, p.pause);
    for (0..8) |_| p.record(4, 4);
    try std.testing.expectEqual(8, p.width);
    for (0..16) |_| p.record(p.width, p.width);
    try std.testing.expectEqual(c.proposals, p.width);
}
