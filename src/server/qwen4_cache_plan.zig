//! Qwen4 startup accounting. Batch and scratch have already been subtracted.
//! No model or Metal allocations are needed to size either cache.
const std = @import("std");
const qwen4 = @import("../model/qwen4/model.zig");
const DecisionCache = @import("decision_cache.zig");
const Plan = @This();

const snapshot_step = qwen4.snapshot_step;
pub const protected_sessions = 4;
pub const header_capacity = 256;
pub const max_headers = 4;

/// Charge the recurrent state once per snapshot, including page rounding
/// and entry metadata. Each row also needs its exact token ID.
pub const fixed = std.mem.alignForward(u64, qwen4.State.snapshotBytes(0) + 128, 64 << 10);
pub const per_token = qwen4.State.snapshot_per_token + @sizeOf(u32);
pub const step_bytes = fixed + snapshot_step * per_token;

pub fn cost(tokens: usize, copies: usize) u64 {
    return tokens * per_token + copies * fixed;
}

tokens: usize,
bytes: u64,
remaining: u64,
context: usize,
automatic: bool,
answers: bool = false,
decisions: Decisions = .{},
state_bytes: u64 = 0,

fn cacheBudget(available: u64, requested: ?usize, context: usize) !usize {
    const blocks = available / step_bytes;
    if (requested) |n| {
        if (n > blocks * snapshot_step and n >= snapshot_step) return error.PrefixCacheTooLarge;
        return n;
    }
    if (context <= snapshot_step + 1) return 0;
    if (blocks == 0) return error.PrefixCacheTooLarge;
    // Keep the pre-draft reservation as a floor for automatic sizing.
    // This is also the admission test when choosing the batch width.
    const entries = protected_sessions + 1;
    if (blocks / 2 < entries) return @max(1, blocks / 2) * snapshot_step;
    const rows = (available / 2 - entries * fixed) / (snapshot_step * per_token);
    return @min(blocks, rows) * snapshot_step;
}

/// Explicit token counts have to fit even as separate one-block entries.
/// Preserve the automatic floor before allocating any optional buffers.
pub fn init(spare: u64, requested: ?usize, context: usize) !Plan {
    const tokens = try cacheBudget(spare, requested, context);
    const worst = tokens / snapshot_step * step_bytes;
    const bytes = if (requested != null) worst else @min(worst, @max(step_bytes, spare / 2));
    return .{
        .tokens = tokens,
        .bytes = bytes,
        .remaining = spare - bytes,
        .context = context,
        .automatic = requested == null,
    };
}

/// Charge the admitted draft, including every lane and both scratch
/// reserves, then size System One against exactly the same space as before.
pub fn finish(self: *Plan, draft_bytes: u64, segments: bool, disk: bool) !void {
    if (draft_bytes > self.remaining) return error.ContextTooLarge;
    self.remaining -= draft_bytes;
    if (self.tokens < snapshot_step) return;
    if (self.remaining >= DecisionCache.bytes) {
        self.answers = true;
        self.remaining -= DecisionCache.bytes;
        if (segments) {
            self.state_bytes = self.decisions.reserve(self.remaining, self.tokens, if (disk) 0 else self.context);
            self.remaining -= self.state_bytes;
        }
    }

    // Grow only an automatic cache too shallow for one full prompt. Keep
    // one recurrent copy free. Multiple entries share this same byte cap,
    // enforced before allocating either a shared header or a private tail.
    if (!self.automatic or self.remaining < fixed) return;
    // Leave the last prompt ID for decode and at least one output ID.
    const last = (self.context -| 2) / snapshot_step * snapshot_step;
    if (self.tokens >= last) return;
    const available = self.bytes + (self.remaining - fixed);
    const blocks = (available - fixed) / (snapshot_step * per_token);
    const tokens = @min(last, blocks * snapshot_step);
    if (tokens <= self.tokens) return;
    const bytes = @min(available, tokens / snapshot_step * step_bytes);
    self.remaining -= bytes - self.bytes;
    self.tokens = tokens;
    self.bytes = bytes;
}

/// An idle slot lends its spare decode state to a rolling checkpoint.
/// Charge the ID copy separately without reducing the host token limit,
/// the recurrent headroom or the selected batch size.
pub fn reserveStandby(self: *Plan) u32 {
    if (!self.automatic or self.tokens < snapshot_step or self.remaining < fixed) return 0;
    const key = std.mem.alignForward(u64, self.context * @sizeOf(u32), 64 << 10);
    const spare = @min(key, self.remaining - fixed);
    const charge = key - spare;
    if (self.bytes < cost(self.tokens, 1) + charge) return 0;
    self.remaining -= spare;
    self.bytes -= charge;
    return @intCast(self.context);
}

const Decisions = struct {
    headers: usize = 0,
    document: u32 = 0,

    /// Called once at startup. Allow for page rounding of individual
    /// allocations, including the key retained alongside a document.
    fn reserve(self: *Decisions, spare: u64, budget: usize, context: usize) u64 {
        if (budget < qwen4.snapshot_step) return 0;
        const bytes = std.mem.alignForward(u64, qwen4.State.sizeFor(header_capacity), 8 << 20);
        self.headers = @min(max_headers, spare / bytes);
        const reserved = self.headers * bytes;
        const positions: u32 = @intCast(@min(context, budget, 24 * 1024));
        if (positions <= qwen4.max_segment) return reserved;
        const extra = std.mem.alignForward(u64, qwen4.State.sizeFor(positions) + @sizeOf(u32) * positions, 8 << 20);
        if (extra > spare - reserved) return reserved;
        self.document = positions;
        return reserved + extra;
    }
};

test "KV extent metadata fits the same fixed checkpoint allowance at 1M" {
    var blocks: std.ArrayList([]u8) = .empty;
    defer blocks.deinit(std.testing.allocator);
    for (0..@divExact(1 << 20, snapshot_step)) |_| try blocks.append(std.testing.allocator, &.{});
    try std.testing.expect(blocks.capacity * @sizeOf([]u8) + @sizeOf(qwen4.Snapshot) + qwen4.State.snapshotBytes(0) <= fixed);
}

test "reserve the target cache before any speculative allocations" {
    const context = 131072;
    const disabled = try Plan.init(0, 1, context);
    try std.testing.expectEqual(@as(u64, 0), disabled.bytes);
    const minimum = try Plan.init(step_bytes, null, context);
    try std.testing.expectEqual(step_bytes, minimum.bytes);
    const automatic = try Plan.init(40 * step_bytes, null, context);
    try std.testing.expectEqual(20 * step_bytes, automatic.bytes);
    const explicit = try Plan.init(40 * step_bytes, 40 * snapshot_step, context);
    try std.testing.expectEqual(40 * step_bytes, explicit.bytes);
    try std.testing.expectError(error.PrefixCacheTooLarge, Plan.init(40 * step_bytes - 1, 40 * snapshot_step, context));
}

test "Qwen4 sizes even the shortest cache entries and checks overrides before multiplication" {
    const room = 8 * step_bytes;
    try std.testing.expectEqual(4 * snapshot_step, try cacheBudget(room, null, 65536));
    try std.testing.expectEqual(8 * snapshot_step, try cacheBudget(room, 8 * snapshot_step, 65536));
    try std.testing.expectEqual(1, try cacheBudget(0, 1, 65536));
    try std.testing.expectEqual(0, try cacheBudget(0, null, snapshot_step + 1));
    try std.testing.expectEqual(snapshot_step, try cacheBudget(step_bytes, null, snapshot_step + 2));
    try std.testing.expectError(error.PrefixCacheTooLarge, cacheBudget(step_bytes - 1, null, 65536));
    try std.testing.expectError(error.PrefixCacheTooLarge, cacheBudget(room - 1, 8 * snapshot_step, 65536));
    try std.testing.expectError(error.PrefixCacheTooLarge, cacheBudget(room, std.math.maxInt(usize), 65536));
}

test "System One retains only states that fit after all other reservations" {
    const plenty = 2 << 30;
    var off: Decisions = .{};
    try std.testing.expectEqual(0, off.reserve(plenty, 1, 65536));
    try std.testing.expectEqual(0, off.reserve(1, 65536, 65536));
    try std.testing.expectEqual(0, off.headers);
    try std.testing.expectEqual(0, off.document);

    var full: Decisions = .{};
    const total = full.reserve(plenty, 65536, 65536);
    try std.testing.expectEqual(max_headers, full.headers);
    try std.testing.expectEqual(24 * 1024, full.document);
    var short: Decisions = .{};
    const headers = short.reserve(total - 1, 65536, 65536);
    try std.testing.expectEqual(0, short.document);
    try std.testing.expect(total >= headers + qwen4.State.sizeFor(full.document));
    var disk: Decisions = .{};
    try std.testing.expectEqual(headers, disk.reserve(plenty, 65536, 0));
    try std.testing.expectEqual(0, disk.document);
    var small: Decisions = .{};
    try std.testing.expect(small.reserve(total, 4096, 8192) <= total);
    try std.testing.expectEqual(4096, small.document);
}

test "Qwen4 cache keeps overrides exact and refuses an overcommitted draft" {
    const spare = 8 << 30;
    const context = 256 * 1024;
    for ([_]usize{ 1, snapshot_step - 1, snapshot_step, 63 * snapshot_step + 17 }) |n| {
        var plan = try Plan.init(spare, n, context);
        try plan.finish(0, true, false);
        try std.testing.expectEqual(n, plan.tokens);
        try std.testing.expectEqual(n / snapshot_step * step_bytes, plan.bytes);
        try std.testing.expectEqual(n >= snapshot_step, plan.answers);
    }
    var tight = try Plan.init(step_bytes, null, context);
    try std.testing.expectError(error.ContextTooLarge, tight.finish(1, false, false));
    try tight.finish(0, false, false);
    try std.testing.expectEqual(snapshot_step, tight.tokens);
    try std.testing.expectEqual(0, tight.remaining);
    var tiny = try Plan.init(spare, null, snapshot_step + 1);
    try tiny.finish(0, true, false);
    try std.testing.expectEqual(0, tiny.tokens);
    try std.testing.expectEqual(spare, tiny.remaining);
}

test "Qwen4 cache leaves already covered contexts alone and preserves System One" {
    const spare = 20 << 30;
    const base = try Plan.init(spare, null, 64 * 1024);
    for ([_]bool{ false, true }) |disk| {
        var plan = base;
        try plan.finish(2 << 30, true, disk);
        try std.testing.expectEqual(base.tokens, plan.tokens);
        try std.testing.expectEqual(base.bytes, plan.bytes);
        try std.testing.expect(plan.answers);
        try std.testing.expectEqual(max_headers, plan.decisions.headers);
        try std.testing.expectEqual(@as(u32, if (disk) 0 else 24 * 1024), plan.decisions.document);
    }
}
