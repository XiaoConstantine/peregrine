//! Private System One KV. The cache lives inside the reservation for
//! ONE admitted score, including during replacement. The owner holds
//! the decision lane lock, and also the GPU ticket for changes in storage.
const std = @import("std");
const gl = @import("../model/glimmer/model.zig");
const c = @import("../model/glimmer/config.zig");
const State = gl.State;
const Self = @This();

const short = 0;
const slots = 3; // One short slot and two recent documents.
const document_min = 2 * c.chunk;
const max_tokens = 65536;
const max_bytes = 1280 << 20;

limit: usize = 0,
budget: usize = 0,
entries: [slots]?State = @splat(null),
recent: usize = 1,

pub fn init(limit: usize, prefix_tokens: usize, reserved: usize) Self {
    if (prefix_tokens < c.chunk or limit < State.decision_rows) return .{};
    return .{ .limit = @min(limit, prefix_tokens, max_tokens), .budget = @min(max_bytes, reserved) };
}

pub const Plan = struct {
    index: usize,
    capacity: usize,
    ready: bool,
};

fn cost(n: usize) usize {
    return State.decisionBytes(n) + n * @sizeOf(u32);
}

fn reuse(s: *const State, ids: []const u32) usize {
    if (s.decision) return s.decisionReuse(ids[0 .. ids.len - 1]);
    return s.reusable(ids);
}

/// Select from token comparisons only. No allocations or queue tickets.
/// An unrelated header hit should not destroy a much deeper recent
/// checkpoint when the second document slot could handle the request.
pub fn plan(self: *const Self, ids: []const u32, longest: usize) ?Plan {
    if (longest > self.limit) return null;
    const capacity = if (longest <= State.decision_rows)
        State.decision_rows
    else
        @min(self.limit, std.math.ceilPowerOfTwoAssert(usize, @max(longest, document_min)));
    if (cost(capacity) > self.budget) return null;

    var index: usize = short;
    if (longest > State.decision_rows) {
        const other = slots - self.recent;
        index = if (self.entries[self.recent] == null) self.recent else other;
        var best: usize = 0;
        for ([_]usize{ other, self.recent }) |i| {
            const s = if (self.entries[i]) |*state| state else continue;
            if (s.capacity < longest or s.checkpoint == 0) continue;
            const n = reuse(s, ids);
            if (n > best and n >= @min(c.chunk, ids.len / 2)) {
                index = i;
                best = n;
            }
        }
    }
    if (self.entries[index]) |*s| {
        if (s.capacity >= longest) return .{ .index = index, .capacity = s.capacity, .ready = true };
    }
    return .{ .index = index, .capacity = capacity, .ready = false };
}

/// Group packing may use a larger private plane. Only grow on demand
/// and before the first forward. Keep a valuable document hit even when
/// a larger allocation could fit more suffixes.
pub fn forGroup(self: *const Self, p: Plan, wanted: usize) Plan {
    if (p.capacity >= wanted or p.capacity >= State.flat_limit) return p;
    if (p.ready and p.index != short) return p;
    const n = @min(self.limit, State.flat_limit, std.math.ceilPowerOfTwoAssert(usize, wanted));
    if (n <= p.capacity or cost(n) > self.budget) return p;
    return .{ .index = p.index, .capacity = n, .ready = false };
}

fn drop(self: *Self, i: usize) void {
    if (self.entries[i]) |*s| s.deinit();
    self.entries[i] = null;
}

pub fn clear(self: *Self) void {
    for (0..slots) |i| self.drop(i);
}

/// Free the victim before allocating its replacement. A large document
/// first displaces the older document, then the short slot if necessary.
fn victims(self: *const Self, p: Plan) [slots]bool {
    var evict: [slots]bool = @splat(false);
    if (p.ready) return evict;
    evict[p.index] = true;
    var total = cost(p.capacity);
    for (&self.entries, 0..) |*entry, i| {
        if (i != p.index) if (entry.*) |*s| {
            total += cost(s.capacity);
        };
    }
    for ([_]usize{ slots - self.recent, self.recent, short }) |i| {
        if (total <= self.budget) break;
        if (!evict[i]) if (self.entries[i]) |*s| {
            evict[i] = true;
            total -= cost(s.capacity);
        };
    }
    std.debug.assert(total <= self.budget);
    return evict;
}

pub fn acquire(self: *Self, model: *gl.Model, p: Plan) !*State {
    if (!p.ready) {
        for (self.victims(p), 0..) |evict, i| if (evict) self.drop(i);
        self.entries[p.index] = try State.initDecision(model.a, &model.device, p.capacity);
    }
    if (p.index != short) self.recent = p.index;
    return &self.entries[p.index].?;
}

const T = std.testing;

fn fake(capacity: usize, prefix: []u32) State {
    var s: State = undefined;
    s.capacity = capacity;
    s.decision = true;
    s.prefix = prefix;
    s.checkpoint = prefix.len;
    return s;
}

test "private decisions keep two alternating documents, a hot short prefix and no verifier row" {
    var a = [_]u32{2} ** 2846;
    var b = a;
    b[164] = 8;
    var input = a ++ [_]u32{4} ** 69;
    var docs = init(272 * 1024, 272 * 1024, 2 << 30);
    try T.expectEqual(max_tokens, docs.limit);
    const first = docs.plan(&input, input.len).?;
    try T.expect(!first.ready);
    try T.expectEqual(document_min, first.capacity);
    docs.entries[first.index] = fake(first.capacity, &a);
    docs.recent = first.index;
    input[164] = 8;
    const second = docs.plan(&input, input.len).?;
    try T.expect(second.index != first.index and !second.ready);
    docs.entries[second.index] = fake(second.capacity, &b);
    docs.recent = second.index;
    for (0..10) |i| {
        input[164] = if (i % 2 == 0) 2 else 8;
        const p = docs.plan(&input, input.len).?;
        try T.expect(p.ready);
        try T.expectEqual(if (i % 2 == 0) first.index else second.index, p.index);
        const n = reuse(&docs.entries[p.index].?, &input);
        try T.expectEqual(2816, n);
        docs.recent = p.index;
        try T.expectEqual(short, docs.plan(input[0..213], 213).?.index);
    }
    input[164] = 10;
    try T.expectEqual(first.index, docs.plan(&input, input.len).?.index);
    const growth = docs.plan(&input, 5000).?;
    try T.expect(!growth.ready);
    try T.expectEqual(2 * document_min, growth.capacity);
}

test "every reachable private decision allocation fits before allocation, or falls back" {
    var ids = [_]u32{1} ** 214;
    try T.expect(init(65536, 1, max_bytes).plan(&ids, ids.len) == null);
    try T.expect(init(65536, c.chunk, max_bytes).plan(&ids, c.chunk + 1) == null);
    try T.expect(init(65536, 65536, cost(1024) - 1).plan(&ids, ids.len) == null);
    try T.expect(init(65536, 65536, cost(1024)).plan(&ids, ids.len) != null);
    try T.expect(init(65536, 65536, max_bytes).plan(&ids, max_tokens + 1) == null);
    for ([_]usize{ 1024, 2048, 4096, 8192, 16384, 32768, 65536 }) |wanted| {
        for ([_]usize{ cost(wanted) - 1, cost(wanted), max_bytes, 2 << 30 }) |budget| {
            var docs = init(max_tokens, max_tokens, budget);
            const p = docs.plan(&ids, wanted) orelse {
                const cap = if (wanted <= State.decision_rows) wanted else @max(wanted, document_min);
                try T.expect(budget < cost(cap));
                continue;
            };
            for (0..slots) |i| docs.entries[i] = fake(if (i == short) 1024 else 8192, &ids);
            const evict = docs.victims(p);
            try T.expect(evict[p.index]);
            var after = cost(p.capacity);
            for (evict, 0..) |remove, i| {
                if (!remove) after += cost(docs.entries[i].?.capacity);
            }
            try T.expect(after <= docs.budget and docs.budget <= budget);
        }
    }
}

test "Glimmer group planes obey the same memory and context budgets" {
    var ids = [_]u32{2} ** 214;
    var docs = init(max_tokens, max_tokens, max_bytes);
    const first = docs.plan(&ids, 214).?;
    try T.expectEqual(1024, docs.forGroup(first, 3 * 214).capacity);
    try T.expectEqual(4096, docs.forGroup(first, 16 * 214).capacity);
    docs.entries[1] = fake(4096, &ids);
    const ready = Plan{ .index = 1, .capacity = 4096, .ready = true };
    try T.expectEqual(ready, docs.forGroup(ready, 7200));
    docs.budget = cost(4096) - 1;
    try T.expectEqual(first, docs.forGroup(first, 16 * 214));
    docs.limit = 2048;
    try T.expectEqual(2048, docs.forGroup(first, 16 * 214).capacity);
}
