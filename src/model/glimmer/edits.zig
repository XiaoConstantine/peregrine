//! Forecast a repeated edit from three completed records. Only proposed IDs
//! leave this module. The target verifies the entire span in the ordinary
//! copy path, including punctuation and any inferred sequence numbers.
const std = @import("std");
const block_rows = @import("config.zig").wide_rows;

pub const Numbers = struct {
    // Use only canonical, single-token decimal numbers in this vocabulary.
    // IDs need not be consecutive. Missing numbers end a proposal.
    ids: [1000]u32 = @splat(std.math.maxInt(u32)),

    pub fn init(vocab: anytype) Numbers {
        var result: Numbers = .{};
        var buf: [3]u8 = undefined;
        for (&result.ids, 0..) |*id, n| {
            const text = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
            if (vocab.get(text)) |token| id.* = token;
        }
        return result;
    }

    fn value(self: *const Numbers, id: u32) ?i32 {
        if (id == std.math.maxInt(u32)) return null;
        return @intCast(std.mem.findScalar(u32, &self.ids, id) orelse return null);
    }
};

const max_period = 32;
const run = 6;
const Column = union(enum) {
    source: usize,
    literal: u32,
    counter: struct { value: i32, step: i32 },

    fn predict(col: Column, cycle: usize, prompt: []const u32, stride: usize, numbers: *const Numbers) ?u32 {
        switch (col) {
            .source => |at| {
                const idx = at + cycle * stride;
                return if (idx < prompt.len) prompt[idx] else null;
            },
            .literal => |id| return id,
            .counter => |c| {
                const n = c.value + c.step * @as(i32, @intCast(cycle));
                if (n < 0 or n >= numbers.ids.len) return null;
                const id = numbers.ids[@intCast(n)];
                return if (id == std.math.maxInt(u32)) null else id;
            },
        }
    }
};

// A fitted rule contains source offsets, never slices of mutable history.
const Rule = struct {
    width: usize = 0,
    stride: usize = 0,
    columns: [max_period]Column = undefined,

    fn fill(rule: *const Rule, prompt: []const u32, numbers: *const Numbers, skip: usize, out: []u32) usize {
        for (out, skip..) |*id, i| {
            const column = rule.columns[i % rule.width];
            id.* = column.predict(i / rule.width, prompt, rule.stride, numbers) orelse return i - skip;
        }
        return out.len;
    }
};

const Pattern = struct {
    a: []const u32,
    b: []const u32,
    c: []const u32,

    fn column(self: Pattern, i: usize, prompt: []const u32, start: usize, offset: usize, stride: usize, numbers: *const Numbers) ?Column {
        const a = self.a[i];
        const b = self.b[i];
        const c = self.c[i];
        // An insertion/deletion can fall on either side of the observed
        // copy. Test the coordinates relative to this anchor and its peer.
        const period: isize = @intCast(self.a.len);
        const shift = @as(isize, @intCast(stride)) - period;
        const base = @as(isize, @intCast(start + i)) - @as(isize, @intCast(offset));
        for ([_]isize{ base, base + (if (i >= offset) shift else -shift) }) |s| {
            if (s < 0) continue;
            const at: usize = @intCast(s);
            if (at + 2 * stride < prompt.len and prompt[at] == a and prompt[at + stride] == b and prompt[at + 2 * stride] == c)
                return .{ .source = at + 3 * stride };
        }
        if (a == b and b == c) return .{ .literal = c };
        const x = numbers.value(a) orelse return null;
        const y = numbers.value(b) orelse return null;
        const z = numbers.value(c) orelse return null;
        if (y - x != z - y) return null;
        return .{ .counter = .{ .value = 2 * z - y, .step = z - y } };
    }

    fn match(rows: Pattern, prompt: []const u32, numbers: *const Numbers, out: []u32, searches: *usize, rule: *Rule) ?[]const u32 {
        const width = rows.a.len;
        for (0..width - run + 1) |off| {
            const a = rows.a[off..][0..run];
            const b = rows.b[off..][0..run];
            const c = rows.c[off..][0..run];
            // A constant anchor or an A-B-A oscillation provides too
            // little evidence for three distinct input records.
            for (a, b, c) |x, y, z| {
                if (x != y and y != z and x != z) break;
            } else continue;
            if (searches.* == 12) return null;
            searches.* += 1;
            const k = std.mem.findScalar(u32, c, std.mem.max(u32, c)).?;
            var pos: usize = 0;
            for (0..32) |_| {
                const hit = std.mem.findScalarPos(u32, prompt, pos, c[k]) orelse break;
                pos = hit + 1;
                if (hit < k + 2 * run) continue;
                const at = hit - k;
                if (at + run > prompt.len or !std.mem.eql(u32, prompt[at..][0..run], c)) continue;
                const low = @max(run, width - 8);
                const high = @min(width + 8, at / 2);
                if (low > high) continue;
                for (low..high + 1) |stride| {
                    // Same-stride matches often predict a tool result after
                    // a quoted call. Leave ordinary copies to prompt lookup.
                    if (stride == width) continue;
                    const start = at - 2 * stride;
                    if (!std.mem.eql(u32, prompt[start..][0..run], a) or !std.mem.eql(u32, prompt[start + stride ..][0..run], b)) continue;
                    for (rule.columns[0..width], 0..) |*col, i| {
                        col.* = rows.column(i, prompt, start, off, stride, numbers) orelse break;
                    } else {
                        rule.width = width;
                        rule.stride = stride;
                        const count = rule.fill(prompt, numbers, 0, out);
                        if (count >= 8) return out[0..count];
                    }
                }
            }
        }
        return null;
    }
};

/// Search only the emitted suffix. Bound source scans even on repetitive
/// input, and fall back to the assistant on weak or ambiguous evidence.
pub fn predict(prompt: []const u32, emitted: []const u32, numbers: *const Numbers, out: []u32) ?[]const u32 {
    var rule: Rule = .{};
    return detect(prompt, emitted, numbers, out, &rule);
}

fn detect(prompt: []const u32, emitted: []const u32, numbers: *const Numbers, out: []u32, rule: *Rule) ?[]const u32 {
    if (emitted.len < 24 or prompt.len < 3 * run) return null;
    var searches: usize = 0;
    for (8..@min(max_period, emitted.len / 3) + 1) |width| {
        const tail = emitted[emitted.len - 3 * width ..];
        const rows = Pattern{ .a = tail[0..width], .b = tail[width .. 2 * width], .c = tail[2 * width ..] };
        // Repeated padding often creates a second, shorter period.
        // Require stable fields to have stayed stable across both gaps.
        var fixed: usize = 0;
        for (rows.a, rows.b, rows.c) |a, b, c| {
            if ((a == b) != (b == c)) break;
            fixed += @intFromBool(a == b);
        } else if (fixed >= 3 and fixed < width) {
            if (rows.match(prompt, numbers, out, &searches, rule)) |span| return span;
            if (searches >= 12) return null;
        }
    }
    return null;
}

/// One per reply. Reuse the operation through later blocks only while
/// *every* accepted ID still agrees. No rejected ID is fed into detection.
pub const Cursor = struct {
    // Keep two verifier blocks. A full block consumes at most 32 IDs
    // including the bonus target prediction, which must also agree.
    forecast: [2 * block_rows]u32 = undefined,
    start: usize = 0,
    len: usize = 0,
    skip: usize = 0,
    rule: Rule = .{},

    pub fn continuation(self: *Cursor, prompt: []const u32, emitted: []const u32, numbers: *const Numbers) ?[]const u32 {
        if (self.len >= 8 and emitted.len >= self.start) {
            const n = emitted.len - self.start;
            if (n <= self.len and std.mem.eql(u32, emitted[self.start..], self.forecast[0..n])) {
                // Roll the window only after verifying the whole intervening
                // span. Allow for up to three ordinary tokens after a
                // verifier block when an attention split clips the next
                // step below editStep's minimum width.
                if (self.len == self.forecast.len and self.len - n < block_rows + 3 and self.rule.width != 0) {
                    self.start = emitted.len;
                    self.skip += n;
                    self.len = self.rule.fill(prompt, numbers, self.skip, &self.forecast);
                    if (self.len >= 8) return self.forecast[0..self.len];
                } else if (self.len - n >= 8) return self.forecast[n..self.len];
            }
        }
        self.len = 0;
        self.skip = 0;
        const hit = detect(prompt, emitted, numbers, &self.forecast, &self.rule) orelse return null;
        self.start = emitted.len;
        self.len = hit.len;
        return hit;
    }
};

test "Glimmer edits infer an insertion with nonconsecutive counter IDs" {
    var nums: Numbers = .{};
    nums.ids[7..13].* = .{ 18, 15, 13, 71, 8, 98 };
    var source: [6 * 8]u32 = undefined;
    var answer: [6 * 10]u32 = undefined;
    for (0..6) |i| {
        source[i * 8 ..][0..8].* = .{ 2, 4, @intCast(210 + i), 1, 35, @intCast(250 - i), 31, 84 };
        @memcpy(answer[i * 10 ..][0..8], source[i * 8 ..][0..8]);
        answer[i * 10 + 8] = 123;
        answer[i * 10 + 9] = nums.ids[7 + i];
    }
    var out: [30]u32 = undefined;
    try std.testing.expectEqual(null, predict(&source, answer[0..29], &nums, &out));
    try std.testing.expectEqualSlices(u32, answer[30..], predict(&source, answer[0..30], &nums, &out).?);
    try std.testing.expectEqual(null, predict(&source, &source, &nums, &out));
    var cursor: Cursor = .{};
    try std.testing.expectEqualSlices(u32, answer[30..], cursor.continuation(&source, answer[0..30], &nums).?);
    try std.testing.expectEqualSlices(u32, answer[42..], cursor.continuation(&source, answer[0..42], &nums).?);
    var different = answer;
    different[41] = 666;
    try std.testing.expectEqual(null, cursor.continuation(&source, different[0..42], &nums));
    try std.testing.expectEqual(0, cursor.len);
    nums.ids[11] = std.math.maxInt(u32);
    try std.testing.expectEqualSlices(u32, answer[30..49], predict(&source, answer[0..30], &nums, &out).?);
    answer[29] = 11;
    try std.testing.expectEqual(null, predict(&source, answer[0..30], &nums, &out));
}

test "Glimmer edits remove a repeated field and stop at the prompt edge" {
    var source: [5 * 12]u32 = undefined;
    var answer: [5 * 9]u32 = undefined;
    for (0..5) |i| {
        source[i * 12 ..][0..12].* = .{ 3, @intCast(20 + i), 6, 7, 8, @intCast(3000 + i), 44, 55, 56, @intCast(3500 + i), 9, 10 };
        @memcpy(answer[i * 9 ..][0..6], source[i * 12 ..][0..6]);
        @memcpy(answer[i * 9 + 6 ..][0..3], source[i * 12 + 9 ..][0..3]);
    }
    var out: [31]u32 = undefined;
    try std.testing.expectEqualSlices(u32, answer[27..], predict(&source, answer[0..27], &.{}, &out).?);
    try std.testing.expectEqual(null, predict(source[0..36], answer[0..27], &.{}, &out));
    try std.testing.expectEqual(null, predict(&source, &([_]u32{2} ** 200), &.{}, &out));
}

test "Glimmer edits roll verified columns across long runs and recheck the bonus ID" {
    const count = 173;
    var nums: Numbers = .{};
    var source: [count * 8]u32 = undefined;
    var answer: [count * 10]u32 = undefined;
    for (0..count) |i| {
        nums.ids[i] = @intCast(9_000 - 7 * i);
        // Past the first few records the fields stop varying. The rule
        // still applies, but a fresh search cannot establish an anchor.
        const k: usize = @min(3, i);
        source[i * 8 ..][0..8].* = .{ 2, 4, @intCast(210 + k), 1, 35, @intCast(250 - k), 31, 84 };
        @memcpy(answer[i * 10 ..][0..8], source[i * 8 ..][0..8]);
        answer[i * 10 + 8] = 123;
        answer[i * 10 + 9] = nums.ids[i];
    }
    var cur: Cursor = .{};
    var at: usize = 30;
    while (at + 8 <= answer.len) {
        const span = cur.continuation(&source, answer[0..at], &nums) orelse return error.LostRule;
        try std.testing.expectEqualSlices(u32, answer[at..][0..span.len], span);
        // Include truncated and full blocks, also crossing record edges.
        at += @min(if (at % 3 == 0) @as(usize, 19) else 32, span.len);
    }
    try std.testing.expect(cur.skip > 1024);
    try std.testing.expectEqual(null, cur.continuation(&source, &answer, &nums));

    cur = .{};
    _ = cur.continuation(&source, answer[0..30], &nums).?;
    _ = cur.continuation(&source, answer[0..62], &nums).?;
    // A full verifier block can be followed by a three-token tail at
    // an attention split. Those tokens run without an edit submission.
    var split = cur;
    const after = split.continuation(&source, answer[0..97], &nums) orelse return error.LostRule;
    try std.testing.expectEqualSlices(u32, answer[97..129], after[0..32]);
    answer[93] = 991;
    try std.testing.expectEqual(null, cur.continuation(&source, answer[0..94], &nums));
    try std.testing.expectEqual(0, cur.len);
}
