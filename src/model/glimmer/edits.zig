//! Forecast a repeated edit from completed records. Only proposed IDs
//! leave this module. The target verifies the entire span in the ordinary
//! copy path, including punctuation and any inferred sequence numbers.
const std = @import("std");
const block_rows = @import("config.zig").wide_rows;

pub const Numbers = struct {
    // Use only canonical, single-token decimal numbers in this vocabulary.
    // IDs need not be consecutive. Missing numbers end a proposal.
    ids: [1000]u32 = @splat(std.math.maxInt(u32)),
    newline: ?u32 = null,

    pub fn init(vocab: anytype) Numbers {
        var result: Numbers = .{ .newline = vocab.get("\n") };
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

// When lengths vary, a pair of complete lines can still establish the
// same short insertion on two different verbatim source lines. Only a
// single decimal counter may vary. The partial third line must agree.
const LineEdit = struct {
    const limit = 96;
    const max_extra = 8;
    const max_line = limit + max_extra;

    source: usize,
    prefix: bool,
    extra: [max_extra]u32 = undefined,
    len: usize,
    counter: ?usize = null,
    step: i32 = 0,
    value: i32 = 0,
    offset: usize = 0,

    // The line cursor points just past the last forecast ID. Keep a
    // partial line across verifier blocks, even in long repeated runs.
    fn fill(self: *LineEdit, prompt: []const u32, numbers: *const Numbers, out: []u32) usize {
        const newline = numbers.newline orelse return 0;
        var done: usize = 0;
        while (done < out.len and self.source < prompt.len) {
            const rest = prompt[self.source..];
            const n = std.mem.findScalar(u32, rest[0..@min(limit + 1, rest.len)], newline) orelse break;
            if (n < 8) break;
            if (self.counter) |col| {
                if (self.value < 0 or self.value >= numbers.ids.len) break;
                self.extra[col] = numbers.ids[@intCast(self.value)];
                if (self.extra[col] == std.math.maxInt(u32)) break;
            }
            const line = rest[0..n];
            const extra = self.extra[0..self.len];
            const first = if (self.prefix) extra else line;
            const last = if (self.prefix) line else extra;
            const length = first.len + last.len + 1;
            if (self.offset >= length) break;
            const take = @min(length - self.offset, out.len - done);
            for (out[done..][0..take], self.offset..) |*id, i| {
                id.* = if (i < first.len) first[i] else if (i + 1 < length) last[i - first.len] else newline;
            }
            self.offset += take;
            done += take;
            if (self.offset == length) {
                self.source += line.len + 1;
                self.value += self.step;
                self.offset = 0;
            }
        }
        return done;
    }

    fn expand(self: *LineEdit, prompt: []const u32, tail: []const u32, before: []const u32, after: []const u32, numbers: *const Numbers, out: []u32) ?[]const u32 {
        @memcpy(self.extra[0..after.len], after);
        for (before, after, 0..) |x, y, col| {
            if (x == y) continue;
            if (self.counter != null) return null;
            const first = numbers.value(x) orelse return null;
            const second = numbers.value(y) orelse return null;
            self.step = second - first;
            if (@abs(self.step) != 1) return null;
            self.counter = col;
            self.value = second + self.step;
        }
        var check: [max_line]u32 = undefined;
        if (self.fill(prompt, numbers, check[0..tail.len]) != tail.len or !std.mem.eql(u32, check[0..tail.len], tail)) return null;
        const len = self.fill(prompt, numbers, out);
        return if (len >= 8) out[0..len] else null;
    }

    fn match(self: *LineEdit, prompt: []const u32, emitted: []const u32, numbers: *const Numbers, out: []u32) ?[]const u32 {
        const newline = numbers.newline orelse return null;
        if (emitted.len < 20 or out.len < 8) return null;
        const begin = emitted.len -| (3 * (max_line + 1));
        const recent = emitted[begin..];
        const end = std.mem.findScalarLast(u32, recent, newline) orelse return null;
        const mid = std.mem.findScalarLast(u32, recent[0..end], newline) orelse return null;
        const start = if (std.mem.findScalarLast(u32, recent[0..mid], newline)) |i| i + 1 else if (begin == 0) 0 else return null;
        const a = recent[start..mid];
        const b = recent[mid + 1 .. end];
        const tail = recent[end + 1 ..];
        if (@min(a.len, b.len) < 9 or @max(a.len, b.len, tail.len) > max_line) return null;

        for ([_]bool{ false, true }) |prefix| {
            // The unchanged end of the second line anchors a bounded search.
            const off = if (prefix) b.len - 8 else 0;
            const key = b[off..][0..8];
            const pivot = std.mem.findScalar(u32, key, std.mem.max(u32, key)).?;
            var pos: usize = 0;
            for (0..32) |_| {
                const hit = std.mem.findScalarPos(u32, prompt, pos, key[pivot]) orelse break;
                pos = hit + 1;
                if (hit < pivot or prompt.len - (hit - pivot) < key.len or !std.mem.eql(u32, prompt[hit - pivot ..][0..8], key)) continue;
                const top = @min(max_extra, @min(a.len, b.len) - 8);
                for (1..top + 1) |k| {
                    const len_a = a.len - k;
                    const len_b = b.len - k;
                    if (@max(len_a, len_b) > limit) continue;
                    const offset = if (prefix) len_b - 8 else 0;
                    if (hit < pivot + offset + len_a + 1) continue;
                    const second = hit - pivot - offset;
                    const first = second - len_a - 1;
                    const next = second + len_b + 1;
                    if (next >= prompt.len or prompt[second - 1] != newline or prompt[next - 1] != newline) continue;
                    const x = if (prefix) a[k..] else a[0..len_a];
                    const y = if (prefix) b[k..] else b[0..len_b];
                    if (std.mem.eql(u32, x, y) or !std.mem.eql(u32, prompt[first..][0..len_a], x) or
                        !std.mem.eql(u32, prompt[second..][0..len_b], y)) continue;
                    const extra_a = if (prefix) a[0..k] else a[len_a..];
                    const extra_b = if (prefix) b[0..k] else b[len_b..];
                    self.* = .{ .source = next, .prefix = prefix, .len = k };
                    if (self.expand(prompt, tail, extra_a, extra_b, numbers, out)) |span| return span;
                }
            }
        }
        return null;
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

const Forecast = union(enum) { columns: Rule, lines: LineEdit };

/// Search only the emitted suffix. Bound source scans even on repetitive
/// input, and fall back to the assistant on weak or ambiguous evidence.
pub fn predict(prompt: []const u32, emitted: []const u32, numbers: *const Numbers, out: []u32) ?[]const u32 {
    var rule: Forecast = undefined;
    return detect(prompt, emitted, numbers, out, &rule);
}

fn detect(prompt: []const u32, emitted: []const u32, numbers: *const Numbers, out: []u32, rule: *Forecast) ?[]const u32 {
    rule.* = .{ .lines = undefined };
    if (rule.lines.match(prompt, emitted, numbers, out)) |span| return span;
    rule.* = .{ .columns = .{} };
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
            if (rows.match(prompt, numbers, out, &searches, &rule.columns)) |span| return span;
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
    rule: Forecast = undefined,

    pub fn continuation(self: *Cursor, prompt: []const u32, emitted: []const u32, numbers: *const Numbers) ?[]const u32 {
        if (self.len >= 8 and emitted.len >= self.start) {
            const n = emitted.len - self.start;
            if (n <= self.len and std.mem.eql(u32, emitted[self.start..], self.forecast[0..n])) {
                // Roll the window only after verifying the whole intervening
                // span. Allow for up to three ordinary tokens after a
                // verifier block when an attention split clips the next
                // step below editStep's minimum width.
                if (self.len == self.forecast.len and self.len - n < block_rows + 3) {
                    self.start = emitted.len;
                    self.skip += n;
                    const keep = self.len - n;
                    std.mem.copyForwards(u32, self.forecast[0..keep], self.forecast[n..self.len]);
                    const more = self.forecast[keep..];
                    self.len = keep + switch (self.rule) {
                        .columns => |*cols| cols.fill(prompt, numbers, self.skip + keep, more),
                        .lines => |*lines| lines.fill(prompt, numbers, more),
                    };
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

test "Glimmer edits carry variable-length lines and an optional descending counter" {
    const nl = 1;
    var nums: Numbers = .{ .newline = nl };
    for (nums.ids[0..41], 0..) |*id, i| id.* = @intCast(9700 - 13 * i);
    for ([_]bool{ false, true }) |prefix| {
        var source: [2000]u32 = undefined;
        var output: [2000]u32 = undefined;
        var p: usize = 0;
        var n: usize = 0;
        var first_pair: usize = 0;
        for (0..36) |row| {
            const len = 8 + (7 * row) % 34;
            const line = source[p..][0..len];
            for (line, p..) |*id, i| id.* = @intCast(100 + i);
            const extra = [_]u32{ 51, nums.ids[40 - row] };
            const head: []const u32 = if (prefix) &extra else line;
            const tail: []const u32 = if (prefix) line else &extra;
            @memcpy(output[n..][0..head.len], head);
            n += head.len;
            @memcpy(output[n..][0..tail.len], tail);
            n += tail.len;
            output[n] = nl;
            n += 1;
            p += len;
            source[p] = nl;
            p += 1;
            if (row == 1) first_pair = n;
        }
        var cursor: Cursor = .{};
        try std.testing.expectEqual(null, cursor.continuation(source[0..p], output[0 .. first_pair - 1], &nums));
        // Begin partway through line three. More than 32 different
        // positions must survive even if a fresh search would give up.
        var at = first_pair + 4;
        while (at + 8 <= n) {
            const offer = cursor.continuation(source[0..p], output[0..at], &nums) orelse return error.LostLineEdit;
            try std.testing.expectEqualSlices(u32, output[at..][0..offer.len], offer);
            at += @min(offer.len, 29 + (at % 7));
        }
        try std.testing.expect(cursor.skip > 768);
        // A changed token inside a partially emitted line invalidates the
        // inferred operation, including on a fresh lookup.
        cursor = .{};
        _ = cursor.continuation(source[0..p], output[0..first_pair], &nums).?;
        output[first_pair + 2] = 0;
        try std.testing.expectEqual(null, cursor.continuation(source[0..p], output[0 .. first_pair + 4], &nums));
    }
}

test "Glimmer edits require two distinct complete source lines and a bounded affix" {
    const x = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107 };
    const y = [_]u32{ 80, 81, 82, 83, 84, 85, 86, 87, 88 };
    const nl = [_]u32{5};
    const prompt = x ++ nl ++ y ++ nl ++ x ++ nl;
    var nums: Numbers = .{ .newline = nl[0] };
    nums.ids[1..4].* = .{ 20, 25, 21 };
    var out: [31]u32 = undefined;
    const with_tag = x ++ .{11} ++ nl ++ y ++ .{11} ++ nl;
    try std.testing.expectEqualSlices(u32, &(x ++ .{11} ++ nl), predict(&prompt, &with_tag, &nums, &out).?);
    try std.testing.expectEqual(null, predict(&prompt, &with_tag, &.{}, &out));
    try std.testing.expectEqual(null, predict(&(x ++ nl ++ x ++ nl ++ y ++ nl), &((x ++ .{11} ++ nl) ** 2), &nums, &out));
    try std.testing.expectEqual(null, predict(&prompt, &(x ++ .{20} ++ nl ++ y ++ .{21} ++ nl), &nums, &out));
    try std.testing.expectEqual(null, predict(&prompt, &(x ++ .{25} ++ nl ++ y ++ .{21} ++ nl), &nums, &out));
    try std.testing.expectEqual(null, predict(prompt[0 .. prompt.len - 1], &with_tag, &nums, &out));
}
