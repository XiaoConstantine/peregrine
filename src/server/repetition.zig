//! Exact suffix cycles in one generated block. The connection already owns
//! both the accepted IDs and the decoded text. No hashes, vocabulary scans,
//! per-token allocations or GPU synchronization.
const std = @import("std");

pub const Reason = enum { repetition, reasoning_budget, unclosed_thought, no_answer };
pub const Hit = struct {
    at_token: usize,
    reason: Reason = .repetition,
    period: ?usize = null,
};
pub const Report = struct {
    closed_thinking: ?Hit = null,
    stopped: ?Hit = null,
};

const stride = 8;
const max_period = 1024;

/// Use the effective output cap after clamping to the remaining context.
/// An explicit limit can shorten the thought even on a small request. A
/// forced close needs one slot for the marker and at least one for a reply.
pub fn thinkingLimit(cap: usize, options: struct {
    max_tokens: ?u32 = null,
    tools: bool = false,
    guard: bool = true,
}) ?usize {
    const reserve = if (options.guard and cap >= 1024) @min(2048, cap / 8) else 0;
    // Long tool arguments can exceed 2K. Grow the automatic reserve to
    // 4K before giving thoughts more than 12K. Leave short turns alone.
    const automatic = if (options.guard and options.tools) @max(12 * 1024, cap -| 4096) else cap;
    const limit = @min(cap - reserve, options.max_tokens orelse automatic);
    return if (limit < cap -| 1) limit else null;
}

pub const Detector = struct {
    // Back off on a deliberate copy, table or source listing. A block change
    // resets the detector, even when it happens in the middle of a token.
    next: usize = 0,
    copy: ?struct { output: usize, input: usize } = null,

    /// IDs from the current block only. text can include earlier material
    /// from the same channel. Return the *shortest* matching period.
    pub fn check(self: *Detector, ids: []const u32, thinking: bool, text: []const u8, prompt: []const u32) ?usize {
        const n = ids.len;
        const minimum: usize = if (thinking) 256 else 384;
        if (n < minimum or n < self.next) return null;
        self.next = n + stride;
        if (self.copy) |*copy| {
            const added = ids[copy.output..];
            if (std.mem.startsWith(u32, prompt[copy.input..], added)) {
                copy.output = n;
                copy.input += added.len;
                return null;
            }
            self.copy = null;
        }
        const last = ids[n - 1];
        for (1..@min(max_period, n / 2) + 1) |p| {
            // Require 2.5 consecutive copies in reasoning, four in an answer.
            // Short refrains must also cover a substantial window.
            const required = @max(minimum, if (thinking) 2 * p + (p + 1) / 2 else 4 * p);
            if (required > n) break;
            if (last != ids[n - p - 1]) continue;
            const start = n - required;
            if (!std.mem.eql(u32, ids[start .. n - p], ids[start + p ..])) continue;
            // List-shaped thoughts and unclosed fences are just as prone
            // to looping as prose. Protect structured *output* only.
            if (!thinking and structured(text, required)) {
                self.next = n + 64;
                return null;
            }
            // A passage may itself contain repeated text. Protect the
            // copy only while the prompt can account for the whole run.
            if (prompt.len >= required) {
                var first = start;
                while (first > 0 and ids[first - 1] == ids[first + p - 1]) first -= 1;
                if (std.mem.indexOf(u32, prompt, ids[first..])) |pos| {
                    self.copy = .{ .output = n, .input = pos + n - first };
                    return null;
                }
            }
            return p;
        }
        return null;
    }
};

fn structured(text: []const u8, required: usize) bool {
    // Exact rows and repeated lines in code are common even when the whole
    // block isn't in the input. Inspect complete lines, never the partial tail.
    if (std.mem.count(u8, text, "```") % 2 != 0 or std.mem.count(u8, text, "~~~") % 2 != 0) return true;
    const end = std.mem.lastIndexOfScalar(u8, text, '\n') orelse return false;
    // An embedded list in a longer repeating paragraph must not exempt
    // the whole paragraph. Every token covers at least one byte.
    var covered = text.len - end - 1;
    if (covered >= required and !structuredLine(text[end + 1 ..])) return false;
    var rows = std.mem.splitBackwardsScalar(u8, text[0..end], '\n');
    var count: usize = 0;
    while (rows.next()) |row| {
        covered += row.len + 1;
        const line = std.mem.trim(u8, row, " \t\r");
        if (line.len == 0) continue;
        if (!structuredLine(line)) return false;
        count += 1;
        if (count >= 4 and covered >= required) return true;
    }
    return count >= 4;
}

fn structuredLine(s: []const u8) bool {
    if (std.mem.indexOfAny(u8, s, "|\t") != null) return true;
    if (std.mem.countScalar(u8, s, ',') >= 2 and std.mem.indexOf(u8, s, ", ") == null) return true;
    if (std.mem.indexOfScalar(u8, ";{}]", s[s.len - 1]) != null) return true;
    if (std.mem.endsWith(u8, s, ")") and std.mem.indexOfScalar(u8, s, '(') != null) return true;
    for ([_][]const u8{ "- ", "* ", "+ ", "• ", "//", "# ", "return ", "const ", "let " }) |prefix| {
        if (std.mem.startsWith(u8, s, prefix)) return true;
    }
    var i: usize = 0;
    while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    return i > 0 and i + 1 < s.len and (s[i] == '.' or s[i] == ')') and s[i + 1] == ' ';
}

test "an exact 194-token reasoning cycle is caught within 500 tokens" {
    var ids: [1024]u32 = undefined;
    var d: Detector = .{};
    for (&ids, 0..) |*id, i| {
        id.* = @intCast(if (i < 19) 1000 + i else (i - 19) % 194);
        if (d.check(ids[0 .. i + 1], true, "a block of reasoning", &.{})) |p| {
            try std.testing.expectEqual(194, p);
            try std.testing.expect(i + 1 - 19 >= 485 and i + 1 - 19 <= 492);
            return;
        }
    }
    return error.MissingLoop;
}

test "reserve a bounded answer budget only on long requests" {
    try std.testing.expectEqual(null, thinkingLimit(96, .{}));
    try std.testing.expectEqual(896, thinkingLimit(1024, .{}).?);
    try std.testing.expectEqual(3584, thinkingLimit(4096, .{}).?);
    try std.testing.expectEqual(14336, thinkingLimit(16384, .{}).?);
    try std.testing.expectEqual(63488, thinkingLimit(65536, .{}).?);
}

test "an explicit thinking limit leaves the remainder for the answer" {
    for ([_]usize{ 16384, 65536 }) |cap| try std.testing.expectEqual(12288, thinkingLimit(cap, .{ .max_tokens = 12288 }).?);
    try std.testing.expectEqual(3584, thinkingLimit(4096, .{ .max_tokens = 12288 }).?);
    try std.testing.expectEqual(31, thinkingLimit(96, .{ .max_tokens = 31 }).?);
    try std.testing.expectEqual(null, thinkingLimit(2, .{ .max_tokens = 1 }));
    try std.testing.expectEqual(1, thinkingLimit(3, .{ .max_tokens = 1 }).?);
    try std.testing.expectEqual(null, thinkingLimit(16384, .{ .guard = false }));
    try std.testing.expectEqual(1024, thinkingLimit(16384, .{ .max_tokens = 1024, .guard = false }).?);
}

test "tool-enabled replies have room for arguments without reducing short thoughts" {
    for ([_]usize{ 96, 1024, 4096, 8192, 12288 }) |cap| {
        try std.testing.expectEqual(thinkingLimit(cap, .{}), thinkingLimit(cap, .{ .tools = true }));
    }
    for ([_]usize{ 14336, 15360, 16384 }) |cap| {
        try std.testing.expectEqual(12288, thinkingLimit(cap, .{ .tools = true }).?);
    }
    try std.testing.expectEqual(12289, thinkingLimit(16385, .{ .tools = true }).?);
    try std.testing.expectEqual(28672, thinkingLimit(32768, .{ .tools = true }).?);
    try std.testing.expectEqual(6144, thinkingLimit(32768, .{ .tools = true, .max_tokens = 6144 }).?);
    try std.testing.expectEqual(14336, thinkingLimit(16384, .{ .tools = true, .max_tokens = 16384 }).?);
    try std.testing.expectEqual(null, thinkingLimit(16384, .{ .tools = true, .guard = false }));
}

test "an open fence or list cannot suppress a reasoning cycle" {
    const ids = [_]u32{ 1, 2, 3, 4 } ** 64;
    inline for (.{ "- Think again.\n", "1. Check again.\n", "foo();\n", "~~~\n" ++ "again\n" ** 64 }) |line| {
        var d: Detector = .{};
        try std.testing.expectEqual(4, d.check(&ids, true, line ** 65, &.{}).?);
    }
}

test "cycles must be contiguous, substantial and exact" {
    var d: Detector = .{};
    var ids: [4096]u32 = undefined;
    for (&ids, 0..) |*id, i| {
        id.* = @intCast(if (i % 53 == 0) 100 + i else i % 53);
        try std.testing.expectEqual(null, d.check(ids[0 .. i + 1], true, "steps", &.{}));
    }
    @memset(&ids, 42);
    d = .{};
    try std.testing.expectEqual(null, d.check(ids[0..248], true, "one", &.{}));
    try std.testing.expectEqual(1, d.check(ids[0..256], true, "one", &.{}).?);
    try std.testing.expectEqual(null, d.check(ids[0..376], false, "one", &.{}));
    try std.testing.expectEqual(1, d.check(ids[0..384], false, "one", &.{}).?);
}

test "tables, repeated source lines, lists and verbatim copies are protected" {
    const ids = [_]u32{ 1, 2, 3, 4 } ** 256;
    inline for (.{ "| x | 1 |\n", "foo();\n", "1. task\n", "- entry\n", "x,42,done\n", "if (a) {\n", "print(x)\n" }) |line| {
        var d: Detector = .{};
        try std.testing.expectEqual(null, d.check(&ids, false, line ** 256 ++ "partial", &.{}));
    }
    var d: Detector = .{};
    try std.testing.expectEqual(null, d.check(&ids, false, "```zig\n" ++ "x\n" ** 256, &.{}));
    d = .{};
    const prose = "Copy me verbatim. " ** 256;
    try std.testing.expectEqual(null, d.check(&ids, false, prose, &ids));
    d = .{};
    try std.testing.expectEqual(4, d.check(&ids, false, prose, &.{}).?);
}

test "a copy that keeps looping past the original and prose below a table still stop" {
    const ids = [_]u32{ 11, 12 } ** 1024;
    var d: Detector = .{};
    for (1..1025) |n| try std.testing.expectEqual(null, d.check(ids[0..n], false, "copy", ids[0..1024]));
    try std.testing.expectEqual(2, d.check(ids[0..1032], false, "copy", ids[0..1024]).?);
    d = .{};
    const table = "|a|b|\n" ** 4;
    try std.testing.expectEqual(2, d.check(&ids, false, table ++ "again " ** 128, &.{}).?);
    d = .{};
    try std.testing.expectEqual(2, d.check(&ids, true, "First, second, third.\n" ** 128, &.{}).?);
}
