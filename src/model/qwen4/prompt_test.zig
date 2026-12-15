const std = @import("std");
const Lookup = @import("prompt.zig").Lookup;
const expect = std.testing.expect;
const source = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 8, 9, 10, 11, 12, 14 };

fn consume(table: *Lookup, tokens: []const u32) void {
    for (tokens) |id| table.append(id);
}

fn start() !Lookup {
    var t = Lookup.init(&source, 32);
    consume(&t, source[0..7]);
    try expect(t.next().len == 0);
    t.append(8);
    try std.testing.expectEqualSlices(u32, source[8..15], t.next());
    return t;
}

test "probe a short match then propose until the end of the prompt" {
    var t = try start();
    t.append(9);
    try std.testing.expectEqualSlices(u32, source[9..], t.next());
    consume(&t, source[9..]);
    try expect(t.next().len == 0);
}

test "replay only verified edits and discard a contradicted rule" {
    var t = try start();
    consume(&t, &.{ 40, 41, 10, 11 });
    try expect(t.next().len == 0);
    t.append(12);
    try std.testing.expectEqualSlices(u32, &.{ 13, 8, 40, 41, 10, 11, 12, 14 }, t.next());
    consume(&t, &.{ 13, 8, 40, 42 });
    try expect(t.used == 0);
    const other = try start();
    try expect(other.used == 0);
}

test "learn a pure insertion with the preceding token as an anchor" {
    var t = try start();
    consume(&t, &.{ 40, 9, 10, 11 });
    try std.testing.expectEqualSlices(u32, &.{ 12, 13, 8, 40, 9, 10, 11, 12, 14 }, t.next());
}

test "learn a pure deletion without making empty replacements" {
    var t = try start();
    consume(&t, &.{ 10, 11, 12 });
    try std.testing.expectEqualSlices(u32, &.{ 13, 8, 10, 11, 12, 14 }, t.next());
}

test "bound spans by both verifier capacity and the proposal buffer" {
    const input = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 } ++ [_]u32{9} ** 64;
    for ([_]usize{ 0, 1, 2, 8, 11, 32, 65 }) |limit| {
        var t = Lookup.init(&input, limit);
        consume(&t, input[0..8]);
        try expect(t.next().len == @min(7, limit -| 1));
        t.append(9);
        try expect(t.next().len == @min(31, limit -| 1));
    }
}

test "failed resynchronization can start another independent match" {
    var t = try start();
    consume(&t, &([_]u32{99} ** 30));
    try expect(t.next().len == 0);
    consume(&t, source[0..8]);
    try std.testing.expectEqualSlices(u32, source[8..15], t.next());
}

test "returning to the original text invalidates a rule without learning an identity" {
    var t = try start();
    consume(&t, &.{ 40, 41, 10, 11, 12, 13, 8, 9, 10, 11 });
    try expect(t.used == 0);
    try std.testing.expectEqualSlices(u32, &.{ 12, 14 }, t.next());
}

test "recent verified replacements displace the oldest when the table fills" {
    var input: [8 + 9 * 4 + 2]u32 = undefined;
    for (&input, 0..) |*id, i| id.* = @intCast(i + 1);
    input[input.len - 2] = 9;
    input[input.len - 1] = 41;
    var t = Lookup.init(&input, 32);
    consume(&t, input[0..8]);
    try expect(t.next().len == 7);
    for (0..9) |j| {
        const at = 9 + 4 * j;
        t.append(@intCast(90 + j));
        consume(&t, input[at..][0..3]);
    }
    try expect(t.used == 8);
    try std.testing.expectEqualSlices(u32, &.{ 9, 98 }, t.next());
}
