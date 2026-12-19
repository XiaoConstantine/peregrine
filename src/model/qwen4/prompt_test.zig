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
    for ([_]usize{ 0, 1, 2, 8, 11, 32, 33, 63, 64, 65 }) |limit| {
        var t = Lookup.init(&input, limit);
        consume(&t, input[0..8]);
        try expect(t.next().len == @min(7, limit -| 1));
        t.append(9);
        try expect(t.next().len == @min(63, limit -| 1));
    }
}

test "continue a long copy past the old boundary and relearn a change" {
    var input: [100]u32 = undefined;
    for (&input, 0..) |*token, i| token.* = @intCast(i);
    var t = Lookup.init(&input, 64);
    consume(&t, input[0..12]);
    try std.testing.expectEqualSlices(u32, input[12..75], t.next());
    consume(&t, input[12..68]);
    t.append(999);
    consume(&t, input[69..72]);
    try std.testing.expectEqualSlices(u32, input[72..], t.next());
    try expect(t.used == 1);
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

test "verified suffix replacements retain the left context given in the prompt" {
    const input = [_]u32{ 8, 9, 0, 8, 40, 41, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 7, 9, 8, 9, 6, 9, 16, 17, 18, 7, 9, 6, 9, 8, 9 };
    var t = Lookup.init(&input, 32);
    consume(&t, input[7..15]);
    try expect(t.next().len == 7);
    consume(&t, &.{ 40, 41, 10, 11, 12 });
    try std.testing.expectEqualSlices(u32, &.{ 7, 9, 8, 40, 41, 6, 9, 16, 17, 18, 7, 9, 6, 9, 8, 40, 41 }, t.next());
    consume(&t, &.{ 7, 9, 8, 40, 41, 6, 40, 41, 16, 17, 18 });
    try std.testing.expectEqualSlices(u32, &.{ 7, 9, 6, 40, 41, 8, 40, 41 }, t.next());
}

test "start a full proposal when the entire recent history already matches" {
    const input = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 } ++ [_]u32{13} ** 40;
    var t = Lookup.init(&input, 32);
    consume(&t, input[0..12]);
    try expect(t.next().len == 31);
}

const Repeater = @import("repeat.zig").Repeater;

// Only decimal digits have a fixed tokenizer encoding here. Use distinct
// artificial IDs above the digit range for the separators.
fn encode(c: u8) u32 {
    return if (std.ascii.isDigit(c)) 15 + @as(u32, c - '0') else 100 + @as(u32, c);
}

fn append(r: *Repeater, text: []const u8) void {
    for (text) |c| r.append(encode(c));
}

fn starts(r: *Repeater, expected: []const u8) !void {
    r.feedback(8, 8);
    const result = r.next();
    try expect(result.len <= 63 and result.len >= expected.len);
    for (expected, 0..) |c, i| try std.testing.expectEqual(encode(c), result[i]);
}

test "predict increasing and decreasing counters across a decimal boundary" {
    var r: Repeater = .{};
    append(&r, "head: 6,16;7,14;8,12;9,10;1");
    try starts(&r, "0,8;11,6;12,4;13,2;14,0;");
    // Only verified tokens enter the history. A divergent prefix must
    // invalidate the remaining guessed digits of the current field.
    append(&r, "2");
    try expect(r.next().len == 0);
}

test "preserve leading zeros and periodic literal fields" {
    var r: Repeater = .{};
    append(&r, "001A;002B;003A;004B;005A;006B;007A;008B;");
    try starts(&r, "009A;010B;011A;012B;");
    append(&r, "00");
    try starts(&r, "9A;010B;011A;012B;");
}

test "prefer a longer period which accounts for resetting counters" {
    var r: Repeater = .{};
    append(&r, "1,0;1,1;1,2;1,3;2,0;2,1;2,2;2,3;3,0;3,1;3,2;3,3;4,0;4,1;4,2;4,3;");
    try starts(&r, "5,0;5,1;5,2;5,3;6,0;");
}

test "require several verified cycles and reset after an oversized integer" {
    var r: Repeater = .{};
    append(&r, "z0,3;z1,5;z2,7;");
    try expect(r.next().len == 0);
    append(&r, "z3,9;");
    try starts(&r, "z4,11;");
    append(&r, "z4000000000000000000000000000000;");
    try expect(r.next().len == 0);
    for (0..1000) |_| append(&r, "aba");
    try starts(&r, "abaabaaba");
}

test "bound integer prediction without wrapping" {
    var r: Repeater = .{};
    append(&r, "999999996=n;999999997=n;999999998=n;999999999=n;");
    try expect(r.next().len == 0);
}

test "the left context can have a different word boundary in a new occurrence" {
    const input = [_]u32{ 8, 40, 41, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 6, 9, 5, 9, 7, 9, 8, 9 };
    var t = Lookup.init(&input, 32);
    t.pieces = &.{ "", "", "", "", "", ".alpha", "alpha", " beta", " alpha" };
    consume(&t, input[4..12]);
    try expect(t.next().len == 7);
    consume(&t, &.{ 40, 41, 10, 11, 12 });
    try std.testing.expectEqualSlices(u32, &.{ 6, 40, 41, 5, 40, 41, 7, 9, 8, 40, 41 }, t.next());
}

test "require a verified probe before widening a repeated proposal" {
    var r: Repeater = .{};
    append(&r, "1,test;2,test;3,test;4,test;");
    try expect(r.next().len == 7);
    r.feedback(8, 8);
    const full = r.next();
    try expect(full.len == 63);
    const pattern = "5,test;6,test;7,test;8,test;9,test;10,test;11,test;12,test;13,test;";
    for (full, pattern[0..full.len]) |id, c| try std.testing.expectEqual(encode(c), id);
    r.feedback(64, 33);
    try expect(r.next().len == 7);
}

test "only treat single-digit tokens as decimal places on the expected vocabulary" {
    var pieces: [25][]const u8 = @splat("");
    for ("0123456789", 15..) |_, i| pieces[i] = "0123456789"[i - 15 .. i - 14];
    try expect(Repeater.supported(&pieces));
    try expect(!Repeater.supported(pieces[0..24]));
    pieces[20] = "55";
    try expect(!Repeater.supported(&pieces));
}
