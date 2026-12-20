//! Compare the suffix of this request only. Responses and Messages have
//! already been normalized and the template has ordered results by call ID.
const std = @import("std");
const Value = std.json.Value;
const Allocator = std.mem.Allocator;

pub const Report = struct {
    identical_turns: u32,
    action: enum { sample } = .sample,
    /// Complete turns left out of the model's input, not the retained two.
    collapsed_turns: u32,
};

pub const Plan = struct {
    report: ?Report = null,
    /// Index of the first assistant message to omit. Never split a group
    /// of parallel calls and results or alter the client's message array.
    omit_from: usize = std.math.maxInt(usize),
};

const Call = struct {
    name: []const u8,
    arguments: Value,
    result: Value,
};

/// A turn is one assistant message and exactly one result for each call.
/// Stop at the first different or incomplete turn, including any new user
/// message. IDs associate results within a turn but change across turns.
pub fn plan(gpa: Allocator, messages: []const Value, threshold: u32) !Plan {
    if (threshold < 2 or messages.len / 2 < threshold) return .{};
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var end = messages.len;
    const last = try previous(arena.allocator(), messages, &end) orelse return .{};
    const commentary = messages[end].object.get("content") orelse .null;
    var count: u32 = 1;
    var copies: u32 = 1;
    turns: while (end > 0) {
        var scratch = std.heap.ArenaAllocator.init(gpa);
        defer scratch.deinit();
        const prior = try previous(scratch.allocator(), messages, &end) orelse break;
        if (prior.len != last.len) break;
        for (prior, last) |a, b| {
            if (!std.mem.eql(u8, a.name, b.name) or !same(a.arguments, b.arguments, 0) or !same(a.result, b.result, 0))
                break :turns;
        }
        // Changed commentary still merits sampling, but never discard a
        // distinct visible message. Only shorten the identical suffix.
        if (copies == count and same(messages[end].object.get("content") orelse .null, commentary, 0)) copies += 1;
        count += 1;
    }
    if (count < threshold) return .{};
    // A matched turn has one assistant message and last.len results.
    // Keep the earliest two copies for the longest reusable prefix.
    const removed = copies -| 2;
    return .{
        .report = .{ .identical_turns = count, .collapsed_turns = removed },
        .omit_from = messages.len - removed * (1 + last.len),
    };
}

fn role(message: Value, want: []const u8) bool {
    if (message != .object) return false;
    const value = message.object.get("role") orelse return false;
    return value == .string and std.mem.eql(u8, value.string, want);
}

fn previous(a: Allocator, messages: []const Value, end: *usize) !?[]Call {
    const stop = end.*;
    while (end.* > 0 and role(messages[end.* - 1], "tool")) end.* -= 1;
    if (stop == end.* or end.* == 0 or !role(messages[end.* - 1], "assistant")) return null;
    const results = messages[end.*..stop];
    end.* -= 1;
    const calls = messages[end.*].object.get("tool_calls") orelse return null;
    if (calls != .array or calls.array.items.len != results.len) return null;
    const turn = try a.alloc(Call, results.len);
    var ids: std.StringHashMapUnmanaged(void) = .empty;
    for (calls.array.items, results, turn) |item, result, *call| {
        if (item != .object) return null;
        const id = item.object.get("id") orelse .null;
        const reply_id = result.object.get("tool_call_id") orelse .null;
        if (id != .null or reply_id != .null) {
            if (id != .string or id.string.len == 0 or !same(id, reply_id, 0)) return null;
            if ((try ids.getOrPut(a, id.string)).found_existing) return null;
        }
        const function = item.object.get("function") orelse item;
        if (function != .object) return null;
        const name = function.object.get("name") orelse return null;
        if (name != .string or name.string.len == 0) return null;
        // Chat can supply a JSON string. The other endpoints already
        // parsed it into a request-local object.
        var args = function.object.get("arguments") orelse .null;
        if (args == .string) {
            const raw = std.mem.trim(u8, args.string, " \n\r\t");
            args = if (raw.len == 0) .null else std.json.parseFromSliceLeaky(Value, a, raw, .{}) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return null,
            };
        }
        if (args == .null) args = .{ .object = .empty };
        if (args != .object) return null;
        call.* = .{ .name = name.string, .arguments = args, .result = result.object.get("content") orelse .null };
    }
    return turn;
}

/// Map order and JSON whitespace are immaterial. Preserve array order,
/// types and every byte in strings. Decline deeply nested comparisons.
fn same(a: Value, b: Value, depth: usize) bool {
    if (depth > 64 or std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
    switch (a) {
        .null => return true,
        .bool => return a.bool == b.bool,
        .integer => return a.integer == b.integer,
        .float => return a.float == b.float,
        .string => return std.mem.eql(u8, a.string, b.string),
        .number_string => return std.mem.eql(u8, a.number_string, b.number_string),
        .array => |items| {
            if (items.items.len != b.array.items.len) return false;
            for (items.items, b.array.items) |l, r| if (!same(l, r, depth + 1)) return false;
        },
        .object => |obj| {
            if (obj.count() != b.object.count()) return false;
            var it = obj.iterator();
            while (it.next()) |entry| {
                const other = b.object.get(entry.key_ptr.*) orelse return false;
                if (!same(entry.value_ptr.*, other, depth + 1)) return false;
            }
        },
    }
    return true;
}
