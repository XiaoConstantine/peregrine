//! SSE framing shared by Responses and Messages. A request owns its IDs and
//! sequence numbers. They must not restart at call_0 on each tool turn.
const std = @import("std");
const time = @import("../runtime/time.zig");
const utf8_prefix = @import("../utf8_prefix.zig");
const LoopReport = @import("../server/repetition.zig").Report;
const ToolLoop = @import("tool_loop.zig").Report;

var serial = std.atomic.Value(u64).init(0);

pub const Report = struct {
    loop: ?LoopReport = null,
    tool_loop: ?ToolLoop = null,
    seed: ?u64 = null,
};

/// Preserve the protocol's existing null fields and add the extension only
/// to an affected reply. Ordinary JSON and event payloads stay unchanged.
pub fn Final(comptime T: type) type {
    return struct {
        payload: T,
        report: Report,

        pub fn jsonStringify(self: @This(), j: *std.json.Stringify) !void {
            if (self.report.loop == null and self.report.seed == null and self.report.tool_loop == null) return j.write(self.payload);
            try j.beginObject();
            inline for (std.meta.fields(T)) |field| {
                try j.objectField(field.name);
                try j.write(@field(self.payload, field.name));
            }
            try appendReport(j, self.report);
            try j.endObject();
        }
    };
}

fn appendReport(j: *std.json.Stringify, report: Report) !void {
    if (report.loop) |loop| {
        try j.objectField("peregrine_loop");
        try j.write(loop);
    }
    if (report.tool_loop) |action| {
        try j.objectField("peregrine_tool_loop");
        try j.write(action);
    }
    if (report.seed) |n| {
        // A JSON number can lose precision in clients using binary64.
        try j.objectField("peregrine_seed");
        var buf: [20]u8 = undefined;
        try j.write(std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable);
    }
}

/// Only use with a value already validated or encoded by std.json.
pub const Json = struct {
    bytes: []const u8,

    pub fn jsonStringify(self: Json, j: *std.json.Stringify) !void {
        try j.beginWriteRaw();
        try j.writer.writeAll(self.bytes);
        j.endWriteRaw();
    }
};

pub const Identity = struct {
    created: u64,
    clock: u64,
    number: u64,

    pub fn init() Identity {
        return .{
            .created = @intCast(@divTrunc(time.unixNowMs(), 1000)),
            .clock = time.monotonicNowNs(),
            .number = serial.fetchAdd(1, .monotonic),
        };
    }

    pub fn id(self: Identity, a: std.mem.Allocator, prefix: []const u8, index: usize) ![]const u8 {
        return std.fmt.allocPrint(a, "{s}_{x}_{x}_{x}_{x}", .{ prefix, self.created, self.clock, self.number, index });
    }
};

pub fn emit(w: *std.Io.Writer, kind: []const u8, sequence: ?usize, fields: anytype) !void {
    return emitWithReport(w, kind, sequence, fields, .{});
}

pub fn emitWithReport(w: *std.Io.Writer, kind: []const u8, sequence: ?usize, fields: anytype, report: Report) !void {
    try w.print("event: {s}\ndata: ", .{kind});
    var j: std.json.Stringify = .{ .writer = w, .options = .{} };
    try j.beginObject();
    try j.objectField("type");
    try j.write(kind);
    if (sequence) |n| {
        try j.objectField("sequence_number");
        try j.write(n);
    }
    inline for (std.meta.fields(@TypeOf(fields))) |f| {
        try j.objectField(f.name);
        try j.write(@field(fields, f.name));
    }
    try appendReport(&j, report);
    try j.endObject();
    try w.writeAll("\n\n");
}

/// A token limit can cut a UTF-8 character. Match the replacement behavior
/// of Chat instead of letting the JSON writer turn a byte slice into an array.
pub fn utf8(a: std.mem.Allocator, bytes: []const u8) ![]const u8 {
    if (std.unicode.utf8ValidateSlice(bytes)) return bytes;
    var out: std.ArrayList(u8) = .empty;
    var rest = bytes;
    while (rest.len != 0) {
        const valid = utf8_prefix.validPrefixLen(rest);
        try out.appendSlice(a, rest[0..valid]);
        if (valid == rest.len) break;
        try out.appendSlice(a, "\u{fffd}");
        rest = rest[valid + 1 ..];
    }
    return out.items;
}
