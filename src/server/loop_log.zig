//! Optional private evidence for Qwen4 guard interventions. Only the server
//! operator can open this file. The dashboard and clients never read it.
const std = @import("std");
const Io = std.Io;
const Report = @import("repetition.zig").Report;
const Log = @This();
const file_limit = 64 << 20;
const tail_limit = 1 << 20;

io: Io,
file: Io.File,
mutex: Io.Mutex = .init,
remaining: usize = file_limit,

pub fn create(io: Io, dir: Io.Dir, path: []const u8) !Log {
    return .{
        .io = io,
        .file = try dir.createFile(io, path, .{ .exclusive = true, .permissions = .fromMode(0o600) }),
    };
}

pub fn close(self: *Log) void {
    self.file.close(self.io);
}

pub const Entry = struct {
    request_id: u64,
    started_unix_ms: i64,
    endpoint: []const u8,
    output_tokens: usize,
    end_channel: []const u8,
    peregrine_loop: Report,
    reply: []const u8,
    omitted_bytes: usize = 0,

    fn tail(self: Entry) Entry {
        var result = self;
        var skip = self.reply.len -| tail_limit;
        if (skip != 0) {
            while (skip < self.reply.len and self.reply[skip] & 0xc0 == 0x80) skip += 1;
            result.omitted_bytes = skip;
            result.reply = self.reply[skip..];
        }
        return result;
    }
};

/// One JSON line per finished reply, including any unfinished tool markup.
/// An I/O failure must never turn a recovered answer into a failed request.
pub fn record(self: *Log, gpa: std.mem.Allocator, entry: Entry) void {
    if (entry.peregrine_loop.closed_thinking == null and entry.peregrine_loop.stopped == null) return;
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    if (self.remaining == 0) return;
    self.write(gpa, entry) catch |err| {
        self.remaining = 0;
        std.log.warn("Stopped writing --loop-log ({s}). Serving continues.", .{@errorName(err)});
    };
}

fn write(self: *Log, gpa: std.mem.Allocator, entry: Entry) !void {
    var buf = Io.Writer.Allocating.init(gpa);
    defer buf.deinit();
    try std.json.Stringify.value(entry.tail(), .{}, &buf.writer);
    try buf.writer.writeByte('\n');
    if (buf.written().len > self.remaining) return error.LoopLogFull;
    try self.file.writeStreamingAll(self.io, buf.written());
    self.remaining -= buf.written().len;
}

test "loop evidence is private, exclusive and bounded, with one line only on intervention" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var file = try create(io, tmp.dir, "sample.jsonl");
    defer file.close();
    try std.testing.expectEqual(0, (try file.file.stat(io)).permissions.toMode() & 0o077);
    var e: Entry = .{
        .request_id = 8,
        .started_unix_ms = 42,
        .endpoint = "responses",
        .output_tokens = 2311,
        .end_channel = "call",
        .peregrine_loop = .{},
        .reply = "ordinary turn",
    };
    file.record(a, e);
    try std.testing.expectEqual(0, try file.file.length(io));
    e.reply = "🙂\n</think><tool_call>\n\"quoted\"";
    e.peregrine_loop.stopped = .{ .at_token = 2311, .period = 150 };
    file.record(a, e);
    const n = try file.file.length(io);
    try std.testing.expectError(error.PathAlreadyExists, create(io, tmp.dir, "sample.jsonl"));
    const bytes = try tmp.dir.readFileAlloc(io, "sample.jsonl", a, .limited(4096));
    defer a.free(bytes);
    try std.testing.expectEqual(1, std.mem.count(u8, bytes, "\n"));
    const row = try std.json.parseFromSlice(Entry, a, bytes, .{});
    defer row.deinit();
    try std.testing.expectEqualDeep(e, row.value);
    file.remaining = 1;
    try std.testing.expectError(error.LoopLogFull, file.write(a, e));
    try std.testing.expectEqual(n, try file.file.length(io));
    const long = try a.alloc(u8, tail_limit + 1);
    defer a.free(long);
    @memset(long, 'a');
    @memcpy(long[0..4], "🙂");
    e.reply = long;
    try std.testing.expectEqual(4, e.tail().omitted_bytes);
    try std.testing.expect(std.unicode.utf8ValidateSlice(e.tail().reply));
}
