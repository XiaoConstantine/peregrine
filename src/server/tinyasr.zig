//! One reusable recognizer behind Speech.busy. Every operation owns the
//! slot until the entire reply has been drained or the worker has been reaped.
const std = @import("std");
const audio = @import("../api/audio.zig");
const Worker = @import("speech_process.zig");
const Self = @This();
const A = std.mem.Allocator;
const Io = std.Io;
const S = []const u8;

path: []u8,
inode: Io.File.INode = 0,
io: Io,
idle: ?Io.Future(?Worker) = null,

// Multiple versions of the adapter can share the same verified assets.
pub fn init(a: A, io: Io) !Self {
    const home = std.mem.span(std.c.getenv("HOME") orelse return error.SpeechUnavailable);
    if (!std.fs.path.isAbsolute(home)) return error.SpeechUnavailable;
    const Sha = std.crypto.hash.sha2.Sha256;
    var bundle: [32]u8 = undefined;
    var worker: [32]u8 = undefined;
    Sha.hash(@embedFile("tinyasr/lock.json"), &bundle, .{});
    // Same order and separators as ADAPTER in scripts/tinyasr_setup.py.
    var sha = Sha.init(.{});
    inline for (.{ "worker.rs", "live.rs", "live.patch", "tiles.rs", "tiles.c", "tiles.patch", "front.rs", "voice.rs" }, 0..) |name, i| {
        if (i != 0) sha.update("\x00");
        sha.update(@embedFile("tinyasr/" ++ name));
    }
    sha.final(&worker);
    var self: Self = .{ .io = io, .path = try std.fmt.allocPrint(a, "{s}/.cache/peregrine/tinyasr/{s}/dictate-{s}", .{
        home, std.fmt.bytesToHex(bundle, .lower), std.fmt.bytesToHex(worker, .lower),
    }) };
    errdefer self.deinit(a);
    var w = try self.acquire(null);
    errdefer w.deinit();
    try begin(&w, .check, "auto", 0);
    try self.complete(&w);
    return self;
}

pub fn deinit(self: *Self, a: A) void {
    if (self.takeIdle()) |idle| {
        var w = idle;
        w.deinit();
    }
    a.free(self.path);
}

// Ownership moves to a cancellable timer. Cancel waits for it to finish,
// so an arrival at expiry gets either a live helper or a clean start.
// No request or pointer into the server is held by the timer.
fn expire(worker: Worker, delay: Io.Duration) ?Worker {
    var owned = worker;
    owned.io.sleep(delay, .awake) catch return owned;
    owned.deinit();
    return null;
}

fn takeIdle(self: *Self) ?Worker {
    if (self.idle) |*timer| {
        defer self.idle = null;
        return timer.cancel(self.io);
    }
    return null;
}

pub fn acquire(self: *Self, client: ?std.posix.fd_t) !Worker {
    const stat = Io.Dir.cwd().statFile(self.io, self.path, .{ .follow_symlinks = false }) catch return error.SpeechUnavailable;
    if (stat.kind != .file) return error.SpeechUnavailable;
    if (self.takeIdle()) |idle| {
        var w = idle;
        if (self.inode == stat.inode and w.resumeRequest(client)) return w;
        w.deinit();
    }
    self.inode = stat.inode;
    return Worker.start(self.io, &.{ self.path, "serve" }, client);
}

// The six-byte request header precedes one file or a sequence of framed
// live chunks. Errors close the pipe with the helper's existing exit codes.
const Op = enum(u8) { check = 'C', live = 'L', pcm16 = 'S', float = 'F' };
pub fn begin(w: *Worker, op: Op, language: S, bytes: usize) !void {
    var header: [6]u8 = undefined;
    header[0] = @intFromEnum(op);
    header[1] = for ([_]S{ "auto", "en", "zh", "zh-Hant" }, 0..) |code, i| {
        if (std.mem.eql(u8, language, code)) break @intCast(i);
    } else return error.UnsupportedSpeechLocale;
    std.mem.writeInt(u32, header[2..], @intCast(bytes), .little);
    try w.send(&header);
}

pub fn complete(self: *Self, w: *Worker) !void {
    var size: [4]u8 = undefined;
    try w.readExact(&size);
    if (std.mem.readInt(u32, &size, .little) != 0) return error.SpeechRecognitionFailed;
    try w.park();
    self.idle = self.io.concurrent(expire, .{ w.*, .fromSeconds(60) }) catch {
        // No spare I/O task. Serve this reply and fall back to one-shot use.
        w.deinit();
        return;
    };
}

pub fn transcribe(self: *Self, a: A, clip: audio.Clip, pcm: S, signed: bool) !audio.Transcript {
    var w = try self.acquire(clip.client);
    errdefer w.deinit();
    try begin(&w, if (signed) .pcm16 else .float, clip.language, pcm.len);
    try w.send(pcm);
    var size: [4]u8 = undefined;
    try w.readExact(&size);
    const n = std.mem.readInt(u32, &size, .little);
    if (n == 0 or n > 65536 + 8) return error.SpeechRecognitionFailed;
    const bytes = try a.alloc(u8, n);
    defer a.free(bytes);
    try w.readExact(bytes);
    const i = std.mem.indexOfScalar(u8, bytes, '\n') orelse return error.SpeechRecognitionFailed;
    const lang = audio.tinyLanguage(bytes[0..i]) orelse return error.SpeechRecognitionFailed;
    if (!std.mem.eql(u8, bytes[0..i], lang) or
        (!std.mem.eql(u8, clip.language, "auto") and !std.mem.eql(u8, clip.language, lang))) return error.SpeechRecognitionFailed;
    const text = bytes[i + 1 ..];
    if (text.len == 0 or text.len > 65536 or !std.unicode.utf8ValidateSlice(text)) return error.SpeechRecognitionFailed;
    const result = try a.dupe(u8, text);
    errdefer a.free(result);
    try self.complete(&w);
    return .{ .language = lang, .text = result };
}

// Only the exact canonical PCM16 mono 16 kHz layout can take this path.
// Extra chunks, extended formats and malformed files go to AudioToolbox.
pub fn pcm16(bytes: S) !?S {
    const format = "WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data";
    if (bytes.len <= 44 or bytes.len % 2 != 0 or
        !std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..40], format) or
        std.mem.readInt(u32, bytes[4..8], .little) != bytes.len - 8 or
        std.mem.readInt(u32, bytes[40..44], .little) != bytes.len - 44) return null;
    if (bytes.len - 44 > 60 * 16000 * 2) return error.AudioTooLarge;
    return bytes[44..];
}

test "only canonical mono PCM16 WAV skips the system codec" {
    const t = std.testing;
    var wav = ("RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00" ++
        "\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x04\x00\x00\x00\x00\x80\xff\x7f").*;
    try t.expectEqualSlices(u8, &.{ 0, 128, 255, 127 }, (try pcm16(&wav)).?);
    for (0..44) |i| {
        wav[i] ^= 1;
        try t.expectEqual(null, try pcm16(&wav));
        wav[i] ^= 1;
    }
    for (0..wav.len) |n| try t.expectEqual(null, try pcm16(wav[0..n]));
}

test "an idle timer gives back a drained worker or reaps it on expiry" {
    const t = std.testing;
    var first = try Worker.start(t.io, &.{"/bin/cat"}, null);
    var idle = t.io.concurrent(expire, .{ first, .fromSeconds(30) }) catch |err| {
        first.deinit();
        return err;
    };
    var active = idle.cancel(t.io).?;
    {
        errdefer active.deinit();
        active.deadline = 0;
        try t.expect(active.resumeRequest(null));
        try active.send("alive");
        var bytes: [5]u8 = undefined;
        try active.readExact(&bytes);
        try t.expectEqualStrings("alive", &bytes);
        try active.park();
    }
    var timer = t.io.concurrent(expire, .{ active, .fromMilliseconds(10) }) catch |err| {
        active.deinit();
        return err;
    };
    try t.expect(timer.await(t.io) == null);
}

test "an idle helper with data left on the pipe cannot cross requests" {
    const t = std.testing;
    var w = try Worker.start(t.io, &.{"/bin/cat"}, null);
    defer w.deinit();
    try w.send("stale bytes");
    var one: [1]u8 = undefined;
    try w.readExact(&one);
    try t.expect(!w.resumeRequest(null));
}

test "parking a speech worker always checks its footprint" {
    const t = std.testing;
    var w = try Worker.start(t.io, &.{"/bin/cat"}, null);
    defer w.deinit();
    try w.send("x");
    var echo: [1]u8 = undefined;
    try w.readExact(&echo);
    // Trigger the real footprint gate without allocating hundreds of MiB.
    // A recent transfer check must not bypass it at handoff.
    w.limit = 1;
    try t.expectError(error.SpeechRecognitionFailed, w.park());
}
