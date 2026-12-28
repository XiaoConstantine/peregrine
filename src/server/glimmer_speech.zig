//! Speech runs outside the generation queue. One short-lived helper
//! processes an in-memory clip at a time. Only final UTF-8 comes back.
const std = @import("std");
const audio = @import("../api/audio.zig");
const api_error = @import("../api/error.zig");
const errors = @import("errors.zig");
const helper = @import("build_options").speech_helper;
const Self = @This();
const A = std.mem.Allocator;
const S = []const u8;
const Io = std.Io;

io: Io,
locale: S,
busy: Io.Mutex = .init,

pub fn start(a: A, io: Io, locale: S) !Self {
    if (helper.len == 0) {
        std.log.err("--glimmer-speech requires ./peregrine serve --model glimmer --glimmer-speech {s} or a build with -Dspeech=true.", .{locale});
        return error.SpeechNotBuilt;
    }
    const reply = invoke(a, io, helper, "check", locale, "") catch |err| {
        std.log.err("Local speech unavailable for {s}. Check macOS 26+, the installed language and the peregrine-speech helper. No assets were requested.", .{locale});
        return err;
    };
    a.free(reply);
    return .{ .io = io, .locale = locale };
}

pub fn backend(self: *Self) audio.Backend {
    return .{ .locale = self.locale, .ptr = self, .transcribe = transcribe };
}

fn transcribe(ptr: *anyopaque, a: A, clip: audio.Clip) ![]u8 {
    const self: *Self = @ptrCast(@alignCast(ptr));
    if (!self.busy.tryLock()) return error.SpeechBusy;
    defer self.busy.unlock(self.io);
    return invoke(a, self.io, helper, @tagName(clip.kind), self.locale, clip.bytes);
}

fn checkTerm(term: std.process.Child.Term) !void {
    if (term != .exited) return error.SpeechRecognitionFailed;
    switch (term.exited) {
        0 => {},
        64 => return error.SpeechUnavailable,
        65 => return error.InvalidAudio,
        66 => return error.AudioTooLarge,
        67 => return error.NoSpeech,
        else => return error.SpeechRecognitionFailed,
    }
}

fn invoke(a: A, io: Io, path: S, operation: S, locale: S, bytes: S) ![]u8 {
    // No shell, no client filenames, no temporary recordings and no
    // diagnostic text from the recognizer in the server's logs.
    var child = std.process.spawn(io, .{
        .argv = &.{ path, operation, locale },
        .stdin = if (bytes.len == 0) .ignore else .pipe,
        .stdout = .pipe,
        .stderr = .ignore,
    }) catch return error.SpeechUnavailable;
    defer child.kill(io);
    if (child.stdin) |input| {
        // A helper crash or timeout must not take down the HTTP server.
        if (std.c.fcntl(input.handle, std.c.F.SETNOSIGPIPE, @as(c_int, 1)) < 0)
            return error.SpeechRecognitionFailed;
        input.writeStreamingAll(io, bytes) catch return error.SpeechRecognitionFailed;
        input.close(io);
        child.stdin = null;
    }
    var buffer: [4096]u8 = undefined;
    var reader = child.stdout.?.readerStreaming(io, &buffer);
    const out = reader.interface.allocRemaining(a, .limited(65536)) catch return error.SpeechRecognitionFailed;
    errdefer a.free(out);
    try checkTerm(child.wait(io) catch return error.SpeechRecognitionFailed);
    if (bytes.len != 0 and out.len == 0) return error.NoSpeech;
    if (!std.unicode.utf8ValidateSlice(out)) return error.SpeechRecognitionFailed;
    return out;
}

pub fn serve(a: A, req: *std.http.Server.Request, caps: errors.TokenCaps, configured: ?audio.Backend) !void {
    if (req.head.method != .POST) return errors.respondMethodNotAllowed(a, req);
    const service = configured orelse return api_error.respondJsonAndClose(a, req, .bad_request, "audio_disabled", "Start Glimmer with --glimmer-speech LOCALE to enable local speech.");
    if (req.head.content_length) |n| if (n > audio.multipart_limit) return errors.respondRequestBodyTooLarge(a, req, .chat);
    const boundary = audio.Boundary.parse(req.head.content_type) catch
        return api_error.respondJsonAndClose(a, req, .bad_request, "invalid_multipart", "Use multipart/form-data with a boundary and one audio file.");
    var buf: [16384]u8 = undefined;
    const reader = try req.readerExpectContinue(&buf);
    const body = reader.allocRemaining(a, .limited(audio.multipart_limit)) catch |err| switch (err) {
        error.StreamTooLong => return errors.respondRequestBodyTooLarge(a, req, .chat),
        else => return err,
    };
    defer a.free(body);
    const form = audio.form(&boundary, body, service.locale) catch |err|
        return errors.respondRequestError(a, req, caps, .chat, err);
    const text = service.transcribe(service.ptr, a, form.file) catch |err|
        return errors.respondRequestError(a, req, caps, .chat, err);
    defer a.free(text);
    const common = api_error.cors_headers ++ [_]std.http.Header{
        .{ .name = "cache-control", .value = "no-store" },
        .{ .name = "x-peregrine-speech", .value = "apple-speech" },
    };
    const plain = common ++ [_]std.http.Header{.{ .name = "content-type", .value = "text/plain; charset=utf-8" }};
    const json = common ++ [_]std.http.Header{.{ .name = "content-type", .value = "application/json" }};
    if (form.text) return req.respond(text, .{ .keep_alive = true, .extra_headers = &plain });
    const payload = try std.json.Stringify.valueAlloc(a, .{ .text = text }, .{});
    defer a.free(payload);
    try req.respond(payload, .{ .keep_alive = true, .extra_headers = &json });
}

test "local speech failures and simultaneous input are bounded without opening a recognizer" {
    const t = std.testing;
    try t.expectError(error.SpeechUnavailable, checkTerm(.{ .exited = 64 }));
    try t.expectError(error.InvalidAudio, checkTerm(.{ .exited = 65 }));
    try t.expectError(error.AudioTooLarge, checkTerm(.{ .exited = 66 }));
    try t.expectError(error.NoSpeech, checkTerm(.{ .exited = 67 }));
    try t.expectError(error.SpeechRecognitionFailed, checkTerm(.{ .exited = 68 }));
    var self = Self{ .io = t.io, .locale = "en-US" };
    try t.expect(self.busy.tryLock());
    defer self.busy.unlock(t.io);
    try t.expectError(error.SpeechBusy, transcribe(&self, t.allocator, .{ .bytes = "ignored", .kind = .wav }));
}

test "the speech helper transport pipes bytes without relying on speech assets" {
    const t = std.testing;
    const out = try invoke(t.allocator, t.io, "/usr/bin/tr", "a", "b", "audio clip");
    defer t.allocator.free(out);
    try t.expectEqualStrings("budio clip", out);
    try t.expectError(error.SpeechRecognitionFailed, invoke(t.allocator, t.io, "/usr/bin/false", "a", "b", "z" ** 131072));
}

test "transcriptions accept binary forms, return JSON or text, and fail closed without local speech" {
    const t = std.testing;
    const a = t.allocator;
    const Fake = struct {
        fn recognize(ptr: *anyopaque, alloc: A, clip: audio.Clip) ![]u8 {
            const calls: *usize = @ptrCast(@alignCast(ptr));
            calls.* += 1;
            try t.expectEqual(audio.Kind.wav, clip.kind);
            try t.expectEqualStrings("RIFF\x04\x00\x00\x00WAVE", clip.bytes);
            return alloc.dupe(u8, "hi \"there\".");
        }
    };
    var calls: usize = 0;
    const fake: audio.Backend = .{ .locale = "en-US", .ptr = &calls, .transcribe = Fake.recognize };
    const upload = "--abc\r\nContent-Disposition: form-data; name=\"file\"; filename=\"ignore.wav\"\r\n\r\nRIFF\x04\x00\x00\x00WAVE\r\n";
    const Field = struct { format: S, enabled: bool = true, expected: S, ok: bool = true };
    for ([_]Field{
        .{ .format = "json", .expected = "{\"text\":\"hi \\\"there\\\".\"}" },
        .{ .format = "text", .expected = "hi \"there\"." },
        .{ .format = "srt", .expected = "unsupported_speech_field", .ok = false },
        .{ .format = "json", .enabled = false, .expected = "audio_disabled", .ok = false },
    }) |case| {
        const body = try std.mem.concat(a, u8, &.{ upload, "--abc\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n", case.format, "\r\n--abc--\r\n" });
        defer a.free(body);
        const query = try std.fmt.allocPrint(a, "POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=abc\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer a.free(query);
        var input = Io.Reader.fixed(query);
        var wire: Io.Writer.Allocating = .init(a);
        defer wire.deinit();
        var server = std.http.Server.init(&input, &wire.writer);
        var req = try server.receiveHead();
        try serve(a, &req, .{ .max_total = 1024, .default_new = 10, .max_new_cap = 128 }, if (case.enabled) fake else null);
        const res = wire.written();
        try t.expect(std.mem.startsWith(u8, res, if (case.ok) "HTTP/1.1 200" else "HTTP/1.1 400"));
        try t.expect(std.mem.indexOf(u8, res, case.expected) != null);
        if (case.ok) try t.expect(std.mem.indexOf(u8, res, "no-store") != null);
    }
    try t.expectEqual(2, calls);
}
