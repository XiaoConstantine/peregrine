//! One short-lived CPU worker per clip or live dictation. Recognition and
//! codec I/O run outside the Glimmer queue. The server opens no audio device.
const std = @import("std");
const audio = @import("../api/audio.zig");
const api_error = @import("../api/error.zig");
const errors = @import("errors.zig");
const helper = @import("build_options").speech_helper;
const Worker = @import("speech_process.zig");
const Live = @import("speech_stream.zig");
const Self = @This();
const A = std.mem.Allocator;
const S = []const u8;
const Io = std.Io;

io: Io,
engine: audio.Engine,
locale: S,
locales: [2]S = .{ "en", "zh" },
tiny: ?[]u8 = null,
busy: Io.Mutex = .init,

// The installer and binary select a private worker by hashes of the model
// lock and the adapter. An older checkout can continue using its own copy.
pub fn tinyPath(a: A) ![]u8 {
    const home = std.mem.span(std.c.getenv("HOME") orelse return error.SpeechUnavailable);
    if (!std.fs.path.isAbsolute(home)) return error.SpeechUnavailable;
    const Sha = std.crypto.hash.sha2.Sha256;
    var bundle: [32]u8 = undefined;
    var worker: [32]u8 = undefined;
    Sha.hash(@embedFile("tinyasr/lock.json"), &bundle, .{});
    Sha.hash(@embedFile("tinyasr/worker.rs"), &worker, .{});
    return std.fmt.allocPrint(a, "{s}/.cache/peregrine/tinyasr/{s}/dictate-{s}", .{
        home, std.fmt.bytesToHex(bundle, .lower), std.fmt.bytesToHex(worker, .lower),
    });
}

pub fn start(a: A, io: Io, engine: audio.Engine, locale: S) !Self {
    if (helper.len == 0) {
        std.log.err("--glimmer-speech requires the launcher or a build with -Dspeech=true.", .{});
        return error.SpeechNotBuilt;
    }
    if (engine == .tinyasr) {
        const binary = try tinyPath(a);
        errdefer a.free(binary);
        const codec = Worker.run(a, io, null, &.{ helper, "codec", "check" }, "", 0) catch |err| {
            std.log.err("Audio codec unavailable. Rebuild with -Dspeech=true.", .{});
            return err;
        };
        a.free(codec);
        const check = Worker.run(a, io, null, &.{ binary, "check", "auto" }, "", 0) catch |err| {
            std.log.err("Missing or invalid TinyASR worker or weights. Run './peregrine setup --tinyasr'. To use Apple, select --glimmer-speech-engine apple and an installed locale.", .{});
            return err;
        };
        a.free(check);
        return .{ .io = io, .locale = "auto", .engine = engine, .tiny = binary };
    }
    const reply = Worker.run(a, io, null, &.{ helper, "check", locale }, "", 0) catch |err| {
        std.log.err("Apple SpeechAnalyzer unavailable for {s}. Check macOS 26+, the installed language and the peregrine-speech helper. No assets were requested.", .{locale});
        return err;
    };
    a.free(reply);
    return .{ .io = io, .locale = locale, .engine = engine, .locales = .{ locale, "" } };
}

pub fn deinit(self: *Self, a: A) void {
    if (self.tiny) |path| a.free(path);
}

pub fn languages(self: *const Self) []const S {
    return self.locales[0..@as(usize, if (self.engine == .apple) 1 else 2)];
}

pub fn backend(self: *Self) audio.Backend {
    return .{ .locale = self.locale, .engine = self.engine, .ptr = self, .transcribe = transcribe };
}

fn transcribe(ptr: *anyopaque, a: A, clip: audio.Clip) !audio.Transcript {
    const self: *Self = @ptrCast(@alignCast(ptr));
    if (!self.busy.tryLock()) return error.SpeechBusy;
    defer self.busy.unlock(self.io);
    const kind = @tagName(clip.kind);
    if (self.engine == .apple) {
        const text = try Worker.run(a, self.io, clip.client, &.{ helper, kind, self.locale }, clip.bytes, 65536);
        errdefer a.free(text);
        if (!std.unicode.utf8ValidateSlice(text)) return error.SpeechRecognitionFailed;
        return .{ .text = text, .language = self.locale };
    }
    // Decode with the same AudioToolbox checks as Apple. Both helpers exit
    // before the request can acquire a GPU slot. Float32 is 4 bytes/sample.
    const pcm = try Worker.run(a, self.io, clip.client, &.{ helper, "pcm", kind }, clip.bytes, 60 * 16000 * 4);
    defer a.free(pcm);
    const bytes = try Worker.run(a, self.io, clip.client, &.{ self.tiny.?, "file", clip.language }, pcm, 65536 + 8);
    defer a.free(bytes);
    const i = std.mem.indexOfScalar(u8, bytes, '\n') orelse return error.SpeechRecognitionFailed;
    const lang = audio.tinyLanguage(bytes[0..i]) orelse return error.SpeechRecognitionFailed;
    if (!std.mem.eql(u8, bytes[0..i], lang) or
        (!std.mem.eql(u8, clip.language, "auto") and !std.mem.eql(u8, clip.language, lang))) return error.SpeechRecognitionFailed;
    const text = bytes[i + 1 ..];
    if (text.len == 0 or text.len > 65536 or !std.unicode.utf8ValidateSlice(text)) return error.SpeechRecognitionFailed;
    return .{ .language = lang, .text = try a.dupe(u8, text) };
}

pub fn handles(path: S) bool {
    return std.mem.eql(u8, path, "/v1/audio/transcriptions") or std.mem.eql(u8, path, Live.path);
}

pub fn serve(a: A, req: *std.http.Server.Request, caps: errors.TokenCaps, configured: ?*Self, socket: std.posix.fd_t) !void {
    const service = configured orelse return api_error.respondJsonAndClose(a, req, .bad_request, "audio_disabled", "Start Glimmer with --glimmer-speech to enable local speech.");
    if (std.mem.startsWith(u8, req.head.target, Live.path))
        return Live.serve(a, req, socket, service);
    var b = service.backend();
    b.client = socket;
    return serveFile(a, req, caps, b);
}

fn serveFile(a: A, req: *std.http.Server.Request, caps: errors.TokenCaps, service: audio.Backend) !void {
    if (req.head.method != .POST) return errors.respondMethodNotAllowed(a, req);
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
    const form = audio.form(&boundary, body, service) catch |err|
        return errors.respondRequestError(a, req, caps, .chat, err);
    const result = service.transcribe(service.ptr, a, form.file) catch |err| {
        if (err == error.ConnectionResetByPeer) return err;
        return errors.respondRequestError(a, req, caps, .chat, err);
    };
    defer a.free(result.text);
    var report: audio.Report = .{};
    report.add(service.engine, result.language);
    const common = api_error.cors_headers ++ report.headers() ++ [_]std.http.Header{
        .{ .name = "cache-control", .value = "no-store" },
    };
    const plain = common ++ [_]std.http.Header{.{ .name = "content-type", .value = "text/plain; charset=utf-8" }};
    const json = common ++ [_]std.http.Header{.{ .name = "content-type", .value = "application/json" }};
    if (form.text) return req.respond(result.text, .{ .keep_alive = true, .extra_headers = &plain });
    const payload = try std.json.Stringify.valueAlloc(a, .{ .text = result.text }, .{});
    defer a.free(payload);
    try req.respond(payload, .{ .keep_alive = true, .extra_headers = &json });
}

test "local speech failures and simultaneous input are bounded without opening a recognizer" {
    const t = std.testing;
    try t.expectError(error.SpeechUnavailable, Worker.checkTerm(.{ .exited = 64 }));
    try t.expectError(error.InvalidAudio, Worker.checkTerm(.{ .exited = 65 }));
    try t.expectError(error.AudioTooLarge, Worker.checkTerm(.{ .exited = 66 }));
    try t.expectError(error.NoSpeech, Worker.checkTerm(.{ .exited = 67 }));
    try t.expectError(error.SpeechRecognitionFailed, Worker.checkTerm(.{ .exited = 68 }));
    var self = Self{ .io = t.io, .engine = .apple, .locale = "en-US" };
    try t.expect(self.busy.tryLock());
    defer self.busy.unlock(t.io);
    try t.expectError(error.SpeechBusy, transcribe(&self, t.allocator, .{ .bytes = "ignored", .kind = .wav }));
}

test "the speech helper transport pipes bytes without relying on speech assets" {
    const t = std.testing;
    const out = try Worker.run(t.allocator, t.io, null, &.{ "/usr/bin/tr", "a", "b" }, "audio clip", 1024);
    defer t.allocator.free(out);
    try t.expectEqualStrings("budio clip", out);
    try t.expectError(error.SpeechRecognitionFailed, Worker.run(t.allocator, t.io, null, &.{"/usr/bin/false"}, "z" ** 131072, 1024));
}

test "transcriptions accept binary forms, return JSON or text, and fail closed without local speech" {
    const t = std.testing;
    const a = t.allocator;
    const Fake = struct {
        fn recognize(ptr: *anyopaque, alloc: A, clip: audio.Clip) !audio.Transcript {
            const calls: *usize = @ptrCast(@alignCast(ptr));
            calls.* += 1;
            try t.expectEqual(audio.Kind.wav, clip.kind);
            try t.expectEqualStrings("RIFF\x04\x00\x00\x00WAVE", clip.bytes);
            return .{ .language = "en", .text = try alloc.dupe(u8, "hi \"there\".") };
        }
    };
    var calls: usize = 0;
    const fake: audio.Backend = .{ .locale = "auto", .ptr = &calls, .transcribe = Fake.recognize };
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
        const caps = errors.TokenCaps{ .max_total = 1024, .default_new = 10, .max_new_cap = 128 };
        if (case.enabled) try serveFile(a, &req, caps, fake) else try serve(a, &req, caps, null, -1);
        const res = wire.written();
        try t.expect(std.mem.startsWith(u8, res, if (case.ok) "HTTP/1.1 200" else "HTTP/1.1 400"));
        try t.expect(std.mem.indexOf(u8, res, case.expected) != null);
        if (case.ok) try t.expect(std.mem.indexOf(u8, res, "no-store") != null);
        try t.expectEqual(case.ok, std.mem.indexOf(u8, res, "x-peregrine-speech: tinyasr") != null);
        try t.expectEqual(case.ok, std.mem.indexOf(u8, res, "x-peregrine-language: en") != null);
    }
    try t.expectEqual(2, calls);
}
