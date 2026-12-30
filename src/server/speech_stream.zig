//! One WebSocket per utterance. No microphone, client files, session
//! registry or cross-request state. Client supplies 16 kHz mono PCM16LE.
const std = @import("std");
const audio = @import("../api/audio.zig");
const api_error = @import("../api/error.zig");
const connection = @import("connection.zig");
const Tiny = @import("tinyasr.zig");
const Worker = @import("speech_process.zig");
const A = std.mem.Allocator;
const S = []const u8;
const WS = std.http.Server.WebSocket;
const eq = std.mem.eql;

pub const path = "/v1/audio/transcriptions/stream";
const max_frame = 16000; // half a second, fits the connection's 16 KiB reader

fn loopback(fd: std.posix.fd_t) bool {
    var peer: std.Io.Threaded.PosixAddress = undefined;
    var len: std.c.socklen_t = @sizeOf(@TypeOf(peer));
    if (std.c.getpeername(fd, &peer.any, &len) != 0) return false;
    if (peer.any.family != std.posix.AF.INET and peer.any.family != std.posix.AF.INET6) return false;
    return switch (std.Io.Threaded.addressFromPosix(&peer)) {
        .ip4 => |v| v.bytes[0] == 127,
        .ip6 => |v| eq(u8, &v.bytes, &std.Io.net.Ip6Address.loopback(0).bytes),
    };
}

fn allowed(host: S, origin: ?S) bool {
    for ([_]S{ "localhost", "127.0.0.1", "[::1]" }) |prefix| {
        if (!std.mem.startsWith(u8, host, prefix)) continue;
        const tail = host[prefix.len..];
        if (tail.len != 0) {
            if (tail[0] != ':' or tail.len == 1) return false;
            for (tail[1..]) |c| if (!std.ascii.isDigit(c)) return false;
        }
        const value = origin orelse return true; // non-browser client
        return std.mem.startsWith(u8, value, "http://") and eq(u8, value["http://".len..], host);
    }
    return false;
}

fn handshake(req: *std.http.Server.Request) !S {
    if (req.head.method != .GET or req.head.expect != null or
        (req.head.content_length orelse 0) != 0 or req.head.transfer_encoding != .none) return error.BadUpgrade;
    const key = switch (req.upgradeRequested()) {
        .websocket => |v| v orelse return error.BadUpgrade,
        else => return error.BadUpgrade,
    };
    var decoded: [16]u8 = undefined;
    const base64 = std.base64.standard.Decoder;
    if ((base64.calcSizeForSlice(key) catch return error.BadUpgrade) != decoded.len) return error.BadUpgrade;
    base64.decode(&decoded, key) catch return error.BadUpgrade;
    var host: ?S = null;
    var origin: ?S = null;
    var version = false;
    var upgrade = false;
    var it = req.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "host")) {
            if (host != null) return error.BadUpgrade;
            host = h.value;
        } else if (std.ascii.eqlIgnoreCase(h.name, "origin")) {
            if (origin != null) return error.BadOrigin;
            origin = h.value;
        } else if (std.ascii.eqlIgnoreCase(h.name, "sec-websocket-version")) {
            version = eq(u8, h.value, "13");
        } else if (std.ascii.eqlIgnoreCase(h.name, "connection")) {
            var words = std.mem.tokenizeAny(u8, h.value, " \t,");
            while (words.next()) |word| if (std.ascii.eqlIgnoreCase(word, "upgrade")) {
                upgrade = true;
            };
        }
    }
    if (!allowed(host orelse return error.BadOrigin, origin)) return error.BadOrigin;
    if (!version or !upgrade) return error.BadUpgrade;
    return key;
}

fn requestedLanguage(target: S) !S {
    if (eq(u8, target, path)) return "auto";
    const prefix = path ++ "?language=";
    if (!std.mem.startsWith(u8, target, prefix)) return error.UnsupportedSpeechLocale;
    return audio.tinyLanguage(target[prefix.len..]) orelse error.UnsupportedSpeechLocale;
}

fn emit(a: A, ws: *WS, value: anytype) !void {
    const json = try std.json.Stringify.valueAlloc(a, value, .{});
    defer a.free(json);
    try ws.writeMessage(json, .text);
}

fn forward(a: A, ws: *WS, worker: *Worker, requested: S, packet: *[65537]u8) !audio.Transcript {
    var total: usize = 0;
    var language: ?S = null;
    try ws.writeMessage("{\"type\":\"ready\",\"model\":\"tinyasr\"}", .text);
    try Tiny.begin(worker, .live, requested, 0);
    // Cap the frame count independently of duration and byte limits.
    for (0..4096) |_| {
        const msg = ws.readSmallMessage() catch |err| switch (err) {
            error.ReadFailed, error.EndOfStream, error.ConnectionClose => return error.ClientClosed,
            else => return error.InvalidAudio,
        };
        if (msg.opcode == .ping and msg.data.len <= 125) {
            try ws.writeMessage(msg.data, .pong);
            continue;
        }
        if (msg.opcode != .binary or msg.data.len > max_frame or msg.data.len % 2 != 0)
            return error.InvalidAudio;
        total += msg.data.len;
        if (total > 60 * 16000 * 2) return error.AudioTooLarge;
        const finish = msg.data.len == 0;
        if (finish and total == 0) return error.NoSpeech;
        var size: [4]u8 = undefined;
        std.mem.writeInt(u32, &size, @intCast(msg.data.len), .little);
        try worker.send(&size);
        try worker.send(msg.data);
        while (true) {
            try worker.readExact(&size);
            const n = std.mem.readInt(u32, &size, .little);
            if (n == 0) break;
            if (n > packet.len) return error.SpeechRecognitionFailed;
            try worker.readExact(packet[0..n]);
            const tag = packet[0];
            const value = packet[1..n];
            if (tag == 'L') {
                const selected = audio.tinyLanguage(value) orelse return error.SpeechRecognitionFailed;
                if (language != null or !eq(u8, value, selected) or
                    (!eq(u8, requested, "auto") and !eq(u8, requested, selected))) return error.SpeechRecognitionFailed;
                language = selected;
                try emit(a, ws, .{ .type = "language", .language = selected });
                continue;
            }
            const lang = language orelse return error.SpeechRecognitionFailed;
            if (tag == 'E') {
                if (value.len != 8) return error.SpeechRecognitionFailed;
                const at: f32 = @bitCast(std.mem.readInt(u32, value[0..4], .little));
                const p: f32 = @bitCast(std.mem.readInt(u32, value[4..8], .little));
                if (!std.math.isFinite(at) or !(p >= 0 and p <= 1)) return error.SpeechRecognitionFailed;
                try emit(a, ws, .{ .type = "end_of_turn", .at = at, .probability = p });
                continue;
            }
            if (!std.unicode.utf8ValidateSlice(value)) return error.SpeechRecognitionFailed;
            const kind: S = switch (tag) {
                'P' => "partial",
                'C' => "commit",
                'R' => "replace",
                'D' => {
                    if (!finish or value.len == 0) return error.SpeechRecognitionFailed;
                    return .{ .text = value, .language = lang };
                },
                else => return error.SpeechRecognitionFailed,
            };
            try emit(a, ws, .{ .type = kind, .language = lang, .text = value });
        }
        if (finish) return error.SpeechRecognitionFailed;
    }
    return error.AudioTooLarge;
}

pub fn serve(a: A, req: *std.http.Server.Request, socket: std.posix.fd_t, service: *@import("glimmer_speech.zig")) !void {
    const fail = api_error.respondJsonAndClose;
    if (service.engine != .tinyasr) return fail(a, req, .bad_request, "unsupported_speech_model", "Live dictation requires TinyASR.");
    if (!loopback(socket)) return fail(a, req, .forbidden, "not_local", "Use loopback for live dictation.");
    const key = handshake(req) catch |err| {
        if (err == error.BadOrigin) return fail(a, req, .forbidden, "invalid_origin", "Use a local same-origin connection.");
        return fail(a, req, .bad_request, "invalid_upgrade", "Use a WebSocket upgrade for live dictation.");
    };
    const lang = requestedLanguage(req.head.target) catch
        return fail(a, req, .bad_request, "speech_locale_mismatch", "Omit language for automatic detection or request en, zh or zh-Hant.");
    // Park or reap the worker and release the slot before notifying the client. A
    // new utterance may arrive as soon as the terminal event is delivered.
    var ws: WS = undefined;
    var packet: [65537]u8 = undefined;
    const result = session: {
        if (!service.busy.tryLock()) return fail(a, req, .too_many_requests, "speech_busy", "Local speech is busy.");
        defer service.busy.unlock(service.io);
        var worker = service.tiny.?.acquire(socket) catch
            return fail(a, req, .service_unavailable, "speech_unavailable", "TinyASR worker unavailable.");
        var complete = false;
        defer if (!complete) worker.deinit();
        ws = try req.respondWebSocket(.{ .key = key });
        try connection.limitUpgrade(req, worker.deadline);
        const reply = forward(a, &ws, &worker, lang, &packet) catch |err| break :session err;
        service.tiny.?.complete(&worker) catch |err| break :session err;
        complete = true;
        break :session reply;
    };
    defer ws.writeMessage("\x03\xe8", .connection_close) catch {};
    const final = result catch |err| {
        const code: S = switch (err) {
            error.ClientClosed, error.ConnectionResetByPeer, error.WriteFailed => return,
            error.AudioTooLarge => "audio_too_large",
            error.InvalidAudio => "invalid_audio",
            error.NoSpeech => "no_speech",
            else => "speech_unavailable",
        };
        return emit(a, &ws, .{ .type = "error", .code = code });
    };
    try emit(a, &ws, .{ .type = "done", .language = final.language, .text = final.text });
}

test "live dictation accepts only a local host and same-origin browser" {
    const t = std.testing;
    try t.expect(allowed("localhost:18901", "http://localhost:18901"));
    try t.expect(allowed("[::1]:18901", null));
    try t.expect(!allowed("127.0.0.1:18901", "https://example.org"));
    try t.expect(!allowed("localhost.evil.test", null));
    try t.expect(!allowed("127.0.0.1", "null"));
    try t.expectError(error.UnsupportedSpeechLocale, requestedLanguage(path ++ "?language=en&language=zh"));
    try t.expectEqualStrings("zh-Hant", try requestedLanguage(path ++ "?language=zh-TW"));
}
