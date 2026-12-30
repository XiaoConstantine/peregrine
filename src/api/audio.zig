//! Inline and multipart audio share the same file bounds. Only the file
//! bytes and their verified format can reach the local decoder.
const std = @import("std");
const A = std.mem.Allocator;
const S = []const u8;
const V = std.json.Value;
fn eq(a: S, b: S) bool {
    return std.mem.eql(u8, a, b);
}

pub const max_bytes = 8 << 20;
pub const max_parts = 4;
pub const multipart_limit = max_bytes + (32 << 10);
pub const Kind = enum { wav, mp3 };
pub const Engine = enum {
    tinyasr,
    apple,

    pub fn model(self: Engine) S {
        return if (self == .apple) "apple-speech" else "tinyasr";
    }
};
pub const Clip = struct {
    kind: Kind,
    bytes: S,
    language: S = "auto",
    client: ?std.posix.fd_t = null,
};
pub const Transcript = struct { text: []u8, language: S };

pub const Backend = struct {
    locale: S,
    engine: Engine = .tinyasr,
    ptr: *anyopaque,
    client: ?std.posix.fd_t = null,
    transcribe: *const fn (*anyopaque, A, Clip) anyerror!Transcript,

    fn language(self: Backend, requested: ?S) !S {
        if (self.engine == .apple) {
            if (requested) |s| if (!matches(self.locale, s)) return error.UnsupportedSpeechLocale;
            return self.locale;
        }
        return tinyLanguage(requested orelse return "auto") orelse error.UnsupportedSpeechLocale;
    }
};

// Only static codes or the server's validated Apple locale leave the
// request arena. Keep the model prompt and both JSON formats unchanged.
pub const Report = struct {
    engine: Engine = .tinyasr,
    bytes: [max_parts * 33]u8 = undefined,
    len: usize = 0,

    pub fn add(self: *Report, engine: Engine, lang: S) void {
        self.engine = engine;
        if (self.len != 0) {
            self.bytes[self.len] = ',';
            self.len += 1;
        }
        @memcpy(self.bytes[self.len..][0..lang.len], lang);
        self.len += lang.len;
    }

    pub fn headers(self: *const Report) [3]std.http.Header {
        return .{
            .{ .name = "x-peregrine-speech", .value = self.engine.model() },
            .{ .name = "x-peregrine-language", .value = self.bytes[0..self.len] },
            .{ .name = "access-control-expose-headers", .value = "x-peregrine-speech, x-peregrine-language" },
        };
    }
};

fn kindOf(data: S) !Kind {
    if (data.len > max_bytes) return error.AudioTooLarge;
    if (data.len < 12) return error.InvalidAudio;
    if (eq(data[0..4], "RIFF") and eq(data[8..12], "WAVE")) {
        if (std.mem.readInt(u32, data[4..8], .little) > data.len - 8) return error.InvalidAudio;
        return .wav;
    }
    // ID3 or an MPEG layer III frame. AudioToolbox still verifies the
    // actual container, codec, sample rate, channel count and duration.
    if (eq(data[0..3], "ID3") or (data[0] == 0xff and data[1] & 0xe6 == 0xe2 and data[1] & 0x18 != 8))
        return .mp3;
    return error.UnsupportedAudioFormat;
}

fn string(value: V, name: S) !S {
    if (value != .object) return error.InvalidAudio;
    const field = value.object.get(name) orelse return error.InvalidAudio;
    return if (field == .string) field.string else error.InvalidAudio;
}

fn decode(a: A, part: V, remaining: usize) !Clip {
    const format = try string(part, "format");
    const kind = std.meta.stringToEnum(Kind, format) orelse return error.UnsupportedAudioFormat;
    const encoded = try string(part, "data");
    if (encoded.len > std.base64.standard.Encoder.calcSize(remaining)) return error.AudioTooLarge;
    const decoder = std.base64.standard.Decoder;
    const n = decoder.calcSizeForSlice(encoded) catch return error.InvalidAudio;
    if (n > remaining) return error.AudioTooLarge;
    const bytes = try a.alloc(u8, n);
    errdefer a.free(bytes);
    decoder.decode(bytes, encoded) catch return error.InvalidAudio;
    if (try kindOf(bytes) != kind) return error.InvalidAudio;
    return .{ .bytes = bytes, .kind = kind };
}

/// Called on the request arena. Convert user input_audio to ordinary
/// text before template escaping, token counting or model admission.
/// Validate the entire set before starting the first transcription.
pub fn normalizeChat(a: A, root: *std.json.ObjectMap, backend: ?Backend, report: *Report) !void {
    const messages = root.get("messages") orelse return;
    if (messages != .array) return;
    var parts: [max_parts]struct { value: *V, clip: Clip } = undefined;
    var count: usize = 0;
    var remaining: usize = max_bytes;
    for (messages.array.items) |msg| {
        if (msg != .object) continue;
        const body = msg.object.get("content") orelse continue;
        if (body != .array) continue;
        for (body.array.items) |*part| {
            if (part.* != .object) continue;
            const ty = part.object.get("type") orelse continue;
            if (ty != .string or !eq(ty.string, "input_audio")) continue;
            if (!eq(try string(msg, "role"), "user")) return error.UnsupportedMessageContent;
            const service = backend orelse return error.AudioDisabled;
            if (count == max_parts) return error.AudioTooLarge;
            const input = part.object.get("input_audio") orelse return error.InvalidAudio;
            var clip = try decode(a, input, remaining);
            const language = input.object.get("language") orelse root.get("language");
            clip.language = try service.language(if (language) |l| switch (l) {
                .string => l.string,
                else => return error.UnsupportedSpeechLocale,
            } else null);
            clip.client = service.client;
            remaining -= clip.bytes.len;
            parts[count] = .{ .value = part, .clip = clip };
            count += 1;
        }
    }
    for (parts[0..count]) |part| {
        const result = try backend.?.transcribe(backend.?.ptr, a, part.clip);
        report.add(backend.?.engine, result.language);
        part.value.* = .{ .object = .empty };
        try part.value.object.put(a, "type", .{ .string = "text" });
        try part.value.object.put(a, "text", .{ .string = result.text });
    }
}

pub fn validLocale(name: S) bool {
    if (name.len < 2 or name.len > 32) return false;
    var parts = std.mem.splitAny(u8, name, "-_");
    const first = parts.first();
    if (first.len < 2 or first.len > 3) return false;
    for (first) |c| if (!std.ascii.isAlphabetic(c)) return false;
    while (parts.next()) |part| {
        if (part.len == 0 or part.len > 8) return false;
        for (part) |c| if (!std.ascii.isAlphanumeric(c)) return false;
    }
    return true;
}

/// The pinned zh recognizer has two writing systems. Bare zh means
/// Simplified Chinese. A client can select Traditional explicitly.
pub fn tinyLanguage(language: S) ?S {
    if (!validLocale(language)) return null;
    var parts = std.mem.splitAny(u8, language, "-_");
    const code = parts.first();
    if (std.ascii.eqlIgnoreCase(code, "en")) return "en";
    if (!std.ascii.eqlIgnoreCase(code, "zh")) return null;
    while (parts.next()) |part| {
        if (std.ascii.eqlIgnoreCase(part, "Hans")) return "zh";
        inline for (.{ "Hant", "TW", "HK", "MO" }) |name|
            if (std.ascii.eqlIgnoreCase(part, name)) return "zh-Hant";
    }
    return "zh";
}

fn matches(locale: S, language: S) bool {
    if (!validLocale(language)) return false;
    if (std.mem.indexOfAny(u8, language, "-_") == null)
        return std.ascii.eqlIgnoreCase(locale[0 .. std.mem.indexOfAny(u8, locale, "-_") orelse locale.len], language);
    if (locale.len != language.len) return false;
    for (locale, language) |a, b| {
        if (std.ascii.toLower(a) == std.ascii.toLower(b)) continue;
        if ((a != '-' and a != '_') or (b != '-' and b != '_')) return false;
    }
    return true;
}

fn trim(s: S) S {
    return std.mem.trim(u8, s, " \t");
}

fn unquote(s: S) !S {
    if (s.len == 0 or s[0] != '"') return s;
    if (s.len < 2 or s[s.len - 1] != '"') return error.InvalidMultipart;
    return s[1 .. s.len - 1];
}

/// The HTTP reader invalidates headers as it consumes the body. Return
/// an owned marker, never a slice of the request's read buffer.
pub const Boundary = struct {
    buf: [74]u8 = undefined,
    len: usize = 0,

    pub fn parse(content_type: ?S) !Boundary {
        var fields = std.mem.splitScalar(u8, content_type orelse return error.InvalidMultipart, ';');
        if (!std.ascii.eqlIgnoreCase(trim(fields.first()), "multipart/form-data")) return error.InvalidMultipart;
        var result: Boundary = .{};
        while (fields.next()) |param| {
            const sep = std.mem.indexOfScalar(u8, param, '=') orelse continue;
            if (!std.ascii.eqlIgnoreCase(trim(param[0..sep]), "boundary")) continue;
            const b = try unquote(trim(param[sep + 1 ..]));
            if (result.len != 0 or b.len == 0 or b.len > 70 or b[b.len - 1] == ' ') return error.InvalidMultipart;
            for (b) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "'()+_,-./:=? ", c) == null) return error.InvalidMultipart;
            @memcpy(result.buf[0..4], "\r\n--");
            @memcpy(result.buf[4..][0..b.len], b);
            result.len = 4 + b.len;
        }
        if (result.len == 0) return error.InvalidMultipart;
        return result;
    }
};

fn fieldName(headers: S) !S {
    var name: ?S = null;
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    while (lines.next()) |line| {
        const sep = std.mem.indexOfScalar(u8, line, ':') orelse return error.InvalidMultipart;
        const key = line[0..sep];
        if (std.ascii.eqlIgnoreCase(key, "Content-Type")) continue; // inspect file bytes instead
        if (!std.ascii.eqlIgnoreCase(key, "Content-Disposition") or name != null) return error.InvalidMultipart;
        var fields = std.mem.splitScalar(u8, line[sep + 1 ..], ';');
        if (!std.ascii.eqlIgnoreCase(trim(fields.first()), "form-data")) return error.InvalidMultipart;
        while (fields.next()) |field| {
            const i = std.mem.indexOfScalar(u8, field, '=') orelse continue;
            if (!std.ascii.eqlIgnoreCase(trim(field[0..i]), "name")) continue;
            if (name != null) return error.InvalidMultipart;
            name = try unquote(trim(field[i + 1 ..]));
        }
        if (name == null) return error.InvalidMultipart;
    }
    return name orelse error.InvalidMultipart;
}

pub const Form = struct {
    file: Clip,
    text: bool,
};

/// Parse a small, bounded multipart form in place. Ignore filenames and
/// never interpret any field as a path, command or remote URL.
pub fn form(boundary: *const Boundary, body: S, service: Backend) !Form {
    if (body.len > multipart_limit) return error.AudioTooLarge;
    const marker = boundary.buf[0..boundary.len];
    if (!std.mem.startsWith(u8, body, marker[2..])) return error.InvalidMultipart;
    var rest = body[marker.len - 2 ..];
    var file: ?Clip = null;
    var requested: ?S = null;
    var text = false;
    const Field = enum { file, model, language, response_format, stream };
    var seen = std.EnumSet(Field).initEmpty();
    while (!eq(rest, "--\r\n") and !eq(rest, "--")) {
        if (!std.mem.startsWith(u8, rest, "\r\n")) return error.InvalidMultipart;
        rest = rest[2..];
        const sep = std.mem.indexOf(u8, rest[0..@min(rest.len, 8192)], "\r\n\r\n") orelse return error.InvalidMultipart;
        const name = try fieldName(rest[0..sep]);
        const field = std.meta.stringToEnum(Field, name) orelse return error.UnsupportedSpeechField;
        if (seen.contains(field)) return error.InvalidMultipart;
        seen.insert(field);
        rest = rest[sep + 4 ..];
        const end = std.mem.indexOf(u8, rest, marker) orelse return error.InvalidMultipart;
        const data = rest[0..end];
        rest = rest[end + marker.len ..];
        switch (field) {
            .file => file = .{ .kind = try kindOf(data), .bytes = data },
            .model => if (!eq(data, service.engine.model()) and !eq(data, "whisper-1")) return error.UnsupportedSpeechModel,
            .language => requested = data,
            .response_format => text = if (eq(data, "text")) true else if (eq(data, "json")) false else return error.UnsupportedSpeechField,
            .stream => if (!eq(data, "false")) return error.UnsupportedSpeechField,
        }
    }
    var clip = file orelse return error.InvalidMultipart;
    clip.language = try service.language(requested);
    clip.client = service.client;
    return .{ .file = clip, .text = text };
}

test "audio multipart handles binary content, quoted boundary, model, locale and text format" {
    const t = std.testing;
    var ct = "multipart/form-data; boundary=\"media-45\"".*;
    const marker = try Boundary.parse(&ct);
    @memset(&ct, 0); // the HTTP reader can reuse this memory
    const header = "--media-45\r\nContent-Disposition: form-data; name=";
    const wav = "RIFF\x08\x00\x00\x00WAVE\x00\r\n\xef";
    const file = header ++ "\"file\"; filename=\"not a path.wav\"\r\nContent-Type: audio/wav\r\n\r\n" ++ wav ++ "\r\n";
    const end = "--media-45--\r\n";
    const fields = header ++ "\"response_format\"\r\n\r\ntext\r\n" ++ header ++ "\"language\"\r\n\r\nen\r\n" ++ header ++ "\"model\"\r\n\r\napple-speech\r\n";
    const apple = Backend{ .engine = .apple, .locale = "en-US", .ptr = undefined, .transcribe = undefined };
    var french = apple;
    french.locale = "fr-CA";
    const out = try form(&marker, file ++ fields ++ end, apple);
    try t.expect(out.text and out.file.kind == .wav);
    try t.expectEqualSlices(u8, wav, out.file.bytes);
    const json = try form(&marker, file ++ end, apple);
    try t.expect(!json.text);
    try t.expectEqualStrings("en-US", json.file.language);
    const tiny = Backend{ .locale = "auto", .ptr = undefined, .transcribe = undefined };
    try t.expectEqualStrings("auto", (try form(&marker, file ++ end, tiny)).file.language);
    const zh = header ++ "language\r\n\r\nzh-TW\r\n";
    const model = header ++ "model\r\n\r\ntinyasr\r\n";
    try t.expectEqualStrings("zh-Hant", (try form(&marker, file ++ zh ++ model ++ end, tiny)).file.language);
    try t.expectError(error.UnsupportedSpeechModel, form(&marker, file ++ fields ++ end, tiny));
    try t.expectError(error.UnsupportedSpeechModel, form(&marker, file ++ model ++ end, apple));
    try t.expectError(error.UnsupportedSpeechLocale, form(&marker, file ++ zh ++ end, apple));
    try t.expectError(error.UnsupportedSpeechLocale, form(&marker, file ++ header ++ "language\r\n\r\nfr\r\n" ++ end, tiny));
    inline for (.{ tiny, apple }) |service| {
        _ = try form(&marker, file ++ header ++ "model\r\n\r\nwhisper-1\r\n" ++ end, service);
    }
    try t.expectError(error.InvalidMultipart, form(&marker, file ++ file ++ end, apple));
    try t.expectError(error.InvalidMultipart, form(&marker, fields ++ end, apple));
    try t.expectError(error.InvalidMultipart, form(&marker, file, apple));
    try t.expectError(error.UnsupportedSpeechLocale, form(&marker, file ++ fields ++ end, french));
    try t.expectError(error.UnsupportedSpeechModel, form(&marker, file ++ header ++ "model\r\n\r\nremote\r\n" ++ end, apple));
    try t.expectError(error.UnsupportedSpeechField, form(&marker, file ++ header ++ "stream\r\n\r\ntrue\r\n" ++ end, apple));
    for ([_]S{ "application/json", "multipart/form-data", "multipart/form-data;boundary=1;boundary=2", "multipart/form-data; boundary=x\n", "multipart/form-data; boundary=\"\"" }) |bad|
        try t.expectError(error.InvalidMultipart, Boundary.parse(bad));
    try t.expect(!validLocale("--option") and !validLocale("en US") and !validLocale("en_US/../../test"));
    try t.expect(matches("en_US", "en-US") and !matches("en_US", "en-GB"));
}

test "dictation accepts only supported language families and honors explicit scripts" {
    const t = std.testing;
    try t.expectEqualStrings("en", tinyLanguage("en_GB").?);
    try t.expectEqualStrings("zh", tinyLanguage("ZH").?);
    try t.expectEqualStrings("zh", tinyLanguage("zh-Hans-TW").?);
    try t.expectEqualStrings("zh-Hant", tinyLanguage("zh-Hant-CN").?);
    try t.expectEqualStrings("zh-Hant", tinyLanguage("zh_HK").?);
    for ([_]S{ "en-", "zh\n", "en,zh", "eng", "de", "", "zh/../../x" }) |bad|
        try t.expect(tinyLanguage(bad) == null);
}

test "unsupported, truncated and oversized audio never reach the backend" {
    const t = std.testing;
    try t.expectError(error.InvalidAudio, kindOf("RIFF"));
    try t.expectError(error.InvalidAudio, kindOf("RIFF\xff\xff\xff\x7fWAVE"));
    try t.expectError(error.UnsupportedAudioFormat, kindOf("https://example.org/audio.wav"));
    try t.expectEqual(Kind.mp3, try kindOf("\xff\xfb\x90\x00" ++ "\x00" ** 8));
    const valid = "{\"format\":\"wav\",\"data\":\"UklGRgQAAABXQVZF\"}";
    var doc = try std.json.parseFromSlice(V, t.allocator, valid, .{});
    defer doc.deinit();
    try t.expectError(error.AudioTooLarge, decode(t.allocator, doc.value, 11));
    const clip = try decode(t.allocator, doc.value, 12);
    defer t.allocator.free(clip.bytes);
    try t.expectEqual(Kind.wav, clip.kind);
    doc.value.object.getPtr("format").?.* = .{ .string = "mp3" };
    try t.expectError(error.InvalidAudio, decode(t.allocator, doc.value, 12));
    doc.value.object.getPtr("format").?.* = .{ .string = "url" };
    try t.expectError(error.UnsupportedAudioFormat, decode(t.allocator, doc.value, 12));
}
