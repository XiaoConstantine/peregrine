//! Bounded, inline Glimmer images. The only bytes retained after a turn
//! are a content digest and, in the server, bounded projected features.
const std = @import("std");
const A = std.mem.Allocator;
const S = []const u8;
const V = std.json.Value;
pub const max_images = 4;
pub const max_bytes = 8 << 20; // decoded file bytes across a request
pub const max_pixels = 16 * 1024 * 1024;
pub const max_side = 8192;
pub const max_tokens = 4096;
pub const max_total_tokens = 8192;
pub const body_limit = 12 << 20; // includes base64, JSON, and text
pub const start_id = 200080;
pub const end_id = 200081;
pub const patch_id = 200092;

const c = @import("config.zig");
pub const feature_bytes = c.dim * 2;
pub const weight_bytes = 3_843_691_520;
pub const encoder_scratch = 3 << 30;
pub const stage_bytes = c.chunk * feature_bytes;
pub const cache_capacity = max_images;

// At most one encoder runs, each admitted stream can hold its own
// disjoint set of images, and four additional images can stay cached.
pub fn scratchBytes(streams: usize) usize {
    return encoder_scratch + stage_bytes +
        (cache_capacity * max_tokens + streams * max_total_tokens) * feature_bytes;
}

pub const Span = struct {
    start: usize, // first placeholder in the absolute prompt
    features: S, // BF16 rows after projection and RMS normalization

    pub const Copy = struct { offset: usize, bytes: S };

    // Clip to this prefill tile. A restored checkpoint can be inside an
    // image, and several disjoint images can straddle the same tile.
    pub fn overlap(self: Span, from: usize, rows: usize) ?Copy {
        const lo = @max(from, self.start);
        const hi = @min(from + rows, self.start + @divExact(self.features.len, feature_bytes));
        if (lo >= hi) return null;
        return .{
            .offset = (lo - from) * feature_bytes,
            .bytes = self.features[(lo - self.start) * feature_bytes .. (hi - self.start) * feature_bytes],
        };
    }
};

pub const Kind = enum { png, jpeg };
pub const Grid = struct {
    width: u32,
    height: u32,
    cols: u32, // merged tokens, not raw 14x14 patches
    rows: u32,

    pub fn tokens(self: Grid) usize {
        return @as(usize, self.cols) * self.rows;
    }
};
pub const Key = struct {
    digest: [32]u8,
    grid: Grid,
};
pub const Image = struct {
    bytes: S,
    kind: Kind,
    key: Key,
    // Only the actual grid belongs in the cache key. Two budgets can
    // select the same grid and therefore exactly the same BF16 rows.
    budget: u32 = max_tokens,
};
pub const Probe = *const fn (S, Kind, u32) anyerror!Grid;

pub fn free(a: A, images: []const Image) void {
    for (images) |image| a.free(image.bytes);
    a.free(images);
}

fn string(v: V, name: S) !S {
    if (v != .object) return error.UnsupportedMessageContent;
    const value = v.object.get(name) orelse return error.UnsupportedMessageContent;
    if (value != .string) return error.UnsupportedMessageContent;
    return value.string;
}

fn mime(s: S) !Kind {
    if (std.ascii.eqlIgnoreCase(s, "image/png")) return .png;
    if (std.ascii.eqlIgnoreCase(s, "image/jpeg")) return .jpeg;
    return error.UnsupportedImageType;
}

const Encoded = struct { kind: Kind, data: S };

fn encoded(v: V) !Encoded {
    const part = try string(v, "type");
    if (std.mem.eql(u8, part, "image")) {
        const source = v.object.get("source") orelse return error.UnsupportedMessageContent;
        if (!std.mem.eql(u8, try string(source, "type"), "base64")) return error.InlineImageRequired;
        return .{ .kind = try mime(try string(source, "media_type")), .data = try string(source, "data") };
    }
    const url = if (std.mem.eql(u8, part, "image_url"))
        try string(v.object.get("image_url") orelse return error.UnsupportedMessageContent, "url")
    else if (std.mem.eql(u8, part, "input_image"))
        try string(v, "image_url")
    else
        return error.UnsupportedMessageContent;
    if (!std.ascii.startsWithIgnoreCase(url, "data:")) return error.InlineImageRequired;
    const comma = std.mem.indexOfScalar(u8, url, ',') orelse return error.InvalidImage;
    const header = url[5..comma];
    const marker = ";base64";
    if (!std.ascii.endsWithIgnoreCase(header, marker)) return error.InvalidImage;
    return .{ .kind = try mime(header[0 .. header.len - marker.len]), .data = url[comma + 1 ..] };
}

/// The decoder receives only validated file bytes, never a filename or URL.
pub const List = struct {
    a: A,
    probe: ?Probe,
    budget: u32 = max_tokens,
    items: std.ArrayList(Image) = .empty,
    bytes: usize = 0,
    pixels: usize = 0,
    tokens: usize = 0,

    pub fn deinit(self: *List) void {
        for (self.items.items) |image| self.a.free(image.bytes);
        self.items.deinit(self.a);
    }

    pub fn append(self: *List, v: V) !usize {
        if (self.items.items.len >= max_images) return error.TooManyImages;
        const src = try encoded(v);
        const probe = self.probe orelse return error.VisionDisabled;
        if (src.data.len > std.base64.standard.Encoder.calcSize(max_bytes - self.bytes)) return error.ImageTooLarge;
        const decoder = std.base64.standard.Decoder;
        const n = decoder.calcSizeForSlice(src.data) catch return error.InvalidImage;
        if (n > max_bytes - self.bytes) return error.ImageTooLarge;
        if (n < 8) return error.InvalidImage;
        const bytes = try self.a.alloc(u8, n);
        errdefer self.a.free(bytes);
        decoder.decode(bytes, src.data) catch return error.InvalidImage;
        const signature: S = switch (src.kind) {
            .png => "\x89PNG\r\n\x1a\n",
            .jpeg => "\xff\xd8\xff",
        };
        if (!std.mem.startsWith(u8, bytes, signature)) return error.InvalidImage;
        // Probe reads metadata only. No pixel storage until after admission.
        const grid = try probe(bytes, src.kind, self.budget);
        if (grid.width == 0 or grid.height == 0 or grid.tokens() == 0) return error.InvalidImage;
        const pixels = @as(usize, grid.width) * grid.height;
        if (grid.width > max_side or grid.height > max_side or pixels > max_pixels - self.pixels or
            grid.tokens() > @min(self.budget, max_tokens) or grid.tokens() > max_total_tokens - self.tokens) return error.ImageTooLarge;
        var key: Key = .{ .digest = undefined, .grid = grid };
        std.crypto.hash.sha2.Sha256.hash(bytes, &key.digest, .{});
        try self.items.append(self.a, .{ .bytes = bytes, .kind = src.kind, .key = key, .budget = self.budget });
        self.bytes += n;
        self.pixels += pixels;
        self.tokens += grid.tokens();
        return grid.tokens();
    }

    pub fn finish(self: *List) ![]Image {
        return self.items.toOwnedSlice(self.a);
    }
};

/// Encode an image identity only in the private cache key, leaving input
/// IDs, prompt length, the sampler and speculative prompt lookup untouched.
/// Issued tags are outside the vocabulary and never recycled. Forgetting a
/// mapping can only cost a cache hit, even with a live checkpoint or loan.
pub const Registry = struct {
    pub const first_tag: u32 = 1 << 31;
    const Entry = struct { key: Key, tag: u32 };
    entries: [256]Entry = undefined,
    len: usize = 0,
    next: u32 = first_tag,

    fn intern(self: *Registry, key: Key) !u32 {
        for (self.entries[0..self.len], 0..) |entry, i| {
            if (!std.meta.eql(entry.key, key)) continue;
            // Recently seen entries go last, including a long-running
            // conversation's first screenshot.
            std.mem.copyForwards(Entry, self.entries[i .. self.len - 1], self.entries[i + 1 .. self.len]);
            self.entries[self.len - 1] = entry;
            return entry.tag;
        }
        const tag = self.next;
        self.next = std.math.add(u32, tag, 1) catch return error.ImageIdentityExhausted;
        if (self.len == self.entries.len) {
            std.mem.copyForwards(Entry, self.entries[0 .. self.len - 1], self.entries[1..self.len]);
            self.len -= 1;
        }
        self.entries[self.len] = .{ .key = key, .tag = tag };
        self.len += 1;
        return tag;
    }

    /// Caller holds the registry lock. Check the full expansion, including
    /// the two framing tokens, before any state lookup or feature copy.
    pub fn bind(self: *Registry, cache_ids: []u32, images: []const Image, starts: []usize) !void {
        if (starts.len != images.len) return error.ImageTokenMismatch;
        var i: usize = 0;
        var n: usize = 0;
        while (i < cache_ids.len) : (i += 1) {
            if (cache_ids[i] != start_id) {
                if (cache_ids[i] == patch_id or cache_ids[i] == end_id) return error.ImageTokenMismatch;
                continue;
            }
            if (n == images.len) return error.ImageTokenMismatch;
            const key = images[n].key;
            const end = i + 1 + key.grid.tokens();
            if (end >= cache_ids.len or cache_ids[end] != end_id or
                !std.mem.allEqual(u32, cache_ids[i + 1 .. end], patch_id)) return error.ImageTokenMismatch;
            cache_ids[i] = try self.intern(key);
            starts[n] = i + 1;
            i = end;
            n += 1;
        }
        if (n != images.len) return error.ImageTokenMismatch;
    }
};

test "Glimmer image bounds and MIME validation happen before any pixel decode" {
    const a = std.testing.allocator;
    const probe = struct {
        fn grid(bytes: S, _: Kind, _: u32) !Grid {
            const dim: u32 = if (bytes.len == 9) 5000 else 28;
            return .{ .width = dim, .height = dim, .rows = 1, .cols = 1 };
        }
    }.grid;
    var list = List{ .a = a, .probe = probe };
    defer list.deinit();
    const part = try std.json.parseFromSlice(V, a,
        \\{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo="}
    , .{});
    defer part.deinit();
    const url = part.value.object.getPtr("image_url").?;
    const valid = url.string;
    const cases = .{
        .{ "file:///tmp/p.png", error.InlineImageRequired },
        .{ "https://example.org/image.png", error.InlineImageRequired },
        .{ "data:image/svg+xml;base64,iVBORw0KGgo=", error.UnsupportedImageType },
        .{ "data:image/jpeg;base64,iVBORw0KGgo=", error.InvalidImage },
        .{ "data:image/png;base64,iVBORw0KGg==", error.InvalidImage },
        .{ "data:image/png;base64,iVBORw0KGgoA", error.ImageTooLarge },
        .{ "data:image/png;base64,!!!!!!!@@@@@", error.InvalidImage },
    };
    inline for (cases) |case| {
        url.* = .{ .string = case[0] };
        try std.testing.expectError(case[1], list.append(part.value));
    }
    url.* = .{ .string = valid };
    list.bytes = max_bytes - 7;
    try std.testing.expectError(error.ImageTooLarge, list.append(part.value));
    list.bytes = 0;
    list.tokens = max_total_tokens;
    try std.testing.expectError(error.ImageTooLarge, list.append(part.value));
    list.tokens = 0;
    list.pixels = max_pixels - 10;
    try std.testing.expectError(error.ImageTooLarge, list.append(part.value));
    list.pixels = 0;
    for (0..max_images) |_| try std.testing.expectEqual(1, try list.append(part.value));
    try std.testing.expectError(error.TooManyImages, list.append(part.value));
}

test "Glimmer image cache identities include geometry, never wrap and validate markers" {
    var reg: Registry = .{};
    var img = Image{ .bytes = "", .kind = .png, .key = .{ .digest = .{0} ** 32, .grid = .{ .width = 56, .height = 28, .cols = 2, .rows = 1 } } };
    const ids = [_]u32{ 123, start_id, patch_id, patch_id, end_id, 456 };
    var keys = ids;
    var positions: [1]usize = undefined;
    try reg.bind(&keys, &.{img}, &positions);
    try std.testing.expectEqual(2, positions[0]);
    try std.testing.expect(keys[1] > 202048);
    const first = keys[1];
    try std.testing.expectEqual(first, try reg.intern(img.key));
    std.mem.swap(u32, &img.key.grid.rows, &img.key.grid.cols);
    try std.testing.expect(first != try reg.intern(img.key));
    for (0..300) |i| {
        std.mem.writeInt(u32, img.key.digest[0..4], @intCast(i), .little);
        try std.testing.expect(first != try reg.intern(img.key));
    }
    reg.next = std.math.maxInt(u32);
    img.key.digest[31] = 1;
    try std.testing.expectError(error.ImageIdentityExhausted, reg.intern(img.key));
    keys = ids;
    keys[3] = 0;
    try std.testing.expectError(error.ImageTokenMismatch, reg.bind(&keys, &.{img}, &positions));
    try std.testing.expectError(error.ImageTokenMismatch, reg.bind(&keys, &.{}, &.{}));
}

test "Glimmer image feature copies are clipped at a tile or restored prefix" {
    const bytes = try std.testing.allocator.alloc(u8, feature_bytes * 3);
    defer std.testing.allocator.free(bytes);
    const span: Span = .{ .start = 2047, .features = bytes };
    try std.testing.expect(span.overlap(1, 2046) == null);
    const head = span.overlap(0, 2048).?;
    try std.testing.expectEqual(feature_bytes * 2047, head.offset);
    try std.testing.expectEqual(feature_bytes, head.bytes.len);
    const tail = span.overlap(2048, 2048).?;
    try std.testing.expectEqual(0, tail.offset);
    try std.testing.expectEqual(feature_bytes * 2, tail.bytes.len);
    try std.testing.expect(tail.bytes.ptr == bytes.ptr + feature_bytes);
    try std.testing.expect(span.overlap(2049, 1).?.bytes.ptr == bytes.ptr + feature_bytes * 2);
    try std.testing.expect(span.overlap(2050, 2) == null);
}
