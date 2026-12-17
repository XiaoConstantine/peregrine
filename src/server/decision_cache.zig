//! Small per-model RAM cache for deterministic decisions. Only the rendered
//! state, rendered question, ordered label IDs and temperature affect the
//! probabilities. The caller always emits its own question and option names.
//! A hash filters candidates. A hit requires a complete byte comparison.
const std = @import("std");
const Io = std.Io;
const systemone = @import("../systemone.zig");
const Cache = @This();

pub const Key = struct {
    prefix: []const u8,
    suffix: []const u8,
    labels: []const u32,
    temperature: f64,

    fn hash(self: Key) ?u64 {
        if (self.prefix.len + self.suffix.len > max_bytes or self.labels.len > max_labels) return null;
        return std.hash.Wyhash.hash(std.hash.Wyhash.hash(0, self.prefix), self.suffix);
    }
};

pub const Usage = struct { prefix: usize, suffix: usize };

const max_bytes = 8192;
const max_labels = systemone.max_choice_options;
const capacity = 128;
const Entry = struct {
    stamp: u64,
    hash: u64,
    usage: Usage,
    prefix_len: usize,
    len: usize,
    count: usize,
    temperature: f64,
    text: [max_bytes]u8,
    labels: [max_labels]u32,
    probabilities: [max_labels]f64,

    fn matches(self: *const Entry, key: Key, hash: u64) bool {
        return self.hash == hash and self.temperature == key.temperature and self.prefix_len == key.prefix.len and
            std.mem.eql(u32, self.labels[0..self.count], key.labels) and
            std.mem.eql(u8, self.text[0..self.prefix_len], key.prefix) and
            std.mem.eql(u8, self.text[self.prefix_len..self.len], key.suffix);
    }
};

pub const bytes = capacity * @sizeOf(Entry);
entries: []Entry = &.{},
used: usize = 0,
tick: u64 = 0,
mutex: Io.Mutex = .init,

pub fn init(gpa: std.mem.Allocator) !Cache {
    return .{ .entries = try gpa.alloc(Entry, capacity) };
}

pub fn deinit(self: *Cache, gpa: std.mem.Allocator) void {
    gpa.free(self.entries);
}

pub fn get(self: *Cache, io: Io, key: Key, out: []f64) ?Usage {
    if (self.entries.len == 0) return null;
    const hash = key.hash() orelse return null;
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    for (self.entries[0..self.used]) |*e| {
        if (!e.matches(key, hash)) continue;
        self.tick +%= 1;
        e.stamp = self.tick;
        @memcpy(out, e.probabilities[0..e.count]);
        return e.usage;
    }
    return null;
}

pub fn put(self: *Cache, io: Io, key: Key, probabilities: []const f64, usage: Usage) void {
    if (self.entries.len == 0) return;
    const hash = key.hash() orelse return;
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    var e = &self.entries[0];
    for (self.entries[0..self.used]) |*candidate| {
        // Another connection can finish an identical miss first.
        if (candidate.matches(key, hash)) return;
        if (candidate.stamp < e.stamp) e = candidate;
    }
    if (self.used < self.entries.len) {
        e = &self.entries[self.used];
        self.used += 1;
    }
    self.tick +%= 1;
    e.stamp = self.tick;
    e.hash = hash;
    e.usage = usage;
    e.temperature = key.temperature;
    e.prefix_len = key.prefix.len;
    e.len = key.prefix.len + key.suffix.len;
    e.count = key.labels.len;
    @memcpy(e.text[0..e.prefix_len], key.prefix);
    @memcpy(e.text[e.prefix_len..e.len], key.suffix);
    @memcpy(e.labels[0..e.count], key.labels);
    @memcpy(e.probabilities[0..e.count], probabilities);
}

test "only identical rendered input, split, label order and temperature hit" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var cache = try init(gpa);
    defer cache.deinit(gpa);
    var key = Key{ .prefix = "abc", .suffix = "xy", .labels = &.{ 3, 5 }, .temperature = 1 };
    const values = [_]f64{ 0.125, 0.875 };
    var out: [2]f64 = undefined;
    const usage = Usage{ .prefix = 2, .suffix = 1 };
    cache.put(io, key, &values, usage);
    cache.put(io, key, &values, usage);
    try std.testing.expectEqual(1, cache.used);
    try std.testing.expectEqual(usage, cache.get(io, key, &out).?);
    try std.testing.expectEqualSlices(f64, &values, &out);
    key.temperature = 0.8;
    try std.testing.expect(cache.get(io, key, &out) == null);
    key.temperature = 1;
    key.labels = &.{ 5, 3 };
    try std.testing.expect(cache.get(io, key, &out) == null);
    key.labels = &.{ 3, 5 };
    key.prefix = "ab";
    key.suffix = "cxy";
    cache.entries[0].hash = key.hash().?;
    try std.testing.expect(cache.get(io, key, &out) == null);
    key.prefix = "abl";
    key.suffix = "xy";
    cache.entries[0].hash = key.hash().?;
    try std.testing.expect(cache.get(io, key, &out) == null);
    key.prefix = "a" ** max_bytes;
    cache.put(io, key, &values, usage);
    try std.testing.expect(cache.get(io, key, &out) == null);
    var disabled: Cache = .{};
    key.prefix = "abc";
    disabled.put(io, key, &values, usage);
    try std.testing.expect(disabled.get(io, key, &out) == null);
}

test "a recently read question survives eviction" {
    var small: [2]Entry = undefined;
    var cache: Cache = .{ .entries = &small };
    const io = std.testing.io;
    var key = Key{ .prefix = "prefix", .suffix = "A", .labels = &.{ 1, 2 }, .temperature = 1 };
    const values = [_]f64{ 0.75, 0.25 };
    var out: [2]f64 = undefined;
    const usage = Usage{ .prefix = 3, .suffix = 2 };
    cache.put(io, key, &values, usage);
    key.suffix = "B";
    cache.put(io, key, &values, usage);
    key.suffix = "A";
    try std.testing.expect(cache.get(io, key, &out) != null);
    key.suffix = "C";
    cache.put(io, key, &values, usage);
    key.suffix = "B";
    try std.testing.expect(cache.get(io, key, &out) == null);
    key.suffix = "A";
    try std.testing.expect(cache.get(io, key, &out) != null);
}
