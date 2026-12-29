//! Projected image cache for a single Glimmer server. Metadata probes
//! never take the model queue. Encoder turns are bounded and cancelable.
const std = @import("std");
const image = @import("../model/glimmer/image.zig");
const vision = @import("../model/glimmer/vision.zig");
const now = @import("../runtime/time.zig").monotonicNowNs;
const Io = std.Io;
const A = std.mem.Allocator;
const Self = @This();
const Status = @import("status.zig");

a: A,
io: Io,
lookup: Io.Mutex = .init,
encoder: Io.Mutex = .init,
// One in-flight compact preview may yield its *evaluated* vision
// state to the foreground request that interrupted it. Protected by
// encoder, never by the GPU ticket. No input bytes or slot pointers.
pending: ?Progress = null,
resolved: Io.Event = .unset,
preview_lock: Io.Mutex = .init,
latest: std.atomic.Value(u64) = .init(0),
registry: image.Registry = .{},
cache: [image.cache_capacity]?*Feature = @splat(null),

/// The LRU owns one reference. An admitted request pins its features
/// through prefill, even if another stream evicts them in the meantime.
const Feature = struct {
    key: image.Key,
    rows: []u8,
    refs: std.atomic.Value(usize) = .init(1),

    fn create(a: A, key: image.Key) !*Feature {
        const f = try a.create(Feature);
        errdefer a.destroy(f);
        f.* = .{ .key = key, .rows = try a.alloc(u8, key.grid.tokens() * image.feature_bytes) };
        return f;
    }

    fn retain(f: *Feature) *Feature {
        _ = f.refs.fetchAdd(1, .monotonic);
        return f;
    }

    fn release(f: *Feature, a: A) void {
        if (f.refs.fetchSub(1, .acq_rel) != 1) return;
        a.free(f.rows);
        a.destroy(f);
    }
};

const Progress = struct {
    feature: *Feature,
    next: usize,
    work_ns: u64,
    serial: u64,
    expires: u64,
};

// The request counter changes before the image has even been parsed.
// Allow parsing and one decode turn for admission, off the GPU and
// outside the slot lease. Only a matching foreground can take the work.
const transfer_ns = 80 * std.time.ns_per_ms;

fn offer(self: *Self, job: Preview, f: *Feature, next: usize, work_ns: u64) bool {
    if (next == 0 or !job.oneQuestion()) return false;
    std.debug.assert(self.pending == null);
    self.resolved.reset();
    self.pending = .{
        .feature = f.retain(),
        .next = next,
        .work_ns = work_ns,
        .serial = job.serial,
        .expires = now() +| transfer_ns,
    };
    return true;
}

// Always the first action under encoder. At an image mismatch the
// staging buffer must be cleared before even preparing the next image.
fn take(self: *Self, comptime backend: type, key: ?image.Key) ?Progress {
    const p = self.pending orelse return null;
    self.pending = null;
    self.resolved.set(self.io);
    if (key) |want| {
        if (p.serial == self.latest.load(.acquire) and now() < p.expires and std.meta.eql(want, p.feature.key))
            return p;
    }
    if (p.next < backend.layers + 2) backend.clear();
    p.feature.release(self.a);
    return null;
}

/// The incoming chat has its slot and won't need any encoder work.
/// Signal only. The preview owner cleans up outside the foreground path.
pub fn skipTransfer(self: *Self) void {
    self.resolved.set(self.io);
}

// Called by the preview owner before unlocking preview_lock, after
// returning its slot. If the encoder is busy, the new owner takes or
// discards the offer itself. Never wait for a foreground encode to end.
fn expire(self: *Self, comptime backend: type) void {
    if (!self.encoder.tryLock()) return;
    const deadline = if (self.pending) |p| p.expires else 0;
    self.encoder.unlock(self.io);
    if (deadline == 0) return;
    const left = deadline -| now();
    if (left > 0) self.resolved.waitTimeout(self.io, .{ .duration = .{ .clock = .awake, .raw = .fromNanoseconds(left) } }) catch {};
    if (!self.encoder.tryLock()) return;
    defer self.encoder.unlock(self.io);
    _ = self.take(backend, null);
}

pub fn create(a: A, io: Io) !*Self {
    const self = try a.create(Self);
    self.* = .{ .a = a, .io = io };
    return self;
}

pub fn destroy(self: *Self) void {
    std.debug.assert(self.pending == null);
    for (self.cache) |item| if (item) |f| f.release(self.a);
    self.a.destroy(self);
}

pub fn bind(self: *Self, ids: []u32, images: []const image.Image, starts: []usize) !void {
    self.lookup.lockUncancelable(self.io);
    defer self.lookup.unlock(self.io);
    try self.registry.bind(ids, images, starts);
}

fn get(self: *Self, key: image.Key) ?*Feature {
    self.lookup.lockUncancelable(self.io);
    defer self.lookup.unlock(self.io);
    for (&self.cache, 0..) |item, i| {
        const f = item orelse return null;
        if (!std.meta.eql(key, f.key)) continue;
        std.mem.copyBackwards(?*Feature, self.cache[1..][0..i], self.cache[0..i]);
        self.cache[0] = f;
        return f.retain();
    }
    return null;
}

fn remember(self: *Self, f: *Feature) void {
    self.lookup.lockUncancelable(self.io);
    const n = self.cache.len - 1;
    const old = self.cache[n];
    std.mem.copyBackwards(?*Feature, self.cache[1..], self.cache[0..n]);
    self.cache[0] = f.retain();
    self.lookup.unlock(self.io);
    if (old) |evicted| evicted.release(self.a);
}

/// One best-effort preview for the whole server. Issue the serial before
/// waiting for the previous preview so bursts can skip intermediate frames.
/// Foreground requests count themselves before parsing or slot admission.
pub const Preview = struct {
    cache: *Self,
    serial: u64,
    foreground: *const Status,
    chats: u64,
    decisions: u64,
    compact: bool = false,
    transfer: bool = false,

    pub fn check(self: Preview) !void {
        if (self.serial != self.cache.latest.load(.acquire)) return error.PreviewSuperseded;
        // Existing decoders may finish. Any new foreground request wins,
        // even if an older one finished and the active count is unchanged.
        if (self.foreground.chats.load(.monotonic) != self.chats or
            self.foreground.decisions.load(.monotonic) != self.decisions)
            return error.PreviewBusy;
    }

    pub fn yieldToQuestion(self: Preview, layer: usize) !bool {
        self.check() catch |err| {
            if (err == error.PreviewBusy and layer != 0 and self.oneQuestion()) return true;
            return err;
        };
        return false;
    }

    pub fn oneQuestion(self: Preview) bool {
        return self.transfer and self.serial == self.cache.latest.load(.acquire) and
            self.foreground.chats.load(.monotonic) == self.chats +% 1 and
            self.foreground.decisions.load(.monotonic) == self.decisions;
    }

    pub fn lock(self: Preview) void {
        self.cache.preview_lock.lockUncancelable(self.cache.io);
    }

    pub fn unlock(self: Preview) void {
        if (self.transfer) self.cache.expire(vision);
        self.cache.preview_lock.unlock(self.cache.io);
    }
};

pub fn preview(self: *Self, foreground: *const Status) Preview {
    return .{
        .cache = self,
        .serial = self.latest.fetchAdd(1, .acq_rel) +% 1,
        .foreground = foreground,
        .chats = foreground.chats.load(.monotonic),
        .decisions = foreground.decisions.load(.monotonic),
    };
}

pub const Prepared = struct {
    refs: [image.max_images]*Feature = undefined,
    spans: [image.max_images]image.Span = undefined,
    count: usize = 0,
    job: ?Preview = null,
    hits: u32 = 0,
    prefix_hits: u32 = 0,
    // Include image rows restored from the prompt cache.
    image_rows: usize = 0,
    // First row after the last skipped patch. A prefix below this floor
    // must never enter the embedding path without its projected rows.
    through: usize = 0,
    resumed_stages: u32 = 0,
    resumed_ns: u64 = 0,
    work_ns: u64 = 0,
    max_stage_ns: u64 = 0,

    pub fn deinit(self: *Prepared, a: A) void {
        for (self.refs[0..self.count]) |f| f.release(a);
        self.count = 0;
    }

    /// A canceled preview never displaces another frame from the LRU.
    /// The slot stays private until its complete checkpoint is published.
    pub fn commitPreview(self: *const Prepared) void {
        const cache = self.job.?.cache;
        for (self.refs[0..self.count]) |f| {
            if (cache.get(f.key)) |old| old.release(cache.a) else cache.remember(f);
        }
    }

    /// A foreground request may arrive after projection but before the
    /// preview has a valid prompt checkpoint. Transfer only the image.
    pub fn offerProjection(self: *const Prepared) void {
        const job = self.job orelse return;
        if (!job.transfer or self.count != 1 or self.hits != 0) return;
        const cache = job.cache;
        cache.encoder.lockUncancelable(cache.io);
        defer cache.encoder.unlock(cache.io);
        _ = cache.offer(job, self.refs[0], vision.layers + 2, self.work_ns);
    }

    fn hit(self: *Prepared, f: *Feature) *Feature {
        self.hits += 1;
        return f;
    }
};

pub fn prepare(self: *Self, batch: anytype, socket: std.posix.fd_t, images: []const image.Image, starts: []const usize, reusable: usize, job: ?Preview) !Prepared {
    return self.prepareWith(vision, batch, socket, images, starts, reusable, job);
}

fn prepareWith(self: *Self, comptime backend: type, batch: anytype, socket: std.posix.fd_t, images: []const image.Image, starts: []const usize, reusable: usize, job: ?Preview) !Prepared {
    var result: Prepared = .{ .job = job };
    errdefer result.deinit(self.a);
    // Decide once, before the first encoder stage. Count even cached
    // rows so the same preview gets the same policy during prefill.
    for (images) |im| result.image_rows += im.key.grid.tokens();
    if (result.job) |*p| p.compact = result.image_rows <= compact_rows;
    for (images, starts) |im, start| {
        // Only the acquired slot's own image-tagged checkpoint is stable
        // before the GPU turn. Never speculate that a peer will lend a row.
        const end = start + im.key.grid.tokens();
        if (end <= reusable) {
            result.hits += 1;
            result.prefix_hits += 1;
            result.through = end;
            continue;
        }
        const f = try self.project(backend, batch, socket, im, &result);
        result.refs[result.count] = f;
        result.spans[result.count] = .{ .start = start, .features = f.rows };
        result.count += 1;
    }
    if (job == null and result.hits == images.len) self.skipTransfer();
    return result;
}

fn project(self: *Self, comptime backend: type, batch: anytype, socket: std.posix.fd_t, im: image.Image, stats: *Prepared) !*Feature {
    if (stats.job) |job| try job.check();
    if (self.get(im.key)) |f| return stats.hit(f);
    if (stats.job != null) {
        for (stats.refs[0..stats.count]) |f| if (std.meta.eql(im.key, f.key)) return stats.hit(f.retain());
    }
    // A hit on an unrelated image can proceed while this one encodes.
    // Never wait for the encoder mutex while holding a GPU ticket.
    self.encoder.lockUncancelable(self.io);
    defer self.encoder.unlock(self.io);
    const Queue = @TypeOf(batch.*);
    const connected = Queue.connected(socket);
    const progress = self.take(backend, if (connected and stats.job == null) im.key else null);
    if (!connected) return error.Canceled;
    if (progress == null) {
        if (self.get(im.key)) |f| return stats.hit(f);
    }
    const start = now();
    const result = if (progress) |p| p.feature else try Feature.create(self.a, im.key);
    errdefer result.release(self.a);
    var stage: usize = if (progress) |p| p.next else 0;
    var clear = stage < backend.layers + 2;
    defer if (clear) backend.clear();
    errdefer |err| if (err == error.PreviewBusy and Queue.connected(socket)) {
        if (stats.job) |job| {
            if (self.offer(job, result, stage, stats.work_ns) and stage < backend.layers + 2) clear = false;
        }
    };
    if (progress) |p| {
        stats.resumed_stages = @intCast(p.next);
        stats.resumed_ns = p.work_ns;
    } else {
        try backend.prepare(im);
        stats.work_ns += now() - start;
    }
    while (stage < backend.layers + 2) {
        if (stats.job) |job| try batch.beginPreview(job, socket) else batch.beginChunk();
        defer batch.leave();
        const start_stage = stage;
        const acquired = now();
        defer {
            const ns = now() - acquired;
            stats.work_ns += ns;
            stats.max_stage_ns = @max(stats.max_stage_ns, ns);
        }
        while (true) {
            if (stats.job) |job| {
                try job.check();
                if (stage != start_stage) try batch.checkPreview();
            }
            if (!Queue.connected(socket)) return error.Canceled;
            const before = now();
            try backend.stage(stage, result.rows);
            stage += 1;
            const end = now();
            if (!extendTurn(start_stage, stage, im.key.grid.tokens(), stats.job != null, end - acquired, end - before)) break;
        }
    }
    if (stats.job) |job| try job.check() else self.remember(result);
    return result;
}

pub const compact_rows = 512;

/// A 512-row screenshot takes only a few ms per stage. Waiting for a
/// whole decode round after every short group costs more than the image.
/// Bound consecutive stages even on a fast clock. Use the previous stage
/// to estimate the next one, checking for cancellation between the two.
/// Stage zero embeds patches, stages 1..50 are layers, 51 projects.
fn extendTurn(start: usize, next: usize, rows: usize, background: bool, elapsed: u64, last: u64) bool {
    const count = next - start + 1;
    if (rows <= compact_rows) {
        if (next >= vision.layers + 2) return false;
        if (background) return count <= 4 and elapsed +| last <= 17 * std.time.ns_per_ms;
        return count <= 16 and elapsed +| last <= 64 * std.time.ns_per_ms;
    }
    // Larger previews always yield. Keep global attention on separate
    // turns for grids above 1,024 rows.
    if (background) return false;
    if (start == 0 or next > vision.layers) return false;
    if (count > 8 or rows * count > 6144) return false;
    if (rows > 1024 and (start % 4 == 0 or next % 4 == 0 or next == vision.layers)) return false;
    return elapsed +| last <= 28 * std.time.ns_per_ms;
}

test "foreground encoder turns respect time, work and full attention boundaries" {
    const ms = std.time.ns_per_ms;
    const expect = std.testing.expect;
    try expect(!extendTurn(0, 1, 513, false, 0, 0));
    try expect(extendTurn(1, 2, 2691, false, 12 * ms, 12 * ms));
    try expect(!extendTurn(1, 2, 2691, false, 15 * ms, 15 * ms));
    try expect(!extendTurn(1, 3, 2691, false, 1, 1));
    try expect(!extendTurn(3, 4, 2691, false, 1, 1));
    try expect(!extendTurn(4, 5, 2691, false, 1, 1));
    try expect(!extendTurn(49, 50, 2691, false, 1, 1));
    try expect(!extendTurn(50, 51, 513, false, 1, 1));
    try expect(extendTurn(1, 8, 513, false, 21 * ms, 3 * ms));
    try expect(!extendTurn(1, 9, 513, false, 0, 0));
    try expect(!extendTurn(1, 2, 4096, false, 0, 0));
}

test "short image turns bound preview work and stop after projection" {
    const ms = std.time.ns_per_ms;
    const expect = std.testing.expect;
    try expect(extendTurn(0, 1, 510, false, 3 * ms, 3 * ms));
    try expect(extendTurn(0, 15, 512, false, 60 * ms, 4 * ms));
    try expect(!extendTurn(0, 16, 512, false, 0, 0));
    try expect(!extendTurn(0, 13, 510, false, 60 * ms, 5 * ms));
    try expect(extendTurn(48, 51, 512, true, 12 * ms, 5 * ms));
    try expect(!extendTurn(48, 51, 512, true, 13 * ms, 5 * ms));
    try expect(!extendTurn(1, 5, 1, true, 0, 0));
    try expect(!extendTurn(1, 2, 513, true, 0, 0));
    try expect(!extendTurn(51, 52, 512, false, 0, 0));
    try expect(!extendTurn(51, 52, 512, true, 0, 0));

    // With uniform four-ms stages a 30 x 17 frame needs four
    // foreground turns or thirteen lower-priority preview turns.
    for ([_]bool{ false, true }, [_]usize{ 4, 13 }) |background, expected| {
        var first: usize = 0;
        var turns: usize = 0;
        for (1..53) |next| {
            if (extendTurn(first, next, 510, background, (next - first) * 4 * ms, 4 * ms)) continue;
            turns += 1;
            first = next;
        }
        try std.testing.expectEqual(expected, turns);
        try std.testing.expectEqual(52, first);
    }
}

const TestEncoder = struct {
    const layers = 50;
    var held = false;
    var fail = false;
    var foreground: Status = .{ .settings = undefined, .started = 0 };
    var interrupt: ?usize = null;
    var decision = false;
    var prepares: usize = 0;
    var clears: usize = 0;
    fn reset() void {
        held = false;
        fail = false;
        interrupt = null;
        decision = false;
        prepares = 0;
        clears = 0;
        foreground = .{ .settings = undefined, .started = 0 };
    }
    var stages: usize = 0;
    var turns: usize = 0;
    var cleared = false;
    fn connected(socket: std.posix.fd_t) bool {
        return socket != -1;
    }
    fn beginPreview(self: *@This(), job: Preview, _: std.posix.fd_t) !void {
        try job.check();
        self.beginChunk();
    }
    fn checkPreview(_: *@This()) !void {
        std.debug.assert(held);
    }
    fn beginChunk(_: *@This()) void {
        std.debug.assert(!held);
        held = true;
        turns += 1;
    }
    fn leave(_: *@This()) void {
        std.debug.assert(held);
        held = false;
    }
    fn prepare(_: image.Image) !void {
        try std.testing.expect(!held);
        prepares += 1;
        cleared = false;
        stages = 0;
        turns = 0;
    }
    fn stage(i: usize, dst: []u8) !void {
        try std.testing.expect(held);
        try std.testing.expectEqual(stages, i);
        stages += 1;
        if (interrupt == i) foreground.begin(decision);
        if (fail and i == 7) return error.ImageEncoderFailed;
        if (i == layers + 1) @memset(dst, 91);
    }
    fn clear() void {
        std.debug.assert(!held);
        clears += 1;
        cleared = true;
    }
};

test "Glimmer image misses yield between turns and failures release the queue without publication" {
    const Fake = TestEncoder;
    Fake.reset();
    const t = std.testing;
    const cache = try create(t.allocator, t.io);
    defer cache.destroy();
    var b = Fake{};
    var stats: Prepared = .{};
    var im: image.Image = .{ .bytes = "", .kind = .png, .key = .{
        .grid = .{ .width = 28, .height = 28, .cols = 1, .rows = 1 },
        .digest = @splat(0),
    } };
    try t.expectError(error.Canceled, cache.project(Fake, &b, -1, im, &stats));
    Fake.fail = true;
    try t.expectError(error.ImageEncoderFailed, cache.project(Fake, &b, 1, im, &stats));
    try t.expect(Fake.cleared and !Fake.held and cache.get(im.key) == null);
    Fake.fail = false;
    const early = cache.preview(&Fake.foreground);
    const latest = cache.preview(&Fake.foreground);
    stats.job = early;
    try t.expectError(error.PreviewSuperseded, cache.project(Fake, &b, 1, im, &stats));
    stats.job = latest;
    Fake.interrupt = 6;
    try t.expectError(error.PreviewBusy, cache.project(Fake, &b, 1, im, &stats));
    try t.expectEqual(7, Fake.stages);
    try t.expect(Fake.cleared and !Fake.held and cache.get(im.key) == null);
    Fake.interrupt = null;
    Fake.foreground.end();
    const fresh = cache.preview(&Fake.foreground);
    {
        const images = [_]image.Image{ im, im };
        var unpublished = try cache.prepareWith(Fake, &b, 1, &images, &.{ 1, 4 }, 0, fresh);
        defer unpublished.deinit(t.allocator);
        try t.expect(cache.get(im.key) == null);
        try t.expect(unpublished.hits == 1 and unpublished.refs[0] == unpublished.refs[1]);
        try t.expect(unpublished.job.?.compact);
    }
    try t.expect(cache.get(im.key) == null);
    {
        var completed = try cache.prepareWith(Fake, &b, 1, &.{im}, &.{1}, 0, fresh);
        defer completed.deinit(t.allocator);
        completed.commitPreview();
    }
    {
        // Even a fully cached frame makes the foreground/preview
        // distinction at prefill. Sum image rows across the request.
        var screen = im;
        screen.key.grid.cols = 32;
        screen.key.grid.rows = 16;
        var small = try cache.prepareWith(Fake, &b, 1, &.{screen}, &.{1}, 513, fresh);
        defer small.deinit(t.allocator);
        try t.expect(small.job.?.compact and small.prefix_hits == 1);
        var large = try cache.prepareWith(Fake, &b, 1, &.{ screen, im }, &.{ 1, 515 }, 516, fresh);
        defer large.deinit(t.allocator);
        try t.expect(!large.job.?.compact and large.prefix_hits == 2);
    }
    const first = cache.get(im.key) orelse return error.MissingPreview;
    defer first.release(t.allocator);
    try t.expectEqual(52, Fake.stages);
    try t.expect(Fake.turns >= 13 and Fake.turns <= 52);
    try t.expect(Fake.cleared and !Fake.held);
    Fake.stages = 0;
    stats.job = null;
    const second = try cache.project(Fake, &b, 1, im, &stats);
    second.release(t.allocator);
    try t.expect(first == second and Fake.stages == 0 and stats.hits == 1);
    const original = im.key;
    for (1..image.cache_capacity + 1) |i| {
        im.key.digest[0] = @intCast(i);
        const f = try cache.project(Fake, &b, 1, im, &stats);
        try t.expect(first != f);
        f.release(t.allocator);
    }
    try t.expectEqual(52, Fake.stages);
    try t.expect(Fake.turns >= 4 and Fake.turns <= 52);
    try t.expect(cache.get(original) == null);
    try t.expectEqual(91, first.rows[0]); // still pinned by the original stream

    // No projection remains for the first frame. Covering its final
    // patch avoids all 52 stages, while an uncached later frame still
    // needs exactly one encode, even when it has the same layout.
    var old = im;
    old.key = original;
    im.key.digest[0] = 32;
    Fake.stages = 0;
    var retry = try cache.prepareWith(Fake, &b, 1, &.{old}, &.{13}, 14, null);
    defer retry.deinit(t.allocator);
    try t.expectEqual(1, retry.image_rows);
    try t.expect(retry.hits == 1 and retry.prefix_hits == 1 and retry.count == 0 and retry.through == 14);
    try t.expectEqual(0, Fake.stages);
    var mixed = try cache.prepareWith(Fake, &b, 1, &.{ old, im }, &.{ 13, 33 }, 33, null);
    defer mixed.deinit(t.allocator);
    try t.expectEqual(2, mixed.image_rows);
    try t.expect(mixed.prefix_hits == 1 and mixed.count == 1 and mixed.spans[0].start == 33);
    try t.expectEqual(52, Fake.stages);
    try t.expect(cache.get(original) == null);
    Fake.stages = 0;
    var partial = try cache.prepareWith(Fake, &b, 1, &.{old}, &.{13}, 13, null);
    defer partial.deinit(t.allocator);
    try t.expect(partial.prefix_hits == 0 and partial.count == 1 and partial.through == 0);
    try t.expectEqual(52, Fake.stages);
}

const test_screen = image.Image{ .bytes = "", .kind = .png, .key = .{
    .grid = .{ .width = 56, .height = 28, .cols = 2, .rows = 1 },
    .digest = @splat(77),
} };

test "an interrupted compact preview can hand off every evaluated stage exactly once" {
    const t = std.testing;
    const Fake = TestEncoder;
    var b = Fake{};
    const total = Fake.layers + 2;
    for (0..total + 1) |stop| {
        Fake.reset();
        const cache = try create(t.allocator, t.io);
        defer cache.destroy();
        var job = cache.preview(&Fake.foreground);
        job.transfer = true;
        if (stop == total) {
            // Interrupted in the LM. The projection is valid even though
            // the slot containing a partial prefill must be invalidated.
            var p = try cache.prepareWith(Fake, &b, 1, &.{test_screen}, &.{1}, 0, job);
            defer p.deinit(t.allocator);
            Fake.foreground.begin(false);
            p.offerProjection();
        } else {
            Fake.interrupt = stop;
            try t.expectError(error.PreviewBusy, cache.prepareWith(Fake, &b, 1, &.{test_screen}, &.{1}, 0, job));
        }
        defer Fake.foreground.end();
        Fake.interrupt = null;
        try t.expect(cache.get(test_screen.key) == null and !Fake.held);
        const done = @min(total, stop + 1);
        try t.expectEqual(done, Fake.stages);
        try t.expectEqual(done == total, Fake.cleared);
        var resumed = try cache.prepareWith(Fake, &b, 1, &.{test_screen}, &.{1}, 0, null);
        defer resumed.deinit(t.allocator);
        cache.expire(Fake);
        try t.expectEqual(done, resumed.resumed_stages);
        try t.expectEqual(0, resumed.hits);
        try t.expect(cache.pending == null and !Fake.held);
        try t.expectEqual(total, Fake.stages);
        try t.expectEqual(1, Fake.prepares);
        try t.expectEqual(1, Fake.clears);
        try t.expect(std.mem.allEqual(u8, resumed.spans[0].features, 91));
        var replay = try cache.prepareWith(Fake, &b, 1, &.{test_screen}, &.{1}, 0, null);
        defer replay.deinit(t.allocator);
        try t.expect(replay.hits == 1 and replay.resumed_stages == 0);
        try t.expectEqual(1, Fake.prepares);
    }
}

test "preview progress is private, bounded, and discarded on error or mismatch" {
    const t = std.testing;
    const Fake = TestEncoder;
    var b = Fake{};
    const Case = enum { pixels, grid, newer, expired, abandoned, decision, text, disconnected, failed };
    for (std.enums.values(Case)) |reason| {
        Fake.reset();
        const cache = try create(t.allocator, t.io);
        defer cache.destroy();
        var job = cache.preview(&Fake.foreground);
        job.transfer = true;
        Fake.interrupt = 6;
        Fake.decision = reason == .decision;
        try t.expectError(error.PreviewBusy, cache.prepareWith(Fake, &b, 1, &.{test_screen}, &.{1}, 0, job));
        defer Fake.foreground.end();
        Fake.interrupt = null;
        var next = test_screen;
        switch (reason) {
            .pixels => next.key.digest[0] ^= 1,
            .grid => std.mem.swap(u32, &next.key.grid.cols, &next.key.grid.rows),
            .newer => _ = cache.preview(&Fake.foreground),
            .expired, .abandoned => {
                cache.pending.?.expires = 1;
                if (reason == .abandoned) cache.expire(Fake);
            },
            .decision => try t.expect(cache.pending == null and Fake.cleared),
            .text => {
                cache.skipTransfer();
                cache.expire(Fake);
                try t.expect(cache.pending == null and Fake.cleared);
            },
            .disconnected => try t.expectError(error.Canceled, cache.prepareWith(Fake, &b, -1, &.{next}, &.{1}, 0, null)),
            .failed => {
                Fake.fail = true;
                try t.expectError(error.ImageEncoderFailed, cache.prepareWith(Fake, &b, 1, &.{next}, &.{1}, 0, null));
                Fake.fail = false;
            },
        }
        try t.expect(cache.get(test_screen.key) == null);
        var fresh = try cache.prepareWith(Fake, &b, 1, &.{next}, &.{1}, 0, null);
        defer fresh.deinit(t.allocator);
        try t.expect(fresh.resumed_stages == 0 and fresh.hits == 0);
        try t.expectEqual(2, Fake.prepares);
        try t.expectEqual(2, Fake.clears);
        try t.expect(cache.pending == null and !Fake.held);
    }
}
