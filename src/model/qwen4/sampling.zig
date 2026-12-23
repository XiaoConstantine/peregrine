//! A request owns its RNG and token counts. Draw from the target's BF16
//! logits only at positions which actually follow the accepted prefix.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// generation_config.json's eos_token_id: <|im_end|>, <|endoftext|>.
pub const eos = [_]u32{ 248046, 248044 };

/// Selection belongs to one stream. Count positions from its accepted
/// output, never from a prompt offset, a batch row or a speculative guess.
pub const Selection = struct {
    sampler: ?*Sampler = null,
    suppress_eos: bool = false,

    pub fn at(self: Selection, offset: usize) Selection {
        return .{ .sampler = self.sampler, .suppress_eos = self.suppress_eos and offset == 0 };
    }

    /// A successor must wait until the host publishes the selected ID.
    pub fn needsHost(self: Selection) bool {
        return self.sampler != null or self.suppress_eos;
    }

    /// Only called on a completed target row. Hide both ends before
    /// penalties, ranking and normalization. Preserve the GPU's BF16
    /// log-softmax tie breaking whenever its greedy pick is allowed.
    pub fn pick(self: Selection, logits: []u16, greedy: u32) u32 {
        if (!self.suppress_eos) return if (self.sampler) |s| s.next(logits) else greedy;
        if (self.sampler == null and std.mem.indexOfScalar(u32, &eos, greedy) == null) return greedy;

        var saved: [eos.len]u16 = undefined;
        for (eos, &saved) |id, *word| {
            word.* = logits[id];
            logits[id] = bits(-std.math.inf(f32));
        }
        defer for (eos, saved) |id, word| {
            logits[id] = word;
        };
        if (self.sampler) |s| return s.next(logits);

        var best: u32 = 0;
        var peak = -std.math.inf(f32);
        for (logits, 0..) |word, id| {
            const value: f32 = @bitCast(@as(u32, word) << 16);
            if (value > peak) {
                peak = value;
                best = @intCast(id);
            }
        }
        return best;
    }
};

pub const Options = struct {
    temperature: f64 = 0,
    top_k: usize = 0,
    top_p: f64 = 1,
    presence_penalty: f32 = 0,
    frequency_penalty: f32 = 0,
    repetition_penalty: f32 = 1,
    seed: ?u64 = null,

    pub fn stochastic(self: Options) bool {
        return self.temperature > 0 and self.top_k != 1;
    }

    /// Hash the exact rendered UTF-8 prompt once. Other clients, retries,
    /// cached prefixes and scheduling must not perturb the draw sequence.
    pub fn withBaseSeed(self: Options, base: ?u64, prompt: []const u8) Options {
        const value = base orelse return self;
        if (self.seed != null or !self.stochastic()) return self;
        var options = self;
        options.seed = std.hash.XxHash64.hash(value, prompt);
        return options;
    }

    fn penalties(self: Options) bool {
        return self.presence_penalty != 0 or self.frequency_penalty != 0 or self.repetition_penalty != 1;
    }

    pub fn enabled(self: Options) bool {
        return self.stochastic() or self.penalties();
    }
};

const Item = struct {
    id: u32,
    value: f32,

    fn before(_: void, a: Item, b: Item) bool {
        return if (a.value == b.value) a.id < b.id else a.value > b.value;
    }
};

const small_k = 256;
const in_prompt: u32 = 1 << 31;

pub const Sampler = struct {
    options: Options,
    initial: u64,
    rng: std.Random.SplitMix64,
    counts: []u32,
    ranked: []Item,
    buckets: []u32,
    k: usize,

    pub fn init(gpa: Allocator, io: std.Io, options: Options, vocab: usize, prompt: []const u32) !Sampler {
        std.debug.assert(options.enabled() and vocab > 0);
        const k = if (!options.stochastic()) 1 else if (options.top_k == 0) vocab else @min(options.top_k, vocab);
        const counts = try gpa.alloc(u32, if (options.penalties()) vocab else 0);
        errdefer gpa.free(counts);
        const ranked_len = if (k <= small_k) k else if (k == vocab and counts.len == 0) 0 else vocab;
        const ranked = try gpa.alloc(Item, ranked_len);
        errdefer gpa.free(ranked);
        const buckets = try gpa.alloc(u32, if (k <= small_k) 0 else 1 << 16);
        var seed: u64 = undefined;
        if (options.seed) |value| seed = value else io.random(std.mem.asBytes(&seed));
        var self: Sampler = .{
            .options = options,
            .initial = seed,
            .rng = .init(seed),
            .counts = counts,
            .ranked = ranked,
            .buckets = buckets,
            .k = k,
        };
        self.reset(prompt, &.{});
        return self;
    }

    pub fn deinit(self: *Sampler, gpa: Allocator) void {
        gpa.free(self.buckets);
        gpa.free(self.ranked);
        gpa.free(self.counts);
    }

    /// Rewind past any worker lookahead on a reasoning intervention. Each
    /// emitted position gets one draw, including a transition and forced closer.
    pub fn reset(self: *Sampler, prompt: []const u32, generated: []const u32) void {
        self.rng = .init(self.initial);
        for (generated) |_| _ = self.rng.next();
        if (self.counts.len == 0) return;
        @memset(self.counts, 0);
        if (self.options.repetition_penalty != 1) {
            for (prompt) |id| if (id < self.counts.len) {
                self.counts[id] = in_prompt;
            };
        }
        for (generated) |id| self.counts[id] += 1;
    }

    fn score(self: *const Sampler, word: u16, id: usize) f32 {
        var value: f32 = @bitCast(@as(u32, word) << 16);
        if (self.counts.len == 0) return value;
        const count = self.counts[id];
        if (count == 0) return value;
        const factor = self.options.repetition_penalty;
        if (factor != 1) value = if (value < 0) value * factor else value / factor;
        const freq = count & ~in_prompt;
        if (freq != 0) value -= self.options.presence_penalty + self.options.frequency_penalty * @as(f32, @floatFromInt(freq));
        return value;
    }

    /// The shipped preset needs just 20 entries. Visit equal logits in
    /// token ID order so ties are stable across batch layouts.
    fn shortlist(self: *Sampler, logits: []const u16) []const Item {
        var used: usize = 0;
        var threshold = -std.math.inf(f32);
        // When penalties can only lower scores, reject whole vectors
        // before converting the BF16 values or reading the counts.
        const prune = self.options.presence_penalty >= 0 and self.options.frequency_penalty >= 0 and self.options.repetition_penalty >= 1;
        const width = 32;
        var start: usize = 0;
        while (start < logits.len) : (start += width) {
            const len = @min(width, logits.len - start);
            const block = logits[start..][0..len];
            if (prune and len == width) {
                const cutoff: u16 = @truncate(@as(u32, @bitCast(threshold)) >> 16);
                if (threshold >= 0) {
                    // Positive BF16 words sort like signed integers. Both
                    // zeros are ties and lower IDs already have priority.
                    const scores: @Vector(width, i16) = @bitCast(block[0..width].*);
                    if (@reduce(.Max, scores) <= @as(i16, @bitCast(cutoff & 0x7fff))) continue;
                } else {
                    // For negative cutoffs a better logit has a smaller
                    // unsigned word, including every nonnegative value.
                    // Keep equality since a penalized FP32 threshold may
                    // have been truncated towards zero.
                    const scores: @Vector(width, u16) = block[0..width].*;
                    if (@reduce(.Min, scores) > cutoff) continue;
                }
            }
            for (block, start..) |word, id| {
                const value = self.score(word, id);
                if (!(value > threshold) or !std.math.isFinite(value)) continue;
                used = @min(self.k, used + 1);
                var i = used - 1;
                while (i > 0 and self.ranked[i - 1].value < value) : (i -= 1) self.ranked[i] = self.ranked[i - 1];
                self.ranked[i] = .{ .id = @intCast(id), .value = value };
                if (used == self.k) threshold = self.ranked[used - 1].value;
            }
        }
        return self.ranked[0..used];
    }

    // Flipping the magnitude bits of positive words maps BF16 to descending
    // numeric order. The same operation maps the index back to the word.
    fn descending(word: u16) u16 {
        return if (word >= 0x8000) word else word ^ 0x7fff;
    }

    fn bucket(value: f32) u16 {
        if (value == 0) return 0x7fff;
        return descending(bits(value));
    }

    fn wide(self: *Sampler, logits: []const u16) []const Item {
        @memset(self.buckets, 0);
        for (logits, 0..) |word, id| {
            const value = self.score(word, id);
            if (std.math.isFinite(value)) self.buckets[bucket(value)] += 1;
        }
        var size: u32 = 0;
        for (self.buckets) |*b| {
            const n = b.*;
            b.* = size;
            size += n;
        }
        for (logits, 0..) |word, id| {
            const value = self.score(word, id);
            if (!std.math.isFinite(value)) continue;
            const b = &self.buckets[bucket(value)];
            self.ranked[b.*] = .{ .id = @intCast(id), .value = value };
            b.* += 1;
        }
        if (self.counts.len != 0) {
            var start: usize = 0;
            for (self.buckets) |end| {
                if (start >= self.k) break;
                const rows = self.ranked[start..end];
                if (!std.sort.isSorted(Item, rows, {}, Item.before)) std.mem.sortUnstable(Item, rows, {}, Item.before);
                start = end;
            }
        }
        return self.ranked[0..@min(size, self.k)];
    }

    const BucketPrefix = struct { mass: f64 = 0, word: u16 = 0, nth: u32 = 0 };

    fn bucketPrefix(self: *const Sampler, goal: f64, comptime inclusive: bool) BucketPrefix {
        var result: BucketPrefix = .{};
        var peak: f64 = undefined;
        // Both infinities and all NaNs lie outside this range.
        for (bucket(std.math.floatMax(f32))..bucket(-std.math.inf(f32))) |index| {
            const word = descending(@intCast(index));
            const count = self.buckets[word];
            if (count == 0) continue;
            const value: f32 = @bitCast(@as(u32, word) << 16);
            if (result.nth == 0) peak = value;
            const weight = @exp((value - peak) / self.options.temperature);
            result.word = word;
            result.nth = 0;
            // Multiplying by count would round differently at a crossing.
            while (result.nth < count) {
                result.mass += weight;
                result.nth += 1;
                if (if (inclusive) result.mass >= goal else result.mass > goal) return result;
            }
        }
        return result;
    }

    // Without penalties each BF16 word has a single weight. Only the chosen
    // occurrence needs a token ID, so don't scatter the whole vocabulary.
    fn drawUnlimited(self: *Sampler, logits: []const u16, uniform: f64) u32 {
        @memset(self.buckets, 0);
        for (logits) |word| self.buckets[word] += 1;
        // The two zeros share a rank. Ignore their sign in the ID scan too.
        self.buckets[0] += self.buckets[0x8000];
        self.buckets[0x8000] = 0;

        const all = self.bucketPrefix(std.math.inf(f64), true);
        if (all.nth == 0) return 0;
        const top_p = self.options.top_p;
        const keep = if (top_p == 1) all else self.bucketPrefix(all.mass * top_p, true);
        // A uniform below 1 crosses strictly within the kept prefix.
        var pick = self.bucketPrefix(keep.mass * uniform, false);
        const mask: u16 = if (pick.word == 0) 0x7fff else 0xffff;
        for (logits, 0..) |word, id| {
            if (word & mask != pick.word) continue;
            pick.nth -= 1;
            if (pick.nth == 0) return @intCast(id);
        }
        unreachable;
    }

    pub fn next(self: *Sampler, logits: []const u16) u32 {
        const u = @as(f64, @floatFromInt(self.rng.next() >> 11)) * 0x1p-53;
        const items = if (self.k <= small_k)
            self.shortlist(logits)
        else if (self.ranked.len == 0)
            return self.drawUnlimited(logits, u)
        else
            self.wide(logits);
        const id = draw(items, self.options.temperature, self.options.top_p, u);
        if (self.counts.len != 0) self.counts[id] += 1;
        return id;
    }
};

const Prefix = struct { len: usize, mass: f64 };

/// Equal BF16 values share one exponential even when the entire vocabulary
/// participates. Nucleus filtering includes the crossing token (>=), while
/// a uniform draw in [0, 1) uses the first interval ending above it (>).
fn prefix(items: []const Item, temperature: f64, goal: f64, comptime inclusive: bool) Prefix {
    const peak: f64 = items[0].value;
    var total: f64 = 0;
    var previous = -std.math.inf(f32);
    var weight: f64 = 0;
    for (items, 1..) |item, n| {
        if (item.value != previous) {
            weight = @exp((item.value - peak) / temperature);
            previous = item.value;
        }
        total += weight;
        if (if (inclusive) total >= goal else total > goal) return .{ .len = n, .mass = total };
    }
    return .{ .len = items.len, .mass = total };
}

fn draw(items: []const Item, temperature: f64, top_p: f64, uniform: f64) u32 {
    if (items.len == 0) return 0;
    if (items.len == 1 or temperature == 0) return items[0].id;
    const all = prefix(items, temperature, std.math.inf(f64), true);
    const keep = if (top_p == 1) all else prefix(items, temperature, all.mass * top_p, true);
    const pick = prefix(items[0..keep.len], temperature, keep.mass * uniform, false);
    return items[pick.len - 1].id;
}

fn bits(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

test "a forced close affects one greedy position and leaves another stream's choice intact" {
    const a = std.testing.allocator;
    const logits = try a.alloc(u16, @import("inventory.zig").vocab);
    defer a.free(logits);
    @memset(logits, bits(-30));
    const retry: Selection = .{ .suppress_eos = true };
    const peer: Selection = .{};
    try std.testing.expect(retry.at(0).needsHost());
    try std.testing.expect(!retry.at(1).needsHost() and !peer.needsHost());
    logits[23] = bits(-2);
    logits[51] = bits(-2);
    for (eos) |end| {
        logits[end] = bits(40);
        try std.testing.expectEqual(23, retry.at(0).pick(logits, end));
        try std.testing.expectEqual(bits(40), logits[end]);
        try std.testing.expectEqual(end, peer.at(0).pick(logits, end));
        try std.testing.expectEqual(end, retry.at(1).pick(logits, end));
        logits[end] = bits(-30);
    }
    // The GPU can round distinct logits to the same BF16 log probability.
    // Keep its lower-ID winner rather than recomputing a raw argmax.
    @memset(logits, bits(0));
    logits[15] = 0x3f80;
    logits[logits.len - 1] = 0x3f81;
    try std.testing.expectEqual(15, retry.pick(logits, 15));
}

test "a forced close draws once from the remaining distribution and restores the row" {
    const a = std.testing.allocator;
    const logits = try a.alloc(u16, @import("inventory.zig").vocab);
    defer a.free(logits);
    @memset(logits, bits(-std.math.inf(f32)));
    const allowed = [_]u16{ bits(3), bits(2.75), bits(2.5) };
    @memcpy(logits[0..allowed.len], &allowed);
    for (eos) |end| logits[end] = bits(100);
    // Compare each sampler implementation with a vocabulary containing
    // only the legal candidates. A rejected draw would advance the seed.
    for ([_]Options{
        .{ .temperature = 1, .top_k = 2, .top_p = 0.95, .seed = 11 },
        .{ .temperature = 1, .top_k = 257, .top_p = 0.75, .frequency_penalty = 0.5, .seed = 29 },
        .{ .temperature = 1, .top_p = 0.95, .seed = 53 },
        .{ .repetition_penalty = 2, .seed = 37 },
    }) |options| {
        var actual = try Sampler.init(a, std.testing.io, options, logits.len, &.{0});
        defer actual.deinit(a);
        var reference = try Sampler.init(a, std.testing.io, options, allowed.len, &.{0});
        defer reference.deinit(a);
        const retry: Selection = .{ .sampler = &actual, .suppress_eos = true };
        for (0..2) |_| {
            actual.reset(&.{0}, &.{ 1, 2 });
            reference.reset(&.{0}, &.{ 1, 2 });
            const expected = reference.next(&allowed);
            try std.testing.expectEqual(expected, retry.at(0).pick(logits, eos[0]));
            try std.testing.expectEqual(reference.rng, actual.rng);
            try std.testing.expectEqualSlices(u32, reference.counts, actual.counts[0..reference.counts.len]);
            for (eos) |end| try std.testing.expectEqual(bits(100), logits[end]);
            const second = retry.at(1).pick(logits, eos[0]);
            try std.testing.expect(std.mem.indexOfScalar(u32, &eos, second) != null);
        }
    }
}

test "temperature and nucleus use post-top-k mass including the crossing token" {
    const items = [_]Item{ .{ .id = 7, .value = 8 }, .{ .id = 5, .value = 7 }, .{ .id = 6, .value = 6 } };
    try std.testing.expectEqual(7, draw(&items, 1, 0.65, 0.999999));
    try std.testing.expectEqual(5, draw(&items, 1, 0.7, 0.999999));
    try std.testing.expectEqual(6, draw(&items, 1, 0.95, 0.999999));
    try std.testing.expectEqual(7, draw(&items, 0.1, 1, 0.95));
    try std.testing.expectEqual(5, draw(&items, 1, 1, 0.72));
    try std.testing.expectEqual(7, draw(items[0..2], 1, 1, 0.72));
    try std.testing.expectEqual(7, draw(&items, 1e-305, 1, 0.99));
}

test "unlimited nucleus and draw boundaries split signed-zero ties in ID order" {
    const a = std.testing.allocator;
    const logits = [_]u16{ 0x7f80, 0x8000, 0xff80, 0, 0x8000, 0 } ++ [_]u16{0x7fc0} ** 256;
    var s = try Sampler.init(a, std.testing.io, .{ .seed = 0, .temperature = 1, .top_p = 0.5 }, logits.len, &.{});
    defer s.deinit(a);
    // Exactly two of the four finite tokens survive. Their intervals meet at 0.5.
    try std.testing.expectEqual(1, s.drawUnlimited(&logits, 0));
    try std.testing.expectEqual(3, s.drawUnlimited(&logits, 0.5));
    try std.testing.expectEqual(3, s.drawUnlimited(&logits, 1 - 0x1p-53));
}

test "unlimited mass rounds after each token in a bucket" {
    const a = std.testing.allocator;
    const logits = [_]u16{bits(-40)} ** 256 ++ [_]u16{bits(0)};
    var s = try Sampler.init(a, std.testing.io, .{ .seed = 0, .temperature = 1 }, logits.len, &.{});
    defer s.deinit(a);
    // Adding exp(-40) never changes 1, but adding 256 * exp(-40) would.
    try std.testing.expectEqual(256, s.drawUnlimited(&logits, 1 - 0x1p-53));
}

test "unlimited sampling consumes a draw even for empty and singleton rows" {
    const a = std.testing.allocator;
    var logits = [_]u16{0xff80} ** 257;
    var s = try Sampler.init(a, std.testing.io, .{ .seed = 219, .temperature = 1, .top_p = 0.95 }, logits.len, &.{});
    defer s.deinit(a);
    try std.testing.expectEqual(0, s.next(&logits));
    logits[7] = 0xff7f;
    try std.testing.expectEqual(7, s.next(&logits));

    // All finite entries now fit on the shortlist. Replay from the same position.
    const finite = logits[0..256];
    for (finite, 0..) |*word, i| word.* = bits(@as(f32, @floatFromInt(i % 9)) / 4 - 1);
    var short = try Sampler.init(a, std.testing.io, s.options, finite.len, &.{});
    defer short.deinit(a);
    short.reset(&.{}, &.{ 0, 7 });
    for (0..16) |_| try std.testing.expectEqual(short.next(finite), s.next(&logits));
}

test "penalties distinguish prompt, generated frequency and negative logits" {
    const a = std.testing.allocator;
    var s = try Sampler.init(a, std.testing.io, .{ .seed = 0, .repetition_penalty = 2, .presence_penalty = 0.5, .frequency_penalty = 0.25 }, 4, &.{ 0, 0, 3 });
    defer s.deinit(a);
    try std.testing.expectEqual(2, s.score(bits(4), 0));
    try std.testing.expectEqual(-8, s.score(bits(-4), 3));
    const logits = [_]u16{ bits(4), bits(3), bits(2.5), bits(0) };
    try std.testing.expectEqual(1, s.next(&logits));
    try std.testing.expectEqual(0.75, s.score(bits(3), 1));
    try std.testing.expectEqual(2, s.next(&logits));
    s.reset(&.{0}, &.{ 1, 1 });
    try std.testing.expectEqual(0.5, s.score(bits(3), 1));
    try std.testing.expectEqual(-4, s.score(bits(-4), 3));
}

test "negative top-k thresholds keep later winners, truncated penalties and signed zero" {
    const a = std.testing.allocator;
    var logits: [32 * 6 + 1]u16 = @splat(bits(-12));
    logits[0] = bits(-2);
    logits[1] = bits(-2);
    // Both early scores are just below -2 in FP32. A later block with
    // raw minimum exactly BF16(-2) must get through the vector test.
    logits[70] = bits(-2);
    var s = try Sampler.init(a, std.testing.io, .{ .seed = 7, .temperature = 1, .top_k = 2, .frequency_penalty = 0.001 }, logits.len, &.{});
    defer s.deinit(a);
    s.counts[0] = 1;
    s.counts[1] = 2;
    const early = s.shortlist(&logits);
    try std.testing.expectEqual(@as(u32, 70), early[0].id);
    try std.testing.expectEqual(@as(u32, 0), early[1].id);

    logits[96] = 0x8000;
    logits[97] = 0;
    logits[130] = bits(1);
    logits[131] = 0x7fc1;
    logits[163] = bits(1);
    const ranked = s.shortlist(&logits);
    try std.testing.expectEqual(@as(u32, 130), ranked[0].id);
    try std.testing.expectEqual(@as(u32, 163), ranked[1].id);
}

test "ranking keeps full penalty precision and stable ties at both widths" {
    const a = std.testing.allocator;
    var logits: [289]u16 = undefined;
    for (&logits, 0..) |*v, i| v.* = bits(@as(f32, @floatFromInt(i % 31)) - 17);
    for ([_]usize{ 1, 20, 64, 128, 129, 250, 256, 257, 0 }) |k| {
        var s = try Sampler.init(a, std.testing.io, .{ .seed = 42, .temperature = 1, .top_k = k, .frequency_penalty = 0.0001 }, logits.len, &.{});
        defer s.deinit(a);
        var sorted: [logits.len]Item = undefined;
        for (&sorted, 0..) |*item, i| {
            const n: u32 = @intCast(i % 4);
            s.counts[i] = n;
            item.* = .{ .id = @intCast(i), .value = (@as(f32, @floatFromInt(i % 31)) - 17) - @as(f32, @floatFromInt(n)) * 0.0001 };
        }
        std.mem.sortUnstable(Item, &sorted, {}, Item.before);
        const ranked = if (s.k <= small_k) s.shortlist(&logits) else s.wide(&logits);
        try std.testing.expectEqualSlices(Item, sorted[0..s.k], ranked);
    }
}

test "a base seed depends only on the rendered prompt and never overrides an explicit seed" {
    const opts: Options = .{ .temperature = 1, .top_k = 20, .top_p = 0.95 };
    const first = opts.withBaseSeed(0, "abc");
    // Standard XXH64 vector, including base zero.
    try std.testing.expectEqual(0x44bc2cf5ad770999, first.seed.?);
    try std.testing.expect(first.seed.? != opts.withBaseSeed(0, "xyz").seed.?);
    try std.testing.expect(first.seed.? != opts.withBaseSeed(1, "abc").seed.?);
    try std.testing.expectEqual(first.seed, opts.withBaseSeed(0, "abc").seed);
    try std.testing.expectEqual(null, opts.withBaseSeed(null, "abc").seed);
    try std.testing.expectEqual(null, (Options{}).withBaseSeed(0, "abc").seed);
    var explicit = opts;
    explicit.seed = 0;
    try std.testing.expectEqual(0, explicit.withBaseSeed(912, "abc").seed.?);
}

test "a reported seed reproduces both server-derived and random draws" {
    const a = std.testing.allocator;
    const opts: Options = .{ .temperature = 1, .top_k = 20, .top_p = 0.95 };
    const logits = [_]u16{bits(0)} ** 32;
    for ([_]?u64{ null, 0, std.math.maxInt(u64) }) |base| {
        var original = try Sampler.init(a, std.testing.io, opts.withBaseSeed(base, "小鸟 🐦" ** 10), logits.len, &.{});
        defer original.deinit(a);
        var replay = opts;
        replay.seed = original.initial;
        var copy = try Sampler.init(a, std.testing.io, replay.withBaseSeed(23, "other"), logits.len, &.{});
        defer copy.deinit(a);
        for (0..128) |_| try std.testing.expectEqual(original.next(&logits), copy.next(&logits));
    }
}

test "a seeded continuation ignores discarded lookahead" {
    const a = std.testing.allocator;
    const logits = [_]u16{bits(0)} ** 96;
    var s = try Sampler.init(a, std.testing.io, .{ .seed = 7, .temperature = 1, .top_p = 0.95, .top_k = 20, .frequency_penalty = 0.5 }, logits.len, &.{});
    defer s.deinit(a);
    var ids: [64]u32 = undefined;
    for (&ids) |*id| id.* = s.next(&logits);
    s.reset(&.{}, ids[0..12]);
    for (ids[12..]) |id| try std.testing.expectEqual(id, s.next(&logits));
}
