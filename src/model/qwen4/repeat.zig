//! Learn repeated records from verified output in this request. A field
//! can stay fixed or advance by a constant integer step. Generate only
//! proposals. A change in the pattern is an ordinary target rejection.

const max_span = @import("prompt.zig").max_span;
const capacity = 256;
const max_digits = 9;
// The Qwen4 tokenizer represents each ASCII decimal digit by one token.
const zero = 15;
const powers = [_]u32{ 1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000 };

const Atom = struct {
    value: u32,
    digits: u8 = 0, // zero for a literal token

    fn padded(self: Atom) bool {
        return self.digits > 1 and self.value < powers[self.digits - 1];
    }
};

pub const Repeater = struct {
    ring: [capacity]Atom = undefined,
    n: usize = 0,
    partial: Atom = .{ .value = 0 },
    output: [max_span - 1]u32 = undefined,
    confirmed: bool = false,

    pub fn supported(pieces: []const []const u8) bool {
        if (pieces.len < zero + 10) return false;
        for (pieces[zero..][0..10], 0..) |piece, i| {
            if (piece.len != 1 or piece[0] != '0' + i) return false;
        }
        return true;
    }

    pub fn feedback(self: *Repeater, width: usize, accepted: usize) void {
        self.confirmed = width >= 8 and accepted == width;
    }

    fn push(self: *Repeater, atom: Atom) void {
        self.ring[self.n % capacity] = atom;
        self.n += 1;
    }

    pub fn append(self: *Repeater, token: u32) void {
        if (token >= zero and token < zero + 10) {
            if (self.partial.digits == max_digits) {
                // A long run might be a hash or a non-decimal identifier.
                // Keep a sentinel until we see the end of the run.
                self.n = 0;
                self.partial.digits += 1;
            } else if (self.partial.digits < max_digits) {
                self.partial.value = self.partial.value * 10 + (token - zero);
                self.partial.digits += 1;
            }
            return;
        }
        if (self.partial.digits != 0) {
            if (self.partial.digits <= max_digits) self.push(self.partial);
            self.partial = .{ .value = 0 };
        }
        self.push(.{ .value = token });
    }

    fn back(self: *const Repeater, distance: usize) Atom {
        return self.ring[(self.n - distance) % capacity];
    }

    // Use the period with the most supporting history. A longer period
    // can explain e.g. alternating records or resetting counters.
    fn period(self: *const Repeater) usize {
        const size = @min(capacity, self.n);
        if (size < 16) return 0;
        var best: usize = 0;
        var coverage: usize = 0;
        for (1..size / 4 + 1) |p| {
            var seen: usize = 2 * p;
            var variable = false;
            while (seen < size) : (seen += 1) {
                const a = self.back(seen - 2 * p + 1);
                const b = self.back(seen - p + 1);
                const c = self.back(seen + 1);
                if (a.digits == 0) {
                    if (b.digits != 0 or c.digits != 0 or a.value != b.value or b.value != c.value) break;
                } else {
                    if (b.digits == 0 or c.digits == 0 or a.value + c.value != b.value * 2) break;
                    if (a.padded() or b.padded() or c.padded()) {
                        if (a.digits != b.digits or b.digits != c.digits) break;
                    }
                    variable = variable or a.value != b.value;
                }
            }
            // Require four cycles, with extra evidence for short runs.
            const evidence: usize = if (variable) 16 else 24;
            if (seen >= @max(evidence, 4 * p) and seen > coverage) {
                best = p;
                coverage = seen;
                if (seen == size) break;
            }
        }
        return best;
    }

    pub fn next(self: *Repeater) []const u32 {
        const p = self.period();
        if (p == 0) {
            self.confirmed = false;
            return &.{};
        }
        var used: usize = 0;
        var i: usize = 0;
        while (used < self.output.len) : (i += 1) {
            const distance = p - i % p;
            const last = self.back(distance);
            if (last.digits == 0) {
                if (i == 0 and self.partial.digits != 0) return &.{};
                self.output[used] = last.value;
                used += 1;
                continue;
            }
            const prev = self.back(distance + p);
            const delta = @as(i64, last.value) - prev.value;
            const v = last.value + delta * @as(i64, @intCast(1 + i / p));
            if (v < 0 or v >= powers[max_digits]) break;
            const value: u32 = @intCast(v);
            var len: usize = if (last.padded() or prev.padded()) last.digits else 1;
            while (value >= powers[len]) len += 1;
            const skip = if (i == 0) self.partial.digits else 0;
            if (skip > len or (skip != 0 and value / powers[len - skip] != self.partial.value)) return &.{};
            for (skip..len) |j| {
                if (used == self.output.len) break;
                self.output[used] = zero + (value / powers[len - j - 1]) % 10;
                used += 1;
            }
        }
        // Probe briefly before committing a large verification to a
        // newly detected pattern. A rejection resets this confidence.
        return self.output[0..if (self.confirmed) used else @min(used, 7)];
    }
};
