//! Synthetic inputs for the Qwen4 kernel tests. The splitmix64 stream is the
//! one testdata/*_golden.py draw from, so mlx-lm sees the same values.

const metal = @import("../../runtime/metal.zig");
const Q4 = @import("weights.zig").Q4;

pub const Stream = struct {
    s: u64,

    pub fn next(self: *Stream) u64 {
        self.s +%= 0x9E3779B97F4A7C15;
        var z = self.s;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    /// BF16 values 2^(exp_base-127) up to 2^(exp_base+exp_span-127), with a
    /// random sign unless `negative` fixes it.
    pub fn bf16(self: *Stream, out: []u16, exp_base: u64, exp_span: u64, negative: ?bool) void {
        for (out) |*v| {
            const r = self.next();
            const sign: u64 = if (negative) |n| @intFromBool(n) else r >> 63;
            const exp = exp_base + (r >> 32) % exp_span;
            v.* = @intCast((sign << 15) | (exp << 7) | (r & 0x7F));
        }
    }

    pub fn words(self: *Stream, out: []u32) void {
        for (out) |*v| v.* = @truncate(self.next());
    }
};

/// Shared buffers, freed together by deinit.
pub const Buffers = struct {
    device: *metal.Device,
    list: [48]metal.Buffer = undefined,
    n: usize = 0,

    pub fn alloc(self: *Buffers, bytes: usize) !metal.Buffer {
        if (self.n == self.list.len) return error.OutOfMemory;
        self.list[self.n] = try self.device.createSharedBuffer(bytes);
        self.n += 1;
        return self.list[self.n - 1];
    }

    pub fn bf16(self: *Buffers, rng: *Stream, count: usize, exp_base: u64, exp_span: u64, negative: ?bool) !metal.Buffer {
        const b = try self.alloc(count * 2);
        rng.bf16(b.slice(u16)[0..count], exp_base, exp_span, negative);
        return b;
    }

    /// Random nibbles, scales in [2^-7, 2^-6) and biases in (-2^-3, -2^-4],
    /// drawn in that order.
    pub fn q4(self: *Buffers, rng: *Stream, experts: u32, out_dim: u32, in_dim: u32) !Q4 {
        const values = @as(usize, experts) * out_dim * in_dim;
        const weight = try self.alloc(values / 2);
        rng.words(weight.slice(u32)[0 .. values / 8]);
        const scales = try self.bf16(rng, values / 64, 120, 1, false);
        const biases = try self.bf16(rng, values / 64, 123, 1, true);
        return .{
            .weight = weight,
            .scales = scales,
            .biases = biases,
            .experts = experts,
            .out_dim = out_dim,
            .in_dim = in_dim,
        };
    }

    pub fn deinit(self: *Buffers) void {
        for (self.list[0..self.n]) |*b| b.destroy();
    }
};
