//! A checkpoint-free Q8 fixture for glimmer-bench. Distinct target layers
//! repeat across the stack. Results can test scheduling, arbitrary cache
//! boundaries and exactness between paths, never real model quality or speed.
const std = @import("std");
const m = @import("runtime/metal.zig");
const gl = @import("model/glimmer/model.zig");
const cfg = @import("model/glimmer/config.zig");
const wt = @import("model/glimmer/weights.zig");

pub const prefix = "synthetic:";

/// The number of distinct layers named by MODEL, or null for a checkpoint.
pub fn layers(path: []const u8) !?usize {
    if (!std.mem.startsWith(u8, path, prefix)) return null;
    const n = try std.fmt.parseInt(usize, path[prefix.len..], 10);
    if (n == 0 or n > cfg.layers) return error.InvalidSyntheticLayers;
    return n;
}

fn bf16(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

const Affine = struct { scale: u16, bias: u16 };

/// Uniform bytes with a centered affine pair. The standard deviation is
/// close to 1/sqrt(k), so activations keep depending on every key and
/// a wrong KV row changes the logits instead of saturating them.
fn affine(k: usize) Affine {
    const scale = bf16(1.0 / (73.9 * @sqrt(@as(f32, @floatFromInt(k)))));
    const actual: f32 = @bitCast(@as(u32, scale) << 16);
    return .{ .scale = scale, .bias = bf16(-127.5 * actual) };
}

const Synth = struct {
    model: *gl.Model,
    remaining: usize,
    x: u64 = 0x9E3779B97F4A7C15,

    fn buffer(self: *Synth, len: usize) !m.Buffer {
        if (len > self.remaining) return error.SyntheticBudgetMismatch;
        self.remaining -= len;
        var b = try self.model.device.createSharedBuffer(len);
        errdefer b.destroy();
        try self.model.weights.owned.append(self.model.a, b);
        return b;
    }

    fn random(self: *Synth, words: []u32) void {
        var x = self.x;
        for (words) |*w| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            w.* = @truncate(x >> 16);
        }
        self.x = x;
    }

    fn constant(self: *Synth, count: usize, value: u16) !m.Buffer {
        const b = try self.buffer(count * 2);
        @memset(b.slice(u16), value);
        return b;
    }

    // Small positive BF16 values with random mantissas.
    fn codebook(self: *Synth, count: usize) !m.Buffer {
        const b = try self.buffer(count * 2);
        const words = b.slice(u32);
        self.random(words);
        for (words) |*w| w.* = (w.* & 0x007F007F) | 0x3C003C00;
        return b;
    }

    // The same buffer kinds and layouts as weights.Store. A 32 x 128 tile
    // holds 1024 words of bytes, then 64 words of (scale, bias) pairs.
    fn linear(self: *Synth, k: usize, n: usize, tiled: bool) !wt.Linear {
        const p = affine(k);
        if (tiled) {
            const b = try self.buffer(n * k / 16 * 17);
            const words = b.slice(u32);
            self.random(words);
            const pair = @as(u32, p.bias) << 16 | p.scale;
            var t: usize = 0;
            while (t < words.len) : (t += 1088) @memset(words[t + 1024 .. t + 1088], pair);
            return .{ .weight = b, .scales = b, .biases = b, .k = k, .n = n, .bits = .q8, .tiled = true };
        }
        const w = try self.buffer(n * k);
        self.random(w.slice(u32));
        return .{ .weight = w, .scales = try self.constant(n * k / 64, p.scale), .biases = try self.constant(n * k / 64, p.bias), .k = k, .n = n, .bits = .q8 };
    }

    fn norm(self: *Synth, n: usize) !m.Buffer {
        return self.constant(n, 0x3F80);
    }

    // Tile exactly the matrices the checkpoint loader tiles.
    fn target(self: *Synth, distinct: usize, tiled: bool) !void {
        const t = &self.model.target;
        for (t.layers[0..distinct]) |*l| {
            l.* = .{
                .pre = try self.norm(cfg.dim),
                .post = try self.norm(cfg.dim),
                .pre_ff = try self.norm(cfg.dim),
                .post_ff = try self.norm(cfg.dim),
                .qg = try self.linear(cfg.dim, 2 * cfg.q, tiled),
                .kv = try self.linear(cfg.dim, 2 * cfg.kv, tiled),
                .out = try self.linear(cfg.q, cfg.dim, tiled),
                .mlp = .{ .gate_up = try self.linear(cfg.dim, 2 * cfg.mlp, tiled), .down = try self.linear(cfg.mlp, cfg.dim, tiled) },
            };
        }
        for (t.layers[distinct..], distinct..) |*l, i| l.* = t.layers[i % distinct];
        t.head = try self.linear(cfg.dim, cfg.vocab, tiled);
        t.embed = if (tiled) try self.linear(cfg.dim, cfg.vocab, false) else t.head;
        t.norm = try self.norm(cfg.dim);
    }

    fn draft(self: *Synth, tiled: bool) !void {
        var d: wt.Draft = undefined;
        d.fc = try self.linear(cfg.dim * cfg.taps.len, cfg.dim, false);
        d.hidden_norm = try self.norm(cfg.dim);
        d.norm = try self.norm(cfg.dim);
        d.projection = try self.linear(cfg.dim, cfg.rank, false);
        d.pred = try self.codebook(cfg.vocab * cfg.rank);
        d.succ = try self.codebook(cfg.vocab * cfg.rank);
        for (&d.layers) |*l| {
            l.* = .{
                .pre = try self.norm(cfg.dim),
                .post = try self.norm(cfg.dim),
                .q = try self.linear(cfg.dim, cfg.q, false),
                .kv = try self.linear(cfg.dim, 2 * cfg.draft_kv, false),
                .out = try self.linear(cfg.q, cfg.dim, tiled),
                .qnorm = try self.norm(cfg.h),
                .knorm = try self.norm(cfg.h),
                .mlp = .{ .gate_up = try self.linear(cfg.dim, 2 * cfg.mlp, tiled), .down = try self.linear(cfg.mlp, cfg.dim, tiled) },
                .attn_conv = .{ .base = try self.constant(4 * cfg.dim, 0x3C00), .proj = try self.linear(cfg.dim, cfg.conv_dim, false) },
                .mlp_conv = .{ .base = try self.constant(4 * cfg.dim, 0x3C00), .proj = try self.linear(cfg.dim, cfg.conv_dim, false) },
            };
        }
        self.model.draft = d;
    }
};

fn q8(k: usize, n: usize) usize {
    return k * n / 16 * 17;
}

pub const Source = struct {
    distinct: usize,
    with_draft: bool,

    pub fn inspect(self: Source, _: std.mem.Allocator, bits: cfg.Bits, settings: gl.Config) !gl.WeightBytes {
        if (bits != .q8 or settings.vision or self.distinct == 0 or self.distinct > cfg.layers) return error.InvalidSyntheticLayers;
        if (self.with_draft) {
            if (!std.mem.eql(u8, settings.draft_dir orelse return error.InvalidDraft, "synthetic")) return error.InvalidDraft;
        } else if (settings.draft_dir != null) return error.InvalidDraft;

        const d = cfg.dim;
        const mlp = q8(d, 3 * cfg.mlp);
        const target = q8(d, 3 * cfg.q + 2 * cfg.kv) + mlp + 8 * d;
        const draft = q8(d, 2 * cfg.q + 2 * cfg.draft_kv + 2 * cfg.conv_dim) + mlp + 20 * d + 4 * cfg.h;
        // Embedding lookups require row-major storage. A tiled head
        // therefore needs a separate, independently initialized matrix.
        const vocab = q8(d, cfg.vocab) * @as(usize, if (settings.tile_q8) 2 else 1);
        return .{
            .target = self.distinct * target + vocab + 2 * d,
            .draft = if (self.with_draft)
                cfg.taps.len * draft + q8(d, d * cfg.taps.len + cfg.rank) + 4 * d + 4 * cfg.vocab * cfg.rank
            else
                0,
        };
    }

    pub fn load(self: Source, model: *gl.Model) !void {
        var synth = Synth{ .model = model, .remaining = model.limits.weights };
        try synth.target(self.distinct, model.weights.tile_q8);
        if (self.with_draft) try synth.draft(model.weights.tile_q8);
        if (synth.remaining != 0) return error.SyntheticBudgetMismatch;
    }
};

test "Glimmer synthetic benchmarks reject real assistant paths and budget the extra embedding" {
    const t = std.testing;
    try t.expectEqual(null, try layers("/tmp/model"));
    try t.expectEqual(1, try layers("synthetic:1"));
    try t.expectEqual(52, try layers("synthetic:52"));
    try t.expectError(error.InvalidSyntheticLayers, layers("synthetic:0"));
    try t.expectError(error.InvalidSyntheticLayers, layers("synthetic:53"));
    var settings = gl.Config{ .capacity = cfg.chunk, .cache_tokens = 0 };
    const light = Source{ .distinct = 1, .with_draft = false };
    const plain = try light.inspect(t.allocator, .q8, settings);
    try t.expectEqual(0, plain.draft);
    settings.tile_q8 = true;
    const tiled = try light.inspect(t.allocator, .q8, settings);
    try t.expectEqual(q8(cfg.dim, cfg.vocab), tiled.target - plain.target);
    const full = Source{ .distinct = 52, .with_draft = true };
    settings.draft_dir = "real";
    try t.expectError(error.InvalidDraft, full.inspect(t.allocator, .q8, settings));
    settings.draft_dir = "synthetic";
    const sizes = try full.inspect(t.allocator, .q8, settings);
    try t.expect(sizes.draft > 0 and sizes.target > tiled.target);
}
