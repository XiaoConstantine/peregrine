//! The same manifest checks the entire checkpoint and populates the device.
//! Symmetric projections share a single matrix. Read their rows directly
//! into the final unified-memory buffer, with bounded staging for Q8 tiles.
const std = @import("std");
const st = @import("../safetensors.zig");
const metal = @import("../../runtime/metal.zig");
const c = @import("config.zig");
const Buffer = metal.Buffer;
const S = []const u8;
const A = std.mem.Allocator;

pub const Linear = struct {
    weight: Buffer,
    scales: Buffer,
    biases: Buffer,
    k: usize,
    n: usize,
    bits: c.Bits,
    // Tiled matrices use one allocation. All three bindings alias it.
    tiled: bool = false,
};

pub const MLP = struct { gate_up: Linear, down: Linear };
pub const Layer = struct {
    pre: Buffer,
    post: Buffer,
    pre_ff: Buffer,
    post_ff: Buffer,
    qg: Linear,
    kv: Linear,
    out: Linear,
    mlp: MLP,
};
pub const Target = struct {
    embed: Linear,
    head: Linear,
    norm: Buffer,
    layers: [c.layers]Layer,
};

const Conv = struct { base: Buffer, proj: Linear };
pub const DraftLayer = struct {
    pre: Buffer,
    post: Buffer,
    q: Linear,
    kv: Linear,
    out: Linear,
    qnorm: Buffer,
    knorm: Buffer,
    mlp: MLP,
    attn_conv: Conv,
    mlp_conv: Conv,
};
pub const Draft = struct {
    fc: Linear,
    hidden_norm: Buffer,
    layers: [c.taps.len]DraftLayer,
    norm: Buffer,
    projection: Linear,
    pred: Buffer,
    succ: Buffer,
};

pub const Manifest = struct { tensors: usize = 0, bytes: usize = 0 };

pub fn inspect(repo: *const st.Repository, bits: c.Bits, comptime kind: type) !Manifest {
    var loader: Loader(false) = .{ .repo = repo, .bits = bits };
    var dummy: kind = undefined;
    try loader.walk(&dummy);
    return loader.manifest;
}

pub const Store = struct {
    a: A,
    device: *metal.Device,
    owned: std.ArrayList(Buffer) = .empty,
    tile_q8: bool = false,

    pub fn deinit(self: *Store) void {
        for (self.owned.items) |*b| b.destroy();
        self.owned.deinit(self.a);
        self.* = undefined;
    }

    pub fn load(self: *Store, repo: *const st.Repository, bits: c.Bits, out: anytype) !void {
        const plan = try inspect(repo, bits, @TypeOf(out.*));
        try self.owned.ensureUnusedCapacity(self.a, plan.tensors);
        var loader: Loader(true) = .{ .repo = repo, .bits = bits, .store = self };
        try loader.walk(out);
    }
};

const Part = struct { name: S, rows: usize };

fn check(info: st.TensorInfo, ty: st.DType, shape: []const u64, bytes: usize) !void {
    if (info.dtype != ty) return error.TensorDTypeMismatch;
    if (!std.mem.eql(u64, info.shape, shape)) return error.TensorShapeMismatch;
    var expected: usize = if (ty == .u32) 4 else 2;
    for (shape) |x| expected *= x;
    if (bytes != expected) return error.InvalidTensorBuffer;
}

fn Loader(comptime upload: bool) type {
    return struct {
        const Self = @This();
        repo: *const st.Repository,
        bits: c.Bits,
        store: if (upload) *Store else void = if (upload) undefined else {},
        manifest: Manifest = .{},
        prefix: S = "",
        tiled: bool = false,

        fn tensor(self: *Self, name: S, ty: st.DType, shape: []const u64) !st.TensorInfo {
            var key: [192]u8 = undefined;
            const info = self.repo.get(try std.fmt.bufPrint(&key, "{s}{s}", .{ self.prefix, name })) orelse return error.MissingTensor;
            const len = try self.repo.tensorByteLen(info);
            try check(info, ty, shape, len);
            self.manifest.tensors += 1;
            self.manifest.bytes += len;
            return info;
        }

        fn pack(self: *Self, infos: []const st.TensorInfo) !Buffer {
            if (!upload) return undefined;
            var total: usize = 0;
            for (infos) |info| total += try self.repo.tensorByteLen(info);
            var buf = try self.store.device.createSharedBuffer(total);
            errdefer buf.destroy();
            var dest = buf.slice(u8);
            for (infos) |info| {
                const len = try self.repo.tensorByteLen(info);
                try self.repo.readInto(info, dest[0..len]);
                dest = dest[len..];
            }
            self.store.owned.appendAssumeCapacity(buf);
            return buf;
        }

        fn bf(self: *Self, name: S, shape: []const u64) !Buffer {
            return self.pack(&.{try self.tensor(name, .bf16, shape)});
        }

        fn stack(self: *Self, k: usize, parts: []const Part) !Linear {
            var tensors: [3][4]st.TensorInfo = undefined;
            const bits: usize = @intFromEnum(self.bits);
            var n: usize = 0;
            for (parts, 0..) |p, i| {
                n += p.rows;
                var key: [128]u8 = undefined;
                inline for (.{ "weight", "scales", "biases" }, 0..) |suffix, j| {
                    const name = try std.fmt.bufPrint(&key, "{s}." ++ suffix, .{p.name});
                    const cols = if (j == 0) k * bits / 32 else k / 64;
                    tensors[j][i] = try self.tensor(name, if (j == 0) .u32 else .bf16, &.{ p.rows, cols });
                }
            }
            if (upload and self.tiled) {
                if (self.bits != .q8) return error.InvalidTiledShape;
                var buf = try self.store.device.createSharedBuffer(n * k / 16 * 17);
                errdefer buf.destroy();
                var dst = buf.slice(u8);
                for (parts, 0..) |p, i| {
                    const size = p.rows * k / 16 * 17;
                    try @import("q8_layout.zig").load(self.store.a, self.repo, tensors[0][i], tensors[1][i], tensors[2][i], k, p.rows, dst[0..size]);
                    dst = dst[size..];
                }
                self.store.owned.appendAssumeCapacity(buf);
                return .{ .weight = buf, .scales = buf, .biases = buf, .k = k, .n = n, .bits = self.bits, .tiled = true };
            }
            return .{
                .weight = try self.pack(tensors[0][0..parts.len]),
                .scales = try self.pack(tensors[1][0..parts.len]),
                .biases = try self.pack(tensors[2][0..parts.len]),
                .k = k,
                .n = n,
                .bits = self.bits,
            };
        }

        fn lin(self: *Self, name: S, k: usize, n: usize) !Linear {
            return self.stack(k, &.{.{ .name = name, .rows = n }});
        }

        fn mlp(self: *Self) !MLP {
            return .{
                .gate_up = try self.stack(c.dim, &.{
                    .{ .name = "mlp.gate_proj", .rows = c.mlp },
                    .{ .name = "mlp.up_proj", .rows = c.mlp },
                }),
                .down = try self.lin("mlp.down_proj", c.mlp, c.dim),
            };
        }

        fn conv(self: *Self, comptime name: S) !Conv {
            return .{
                .base = try self.bf(name ++ ".base_kernel", &.{ 2, 2, c.dim }),
                .proj = try self.lin(name ++ ".kernel_projection", c.dim, c.conv_dim),
            };
        }

        fn walk(self: *Self, out: anytype) !void {
            const target = @TypeOf(out.*) == Target;
            if (target) {
                self.prefix = "language_model.";
                out.embed = try self.lin("model.embed_tokens", c.dim, c.vocab);
                // The embedding indexes raw rows. Both readers of the
                // shared vocabulary head use layout-aware projections.
                if (upload) self.tiled = self.store.tile_q8;
                out.head = try self.lin("lm_head", c.dim, c.vocab);
                out.norm = try self.bf("model.norm.weight", &.{c.dim});
            } else {
                if (self.bits != .q8) return error.UnsupportedQuantization;
                out.fc = try self.lin("fc", c.dim * c.taps.len, c.dim);
                out.hidden_norm = try self.bf("hidden_norm.weight", &.{c.dim});
                out.norm = try self.bf("norm.weight", &.{c.dim});
                out.projection = try self.lin("candidate_selector.hidden_projection", c.dim, c.rank);
                out.pred = try self.bf("candidate_selector.predecessor_codebook.weight", &.{ c.vocab, c.rank });
                out.succ = try self.bf("candidate_selector.successor_codebook.weight", &.{ c.vocab, c.rank });
            }
            var prefix: [64]u8 = undefined;
            for (&out.layers, 0..) |*l, i| {
                self.prefix = try std.fmt.bufPrint(&prefix, (if (target) "language_model.model." else "") ++ "layers.{d}.", .{i});
                l.pre = try self.bf("input_layernorm.weight", &.{c.dim});
                l.post = try self.bf("post_attention_layernorm.weight", &.{c.dim});
                // Only the large output and feed-forward projections of
                // each assistant layer pay for tiling across draft widths.
                if (upload and !target) self.tiled = self.store.tile_q8;
                l.out = try self.lin("self_attn.o_proj", c.q, c.dim);
                l.mlp = try self.mlp();
                if (!target) self.tiled = false;
                if (target) {
                    l.pre_ff = try self.bf("pre_feedforward_layernorm.weight", &.{c.dim});
                    l.post_ff = try self.bf("post_feedforward_layernorm.weight", &.{c.dim});
                    l.qg = try self.stack(c.dim, &.{
                        .{ .name = "self_attn.q_proj", .rows = c.q },
                        .{ .name = "self_attn.gate_proj", .rows = c.q },
                    });
                    l.kv = try self.stack(c.dim, &.{
                        .{ .name = "self_attn.k_proj", .rows = c.kv },
                        .{ .name = "self_attn.v_proj", .rows = c.kv },
                    });
                } else {
                    l.q = try self.lin("self_attn.q_proj", c.dim, c.q);
                    l.kv = try self.stack(c.dim, &.{
                        .{ .name = "self_attn.k_proj", .rows = c.draft_kv },
                        .{ .name = "self_attn.v_proj", .rows = c.draft_kv },
                    });
                    l.qnorm = try self.bf("self_attn.q_norm.weight", &.{c.h});
                    l.knorm = try self.bf("self_attn.k_norm.weight", &.{c.h});
                    l.attn_conv = try self.conv("attention_conv");
                    l.mlp_conv = try self.conv("mlp_conv");
                }
            }
            var count = self.manifest.tensors;
            if (target) {
                var it = self.repo.tensors.keyIterator();
                while (it.next()) |key| {
                    for ([_]S{ "vision_tower.", "vision_projection.", "vision_adapter." }) |stem| {
                        if (std.mem.startsWith(u8, key.*, stem)) {
                            count += 1;
                            break;
                        }
                    }
                }
            }
            if (self.repo.tensorCount() != count) return error.UnexpectedTensor;
        }
    };
}

test {
    _ = @import("q8_layout.zig");
}

test "Glimmer rejects mixed-width and truncated weight buffers before allocating" {
    const info = st.TensorInfo{ .dtype = .u32, .shape = &.{ 32, 128 }, .begin = 0, .end = 16384, .shard = 0 };
    try check(info, .u32, &.{ 32, 128 }, 16384);
    try std.testing.expectError(error.TensorDTypeMismatch, check(info, .bf16, &.{ 32, 128 }, 16384));
    try std.testing.expectError(error.TensorShapeMismatch, check(info, .u32, &.{ 32, 64 }, 16384));
    try std.testing.expectError(error.InvalidTensorBuffer, check(info, .u32, &.{ 32, 128 }, 16380));
}
