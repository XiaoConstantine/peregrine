//! Qwen4-35B-A3B weights resident on the GPU. Call after inventory.validate,
//! which guarantees every name, dtype and shape used here. The 16 PLE n-gram
//! tables (11.5 GB) and the input embedding (284 MB) are not uploaded: each
//! token reads 16 rows of the first and one of the second, so they are
//! served from the mmap'd shards (model.Embed, ple.tables).

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const safetensors = @import("../safetensors.zig");
const weight_upload = @import("../upload.zig");
const inv = @import("inventory.zig");

/// Affine q4 group-64 weight; `experts` is 1 except for the stacked
/// [256, out, in] switch_mlp tensors.
pub const Q4 = struct {
    weight: metal.Buffer,
    scales: metal.Buffer,
    biases: metal.Buffer,
    experts: u32,
    out_dim: u32,
    in_dim: u32,
};

pub const HyperConnection = struct {
    norm: metal.Buffer, // folded (1 + w), [8192]
    down: Q4, // [256 (+4 inject rows), 8192]
    up: Q4, // [8192, 256]
};

pub const LinearAttention = struct {
    in_qkv: Q4,
    in_z: Q4,
    in_a: Q4,
    in_b: Q4,
    out_proj: Q4,
    conv_weight: metal.Buffer,
    a_log_f32: metal.Buffer, // converted from the checkpoint's BF16
    dt_bias: metal.Buffer,
    norm: metal.Buffer,
};

pub const SparseAttention = struct {
    q_proj: Q4, // per head [q(256) | gate(256)]
    k_proj: Q4,
    v_proj: Q4,
    o_proj: Q4,
    q_norm: metal.Buffer,
    k_norm: metal.Buffer,
    index_qk_proj: Q4,
    index_q_norm: metal.Buffer,
    index_k_norm: metal.Buffer,
};

pub const Moe = struct {
    router: metal.Buffer, // bf16 [256, 2048], unquantized
    shared_gate_proj: Q4,
    shared_up_proj: Q4,
    shared_down_proj: Q4,
    shared_expert_gate: Q4,
    gate_proj: Q4,
    up_proj: Q4,
    down_proj: Q4,
};

pub const Ple = struct {
    key_proj: Q4,
    value_proj: Q4,
    norm_key: metal.Buffer,
    norm_query: metal.Buffer,
    norm_conv: metal.Buffer,
    conv_weight: metal.Buffer,
};

pub const Layer = struct {
    attn_hc: HyperConnection,
    mlp_hc: HyperConnection,
    mixer: union(enum) { linear: LinearAttention, sparse: SparseAttention },
    moe: Moe,
    ple: ?Ple,
};

pub const Weights = struct {
    owned: std.ArrayList(metal.Buffer),
    lm_head: Q4,
    final_mixer: HyperConnection,
    layers: [inv.num_layers]Layer,

    pub fn upload(gpa: std.mem.Allocator, device: *metal.Device, queue: *metal.Queue, repo: *const safetensors.Repository) !Weights {
        var up: Uploader = .{ .gpa = gpa, .device = device, .queue = queue, .repo = repo };
        errdefer up.destroyAll();

        var self: Weights = .{
            .owned = .empty,
            .lm_head = try up.q4("lm_head"),
            .final_mixer = try up.hyper("model.hyper_connection_mixer"),
            .layers = undefined,
        };
        var p_buf: [64]u8 = undefined;
        for (&self.layers, 0..) |*layer, i| {
            const p = try std.fmt.bufPrint(&p_buf, "model.layers.{d}", .{i});
            layer.attn_hc = try up.hyper(try up.fmt("{s}.attn_hyper_connection", .{p}));
            layer.mlp_hc = try up.hyper(try up.fmt("{s}.mlp_hyper_connection", .{p}));
            layer.mixer = if (inv.isLinear(i)) .{ .linear = .{
                .in_qkv = try up.q4(try up.fmt("{s}.linear_attn.in_proj_qkv", .{p})),
                .in_z = try up.q4(try up.fmt("{s}.linear_attn.in_proj_z", .{p})),
                .in_a = try up.q4(try up.fmt("{s}.linear_attn.in_proj_a", .{p})),
                .in_b = try up.q4(try up.fmt("{s}.linear_attn.in_proj_b", .{p})),
                .out_proj = try up.q4(try up.fmt("{s}.linear_attn.out_proj", .{p})),
                .conv_weight = try up.dense(try up.fmt("{s}.linear_attn.conv1d.weight", .{p})),
                .a_log_f32 = try up.bf16AsF32(try up.fmt("{s}.linear_attn.A_log", .{p})),
                .dt_bias = try up.dense(try up.fmt("{s}.linear_attn.dt_bias", .{p})),
                .norm = try up.dense(try up.fmt("{s}.linear_attn.norm.weight", .{p})),
            } } else .{ .sparse = .{
                .q_proj = try up.q4(try up.fmt("{s}.self_attn.q_proj", .{p})),
                .k_proj = try up.q4(try up.fmt("{s}.self_attn.k_proj", .{p})),
                .v_proj = try up.q4(try up.fmt("{s}.self_attn.v_proj", .{p})),
                .o_proj = try up.q4(try up.fmt("{s}.self_attn.o_proj", .{p})),
                .q_norm = try up.dense(try up.fmt("{s}.self_attn.q_norm.weight", .{p})),
                .k_norm = try up.dense(try up.fmt("{s}.self_attn.k_norm.weight", .{p})),
                .index_qk_proj = try up.q4(try up.fmt("{s}.self_attn.indexer.index_qk_proj", .{p})),
                .index_q_norm = try up.dense(try up.fmt("{s}.self_attn.indexer.q_layernorm.weight", .{p})),
                .index_k_norm = try up.dense(try up.fmt("{s}.self_attn.indexer.k_layernorm.weight", .{p})),
            } };
            layer.moe = .{
                .router = try up.dense(try up.fmt("{s}.mlp.gate.weight", .{p})),
                .shared_gate_proj = try up.q4(try up.fmt("{s}.mlp.shared_expert.gate_proj", .{p})),
                .shared_up_proj = try up.q4(try up.fmt("{s}.mlp.shared_expert.up_proj", .{p})),
                .shared_down_proj = try up.q4(try up.fmt("{s}.mlp.shared_expert.down_proj", .{p})),
                .shared_expert_gate = try up.q4(try up.fmt("{s}.mlp.shared_expert_gate", .{p})),
                .gate_proj = try up.q4(try up.fmt("{s}.mlp.switch_mlp.gate_proj", .{p})),
                .up_proj = try up.q4(try up.fmt("{s}.mlp.switch_mlp.up_proj", .{p})),
                .down_proj = try up.q4(try up.fmt("{s}.mlp.switch_mlp.down_proj", .{p})),
            };
            layer.ple = if (i == inv.ple_layer) .{
                .key_proj = try up.q4(try up.fmt("{s}.ple.key_proj", .{p})),
                .value_proj = try up.q4(try up.fmt("{s}.ple.value_proj", .{p})),
                .norm_key = try up.dense(try up.fmt("{s}.ple.norm_key.weight", .{p})),
                .norm_query = try up.dense(try up.fmt("{s}.ple.norm_query.weight", .{p})),
                .norm_conv = try up.dense(try up.fmt("{s}.ple.norm_conv.weight", .{p})),
                .conv_weight = try up.dense(try up.fmt("{s}.ple.conv1d.weight", .{p})),
            } else null;
        }
        self.owned = up.owned;
        return self;
    }

    pub fn deinit(self: *Weights, gpa: std.mem.Allocator) void {
        for (self.owned.items) |*b| b.destroy();
        self.owned.deinit(gpa);
        self.* = undefined;
    }
};

const Uploader = struct {
    gpa: std.mem.Allocator,
    device: *metal.Device,
    queue: *metal.Queue,
    repo: *const safetensors.Repository,
    owned: std.ArrayList(metal.Buffer) = .empty,
    name: [256]u8 = undefined,

    fn destroyAll(self: *Uploader) void {
        for (self.owned.items) |*b| b.destroy();
        self.owned.deinit(self.gpa);
    }

    fn fmt(self: *Uploader, comptime f: []const u8, args: anytype) ![]const u8 {
        return std.fmt.bufPrint(&self.name, f, args);
    }

    fn keep(self: *Uploader, buffer: metal.Buffer) !metal.Buffer {
        var b = buffer;
        self.owned.append(self.gpa, b) catch |e| {
            b.destroy();
            return e;
        };
        return b;
    }

    fn dense(self: *Uploader, name: []const u8) !metal.Buffer {
        try self.owned.ensureUnusedCapacity(self.gpa, 1);
        return self.keep(try weight_upload.namedTensorPrivate(self.device, self.queue, self.repo, name));
    }

    fn q4(self: *Uploader, base: []const u8) !Q4 {
        var key: [256]u8 = undefined;
        const info = self.repo.get(try std.fmt.bufPrint(&key, "{s}.weight", .{base})).?;
        const rank = info.shape.len;
        const out: u32 = @intCast(info.shape[rank - 2]);
        const in: u32 = @intCast(info.shape[rank - 1] * 8);
        const experts: u32 = if (rank == 3) @intCast(info.shape[0]) else 1;
        return .{
            .weight = try self.dense(try std.fmt.bufPrint(&key, "{s}.weight", .{base})),
            .scales = try self.dense(try std.fmt.bufPrint(&key, "{s}.scales", .{base})),
            .biases = try self.dense(try std.fmt.bufPrint(&key, "{s}.biases", .{base})),
            .experts = experts,
            .out_dim = out,
            .in_dim = in,
        };
    }

    fn hyper(self: *Uploader, base: []const u8) !HyperConnection {
        var key: [128]u8 = undefined;
        return .{
            .norm = try self.dense(try std.fmt.bufPrint(&key, "{s}.hc_norm.weight", .{base})),
            .down = try self.q4(try std.fmt.bufPrint(&key, "{s}.input_mix_weight_down", .{base})),
            .up = try self.q4(try std.fmt.bufPrint(&key, "{s}.input_mix_weight_up", .{base})),
        };
    }

    /// Small BF16 vector widened to F32 once, so kernels that read `float*`
    /// (the Qwen3.5 GDN decay path) see the same values the checkpoint holds.
    fn bf16AsF32(self: *Uploader, name: []const u8) !metal.Buffer {
        const info = self.repo.get(name).?;
        const count = try std.math.divExact(usize, try self.repo.tensorByteLen(info), 2);
        var staging = try self.device.createSharedBuffer(count * 2);
        defer staging.destroy();
        try self.repo.readInto(info, staging.slice(u8));
        try self.owned.ensureUnusedCapacity(self.gpa, 1);
        var out = try self.device.createSharedBuffer(count * @sizeOf(f32));
        for (staging.slice(u16)[0..count], out.slice(f32)[0..count]) |bits, *f| {
            f.* = @bitCast(@as(u32, bits) << 16);
        }
        return self.keep(out);
    }
};
