//! Qwen4-35B-A3B (mlx-community 4bit-text) tensor inventory. Every text tensor
//! the forward pass reads must exist with its exact dtype and shape, and no
//! other tensor may be present, before any weight is uploaded: a mixed-bit or
//! re-converted checkpoint fails here instead of in a kernel.

const std = @import("std");
const safetensors = @import("../safetensors.zig");
const DType = safetensors.DType;

/// text_config.max_position_embeddings for the pinned Qwen4 checkpoint.
/// Counts prompt and generated tokens together. Qwen3.5 has its own limit.
pub const max_context_tokens = 1 << 20;

pub const hidden = 2048;
pub const num_layers = 40;
pub const vocab = 248320;
pub const hc_count = 4;
pub const hc_dim = hc_count * hidden; // 8192
pub const hc_lowrank = 256;
pub const num_experts = 256;
pub const moe_intermediate = 512;
pub const num_q_heads = 16;
pub const num_kv_heads = 2;
pub const head_dim = 256;
pub const indexer_qk_dim = (4 + 1) * 128; // 4 query heads + 1 key head
pub const linear_conv_dim = 8192;
pub const linear_value_dim = 4096;
pub const linear_value_heads = 32;
pub const ple_layer = 1; // config `ple_layer_ids: [2]` counts from 1
pub const ngram_heads = 16;
pub const ngram_head_dim = 128;
/// Table h has the (h+1)-th prime after 9,999,999 rows (mlx `_nth_prime_after`).
pub const ngram_table_rows = [ngram_heads]u64{
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
};

pub fn isLinear(layer: usize) bool {
    return (layer + 1) % 4 != 0;
}

pub const Error = error{ MissingTensor, UnexpectedTensor, TensorDTypeMismatch, TensorShapeMismatch } || std.fmt.BufPrintError;

/// Checks `repo` (anything with `get(name) ?TensorInfo` and `tensorCount()`)
/// against the full inventory.
pub fn validate(repo: anytype) Error!void {
    var checker: Checker(@TypeOf(repo)) = .{ .repo = repo };
    try checker.all();
    if (checker.count != repo.tensorCount()) return error.UnexpectedTensor;
}

fn Checker(comptime Repo: type) type {
    return struct {
        repo: Repo,
        count: usize = 0,
        name: [256]u8 = undefined,

        const Self = @This();

        fn all(self: *Self) Error!void {
            try self.q4("model.embed_tokens", &.{}, vocab, hidden);
            try self.q4("lm_head", &.{}, vocab, hidden);
            try self.dense("model.hyper_connection_mixer.hc_norm.weight", &.{hc_dim});
            try self.q4("model.hyper_connection_mixer.input_mix_weight_down", &.{}, hc_lowrank, hc_dim);
            try self.q4("model.hyper_connection_mixer.input_mix_weight_up", &.{}, hc_dim, hc_lowrank);

            var prefix_buf: [64]u8 = undefined;
            for (0..num_layers) |i| {
                const p = try std.fmt.bufPrint(&prefix_buf, "model.layers.{d}", .{i});
                inline for (.{ "attn_hyper_connection", "mlp_hyper_connection" }) |hc| {
                    try self.dense(try self.fmt("{s}.{s}.hc_norm.weight", .{ p, hc }), &.{hc_dim});
                    // The last hc_count rows of `down` are the block inject.
                    try self.q4(try self.fmt("{s}.{s}.input_mix_weight_down", .{ p, hc }), &.{}, hc_lowrank + hc_count, hc_dim);
                    try self.q4(try self.fmt("{s}.{s}.input_mix_weight_up", .{ p, hc }), &.{}, hc_dim, hc_lowrank);
                }

                try self.dense(try self.fmt("{s}.mlp.gate.weight", .{p}), &.{ num_experts, hidden });
                try self.q4(try self.fmt("{s}.mlp.shared_expert.gate_proj", .{p}), &.{}, moe_intermediate, hidden);
                try self.q4(try self.fmt("{s}.mlp.shared_expert.up_proj", .{p}), &.{}, moe_intermediate, hidden);
                try self.q4(try self.fmt("{s}.mlp.shared_expert.down_proj", .{p}), &.{}, hidden, moe_intermediate);
                try self.q4(try self.fmt("{s}.mlp.shared_expert_gate", .{p}), &.{}, 1, hidden);
                try self.q4(try self.fmt("{s}.mlp.switch_mlp.gate_proj", .{p}), &.{num_experts}, moe_intermediate, hidden);
                try self.q4(try self.fmt("{s}.mlp.switch_mlp.up_proj", .{p}), &.{num_experts}, moe_intermediate, hidden);
                try self.q4(try self.fmt("{s}.mlp.switch_mlp.down_proj", .{p}), &.{num_experts}, hidden, moe_intermediate);

                if (isLinear(i)) {
                    // Qwen4 stores A_log as BF16 (Qwen3.5: F32).
                    try self.dense(try self.fmt("{s}.linear_attn.A_log", .{p}), &.{linear_value_heads});
                    try self.dense(try self.fmt("{s}.linear_attn.dt_bias", .{p}), &.{linear_value_heads});
                    try self.dense(try self.fmt("{s}.linear_attn.conv1d.weight", .{p}), &.{ linear_conv_dim, 4, 1 });
                    try self.dense(try self.fmt("{s}.linear_attn.norm.weight", .{p}), &.{128});
                    try self.q4(try self.fmt("{s}.linear_attn.in_proj_qkv", .{p}), &.{}, linear_conv_dim, hidden);
                    try self.q4(try self.fmt("{s}.linear_attn.in_proj_z", .{p}), &.{}, linear_value_dim, hidden);
                    try self.q4(try self.fmt("{s}.linear_attn.in_proj_a", .{p}), &.{}, linear_value_heads, hidden);
                    try self.q4(try self.fmt("{s}.linear_attn.in_proj_b", .{p}), &.{}, linear_value_heads, hidden);
                    try self.q4(try self.fmt("{s}.linear_attn.out_proj", .{p}), &.{}, hidden, linear_value_dim);
                } else {
                    try self.q4(try self.fmt("{s}.self_attn.q_proj", .{p}), &.{}, num_q_heads * head_dim * 2, hidden);
                    try self.q4(try self.fmt("{s}.self_attn.k_proj", .{p}), &.{}, num_kv_heads * head_dim, hidden);
                    try self.q4(try self.fmt("{s}.self_attn.v_proj", .{p}), &.{}, num_kv_heads * head_dim, hidden);
                    try self.q4(try self.fmt("{s}.self_attn.o_proj", .{p}), &.{}, hidden, num_q_heads * head_dim);
                    try self.dense(try self.fmt("{s}.self_attn.q_norm.weight", .{p}), &.{head_dim});
                    try self.dense(try self.fmt("{s}.self_attn.k_norm.weight", .{p}), &.{head_dim});
                    try self.q4(try self.fmt("{s}.self_attn.indexer.index_qk_proj", .{p}), &.{}, indexer_qk_dim, hidden);
                    try self.dense(try self.fmt("{s}.self_attn.indexer.q_layernorm.weight", .{p}), &.{128});
                    try self.dense(try self.fmt("{s}.self_attn.indexer.k_layernorm.weight", .{p}), &.{128});
                }

                if (i == ple_layer) {
                    try self.dense(try self.fmt("{s}.ple.conv1d.weight", .{p}), &.{ hc_dim, 4, 1 });
                    try self.dense(try self.fmt("{s}.ple.norm_conv.weight", .{p}), &.{hc_dim});
                    try self.dense(try self.fmt("{s}.ple.norm_key.weight", .{p}), &.{hc_dim});
                    try self.dense(try self.fmt("{s}.ple.norm_query.weight", .{p}), &.{hc_dim});
                    try self.q4(try self.fmt("{s}.ple.key_proj", .{p}), &.{}, hc_dim, hidden);
                    try self.q4(try self.fmt("{s}.ple.value_proj", .{p}), &.{}, hidden, hidden);
                    for (ngram_table_rows, 0..) |rows, h| {
                        try self.q4(try self.fmt("{s}.ple.ple_embedding.ngram_embedding.{d}", .{ p, h }), &.{}, rows, ngram_head_dim);
                    }
                }
            }
        }

        fn fmt(self: *Self, comptime f: []const u8, args: anytype) ![]const u8 {
            return std.fmt.bufPrint(&self.name, f, args);
        }

        /// Affine q4 group-64 weight: U32 packed values, BF16 scales/biases.
        fn q4(self: *Self, base: []const u8, lead: []const u64, out: u64, in: u64) Error!void {
            var key: [256]u8 = undefined;
            var shape: [3]u64 = undefined;
            @memcpy(shape[0..lead.len], lead);
            shape[lead.len] = out;
            shape[lead.len + 1] = in / 8;
            try self.expect(try std.fmt.bufPrint(&key, "{s}.weight", .{base}), .u32, shape[0 .. lead.len + 2]);
            shape[lead.len + 1] = in / 64;
            try self.expect(try std.fmt.bufPrint(&key, "{s}.scales", .{base}), .bf16, shape[0 .. lead.len + 2]);
            try self.expect(try std.fmt.bufPrint(&key, "{s}.biases", .{base}), .bf16, shape[0 .. lead.len + 2]);
        }

        fn dense(self: *Self, name: []const u8, shape: []const u64) Error!void {
            try self.expect(name, .bf16, shape);
        }

        fn expect(self: *Self, name: []const u8, dtype: DType, shape: []const u64) Error!void {
            const info = self.repo.get(name) orelse {
                std.log.scoped(.peregrine_model).warn("qwen4 checkpoint is missing {s}", .{name});
                return error.MissingTensor;
            };
            if (info.dtype != dtype) {
                std.log.scoped(.peregrine_model).warn("qwen4 tensor {s} has dtype {t}, expected {t}", .{ name, info.dtype, dtype });
                return error.TensorDTypeMismatch;
            }
            if (!std.mem.eql(u64, info.shape, shape)) {
                std.log.scoped(.peregrine_model).warn("qwen4 tensor {s} has shape {any}, expected {any}", .{ name, info.shape, shape });
                return error.TensorShapeMismatch;
            }
            self.count += 1;
        }
    };
}

/// A tensor table parsed from `name DTYPE d0,d1,...` lines, standing in for a
/// Repository in tests.
const FixtureRepo = struct {
    arena: std.heap.ArenaAllocator,
    tensors: std.StringHashMapUnmanaged(safetensors.TensorInfo) = .empty,

    fn init(gpa: std.mem.Allocator, text: []const u8) !FixtureRepo {
        var self: FixtureRepo = .{ .arena = .init(gpa) };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |line| {
            var fields = std.mem.tokenizeScalar(u8, line, ' ');
            const name = fields.next().?;
            const dtype_name = fields.next().?;
            var dims: std.ArrayList(u64) = .empty;
            var it = std.mem.tokenizeScalar(u8, fields.next().?, ',');
            while (it.next()) |d| try dims.append(a, try std.fmt.parseInt(u64, d, 10));
            const dtype: DType = if (std.mem.eql(u8, dtype_name, "BF16")) .bf16 else if (std.mem.eql(u8, dtype_name, "U32")) .u32 else if (std.mem.eql(u8, dtype_name, "F32")) .f32 else .other;
            try self.tensors.put(a, name, .{ .dtype = dtype, .shape = dims.items, .shard = 0, .begin = 0, .end = 0 });
        }
        return self;
    }

    fn deinit(self: *FixtureRepo) void {
        self.arena.deinit();
    }

    pub fn get(self: *const FixtureRepo, name: []const u8) ?safetensors.TensorInfo {
        return self.tensors.get(name);
    }

    pub fn tensorCount(self: *const FixtureRepo) usize {
        return self.tensors.count();
    }
};

const real_tensors = @embedFile("testdata/qwen4-35b-a3b-4bit-text-tensors.txt");

test "Qwen4 context limit matches the pinned plain RoPE checkpoint" {
    const json = @embedFile("../testdata/qwen4-35b-a3b-4bit-text-config.json");
    var config = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer config.deinit();
    const text = config.value.object.get("text_config").?.object;
    try std.testing.expectEqual(max_context_tokens, text.get("max_position_embeddings").?.integer);
    const rope = text.get("rope_parameters").?.object;
    try std.testing.expectEqualStrings("default", rope.get("rope_type").?.string);
}

test "inventory matches the real 4bit-text checkpoint exactly" {
    var repo = try FixtureRepo.init(std.testing.allocator, real_tensors);
    defer repo.deinit();
    try std.testing.expectEqual(@as(usize, 2271), repo.tensorCount());
    try validate(&repo);
}

test "inventory rejects F32 A_log, 8-bit layers, missing and extra tensors" {
    const gpa = std.testing.allocator;
    std.testing.log_level = .err;
    var repo = try FixtureRepo.init(gpa, real_tensors);
    defer repo.deinit();
    const a = repo.arena.allocator();

    const a_log = repo.tensors.getPtr("model.layers.0.linear_attn.A_log").?;
    a_log.dtype = .f32;
    try std.testing.expectError(error.TensorDTypeMismatch, validate(&repo));
    a_log.dtype = .bf16;

    // An 8-bit layer packs 4 values per u32 word.
    const gate = repo.tensors.getPtr("model.layers.5.mlp.shared_expert.gate_proj.weight").?;
    const shape = gate.shape;
    gate.shape = &.{ 512, 512 };
    try std.testing.expectError(error.TensorShapeMismatch, validate(&repo));
    gate.shape = shape;

    const removed = repo.tensors.fetchRemove("model.layers.39.self_attn.indexer.k_layernorm.weight").?;
    try std.testing.expectError(error.MissingTensor, validate(&repo));
    try repo.tensors.put(a, removed.key, removed.value);

    try repo.tensors.put(a, "mtp.fc_hidden.weight", .{ .dtype = .bf16, .shape = &.{ 2048, 2048 }, .shard = 0, .begin = 0, .end = 0 });
    try std.testing.expectError(error.UnexpectedTensor, validate(&repo));
}
