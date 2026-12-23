//! Checkpoint detection for the model families Peregrine serves. Each supported
//! model has fixed dimensions compiled into its own module, so a checkpoint
//! must match one exact fingerprint before any weights are uploaded.

const std = @import("std");

pub const ModelKind = enum {
    qwen35_9b,
    qwen4_35b_a3b,
    glimmer_q4,
    glimmer_q8,
};

const Quantization = struct {
    group_size: u32,
    bits: u32,
    mode: []const u8,
};

/// Qwen3.5-9B fields, parsed exactly as before Qwen4 support was added.
const Qwen35Config = struct {
    text_config: struct {
        model_type: []const u8 = "",
        hidden_size: u32,
        intermediate_size: u32,
        num_hidden_layers: u32,
        num_attention_heads: u32,
        num_key_value_heads: u32,
        head_dim: u32,
        full_attention_interval: u32,
        linear_num_key_heads: u32,
        linear_num_value_heads: u32,
        linear_key_head_dim: u32,
        linear_value_head_dim: u32,
        linear_conv_kernel_dim: u32,
        vocab_size: u32,
        rope_parameters: struct {
            partial_rotary_factor: f64 = 0.25,
        } = .{},
    },
    quantization: Quantization,
};

/// Qwen4 fields with mlx-lm qwen4_exp `TextArgs` defaults (config.py:47-84):
/// a missing value means what the reference model would build from it.
const Qwen4Config = struct {
    text_config: struct {
        hidden_size: u32,
        num_hidden_layers: u32,
        num_attention_heads: u32,
        num_key_value_heads: u32,
        head_dim: u32,
        vocab_size: u32,
        rms_norm_eps: f64,
        rope_parameters: struct {
            rope_theta: f64,
            partial_rotary_factor: f64 = 1.0,
        },
        eos_token_id: std.json.Value,
        num_experts: u32,
        num_experts_per_tok: u32,
        moe_intermediate_size: u32,
        shared_expert_intermediate_size: u32,
        linear_num_key_heads: u32,
        linear_num_value_heads: u32,
        linear_key_head_dim: u32,
        linear_value_head_dim: u32,
        linear_conv_kernel_dim: u32,
        hc_count: u32,
        hc_lowrank: u32,
        indexer_n_heads: u32,
        indexer_kv_heads: u32,
        indexer_head_dim: u32,
        indexer_budget: u32,
        indexer_compress_ratio: u32,
        ngram_size: u32,
        heads_per_ngram: u32,
        ngram_vocab_size_base: u32,
        ple_embed_dim: u32,
        ple_layer_ids: []const u32,
        ple_conv_kernel_size: u32 = 4,
        seed: u64 = 1234,
        layer_types: []const []const u8 = &.{},
        full_attention_interval: u32 = 4,
        output_gate_type: ?[]const u8 = null,
        hidden_act: []const u8 = "silu",
        tie_word_embeddings: bool = false,
        // Off, mlx-lm attends past the budget through routes not ported: a
        // dense key mask without sparse attention; without the fused kernel,
        // a gather (decode, and prefill from sparse_prefill_min_context)
        // or the mask.
        sparse_attention: bool = true,
        sparse_prefill_fused: bool = true,
    },
    quantization: Quantization,
};

const parse_options: std.json.ParseOptions = .{ .ignore_unknown_fields = true };

/// Load-time guard: returns the model a checkpoint directory holds, or an
/// error when it is not one of the exact MLX affine checkpoints served.
pub fn detect(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) !ModelKind {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);

    const bytes = try dir.readFileAlloc(io, "config.json", gpa, .limited(4 * 1024 * 1024));
    defer gpa.free(bytes);

    const Header = struct { text_config: struct { model_type: []const u8 = "" } };
    var header = try std.json.parseFromSlice(Header, gpa, bytes, parse_options);
    defer header.deinit();
    const model_type = header.value.text_config.model_type;
    if (std.mem.eql(u8, model_type, "qwen3_5_text")) {
        try verifyQwen35(gpa, bytes);
        return .qwen35_9b;
    }
    if (std.mem.eql(u8, model_type, "qwen4_moe_text")) {
        try verifyQwen4(gpa, bytes);
        return .qwen4_35b_a3b;
    }
    if (std.mem.eql(u8, model_type, "muse_glimmer_text")) {
        return switch (try @import("glimmer/config.zig").verify(gpa, bytes)) {
            .q4 => .glimmer_q4,
            .q8 => .glimmer_q8,
        };
    }
    return error.UnsupportedArchitecture;
}

fn verifyQuantization(q: Quantization) !void {
    if (!std.mem.eql(u8, q.mode, "affine")) return error.UnsupportedQuantization;
    if (q.bits != 4 or q.group_size != 64) return error.UnsupportedQuantization;
}

fn verifyQwen35(gpa: std.mem.Allocator, bytes: []const u8) !void {
    var parsed = try std.json.parseFromSlice(Qwen35Config, gpa, bytes, parse_options);
    defer parsed.deinit();
    const raw = parsed.value;
    const tc = raw.text_config;

    try verifyQuantization(raw.quantization);
    if (tc.num_attention_heads == 0 or tc.num_key_value_heads == 0) return error.InvalidConfig;
    if (tc.num_attention_heads % tc.num_key_value_heads != 0) return error.InvalidConfig;
    if (tc.full_attention_interval == 0) return error.InvalidConfig;
    if (tc.num_hidden_layers == 0) return error.InvalidConfig;
    if (tc.head_dim == 0) return error.InvalidConfig;

    const rotary_dim: u32 = @intFromFloat(@round(tc.rope_parameters.partial_rotary_factor * @as(f64, @floatFromInt(tc.head_dim))));
    if (rotary_dim == 0 or rotary_dim > tc.head_dim) return error.InvalidConfig;

    const is_qwen35_9b =
        tc.hidden_size == 4096 and
        tc.intermediate_size == 12288 and
        tc.num_hidden_layers == 32 and
        tc.num_attention_heads == 16 and
        tc.num_key_value_heads == 4 and
        tc.head_dim == 256 and
        rotary_dim == 64 and
        tc.full_attention_interval == 4 and
        tc.linear_num_key_heads == 16 and
        tc.linear_num_value_heads == 32 and
        tc.linear_key_head_dim == 128 and
        tc.linear_value_head_dim == 128 and
        tc.linear_conv_kernel_dim == 4 and
        tc.vocab_size == 248320;
    if (!is_qwen35_9b) return error.NotQwen35_9B;
}

fn verifyQwen4(gpa: std.mem.Allocator, bytes: []const u8) !void {
    var parsed = try std.json.parseFromSlice(Qwen4Config, gpa, bytes, parse_options);
    defer parsed.deinit();
    const tc = parsed.value.text_config;
    try verifyQuantization(parsed.value.quantization);

    // Any other key is a per-layer override (an object, or a bool that turns
    // quantization off or on, mlx utils.py `class_predicate`); the kernels
    // assume one uniform q4/g64 layout.
    var whole = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer whole.deinit();
    const quantization = whole.value.object.get("quantization").?.object;
    for (quantization.keys()) |key| {
        const known = std.mem.eql(u8, key, "group_size") or std.mem.eql(u8, key, "bits") or std.mem.eql(u8, key, "mode");
        if (!known) return error.UnsupportedQuantization;
    }

    // The n-gram hash history pads with the first text EOS id.
    const eos: ?i64 = switch (tc.eos_token_id) {
        .integer => |id| id,
        .array => |ids| if (ids.items.len > 0 and ids.items[0] == .integer) ids.items[0].integer else null,
        else => null,
    };

    const exact =
        tc.hidden_size == 2048 and
        tc.num_hidden_layers == 40 and
        tc.num_attention_heads == 16 and
        tc.num_key_value_heads == 2 and
        tc.head_dim == 256 and
        tc.vocab_size == 248320 and
        tc.rms_norm_eps == 1e-6 and
        tc.rope_parameters.rope_theta == 10_000_000 and
        tc.rope_parameters.partial_rotary_factor == 0.25 and
        eos == 248044 and
        tc.num_experts == 256 and
        tc.num_experts_per_tok == 8 and
        tc.moe_intermediate_size == 512 and
        tc.shared_expert_intermediate_size == 512 and
        tc.linear_num_key_heads == 16 and
        tc.linear_num_value_heads == 32 and
        tc.linear_key_head_dim == 128 and
        tc.linear_value_head_dim == 128 and
        tc.linear_conv_kernel_dim == 4 and
        tc.hc_count == 4 and
        tc.hc_lowrank == 256 and
        tc.indexer_n_heads == 4 and
        tc.indexer_kv_heads == 1 and
        tc.indexer_head_dim == 128 and
        tc.indexer_budget == 2048 and
        tc.indexer_compress_ratio == 4 and
        tc.ngram_size == 3 and
        tc.heads_per_ngram == 8 and
        tc.ngram_vocab_size_base == 10_000_000 and
        tc.ple_embed_dim == 2048 and
        std.mem.eql(u32, tc.ple_layer_ids, &.{2}) and
        tc.ple_conv_kernel_size == 4 and
        tc.seed == 1234 and
        // Python `or`: an empty output_gate_type also falls back to hidden_act.
        std.mem.eql(u8, if (tc.output_gate_type) |t| (if (t.len > 0) t else tc.hidden_act) else tc.hidden_act, "sigmoid") and
        !tc.tie_word_embeddings and
        tc.sparse_attention and
        tc.sparse_prefill_fused and
        qwen4LayerScheduleIsStandard(tc.layer_types, tc.full_attention_interval, tc.num_hidden_layers);
    if (!exact) return error.NotQwen4_35B_A3B;
}

/// The effective layer schedule must be 3 Gated DeltaNet layers then 1 QSA
/// layer, repeated. Like mlx-lm, an empty `layer_types` derives it from
/// `full_attention_interval`, and "indexed_attention" means "full_attention".
fn qwen4LayerScheduleIsStandard(layer_types: []const []const u8, interval: u32, layers: u32) bool {
    if (layer_types.len == 0) return interval == 4;
    if (layer_types.len != layers) return false;
    for (layer_types, 0..) |t, i| {
        const full = std.mem.eql(u8, t, "full_attention") or std.mem.eql(u8, t, "indexed_attention");
        if (!full and !std.mem.eql(u8, t, "linear_attention")) return false;
        if (full != ((i + 1) % 4 == 0)) return false;
    }
    return true;
}

fn detectConfig(config_json: []const u8) !ModelKind {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "config.json",
        .data = config_json,
    });
    var path_buf: [4096]u8 = undefined;
    const path_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    return detect(std.testing.allocator, std.testing.io, path_buf[0..path_len]);
}

const qwen4_config_json = @embedFile("testdata/qwen4-35b-a3b-4bit-text-config.json");

fn replaceOnce(comptime haystack: []const u8, comptime needle: []const u8, comptime replacement: []const u8) []const u8 {
    @setEvalBranchQuota(100_000);
    const at = std.mem.indexOf(u8, haystack, needle) orelse @compileError("needle not found: " ++ needle);
    return haystack[0..at] ++ replacement ++ haystack[at + needle.len ..];
}

fn qwen35ConfigJson(
    comptime hidden_size: u32,
    comptime quant_bits: u32,
    comptime quant_group_size: u32,
    comptime quant_mode: []const u8,
) []const u8 {
    return std.fmt.comptimePrint(
        \\{{
        \\  "text_config": {{
        \\    "model_type": "qwen3_5_text",
        \\    "hidden_size": {d},
        \\    "intermediate_size": 12288,
        \\    "num_hidden_layers": 32,
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 4,
        \\    "head_dim": 256,
        \\    "full_attention_interval": 4,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 32,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "vocab_size": 248320,
        \\    "rope_parameters": {{
        \\      "partial_rotary_factor": 0.25
        \\    }}
        \\  }},
        \\  "quantization": {{
        \\    "group_size": {d},
        \\    "bits": {d},
        \\    "mode": "{s}"
        \\  }}
        \\}}
    , .{ hidden_size, quant_group_size, quant_bits, quant_mode });
}

test "detect accepts exact Qwen3.5-9B affine q4 config" {
    try std.testing.expectEqual(ModelKind.qwen35_9b, try detectConfig(qwen35ConfigJson(4096, 4, 64, "affine")));
}

test "detect rejects non-q4 quantization" {
    try std.testing.expectError(error.UnsupportedQuantization, detectConfig(qwen35ConfigJson(4096, 8, 64, "affine")));
}

test "detect rejects non-9B Qwen3.5 config" {
    try std.testing.expectError(error.NotQwen35_9B, detectConfig(qwen35ConfigJson(1024, 4, 64, "affine")));
}

test "detect accepts the real Qwen4-35B-A3B 4bit-text checkpoint config" {
    try std.testing.expectEqual(ModelKind.qwen4_35b_a3b, try detectConfig(qwen4_config_json));
}

test "detect rejects a Qwen4 config whose MoE or PLE shape differs" {
    try std.testing.expectError(
        error.NotQwen4_35B_A3B,
        detectConfig(comptime replaceOnce(qwen4_config_json, "\"num_experts\": 256", "\"num_experts\": 128")),
    );
    try std.testing.expectError(
        error.NotQwen4_35B_A3B,
        detectConfig(comptime replaceOnce(qwen4_config_json, "\"output_gate_type\": \"sigmoid\"", "\"output_gate_type\": \"silu\"")),
    );
}

test "detect checks the effective Qwen4 schedule, seed, and rotary fraction" {
    const swapped = comptime replaceOnce(
        replaceOnce(qwen4_config_json, "\"full_attention\",", "\"linear_attention\","),
        "\"linear_attention\",",
        "\"full_attention\",",
    );
    try std.testing.expectError(error.NotQwen4_35B_A3B, detectConfig(swapped));
    try std.testing.expectEqual(ModelKind.qwen4_35b_a3b, try detectConfig(comptime replaceOnce(qwen4_config_json, "\"full_attention\",", "\"indexed_attention\",")));
    try std.testing.expectError(error.NotQwen4_35B_A3B, detectConfig(comptime replaceOnce(qwen4_config_json, "\"split_ngram_parts\"", "\"seed\": 1235,\n\"split_ngram_parts\"")));
    // The nested fraction is the one mlx-lm reads; missing means 1.0.
    try std.testing.expectError(error.NotQwen4_35B_A3B, detectConfig(comptime replaceOnce(qwen4_config_json, "\"partial_rotary_factor\": 0.25,\n            \"rope_theta\"", "\"rope_theta\"")));
    try std.testing.expectError(error.NotQwen4_35B_A3B, detectConfig(comptime replaceOnce(qwen4_config_json, "\"partial_rotary_factor\": 0.25,\n            \"rope_theta\"", "\"partial_rotary_factor\": 0.249,\n            \"rope_theta\"")));
    // Only sparse attention with the fused prefill kernel is ported.
    try std.testing.expectError(error.NotQwen4_35B_A3B, detectConfig(comptime replaceOnce(qwen4_config_json, "\"split_ngram_parts\"", "\"sparse_attention\": false,\n\"split_ngram_parts\"")));
    try std.testing.expectError(error.NotQwen4_35B_A3B, detectConfig(comptime replaceOnce(qwen4_config_json, "\"split_ngram_parts\"", "\"sparse_prefill_fused\": false,\n\"split_ngram_parts\"")));
    try std.testing.expectEqual(ModelKind.qwen4_35b_a3b, try detectConfig(comptime replaceOnce(qwen4_config_json, "\"split_ngram_parts\"", "\"sparse_attention\": true,\n\"split_ngram_parts\"")));
}

test "detect applies mlx-lm defaults for omitted Qwen4 fields" {
    try std.testing.expectEqual(
        ModelKind.qwen4_35b_a3b,
        try detectConfig(comptime replaceOnce(qwen4_config_json, "\"ple_conv_kernel_size\": 4,", "")),
    );
}

test "detect rejects Qwen4 per-layer quantization overrides" {
    try std.testing.expectError(
        error.UnsupportedQuantization,
        detectConfig(comptime replaceOnce(qwen4_config_json, "\"mode\": \"affine\"", "\"mode\": \"affine\",\n\"lm_head\": false")),
    );
    try std.testing.expectError(
        error.UnsupportedQuantization,
        detectConfig(comptime replaceOnce(qwen4_config_json, "\"mode\": \"affine\"", "\"mode\": \"affine\",\n\"model.layers.0.mlp.gate\": {\"group_size\": 64, \"bits\": 8}")),
    );
}

test "detect keeps parsing a Qwen3.5 config whose text EOS is a list" {
    const with_eos = comptime replaceOnce(qwen35ConfigJson(4096, 4, 64, "affine"), "\"vocab_size\": 248320,", "\"vocab_size\": 248320, \"eos_token_id\": [248044],");
    try std.testing.expectEqual(ModelKind.qwen35_9b, try detectConfig(with_eos));
}

test "detect rejects unknown architectures" {
    try std.testing.expectError(
        error.UnsupportedArchitecture,
        detectConfig(comptime replaceOnce(qwen4_config_json, "\"qwen4_moe_text\"", "\"qwen5_text\"")),
    );
}
