//! Fixed text and proposal architectures for Muse Glimmer 1.5 30B.
//! Each of the constants below is also used in the kernel launch dimensions.
const std = @import("std");

pub const dim = 6656;
pub const mlp = 19968;
pub const layers = 52;
pub const h = 128;
pub const nq = 32;
pub const nk = 2;
pub const q = h * nq;
pub const kv = h * nk;
pub const attn = 2 * (q + kv);
pub const window = 2048;
pub const context = 1 << 20;
pub const default_context_tokens = 272 * 1024;
pub const vocab = @import("format.zig").vocab;
pub const chunk = 2048;
pub const taps = [_]u32{ 1, 13, 25, 37, 49 };
pub const proposals = 16;
// The aggregate limit across different streams. No individual stream
// stores or scores more than 16 positions in a round.
pub const wide_rows = 2 * proposals;
pub const max_streams = 8;

// One stripe spans all 13 global layers' private BF16 K and V planes.
pub fn stripes(tokens: usize) usize {
    return tokens / chunk + @as(usize, @intFromBool(tokens % chunk != 0));
}

pub fn validPool(tokens: usize, capacity: usize, streams: usize) bool {
    if (capacity == 0 or capacity > context or streams == 0 or streams > max_streams) return false;
    return tokens >= capacity and tokens % chunk == 0 and tokens / chunk <= stripes(capacity) * streams;
}
pub const rank = 256;
pub const draft_kv = 1024;
pub const draft_slots = window * 3 + proposals;
pub const draft_bytes = 2 * taps.len * draft_slots * draft_kv * 2 + 2 * proposals * @sizeOf(u32);
pub const conv_dim = 4 * dim / 16;

pub const Bits = enum(u8) { q4 = 4, q8 = 8 };

/// MLX uses a scalar reduction for one row and a matrix reduction for
/// full tiles on M5. Use one reduction for every target row in a reply,
/// including the last prompt token, retries and the final short block.
pub const Decode = enum {
    auto,
    mlx,
    nax,

    pub fn select(self: Decode, bits: Bits, native: bool) !Decode {
        const supported = native and bits == .q8;
        return switch (self) {
            .auto => if (supported) .nax else .mlx,
            .nax => if (supported) .nax else error.RequiresM5Glimmer8Bit,
            .mlx => .mlx,
        };
    }
};

test "Glimmer fixed decode reductions require the matching GPU and quantization" {
    const expect = std.testing.expectEqual;
    try expect(.mlx, try Decode.auto.select(.q4, true));
    try expect(.mlx, try Decode.auto.select(.q8, false));
    try expect(.nax, try Decode.auto.select(.q8, true));
    try expect(.mlx, try Decode.mlx.select(.q8, true));
    try std.testing.expectError(error.RequiresM5Glimmer8Bit, Decode.nax.select(.q8, false));
    try std.testing.expectError(error.RequiresM5Glimmer8Bit, Decode.nax.select(.q4, true));
}

pub fn local(layer: usize) bool {
    return layer % 4 != 3;
}

const S = []const u8;

pub fn detect(a: std.mem.Allocator, io: std.Io, path: S) !Bits {
    var dir = try std.Io.Dir.openDirAbsolute(io, path, .{});
    defer dir.close(io);
    const data = try dir.readFileAlloc(io, "config.json", a, .limited(4 << 20));
    defer a.free(data);
    return verify(a, data);
}

const Quantization = struct {
    group_size: u32,
    bits: u32,
    mode: S = "affine",
    fn validate(self: Quantization) !Bits {
        if (self.group_size != 64 or !same(self.mode, "affine")) return error.UnsupportedQuantization;
        return switch (self.bits) {
            4 => .q4,
            8 => .q8,
            else => error.UnsupportedQuantization,
        };
    }
};

const Rope = struct { rope_theta: f32, rope_type: S };

const Text = struct {
    model_type: S,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    sliding_window: usize,
    max_position_embeddings: usize,
    attention_bias: bool,
    tie_word_embeddings: bool,
    hidden_activation: S,
    layer_rope_theta: []const f32,
    layer_types: []const S,
    rope_parameters: Rope,
    post_norm_eps: f32,
    rms_norm_eps: f32,
    qk_scale_factor: f32,
    output_multiplier: f32,
    final_logit_softcapping: f32,
    bos_token_id: usize,
    eos_token_id: usize,
};

fn same(x: S, y: S) bool {
    return std.mem.eql(u8, x, y);
}

fn validateLayers(types: []const S, theta: []const f32) !void {
    if (types.len != layers or theta.len != layers) return error.UnsupportedArchitecture;
    for (types, theta, 0..) |t, freq, i| {
        if (!same(t, if (local(i)) "sliding_attention" else "full_attention") or
            freq != @as(f32, if (local(i)) 500000 else 0)) return error.UnsupportedArchitecture;
    }
}

pub fn verify(a: std.mem.Allocator, bytes: S) !Bits {
    const Header = struct {
        model_type: S,
        text_config: Text,
        eos_token_id: []const usize,
        quantization: Quantization,
    };
    var parsed = try std.json.parseFromSlice(Header, a, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const raw = parsed.value;
    const t = raw.text_config;
    if (!same(raw.model_type, "muse_glimmer") or !same(t.model_type, "muse_glimmer_text") or
        t.hidden_size != dim or t.intermediate_size != mlp or t.num_hidden_layers != layers or
        t.num_attention_heads != nq or t.num_key_value_heads != nk or t.head_dim != h or
        t.vocab_size != vocab or t.sliding_window != window or t.max_position_embeddings != context or
        t.attention_bias or t.tie_word_embeddings or !same(t.hidden_activation, "silu") or
        t.post_norm_eps != 1e-8 or t.rms_norm_eps != 1e-5 or t.qk_scale_factor != 3.87 or
        t.output_multiplier != 0.19611613513818404 or t.final_logit_softcapping != 20 or
        !same(t.rope_parameters.rope_type, "default") or t.rope_parameters.rope_theta != 500000 or
        t.bos_token_id != 200000 or t.eos_token_id != 200001 or
        !std.mem.eql(usize, raw.eos_token_id, &.{ 200001, 200008 })) return error.UnsupportedArchitecture;
    try validateLayers(t.layer_types, t.layer_rope_theta);
    return raw.quantization.validate();
}

pub fn verifyDraft(a: std.mem.Allocator, io: std.Io, path: S) !void {
    const Draft = struct {
        model_type: S,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        vocab_size: usize,
        sliding_window: usize,
        max_position_embeddings: usize,
        attention_bias: bool,
        hidden_act: S,
        rms_norm_eps: f32,
        is_causal: bool,
        num_target_layers: usize,
        use_sliding_window: bool,
        rope_parameters: Rope,
        layer_types: []const S,
        dflash_config: struct {
            block_size: u32,
            mask_token_id: u32,
            target_layer_ids: []const u32,
            conv_kernel_size: u32,
            conv_group_size: u32,
            selector_rank: u32,
            selector_top_k: u32,
        },
        quantization: Quantization,
    };
    var dir = try std.Io.Dir.openDirAbsolute(io, path, .{});
    defer dir.close(io);
    const bytes = try dir.readFileAlloc(io, "config.json", a, .limited(1024 * 1024));
    defer a.free(bytes);
    var parsed = try std.json.parseFromSlice(Draft, a, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const t = parsed.value;
    const d = t.dflash_config;
    if (!same(t.model_type, "qwen3") or t.hidden_size != dim or t.intermediate_size != mlp or
        t.num_hidden_layers != taps.len or t.num_attention_heads != nq or
        t.num_key_value_heads *| h != draft_kv or t.head_dim != h or t.vocab_size != vocab or
        !t.use_sliding_window or t.sliding_window != window or t.max_position_embeddings != context or
        t.attention_bias or t.is_causal or !same(t.hidden_act, "silu") or t.rms_norm_eps != 1e-5 or
        t.num_target_layers != layers or t.layer_types.len != taps.len or
        !same(t.rope_parameters.rope_type, "default") or t.rope_parameters.rope_theta != 500000 or
        d.block_size != proposals or d.mask_token_id != @import("format.zig").mask or
        d.conv_kernel_size != 2 or d.conv_group_size != 16 or d.selector_rank != rank or d.selector_top_k != 16 or
        !std.mem.eql(u32, d.target_layer_ids, &taps) or try t.quantization.validate() != .q8)
        return error.IncompatibleDraftModel;
    for (t.layer_types) |lt| if (!same(lt, "sliding_attention")) return error.IncompatibleDraftModel;
}

test "local Glimmer layers rotate, global layers never rotate" {
    var types: [layers]S = undefined;
    var theta: [layers]f32 = undefined;
    for (&types, &theta, 0..) |*t, *f, i| {
        t.* = if (local(i)) "sliding_attention" else "full_attention";
        f.* = if (local(i)) 500000 else 0;
    }
    try validateLayers(&types, &theta);
    theta[51] = 500000;
    try std.testing.expectError(error.UnsupportedArchitecture, validateLayers(&types, &theta));
    try std.testing.expectError(error.UnsupportedQuantization, (Quantization{ .bits = 4, .group_size = 128 }).validate());
}
