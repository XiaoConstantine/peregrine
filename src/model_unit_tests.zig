//! Aggregates model/runtime unit tests that need the src/ module root.

test {
    _ = @import("server/status.zig");
    _ = @import("server/generation_limits.zig");
    _ = @import("server/repetition.zig");
    _ = @import("server/web.zig");
    _ = @import("api/request.zig");
    _ = @import("api/response.zig");
    _ = @import("api/responses.zig");
    _ = @import("api/messages.zig");
    _ = @import("model/argmax.zig");
    _ = @import("model/block_attn.zig");
    _ = @import("model/block_linear.zig");
    _ = @import("model/block_mlp.zig");
    _ = @import("model/config.zig");
    _ = @import("model/linear_q4.zig");
    _ = @import("model/model.zig");
    _ = @import("model/prefill.zig");
    _ = @import("model/prefill_arena.zig");
    _ = @import("model/qwen4/attention.zig");
    _ = @import("model/qwen4/chain.zig");
    _ = @import("model/qwen4/gdn.zig");
    _ = @import("model/qwen4/gpu.zig");
    _ = @import("model/qwen4/linear.zig");
    _ = @import("model/qwen4/hyper.zig");
    _ = @import("model/qwen4/inventory.zig");
    _ = @import("model/qwen4/model.zig");
    _ = @import("model/qwen4/moe.zig");
    _ = @import("model/qwen4/ple.zig");
    _ = @import("model/qwen4/sampling.zig");
    _ = @import("model/qwen4/weights.zig");
    _ = @import("model/safetensors.zig");
    _ = @import("model/state.zig");
    _ = @import("model/tokenizer.zig");
    _ = @import("runtime/mlx_gemm.zig");
    _ = @import("server/prefix_state_cache.zig");
    _ = @import("server/prefix_persist.zig");
    _ = @import("server/metrics.zig");
    _ = @import("server/decode_loop.zig");
    _ = @import("server/qwen4.zig");
    _ = @import("server/qwen4_batch.zig");
    _ = @import("server/decision_cache.zig");
    _ = @import("qwen4_chat.zig");
    _ = @import("systemone.zig");
    _ = @import("utf8_prefix.zig");
}
