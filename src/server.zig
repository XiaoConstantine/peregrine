//! Minimal HTTP server for Qwen3.5-9B q4 OpenAI-compatible local inference.
//! Connections are handled on a bounded set of detached worker threads. The
//! shared model/runtime state is protected so only one decode uses the Metal
//! scratch pool at a time.
//! File-size exception: this remains the single minimal HTTP facade until the
//! serving surface stabilizes; split by route family before adding new surface.
const std = @import("std");
const Io = std.Io;
const net = std.Io.net;
const http = std.http;
const metal = @import("runtime/metal.zig");
const runtime_time = @import("runtime/time.zig");
const config = @import("model/config.zig");
const safetensors = @import("model/safetensors.zig");
const Status = @import("server/status.zig");
const qwen4_server = @import("server/qwen4.zig");
const glimmer_config = @import("model/glimmer/config.zig");
const model_mod = @import("model/model.zig");
const mtp_mod = @import("model/mtp.zig");
const prefill_mod = @import("model/prefill.zig");
const generation_limits = @import("server/generation_limits.zig");
const api_error = @import("api/error.zig");
const api_request = @import("api/request.zig");
const api_response = @import("api/response.zig");
const prefix_matching = @import("server/prefix_match.zig");
const decode_loop = @import("server/decode_loop.zig");
const connection = @import("server/connection.zig");
const errors = @import("server/errors.zig");
const prefix_state_cache = @import("server/prefix_state_cache.zig");
const prefix_persist = @import("server/prefix_persist.zig");
const dashboard = @import("server/dashboard.zig");
const metrics_mod = @import("server/metrics.zig");
const stop_sequences = @import("stop_sequences.zig");
const DeviceModel = model_mod.DeviceModel;
const ModelState = model_mod.ModelState;
const Tokenizer = @import("model/tokenizer.zig").Tokenizer;
const Completion = api_response.Completion;
const monotonicNowNs = runtime_time.monotonicNowNs;
const msFromNs = runtime_time.msFromNs;
const log = std.log.scoped(.peregrine_serve);
pub const Options = struct {
    webui: bool = true,
    max_total_tokens: ?usize = null,
    qwen35_default_total_tokens: usize = 8192,
    /// An omitted request limit follows the cap unless explicitly overridden.
    default_new_tokens: ?u32 = null,
    /// Only the implicit 4096-token cap shrinks to fit a smaller context.
    max_new_tokens: ?u32 = null,
    /// Null selects the checkpoint's default. Qwen4 sizes the cache after loading.
    prefix_cache_tokens: ?usize = null,
    /// Qwen4 only. Setting a directory opts in to private SSD spill files.
    prefix_cache_dir: ?[]const u8 = null,
    prefix_cache_disk_gib: ?u32 = null,
    qwen35_default_prefix_cache_tokens: usize = 8192,
    prefill_chunk_tokens: usize = model_mod.DEFAULT_BATCHED_PREFILL_CHUNK_TOKENS,
    prefill_chunk_group_size: usize = model_mod.DEFAULT_BATCHED_PREFILL_CHUNK_GROUP_SIZE,
    max_active_connections: usize = 32,
    /// Null fits up to eight streams to memory. CPU lookup stays serial.
    qwen4_max_batch: ?usize = null,
    glimmer_max_batch: ?usize = null,
    glimmer_tiled: bool = false,
    glimmer_vision: bool = false,
    glimmer_speech: ?[]const u8 = null,
    glimmer_speech_engine: ?@import("api/audio.zig").Engine = null,
    glimmer_cache_retries: bool = false,
    glimmer_pack_decisions: bool = false,
    glimmer_combined_draft: bool = false,
    glimmer_share_prefix: bool = false,
    glimmer_kv_pool_tokens: ?usize = null,
    glimmer_reject_dir: ?[]const u8 = null,
    glimmer_decode: ?@import("model/glimmer/config.zig").Decode = null,
    max_thinking_tokens: ?u32 = null,
    thinking_transition: []const u8 = "",
    sample_thinking: bool = false,
    drop_reasoning_history: bool = false,
    tool_loop_threshold: u32 = 0,
    loop_log: ?[]const u8 = null,
    base_seed: ?u64 = null,
    keep_warm_seconds: ?u32 = null,
    warm_on_type: bool = true,
    no_dflash: bool = false,
    dflash_dir: ?[]const u8 = null,
    socket_timeout_seconds: u32 = 30,
    prewarm_prompt_file: ?[]const u8 = null,
    prewarm_request_file: ?[]const u8 = null,
    /// Persist the startup-prewarmed prefix state to disk and reload it on the
    /// next start, so a fresh process serves the warmed agent prefix without
    /// recomputing the ~minute-long raw cold prefill.
    persist_prefix_state: bool = true,
    /// Override for the persisted prefix-state file; null uses
    /// `$HOME/.cache/peregrine/` with the one-model default file name.
    prefix_state_file: ?[]const u8 = null,
    /// Experimental Qwen3.5 MTP sidecar directory. Disabled by default.
    mtp_dir: ?[]const u8 = null,

    pub fn contextTokens(self: Options, kind: config.ModelKind) usize {
        return self.max_total_tokens orelse switch (kind) {
            .qwen35_9b => self.qwen35_default_total_tokens,
            .qwen4_35b_a3b => qwen4_server.default_context_tokens,
            .glimmer_q4, .glimmer_q8 => glimmer_config.default_context_tokens,
        };
    }

    pub fn tokenCaps(self: Options, kind: config.ModelKind) errors.TokenCaps {
        const total = self.contextTokens(kind);
        const cap: u32 = self.max_new_tokens orelse @intCast(@min(total, 4096));
        return .{
            .max_total = total,
            .max_new_cap = cap,
            .default_new = self.default_new_tokens orelse cap,
        };
    }

    pub fn qwen35PrefixTokens(self: Options) usize {
        return self.prefix_cache_tokens orelse self.qwen35_default_prefix_cache_tokens;
    }

    fn tokenProblem(caps: errors.TokenCaps) ?[]const u8 {
        if (caps.max_total == 0 or caps.max_total > qwen4_server.max_context_tokens) return "--max-total-tokens must be between 1 and 1048576";
        if (caps.max_new_cap == 0) return "--max-new-tokens must be positive";
        if (caps.default_new == 0) return "--default-new-tokens must be positive";
        if (caps.default_new > caps.max_new_cap) return "--default-new-tokens cannot exceed --max-new-tokens";
        if (caps.max_new_cap > caps.max_total) return "--max-new-tokens cannot exceed --max-total-tokens";
        return null;
    }

    /// The CLI reports the particular option without duplicating the bounds.
    pub fn problem(self: Options) ?[]const u8 {
        if (self.no_dflash and self.dflash_dir != null) return "choose either --no-dflash or --dflash-dir";
        // Validate against the largest default until run() checks the
        // actual checkpoint. An explicit context always takes precedence.
        if (tokenProblem(self.tokenCaps(.glimmer_q8))) |msg| return msg;
        const batch = self.qwen4_max_batch orelse qwen4_server.default_batch;
        if (self.glimmer_kv_pool_tokens) |pool| {
            if (!glimmer_config.validPool(pool, self.tokenCaps(.glimmer_q8).max_total, self.glimmer_max_batch orelse 1))
                return "--glimmer-kv-pool-tokens must be a multiple of 2048 covering one context through all configured slots";
        }
        if (self.glimmer_share_prefix and (self.glimmer_max_batch orelse 1) < 2) return "--glimmer-share-prefix needs --glimmer-max-batch 2 or higher";
        if (self.glimmer_cache_retries or self.glimmer_share_prefix or self.glimmer_pack_decisions) {
            const cap = self.tokenCaps(.glimmer_q8).max_total;
            if (cap <= glimmer_config.chunk or (self.prefix_cache_tokens orelse cap) < glimmer_config.chunk)
                return "Glimmer cache options need a context above 2048 tokens and at least 2048 prefix cache tokens";
        }
        if (self.glimmer_pack_decisions and self.glimmer_decode == .mlx) return "--glimmer-pack-decisions requires native nax decode";
        if (self.glimmer_tiled and self.glimmer_decode == .mlx) return "--glimmer-tiled requires native nax decode";
        if (self.glimmer_combined_draft) {
            if ((self.glimmer_max_batch orelse 1) < 2) return "--glimmer-combined-draft needs --glimmer-max-batch 2 or higher";
            if (self.no_dflash or self.glimmer_decode == .mlx) return "--glimmer-combined-draft needs DFlash2 and native nax decode";
        }
        if (self.glimmer_speech) |locale| {
            const audio = @import("api/audio.zig");
            switch (self.glimmer_speech_engine orelse .tinyasr) {
                .apple => if (!audio.validLocale(locale)) return "Apple requires an installed locale, e.g. --glimmer-speech en-US",
                .tinyasr => if (!std.mem.eql(u8, locale, "auto") and audio.tinyLanguage(locale) == null)
                    return "TinyASR supports English and Chinese. Use --glimmer-speech-engine apple for other installed locales",
            }
        } else if (self.glimmer_speech_engine != null) return "--glimmer-speech-engine requires --glimmer-speech";
        if (self.glimmer_reject_dir) |path| if (path.len == 0) return "--glimmer-reject-dir requires a directory path";
        if (self.glimmer_max_batch) |n| if (n == 0 or n > glimmer_config.max_streams) return "--glimmer-max-batch must be between 1 and 8";
        if (self.qwen35PrefixTokens() == 0) return "--prefix-cache-tokens must be positive (use 1 to disable Qwen4 caching)";
        if (self.prefix_cache_disk_gib == 0) return "--prefix-cache-disk-gib must be positive";
        if (self.prefix_cache_disk_gib != null and self.prefix_cache_dir == null) return "--prefix-cache-disk-gib requires --prefix-cache-dir DIR";
        if (self.prefix_cache_dir != null and self.prefix_cache_dir.?.len == 0) return "--prefix-cache-dir needs a writable directory";
        if (self.prefill_chunk_tokens == 0 or self.prefill_chunk_tokens > model_mod.MAX_BATCHED_PREFILL_CHUNK_TOKENS) return "--prefill-chunk-tokens must be between 1 and 1600";
        if (self.prefill_chunk_group_size == 0 or self.prefill_chunk_group_size > model_mod.MAX_BATCHED_PREFILL_CHUNK_GROUP_SIZE) return "--prefill-chunk-group must be between 1 and 10";
        if (self.max_active_connections == 0) return "--max-active-connections must be positive";
        if (batch == 0 or batch > qwen4_server.max_batch) return "--qwen4-max-batch must be between 1 and 128";
        if (self.max_thinking_tokens) |n| {
            if (n == 0 or n > qwen4_server.max_context_tokens) return "--max-thinking-tokens must be between 1 and 1048576";
        }
        _ = api_request.thinkingTransition(self.thinking_transition) catch return "--thinking-transition needs up to 512 bytes of text without '<' or NUL";
        if (self.tool_loop_threshold == 1) return "--tool-loop-threshold must be 0 (off) or at least 2";
        if ((self.keep_warm_seconds orelse 0) > 3600) return "--keep-warm must be between 0 and 3600 seconds";
        if (self.socket_timeout_seconds == 0 or self.socket_timeout_seconds > MAX_SOCKET_TIMEOUT_SECONDS) return "--socket-timeout-s must be between 1 and 3600 seconds";
        return null;
    }

    pub fn validate(self: Options) !void {
        if (self.problem() != null) return error.InvalidServerOptions;
    }
};
const MAX_BODY = 1 << 20; // 1 MiB request-body ceiling
const MAX_PREWARM_PROMPT_BYTES = 1 << 20;
pub const MAX_SOCKET_TIMEOUT_SECONDS: u32 = 3600;
const health_get = "peregrine ok - GET /health, /v1/me, /v1/models, /v1/models/{id}, /v1/prefix/status, /v1/metrics, /v1/metrics/history";
const health_post = "; POST /v1/chat/completions, /v1/responses, /v1/responses/input_tokens, /v1/messages, /v1/messages/count_tokens, /v1/prefix/warmup\n";
const health_headers = api_error.cors_headers ++ [_]http.Header{
    .{ .name = "content-type", .value = "text/plain; charset=utf-8" },
    .{ .name = "vary", .value = "Accept" },
};

const PostRoute = union(enum) {
    chat: api_request.Endpoint,
    prefix_warmup,
};

fn postRouteForPath(path: []const u8) ?PostRoute {
    if (api_request.Endpoint.fromPath(path)) |ep| return .{ .chat = ep };
    if (std.mem.eql(u8, path, "/v1/prefix/warmup")) return .prefix_warmup;
    return null;
}

fn modelIdFromPath(path: []const u8) ?[]const u8 {
    const prefix = "/v1/models/";
    if (!std.mem.startsWith(u8, path, prefix)) return null;
    return path[prefix.len..];
}

const Context = struct {
    status: Status = undefined, // initialized after prewarm, before accepting clients
    io: Io,
    request_gpa: std.mem.Allocator,
    device: *metal.Device,
    queue: *metal.Queue,
    model: *DeviceModel,
    mtp: ?*mtp_mod.Drafter,
    tok: *const Tokenizer,
    max_total: usize, // prompt + completion ceiling (KV capacity)
    default_new: u32, // request default when JSON omits output-token fields
    max_new_cap: u32, // per-request completion ceiling
    prefill_chunk_tokens: usize,
    prefill_chunk_group_size: usize,
    prefix_cache: prefix_state_cache.Cache,
    connection_slots: Io.Semaphore,
    socket_timeout_seconds: u32,
    decode_lock: Io.Mutex = .init,
    metrics: metrics_mod.MetricsState,
    trace_prefill: bool,

    pub fn dashboardSnapshot(ctx: *Context) metrics_mod.Live {
        var live: metrics_mod.Live = .{
            .busy = true,
            .config = .{
                .max_cache_tokens = @intCast(ctx.prefix_cache.max_tokens),
                .prefill_chunk_tokens = @intCast(ctx.prefill_chunk_tokens),
                .prefill_chunk_group_size = @intCast(ctx.prefill_chunk_group_size),
            },
        };
        if (ctx.decode_lock.tryLock()) {
            defer ctx.decode_lock.unlock(ctx.io);
            live.busy = false;
            live.cache = prefixCacheSnapshot(ctx);
            live.stats = prefixCacheCumulativeStats(ctx);
        }
        return live;
    }
};

pub fn run(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, host: []const u8, port: u16, options: Options) !void {
    try options.validate();
    // Reject unsupported checkpoints before any weight upload.
    const kind = try config.detect(gpa, io, model_dir);
    const caps = options.tokenCaps(kind);
    const max_total = caps.max_total;
    if (Options.tokenProblem(caps)) |msg| {
        log.err("{s} (model context of {d} tokens)", .{ msg, max_total });
        return error.InvalidServerOptions;
    }
    const glimmer = kind == .glimmer_q4 or kind == .glimmer_q8;
    if (glimmer and (options.thinking_transition.len != 0 or options.tool_loop_threshold != 0 or options.loop_log != null)) {
        log.err("--thinking-transition, --tool-loop-threshold and --loop-log require Qwen4 or yev3", .{});
        return error.InvalidServerOptions;
    }
    if (kind != .qwen35_9b and options.mtp_dir != null) return error.IncompatibleDraftModel;
    if (options.mtp_dir) |path| {
        mtp_mod.verifyFingerprint(gpa, io, path) catch |err| {
            log.info("MTP config check failed ({s})", .{@errorName(err)});
            return error.IncompatibleMtp;
        };
    }
    if (options.glimmer_kv_pool_tokens != null and kind != .glimmer_q8) {
        log.err("--glimmer-kv-pool-tokens requires 8-bit Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (options.glimmer_share_prefix and kind != .glimmer_q8) {
        log.err("--glimmer-share-prefix requires 8-bit Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (options.glimmer_pack_decisions and kind != .glimmer_q8) {
        log.err("--glimmer-pack-decisions requires 8-bit Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (options.glimmer_cache_retries and kind != .glimmer_q8) {
        log.err("--glimmer-cache-retries requires 8-bit Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (options.glimmer_vision and kind != .glimmer_q8) {
        log.err("--glimmer-vision requires 8-bit Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (options.glimmer_tiled and kind != .glimmer_q8) {
        log.err("--glimmer-tiled requires 8-bit Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (options.glimmer_combined_draft and kind != .glimmer_q8) {
        log.err("--glimmer-combined-draft requires 8-bit Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (!glimmer and options.glimmer_decode != null) {
        log.err("--glimmer-decode requires Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (!glimmer and options.glimmer_speech != null) {
        log.err("--glimmer-speech requires Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (!glimmer and options.glimmer_reject_dir != null) {
        log.err("--glimmer-reject-dir requires Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (!glimmer and options.glimmer_max_batch != null) {
        log.err("--glimmer-max-batch requires Glimmer", .{});
        return error.InvalidServerOptions;
    }
    if (kind != .qwen4_35b_a3b and options.qwen4_max_batch != null) {
        log.err("--qwen4-max-batch requires Qwen4", .{});
        return error.InvalidServerOptions;
    }
    if (kind == .qwen35_9b and (options.max_thinking_tokens != null or options.thinking_transition.len != 0 or options.sample_thinking or options.drop_reasoning_history or options.tool_loop_threshold != 0 or options.base_seed != null)) {
        log.err("--max-thinking-tokens, --thinking-transition, --sample-thinking, --drop-reasoning-history, --tool-loop-threshold and --base-seed require Qwen4 or yev3", .{});
        return error.InvalidServerOptions;
    }
    if (kind == .qwen35_9b and options.loop_log != null) {
        log.err("--loop-log requires Qwen4 or yev3", .{});
        return error.InvalidServerOptions;
    }
    if (kind == .qwen35_9b and (options.keep_warm_seconds != null or !options.warm_on_type)) {
        log.err("--keep-warm and --no-warm-on-type require Qwen4", .{});
        return error.InvalidServerOptions;
    }
    if (kind == .qwen35_9b and max_total > model_mod.MAX_CONTEXT_TOKENS) {
        log.err("Qwen3.5 supports at most {d} total tokens", .{model_mod.MAX_CONTEXT_TOKENS});
        return error.InvalidServerOptions;
    }
    if (options.prefix_cache_dir != null and !glimmer and kind != .qwen4_35b_a3b) {
        log.err("--prefix-cache-dir requires Glimmer or Qwen4", .{});
        return error.InvalidServerOptions;
    }
    if (options.prefix_cache_dir != null and glimmer and (max_total <= glimmer_config.chunk or (options.prefix_cache_tokens orelse max_total) < glimmer_config.chunk)) {
        log.err("--prefix-cache-dir needs a Glimmer context above 2048 tokens and at least 2048 prefix cache tokens", .{});
        return error.InvalidServerOptions;
    }
    if (options.dflash_dir) |path| {
        if (kind == .qwen35_9b or options.mtp_dir != null) return error.IncompatibleDraftModel;
        if (!std.fs.path.isAbsolute(path)) return error.DraftRequiresAbsolutePath;
    }
    var listener = try Status.reserve(host, port);
    defer listener.deinit(io);
    log.info("loading {s}", .{model_dir});
    std.debug.print("Loading {s} weights…\n", .{if (glimmer) "Muse Glimmer" else if (kind == .qwen35_9b) "Qwen3.5" else "Qwen4"});
    var repo = try safetensors.Repository.open(gpa, io, model_dir);
    defer repo.deinit();
    if (glimmer) return @import("server/glimmer.zig").run(gpa, io, model_dir, &repo, &listener, .{
        .bits = if (kind == .glimmer_q4) .q4 else .q8,
        .batch_limit = options.glimmer_max_batch orelse 1,
        .tiled = options.glimmer_tiled,
        .vision = options.glimmer_vision,
        .cache_retries = options.glimmer_cache_retries,
        .pack_decisions = options.glimmer_pack_decisions,
        .combined_draft = options.glimmer_combined_draft,
        .share_prefix = options.glimmer_share_prefix,
        .kv_pool_tokens = options.glimmer_kv_pool_tokens,
        .reject_dir = options.glimmer_reject_dir,
        .speech_locale = options.glimmer_speech,
        .speech_engine = options.glimmer_speech_engine orelse .tinyasr,
        .decode = options.glimmer_decode orelse .auto,
        .webui = options.webui,
        .max_total_tokens = max_total,
        .default_new_tokens = caps.default_new,
        .max_new_tokens = caps.max_new_cap,
        .prefix_cache_tokens = options.prefix_cache_tokens orelse max_total,
        .prefix_cache_dir = options.prefix_cache_dir,
        .prefix_cache_disk_bytes = @as(u64, options.prefix_cache_disk_gib orelse 32) << 30,
        .max_active_connections = options.max_active_connections,
        .max_thinking_tokens = options.max_thinking_tokens,
        .drop_reasoning_history = options.drop_reasoning_history,
        .base_seed = options.base_seed,
        .socket_timeout_seconds = options.socket_timeout_seconds,
        .keep_warm_seconds = options.keep_warm_seconds orelse 15,
        .warm_on_type = options.warm_on_type,
        .no_dflash = options.no_dflash,
        .dflash_dir = options.dflash_dir,
    });
    if (kind == .qwen4_35b_a3b) return qwen4_server.run(gpa, io, model_dir, &repo, &listener, .{
        .webui = options.webui,
        .max_total_tokens = max_total,
        .default_new_tokens = caps.default_new,
        .max_new_tokens = caps.max_new_cap,
        .prefix_cache_tokens = options.prefix_cache_tokens,
        .prefix_cache_dir = options.prefix_cache_dir,
        .prefix_cache_disk_bytes = @as(u64, options.prefix_cache_disk_gib orelse 32) << 30,
        .max_active_connections = options.max_active_connections,
        .batch_limit = options.qwen4_max_batch,
        .max_thinking_tokens = options.max_thinking_tokens,
        .thinking_transition = options.thinking_transition,
        .sample_thinking = options.sample_thinking,
        .drop_reasoning_history = options.drop_reasoning_history,
        .tool_loop_threshold = options.tool_loop_threshold,
        .loop_log = options.loop_log,
        .base_seed = options.base_seed,
        .keep_warm_seconds = options.keep_warm_seconds orelse qwen4_server.default_keep_warm_seconds,
        .warm_on_type = options.warm_on_type,
        .no_dflash = options.no_dflash,
        .dflash_dir = options.dflash_dir,
        .socket_timeout_seconds = options.socket_timeout_seconds,
    });
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    const model = try gpa.create(DeviceModel);
    errdefer gpa.destroy(model);
    model.* = try DeviceModel.upload(&device, &queue, &repo);
    defer {
        model.deinit();
        gpa.destroy(model);
    }
    var mtp: ?*mtp_mod.Drafter = null;
    if (options.mtp_dir) |mtp_dir| {
        log.info("loading MTP sidecar {s}", .{mtp_dir});
        var mtp_repo = safetensors.Repository.open(gpa, io, mtp_dir) catch |err| {
            log.info("Cannot open MTP weights ({s})", .{@errorName(err)});
            return error.IncompatibleMtp;
        };
        defer mtp_repo.deinit();
        const drafter = try gpa.create(mtp_mod.Drafter);
        errdefer gpa.destroy(drafter);
        drafter.* = try mtp_mod.Drafter.upload(&device, &queue, model.library, &mtp_repo);
        mtp = drafter;
    }
    defer if (mtp) |drafter| {
        drafter.deinit();
        gpa.destroy(drafter);
    };
    var tok = try Tokenizer.load(gpa, io, model_dir);
    defer tok.deinit();

    var ctx: Context = .{
        .io = io,
        .request_gpa = std.heap.smp_allocator,
        .device = &device,
        .queue = &queue,
        .model = model,
        .mtp = mtp,
        .tok = &tok,
        .max_total = max_total,
        .default_new = caps.default_new,
        .max_new_cap = caps.max_new_cap,
        .prefill_chunk_tokens = options.prefill_chunk_tokens,
        .prefill_chunk_group_size = options.prefill_chunk_group_size,
        .prefix_cache = try prefix_state_cache.Cache.init(@min(options.qwen35PrefixTokens(), max_total), options.prefill_chunk_tokens),
        .connection_slots = .{ .permits = options.max_active_connections },
        .socket_timeout_seconds = options.socket_timeout_seconds,
        .metrics = metrics_mod.MetricsState.init(io),
        .trace_prefill = std.c.getenv("PEREGRINE_TRACE_PREFILL") != null,
    };
    defer ctx.prefix_cache.deinit(ctx.request_gpa);
    if (mtp != null) ctx.prefix_cache.enableHiddenTracking();

    var default_prefix_state_path: ?[]u8 = null;
    defer if (default_prefix_state_path) |p| ctx.request_gpa.free(p);
    const prefix_state_path: ?[]const u8 = if (!options.persist_prefix_state)
        null
    else if (options.prefix_state_file) |path|
        path
    else blk: {
        default_prefix_state_path = try prefix_persist.resolveDefaultPath(ctx.request_gpa);
        break :blk default_prefix_state_path;
    };
    const prefix_persist_state = if (prefix_state_path) |path|
        try prefix_persist.loadAtStartup(io, ctx.request_gpa, &device, &ctx.prefix_cache, path, model_dir, model.vocab)
    else
        null;

    var prewarm_computed_tokens: usize = 0;
    if (options.prewarm_prompt_file) |path| {
        prewarm_computed_tokens += try startupPrewarmFile(io, &ctx, path, .prompt);
    }
    if (options.prewarm_request_file) |path| {
        prewarm_computed_tokens += try startupPrewarmFile(io, &ctx, path, .request);
    }
    if (prefix_persist_state) |state| {
        prefix_persist.saveAfterPrewarm(io, &ctx.prefix_cache, state, prewarm_computed_tokens);
    }
    ctx.status = try Status.start(&listener, .{
        .webui = options.webui,
        .dashboard = options.webui,
        .model = api_response.served.id,
        .name = "Qwen3.5-9B (4-bit)",
        .max_total_tokens = max_total,
        .default_new_tokens = caps.default_new,
        .max_new_tokens = caps.max_new_cap,
        .batch_limit = 1,
        .max_active_connections = options.max_active_connections,
        .lookup = "GPU",
        .draft = if (mtp != null) "MTP" else "off",
        .prefix_cache_tokens = ctx.prefix_cache.max_tokens,
        .metal_bytes_at_start = device.memory.current,
        .metal_budget_bytes = device.recommendedWorkingSet(),
    });

    while (true) {
        const stream = listener.accept(io) catch |e| {
            std.log.warn("accept failed: {}", .{e});
            continue;
        };
        ctx.connection_slots.waitUncancelable(io);
        const thread = std.Thread.spawn(.{}, connectionWorker, .{ io, stream, &ctx }) catch |e| {
            std.log.warn("spawn connection worker failed: {}", .{e});
            ctx.connection_slots.post(io);
            var s = stream;
            s.close(io);
            continue;
        };
        thread.detach();
    }
}
fn connectionWorker(io: Io, stream: net.Stream, ctx: *Context) void {
    defer ctx.connection_slots.post(io);
    connection.serve(io, stream, .fromSeconds(ctx.socket_timeout_seconds), ctx, serveRequest) catch |e| errors.logConnectionError(e);
}

fn serveRequest(req: *http.Server.Request, ctx: *Context, _: std.posix.fd_t) !void {
    const t = req.head.target;
    const path = t[0 .. std.mem.indexOfScalar(u8, t, '?') orelse t.len];

    if (req.head.method == .OPTIONS) {
        try api_error.respondOptions(req);
        return;
    }

    if (req.head.method == .GET) {
        return serveGet(req, ctx, path);
    }

    if (std.mem.eql(u8, path, "/v1/me")) {
        try errors.respondMethodNotAllowed(ctx.request_gpa, req);
        return;
    }
    if (modelIdFromPath(path)) |id| {
        if (req.head.method == .DELETE) {
            if (!api_response.isServedModelId(id)) {
                try errors.respondModelNotFound(ctx.request_gpa, req);
                return;
            }
            try errors.respondUnsupportedOpenAIEndpoint(ctx.request_gpa, req);
            return;
        }
        try errors.respondMethodNotAllowed(ctx.request_gpa, req);
        return;
    }
    if (errors.isKnownUnsupportedOpenAIPath(path)) {
        try errors.respondUnsupportedOpenAIEndpoint(ctx.request_gpa, req);
        return;
    }
    if (req.head.method != .POST) {
        try errors.respondMethodNotAllowed(ctx.request_gpa, req);
        return;
    }

    const route = postRouteForPath(path) orelse {
        try errors.respondNotFound(ctx.request_gpa, req);
        return;
    };

    const body = try readLimitedBody(req, ctx, if (route == .chat) route.chat else .chat) orelse return;
    defer ctx.request_gpa.free(body);

    try servePost(req, ctx, route, body);
}

fn serveGet(req: *http.Server.Request, ctx: *Context, path: []const u8) !void {
    if (try ctx.status.serveGet(ctx.request_gpa, req, path)) return;
    if (try dashboard.serveGet(req, path, ctx.request_gpa, ctx)) return;
    if (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/health")) {
        const body = if (ctx.status.settings.dashboard) health_get ++ ", /dashboard" ++ health_post else health_get ++ health_post;
        try req.respond(body, .{ .keep_alive = true, .extra_headers = &health_headers });
    } else if (std.mem.eql(u8, path, "/v1/me")) {
        const body = try api_response.buildMeResponse(ctx.request_gpa);
        defer ctx.request_gpa.free(body);
        try req.respond(body, .{ .keep_alive = true, .extra_headers = &api_response.json_ct });
    } else if (std.mem.eql(u8, path, "/v1/models")) {
        const body = try api_response.buildModelListResponse(ctx.request_gpa, ctx.max_total);
        defer ctx.request_gpa.free(body);
        try req.respond(body, .{ .keep_alive = true, .extra_headers = &api_response.json_ct });
    } else if (modelIdFromPath(path)) |id| {
        const body = api_response.buildModelResponse(ctx.request_gpa, id, ctx.max_total) catch |e| switch (e) {
            error.ModelNotFound => return errors.respondModelNotFound(ctx.request_gpa, req),
            else => return e,
        };
        defer ctx.request_gpa.free(body);
        try req.respond(body, .{ .keep_alive = true, .extra_headers = &api_response.json_ct });
    } else if (std.mem.eql(u8, path, "/v1/prefix/status")) {
        try respondPrefixStatus(req, ctx);
    } else if (std.mem.eql(u8, path, "/v1/chat/completions")) {
        try errors.respondUnsupportedOpenAIEndpoint(ctx.request_gpa, req);
    } else if (postRouteForPath(path) != null) {
        try errors.respondMethodNotAllowed(ctx.request_gpa, req);
    } else if (errors.isKnownUnsupportedOpenAIPath(path)) {
        try errors.respondUnsupportedOpenAIEndpoint(ctx.request_gpa, req);
    } else {
        try errors.respondNotFound(ctx.request_gpa, req);
    }
}

fn readLimitedBody(req: *http.Server.Request, ctx: *Context, ep: api_request.Endpoint) !?[]u8 {
    if (req.head.content_length) |cl| if (cl > MAX_BODY) {
        try errors.respondRequestBodyTooLarge(ctx.request_gpa, req, ep);
        return null;
    };
    var body_buf: [64 * 1024]u8 = undefined;
    const body_reader = try req.readerExpectContinue(&body_buf);
    return body_reader.allocRemaining(ctx.request_gpa, .limited(MAX_BODY)) catch |e| switch (e) {
        error.StreamTooLong => {
            try errors.respondRequestBodyTooLarge(ctx.request_gpa, req, ep);
            return null;
        },
        else => return e,
    };
}

fn servePost(req: *http.Server.Request, ctx: *Context, route: PostRoute, body: []const u8) !void {
    switch (route) {
        .chat => |ep| try handleChat(req, ctx, body, ep),
        .prefix_warmup => try handlePrefixWarmup(req, ctx, body),
    }
}

fn tokenCaps(ctx: *const Context) errors.TokenCaps {
    return .{
        .default_new = ctx.default_new,
        .max_new_cap = ctx.max_new_cap,
        .max_total = ctx.max_total,
    };
}

fn handleChat(req: *http.Server.Request, ctx: *Context, body: []const u8, ep: api_request.Endpoint) !void {
    if (!ep.countOnly()) ctx.status.begin(false);
    defer if (!ep.countOnly()) ctx.status.end();
    const gpa = ctx.request_gpa;
    const params = api_request.parseGeneration(gpa, body, ctx.default_new, ctx.max_new_cap, .qwen35, ep) catch |e| {
        return errors.respondRequestError(gpa, req, tokenCaps(ctx), ep, e);
    };
    defer params.deinit(gpa);
    if (ep.countOnly()) return api_request.respondCount(gpa, req, ctx.tok, params);

    if (params.stream) {
        respondChatSseStreaming(req, ctx, &params) catch |e| switch (e) {
            error.WriteFailed, error.ConnectionResetByPeer => return e,
            else => return errors.respondGenError(gpa, req, tokenCaps(ctx), ep, e),
        };
        return;
    }

    var result = complete(ctx, &params) catch |e| {
        return errors.respondGenError(gpa, req, tokenCaps(ctx), ep, e);
    };
    const c = &result.reply;
    defer gpa.free(c.text);
    ctx.status.chatUsage(c.prompt_tokens, c.completion_tokens);
    const sent = if (ep == .chat)
        api_response.respondChatJson(gpa, req, c, !params.thinking_disabled, params.response_format_validation)
    else
        api_response.respondAgentJson(gpa, req, &params, c);
    // The response parser knows which calls were complete.
    result.metric.setReply(c.*);
    sent catch |e| {
        result.metric.finishError(metrics_mod.errorKind(e));
        if (e == error.InvalidToolCall) return errors.respondGenError(gpa, req, tokenCaps(ctx), ep, e);
        return e;
    };
    result.metric.finish();
}

fn handlePrefixWarmup(req: *http.Server.Request, ctx: *Context, body: []const u8) !void {
    const gpa = ctx.request_gpa;
    const prompt = api_request.parseWarmupPrompt(gpa, body) catch |e| {
        return errors.respondRequestError(gpa, req, tokenCaps(ctx), .chat, e);
    };
    defer gpa.free(prompt);

    const result = prewarmPromptCache(ctx, prompt) catch |e| {
        return errors.respondGenError(gpa, req, tokenCaps(ctx), .chat, e);
    };

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.print(
        gpa,
        "{{\"object\":\"prefix.warmup\",\"prompt_tokens\":{d},\"cached_tokens\":{d},\"reused_tokens\":{d},\"computed_tokens\":{d},\"cached_logits\":{}}}",
        .{ result.prompt_tokens, result.cached_tokens, result.reused_tokens, result.computed_tokens, result.cached_logits },
    );
    try req.respond(out.items, .{ .keep_alive = true, .extra_headers = &api_response.json_ct });
}

fn respondPrefixStatus(req: *http.Server.Request, ctx: *Context) !void {
    if (!ctx.decode_lock.tryLock()) {
        return respondPrefixStatusJson(req, ctx, busyPrefixStatus(ctx));
    }
    defer ctx.decode_lock.unlock(ctx.io);

    return respondPrefixStatusJson(req, ctx, prefixStatus(ctx));
}

const PrefixStatus = struct {
    busy: bool = false,
    cached_tokens: usize,
    max_cache_tokens: usize,
    resident_entries: usize,
    resident_tokens: usize,
    pinned_entries: usize,
    cached_logits: bool,
    hits: usize,
    misses: usize,
    hit_tokens: usize,
    evictions: usize,
    prefill_chunk_tokens: usize,
    prefill_chunk_group_size: usize,
};

fn busyPrefixStatus(ctx: *const Context) PrefixStatus {
    return .{
        .busy = true,
        .cached_tokens = 0,
        .max_cache_tokens = ctx.prefix_cache.max_tokens,
        .resident_entries = 0,
        .resident_tokens = 0,
        .pinned_entries = 0,
        .cached_logits = false,
        .hits = 0,
        .misses = 0,
        .hit_tokens = 0,
        .evictions = 0,
        .prefill_chunk_tokens = ctx.prefill_chunk_tokens,
        .prefill_chunk_group_size = ctx.prefill_chunk_group_size,
    };
}

fn prefixStatus(ctx: *const Context) PrefixStatus {
    return .{
        .busy = false,
        .cached_tokens = ctx.prefix_cache.activeTokenCount(),
        .max_cache_tokens = ctx.prefix_cache.max_tokens,
        .resident_entries = ctx.prefix_cache.entryCount(),
        .resident_tokens = ctx.prefix_cache.resident_tokens,
        .pinned_entries = ctx.prefix_cache.pinnedEntryCount(),
        .cached_logits = ctx.prefix_cache.activeCachedNextTokenValid(),
        .hits = ctx.prefix_cache.hits,
        .misses = ctx.prefix_cache.misses,
        .hit_tokens = ctx.prefix_cache.hit_tokens,
        .evictions = ctx.prefix_cache.evictions,
        .prefill_chunk_tokens = ctx.prefill_chunk_tokens,
        .prefill_chunk_group_size = ctx.prefill_chunk_group_size,
    };
}

fn respondPrefixStatusJson(req: *http.Server.Request, ctx: *Context, status: PrefixStatus) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(ctx.request_gpa);
    if (status.busy) {
        try out.print(
            ctx.request_gpa,
            "{{\"object\":\"prefix.status\",\"busy\":true,\"cached_tokens\":null,\"max_cache_tokens\":{d},\"resident_entries\":null,\"resident_tokens\":null,\"pinned_entries\":null,\"cached_logits\":null,\"hits\":null,\"misses\":null,\"hit_tokens\":null,\"evictions\":null,\"prefill_chunk_tokens\":{d},\"prefill_chunk_group_size\":{d}}}",
            .{ status.max_cache_tokens, status.prefill_chunk_tokens, status.prefill_chunk_group_size },
        );
    } else {
        try out.print(
            ctx.request_gpa,
            "{{\"object\":\"prefix.status\",\"busy\":false,\"cached_tokens\":{d},\"max_cache_tokens\":{d},\"resident_entries\":{d},\"resident_tokens\":{d},\"pinned_entries\":{d},\"cached_logits\":{},\"hits\":{d},\"misses\":{d},\"hit_tokens\":{d},\"evictions\":{d},\"prefill_chunk_tokens\":{d},\"prefill_chunk_group_size\":{d}}}",
            .{ status.cached_tokens, status.max_cache_tokens, status.resident_entries, status.resident_tokens, status.pinned_entries, status.cached_logits, status.hits, status.misses, status.hit_tokens, status.evictions, status.prefill_chunk_tokens, status.prefill_chunk_group_size },
        );
    }
    try req.respond(out.items, .{ .keep_alive = true, .extra_headers = &api_response.json_ct });
}

/// Snapshot of live prefix-cache occupancy. Caller must hold the decode lock.
fn prefixCacheSnapshot(ctx: *const Context) metrics_mod.CacheSnapshot {
    const cs = ctx.prefix_cache.stats();
    return .{
        .cached_tokens = @intCast(ctx.prefix_cache.activeTokenCount()),
        .max_cache_tokens = @intCast(cs.max_tokens),
        .resident_entries = @intCast(cs.entry_count),
        .reserved_tokens = @intCast(cs.reserved_tokens),
        .resident_tokens = @intCast(ctx.prefix_cache.resident_tokens),
        .pinned_entries = @intCast(ctx.prefix_cache.pinnedEntryCount()),
        .cached_logits = ctx.prefix_cache.activeCachedNextTokenValid(),
        .evictions_total = cs.evictions,
    };
}

/// Cumulative cache counters for the metrics snapshot. Caller must hold the
/// decode lock (the underlying counters are read safely under it).
fn prefixCacheCumulativeStats(ctx: *const Context) metrics_mod.CumulativeCacheStats {
    const cs = ctx.prefix_cache.stats();
    return .{
        .hits = @intCast(cs.hits),
        .misses = @intCast(cs.misses),
        .hit_tokens = @intCast(cs.hit_tokens),
        .computed_tokens = @intCast(cs.computed_tokens),
        .evictions = @intCast(cs.evictions),
        .prefill_chunk_tokens = @intCast(ctx.prefill_chunk_tokens),
        .prefill_chunk_group_size = @intCast(ctx.prefill_chunk_group_size),
    };
}

const StartupPrewarmProgress = struct {
    label: []const u8,
    last_reported: usize = 0,

    fn callback(self: *StartupPrewarmProgress) DeviceModel.GeneratedTokenCallback {
        return .{
            .context = self,
            .emit = emitNoop,
            .progress = progressOpaque,
        };
    }

    fn emitNoop(context: *anyopaque, tokens: []const u32) anyerror!void {
        _ = context;
        _ = tokens;
    }

    fn progressOpaque(context: *anyopaque, done: usize, total: usize) anyerror!void {
        const self: *StartupPrewarmProgress = @ptrCast(@alignCast(context));
        if (done != total and done < self.last_reported + prewarm_progress_token_interval) return;
        self.last_reported = done;
        log.info("prewarming {s} ({d}/{d} prompt tokens)", .{ self.label, done, total });
    }
};

const prewarm_progress_token_interval = 4096;

const StartupPrewarmFileKind = enum {
    prompt,
    request,
};

fn startupPrewarmFile(io: Io, ctx: *Context, path: []const u8, kind: StartupPrewarmFileKind) !usize {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, ctx.request_gpa, .limited(MAX_PREWARM_PROMPT_BYTES));
    defer ctx.request_gpa.free(bytes);
    const prompt = switch (kind) {
        .prompt => bytes,
        .request => try api_request.parseWarmupPromptWithDefaultMode(ctx.request_gpa, bytes, .before_last_user_content),
    };
    defer if (kind == .request) ctx.request_gpa.free(prompt);

    var progress: StartupPrewarmProgress = .{ .label = path };
    const result = try prewarmPromptCacheWithCallback(ctx, prompt, progress.callback());
    log.info(
        "prewarmed prefix cache from {s}{s} (prompt_tokens={d}, cached_tokens={d}, reused_tokens={d}, computed_tokens={d}, cached_logits={})",
        .{
            if (kind == .request) "request " else "",
            path,
            result.prompt_tokens,
            result.cached_tokens,
            result.reused_tokens,
            result.computed_tokens,
            result.cached_logits,
        },
    );
    return result.computed_tokens;
}

fn finishChatSseWithError(stream: *http.BodyWriter, metadata: *api_response.Stream, e: anyerror) !void {
    // A client may press Stop during generation or while end() flushes.
    // Do not retry a failed write or send a second response on that socket.
    if (e == error.WriteFailed or e == error.ConnectionResetByPeer) return e;
    try api_response.writeSseError(stream, metadata, e);
    try api_response.writeSseDone(stream, metadata);
    try stream.end();
}

fn respondChatSseStreaming(
    req: *http.Server.Request,
    ctx: *Context,
    params: *const api_request.ChatParams,
) !void {
    const gpa = ctx.request_gpa;
    const ids = try ctx.tok.encode(gpa, params.prompt);
    defer gpa.free(ids);
    if (ids.len == 0) return error.EmptyPrompt;
    const effective_max_new = try generation_limits.effectiveMaxNewTokens(ids.len, params.max_new_tokens, ctx.max_total);

    const gen = try gpa.alloc(u32, effective_max_new);
    defer gpa.free(gen);
    const stop_tokens = try params.encodeStops(gpa, ctx.tok);
    defer stop_sequences.freeTokenSequences(gpa, stop_tokens);

    var encoder = try api_response.Stream.init(gpa, params, ids.len);
    defer encoder.deinit(gpa);
    const metadata = &encoder;
    var body_buf: [16 * 1024]u8 = undefined;
    var stream = try req.respondStreaming(&body_buf, .{
        .respond_options = .{
            .keep_alive = false,
            .extra_headers = &api_response.sse_ct,
        },
    });
    api_response.writeSseRole(gpa, &stream, metadata) catch |e| return finishChatSseWithError(&stream, metadata, e);
    try api_response.flushSse(&stream);

    const expose_reasoning = !params.thinking_disabled;
    var sink: api_response.ChatTokenSink = .{
        .gpa = gpa,
        .destination = .{ .live = .{ .tok = ctx.tok, .stream = &stream, .metadata = metadata } },
        .stop_sequences = params.stop,
        .expose_reasoning = expose_reasoning,
        .tool_mode = params.tool_mode,
    };
    defer sink.deinit();
    var result = generateWithStaticPrefixCache(ctx, ids, params, gen, .{
        .context = &sink,
        .emit = api_response.ChatTokenSink.emitOpaque,
        .progress = api_response.ChatTokenSink.progressOpaque,
    }, stop_tokens) catch |e| return finishChatSseWithError(&stream, metadata, e);
    const n = result.n;
    if (ctx.trace_prefill) {
        log.info(
            "trace: chat stream generated tokens={d} emitted_len={d} pending_bytes={d} assistant_bytes={d}",
            .{ n, sink.emitted_len, sink.pending_bytes.items.len, sink.assistant_bytes.items.len },
        );
    }

    finishChatSse(
        gpa,
        ctx,
        &stream,
        metadata,
        &sink,
        gen[0..n],
        ids.len,
        effective_max_new,
        params,
        &result,
        stop_tokens,
    ) catch |e| {
        result.metric.finishError(metrics_mod.errorKind(e));
        return finishChatSseWithError(&stream, metadata, e);
    };
    result.metric.finish();
}

fn finishChatSse(
    gpa: std.mem.Allocator,
    ctx: *Context,
    stream: *http.BodyWriter,
    metadata: *api_response.Stream,
    sink: *api_response.ChatTokenSink,
    generated: []const u32,
    prompt_tokens: usize,
    effective_max_new: usize,
    params: *const api_request.ChatParams,
    result: *Generated,
    stop_tokens: []const []const u32,
) !void {
    const text = try ctx.tok.decode(gpa, generated);
    defer gpa.free(text);
    if (ctx.trace_prefill) {
        log.info("trace: chat stream decoded_text_len={d}", .{text.len});
    }
    const stopped = stop_sequences.apply(text, params.stop);
    const stopped_by_token_sequence = stop_sequences.generatedEndsWith(generated, stop_tokens);

    var c: Completion = .{
        .text = text,
        .prompt_tokens = prompt_tokens,
        .completion_tokens = generated.len,
        .cached_tokens = result.reused,
        .cache_write_tokens = result.written,
        .reasoning_tokens = if (!params.thinking_disabled) api_response.reasoningTokens(ctx.tok, generated, .qwen35) else 0,
        .stop_sequence = stopped.sequence,
        .hit_max = generated.len == effective_max_new and !stopped.stopped and !stopped_by_token_sequence,
    };
    try sink.flushFinal();
    if (ctx.trace_prefill) {
        log.info(
            "trace: chat stream flush final emitted_len={d} pending_bytes={d} assistant_bytes={d}",
            .{ sink.emitted_len, sink.pending_bytes.items.len, sink.assistant_bytes.items.len },
        );
    }
    c.tool_calls = sink.tool_call_count;
    if (params.endpoint == .chat) {
        var assistant = try api_response.parseAssistantOutputOrContent(gpa, stopped.text, !params.thinking_disabled);
        defer assistant.deinit(gpa);
        if (assistant.reasoning_content) |reasoning| {
            if (sink.reasoning_emitted_len < reasoning.len) {
                try api_response.writeSseReasoning(gpa, stream, metadata, reasoning[sink.reasoning_emitted_len..]);
            }
        }
        if (assistant.tool_call) |call| {
            if (!sink.emitted_tool_call) try api_response.writeSseToolCall(gpa, stream, metadata, call, 0);
            c.tool_calls = 1;
        } else if (!sink.stop_seen and sink.emitted_len < assistant.content.len) {
            try api_response.writeSseContent(gpa, stream, metadata, assistant.content[sink.emitted_len..]);
        }
    }
    result.metric.setReply(c);
    const reason = if (c.tool_calls != 0) "tool_calls" else api_response.finishReason(c);
    try api_response.writeSseFinish(gpa, stream, metadata, reason, c, params.stream_include_usage);
    ctx.status.chatUsage(c.prompt_tokens, c.completion_tokens);
    try api_response.writeSseDone(stream, metadata);
    try stream.end();
    if (ctx.trace_prefill) {
        log.info("trace: chat stream ended", .{});
    }
}

// The connection completes the record after parsing stops and calls.
const Generated = struct { n: usize, reused: usize = 0, written: usize = 0, metric: metrics_mod.Request };

fn generateWithStaticPrefixCache(
    ctx: *Context,
    prompt_ids: []const u32,
    params: *const api_request.ChatParams,
    out: []u32,
    callback: ?DeviceModel.GeneratedTokenCallback,
    stop_token_sequences: []const []const u32,
) !Generated {
    ctx.decode_lock.lockUncancelable(ctx.io);
    defer ctx.decode_lock.unlock(ctx.io);

    // Structured metrics are always collected (independent of trace_prefill)
    // so the dashboard has data even when the env var is not set.
    var mreq = ctx.metrics.beginRequest(@intCast(out.len));
    mreq.record.endpoint = params.endpoint;
    mreq.record.stream = params.stream;
    const request_start_ns = monotonicNowNs();
    errdefer |e| mreq.finishError(metrics_mod.errorKind(e));
    const prewarm = try prewarmStaticPromptTokenPrefixLocked(ctx, prompt_ids, params.cache_prefix_prompt, callback);
    const n = try generateWithPrefixCacheLocked(ctx, prompt_ids, out, callback, prewarm, stop_token_sequences, request_start_ns, &mreq);
    if (params.endpoint != .responses) return .{ .n = n, .metric = mreq };
    const reused = mreq.record.reuse_tokens;
    const stored = if (ctx.prefix_cache.findPrefix(prompt_ids)) |p| p.len else 0;
    return .{ .n = n, .reused = reused, .written = stored -| reused, .metric = mreq };
}

const PrefixReuse = struct {
    match: ?prefix_state_cache.Match,
    reuse_len: usize,
    direct_fill_empty_cache: bool,
};

const InitialNextToken = struct {
    prefix_match: ?prefix_state_cache.Match,
    token: u32,
};

fn generateWithPrefixCacheLocked(
    ctx: *Context,
    prompt_ids: []const u32,
    out: []u32,
    callback: ?DeviceModel.GeneratedTokenCallback,
    prewarm: StaticPrewarm,
    stop_token_sequences: []const []const u32,
    request_start_ns: u64,
    mreq: *metrics_mod.Request,
) !usize {
    if (prompt_ids.len == 0 or out.len == 0) return error.EmptyInput;
    _ = try generation_limits.effectiveMaxNewTokens(prompt_ids.len, @intCast(out.len), ctx.max_total);
    const requested = std.math.add(usize, prompt_ids.len, out.len) catch return error.SequenceTooLong;
    // decode_metrics is always populated so structured metrics can capture
    // first-emit/decode-step/acceptance data independent of trace_prefill.
    var decode_metrics = decode_loop.Metrics{ .request_start_ns = request_start_ns, .time_emits = ctx.trace_prefill };
    const metrics_ptr: ?*decode_loop.Metrics = &decode_metrics;

    const cache_store_limit = prewarm.limit;
    const prefix_reuse = try resolveReusablePrefix(ctx, prompt_ids, callback, cache_store_limit);
    const local_capacity = requested - prefix_reuse.reuse_len;
    // The model can use a checkpoint just computed during this request.
    // Only its previously resident part is a hit. A longer match, if
    // available, already existed before the static prefix was prepared.
    const reused_tokens = if (prefix_reuse.direct_fill_empty_cache)
        0
    else if (prewarm.limit == prefix_reuse.reuse_len)
        prefix_reuse.reuse_len - prewarm.computed
    else
        prefix_reuse.reuse_len;
    const computed_tokens = prompt_ids.len - reused_tokens;
    recordPrefixAccess(&ctx.prefix_cache, reused_tokens, computed_tokens);
    mreq.setPromptStats(
        @intCast(prompt_ids.len),
        @intCast(out.len),
        @intCast(reused_tokens),
        @intCast(computed_tokens),
    );
    if (ctx.trace_prefill) {
        const hit_ratio = if (prompt_ids.len > 0)
            @as(f64, @floatFromInt(reused_tokens)) / @as(f64, @floatFromInt(prompt_ids.len))
        else
            0;
        log.info(
            "trace: generate prompt_tokens={d} out_tokens={d} reuse_tokens={d} computed_tokens={d} prefix_hit_ratio={d:.3} local_capacity={d} direct_fill_empty_cache={}",
            .{ prompt_ids.len, out.len, reused_tokens, computed_tokens, hit_ratio, local_capacity, prefix_reuse.direct_fill_empty_cache },
        );
    }

    var work_state = try ModelState.initBf16FullCaches(ctx.device, local_capacity);
    defer work_state.deinit();
    var work_next_token = try ctx.device.createSharedBuffer(@sizeOf(u32));
    defer work_next_token.destroy();

    const effective_cache_store_limit = effectivePromptCacheStoreLimit(
        cache_store_limit,
        prefix_reuse.direct_fill_empty_cache,
        prefix_reuse.reuse_len,
        ctx.prefix_cache.entryCount(),
    );
    try copyReusablePrefixState(ctx, prefix_reuse, &work_state);
    if (!prefix_reuse.direct_fill_empty_cache) {
        try reportPrefillProgress(callback, prefix_reuse.reuse_len, prompt_ids.len);
    }

    // When MTP is loaded, capture the target's normalized prompt hidden states
    // during prefill so the drafter can be seeded without a full prompt replay.
    const prompt_len_u32 = std.math.cast(u32, prompt_ids.len) orelse return error.SequenceTooLong;
    var mtp_prompt_hidden: ?metal.Buffer = if (ctx.mtp != null)
        try ctx.device.createSharedBuffer(try hiddenRowsBytes(prompt_len_u32))
    else
        null;
    defer if (mtp_prompt_hidden) |*buf| buf.destroy();

    const initial_next_token = try initialNextTokenFromPrefix(
        ctx,
        prompt_ids,
        prefix_reuse.match,
        prefix_reuse.reuse_len,
        &work_state,
        work_next_token,
        callback,
        effective_cache_store_limit,
        false,
        mtp_prompt_hidden,
    );
    const prefill_done_ns = monotonicNowNs();
    const decode_prefix = ctx.prefix_cache.prefixState(initial_next_token.prefix_match);
    // Carry the drafter-seed measurement to the greedy fallback path so MTP
    // fallback records still report the drafter-prefill cost that contributed
    // to setup latency.
    var fallback_drafter_seed_ms: ?f64 = null;
    if (ctx.mtp) |drafter| mtp_decode: {
        var mtp_state = try mtp_mod.State.initBf16(ctx.device, requested);
        defer mtp_state.deinit();

        // Seed the drafter from the captured prompt hiddens. When prefill was
        // skipped because the full prompt was already cached with a valid next
        // token, copy the cached hidden rows into the prompt-hidden buffer
        // first; otherwise prefill already populated it.
        const drafter_seed_start_ns = monotonicNowNs();
        const mtp_ready = try seedMtpDrafter(
            ctx,
            drafter,
            prompt_ids,
            mtp_prompt_hidden.?,
            &mtp_state,
            initial_next_token.prefix_match,
            prefix_reuse.reuse_len,
        );
        const drafter_seed_ms: ?f64 = elapsedMs(drafter_seed_start_ns, monotonicNowNs());
        fallback_drafter_seed_ms = drafter_seed_ms;
        if (ctx.trace_prefill) {
            log.info("trace: mtp drafter seed ms={d:.3}", .{drafter_seed_ms.?});
        }
        if (!mtp_ready) break :mtp_decode;

        var verifier_state = try ModelState.initBf16FullCaches(ctx.device, local_capacity);
        defer verifier_state.deinit();
        try verifier_state.copyPrefixFrom(&work_state, prompt_ids.len - prefix_reuse.reuse_len);

        var draft_token = try ctx.device.createSharedBuffer(@sizeOf(u32));
        defer draft_token.destroy();
        var verify_token = try ctx.device.createSharedBuffer(@sizeOf(u32));
        defer verify_token.destroy();
        var bonus_token = try ctx.device.createSharedBuffer(@sizeOf(u32));
        defer bonus_token.destroy();
        var verifier_hidden = try ctx.device.createPrivateBuffer(try hiddenRowsBytes(2));
        defer verifier_hidden.destroy();
        var single_hidden = try ctx.device.createPrivateBuffer(try hiddenRowsBytes(1));
        defer single_hidden.destroy();

        if (metrics_ptr) |metrics| metrics.decode_start_ns = monotonicNowNs();
        const generated = try decode_loop.decodeSpeculativeFromPrefixCache(.{
            .device = ctx.device,
            .queue = ctx.queue,
            .model = ctx.model,
            .drafter = drafter,
            .eos_id = ctx.tok.eos_id,
            .prompt_len = prompt_ids.len,
            .prefix_len = prefix_reuse.reuse_len,
            .state = &work_state,
            .verifier_state = &verifier_state,
            .mtp_state = &mtp_state,
            .prefix = decode_prefix,
            .initial_next_token = initial_next_token.token,
            .initial_hidden_rows = mtp_prompt_hidden.?,
            .initial_hidden_row = @intCast(prompt_ids.len - 1),
            .next_token = work_next_token,
            .draft_token = draft_token,
            .verify_token = verify_token,
            .bonus_token = bonus_token,
            .verifier_hidden = verifier_hidden,
            .single_hidden = single_hidden,
            .out = out,
            .callback = callback,
            .stop_token_sequences = stop_token_sequences,
            .trace = ctx.trace_prefill,
            .metrics = metrics_ptr,
        });
        if (ctx.trace_prefill) logDecodeMetrics("mtp", &decode_metrics, prompt_ids.len, out.len, generated, prefill_done_ns, ctx.prefix_cache.stats());
        recordDecodeMetrics(ctx, mreq, .mtp, &decode_metrics, prefill_done_ns, generated, drafter_seed_ms);
        return generated;
    }
    if (metrics_ptr) |metrics| metrics.decode_start_ns = monotonicNowNs();
    const generated = try decode_loop.decodeFromPrefixCache(.{
        .device = ctx.device,
        .queue = ctx.queue,
        .model = ctx.model,
        .eos_id = ctx.tok.eos_id,
        .prompt_len = prompt_ids.len,
        .prefix_len = prefix_reuse.reuse_len,
        .state = &work_state,
        .prefix = decode_prefix,
        .initial_next_token = initial_next_token.token,
        .next_token = work_next_token,
        .out = out,
        .callback = callback,
        .stop_token_sequences = stop_token_sequences,
        .trace = ctx.trace_prefill,
        .metrics = metrics_ptr,
    });
    if (ctx.trace_prefill) logDecodeMetrics("greedy", &decode_metrics, prompt_ids.len, out.len, generated, prefill_done_ns, ctx.prefix_cache.stats());
    recordDecodeMetrics(ctx, mreq, .greedy, &decode_metrics, prefill_done_ns, generated, fallback_drafter_seed_ms);
    return generated;
}

/// Decode metric values computed from `decode_loop.Metrics`. Shared between
/// trace logging and structured metrics recording so both paths use the same
/// formulas.
const DecodeMetricValues = struct {
    prefill_ms: f64,
    setup_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    tok_s: f64,
    itl_ms: f64,
    emit_tok_s: f64,
    decode_steps: u32,
    tokens_per_step: f64,
    accepted: u32,
    attempted: u32,
    acceptance: f64,
};

fn computeDecodeMetricValues(
    metrics: *const decode_loop.Metrics,
    generated_tokens: usize,
    prefill_done_ns: u64,
) DecodeMetricValues {
    const end_ns = monotonicNowNs();
    const prefill_ms = elapsedMs(metrics.request_start_ns, prefill_done_ns);
    const setup_ms = elapsedMs(prefill_done_ns, metrics.decode_start_ns);
    const decode_ms = elapsedMs(metrics.decode_start_ns, end_ns);
    const ttft_ms = if (metrics.first_emit_ns) |first| elapsedMs(metrics.request_start_ns, first) else 0;
    const emit_span_ms = if (metrics.first_emit_ns) |first| if (metrics.last_emit_ns) |last| elapsedMs(first, last) else 0 else 0;
    const itl_ms = if (generated_tokens > 1) emit_span_ms / @as(f64, @floatFromInt(generated_tokens - 1)) else 0;
    const tok_s = if (decode_ms > 0) @as(f64, @floatFromInt(generated_tokens)) * 1000.0 / decode_ms else 0;
    const emit_tok_s = if (emit_span_ms > 0 and generated_tokens > 1) @as(f64, @floatFromInt(generated_tokens - 1)) * 1000.0 / emit_span_ms else 0;
    const tokens_per_step = if (metrics.decode_steps > 0) @as(f64, @floatFromInt(generated_tokens)) / @as(f64, @floatFromInt(metrics.decode_steps)) else @as(f64, @floatFromInt(generated_tokens));
    const acceptance = if (metrics.attempted > 0) @as(f64, @floatFromInt(metrics.accepted)) / @as(f64, @floatFromInt(metrics.attempted)) else 0;
    return .{
        .prefill_ms = prefill_ms,
        .setup_ms = setup_ms,
        .ttft_ms = ttft_ms,
        .decode_ms = decode_ms,
        .tok_s = tok_s,
        .itl_ms = itl_ms,
        .emit_tok_s = emit_tok_s,
        .decode_steps = @intCast(metrics.decode_steps),
        .tokens_per_step = tokens_per_step,
        .accepted = @intCast(metrics.accepted),
        .attempted = @intCast(metrics.attempted),
        .acceptance = acceptance,
    };
}

/// Capture decode timings and cache occupancy while the decode lock is held.
fn recordDecodeMetrics(
    ctx: *Context,
    mreq: *metrics_mod.Request,
    mode: metrics_mod.DecodeMode,
    decode_metrics: *const decode_loop.Metrics,
    prefill_done_ns: u64,
    generated: usize,
    drafter_seed_ms: ?f64,
) void {
    const v = computeDecodeMetricValues(decode_metrics, generated, prefill_done_ns);
    mreq.setMode(mode);
    mreq.setDecodeMetrics(
        v.prefill_ms,
        v.setup_ms,
        v.ttft_ms,
        v.decode_ms,
        v.tok_s,
        v.itl_ms,
        v.emit_tok_s,
        v.decode_steps,
        v.tokens_per_step,
        v.accepted,
        v.attempted,
        v.acceptance,
        drafter_seed_ms,
        @intCast(generated),
    );
    // Snapshot cache occupancy while the decode lock is still held.
    const cs = ctx.prefix_cache.stats();
    mreq.setCacheSnapshot(.{
        .cached_tokens = @intCast(ctx.prefix_cache.activeTokenCount()),
        .max_cache_tokens = @intCast(cs.max_tokens),
        .resident_entries = @intCast(cs.entry_count),
        .reserved_tokens = @intCast(cs.reserved_tokens),
        .resident_tokens = @intCast(ctx.prefix_cache.resident_tokens),
        .pinned_entries = @intCast(ctx.prefix_cache.pinnedEntryCount()),
        .cached_logits = ctx.prefix_cache.activeCachedNextTokenValid(),
        .evictions_total = cs.evictions,
    });
}

fn logDecodeMetrics(
    mode: []const u8,
    metrics: *const decode_loop.Metrics,
    prompt_tokens: usize,
    max_new_tokens: usize,
    generated_tokens: usize,
    prefill_done_ns: u64,
    cache_stats: ?prefix_state_cache.Cache.Stats,
) void {
    const end_ns = monotonicNowNs();
    const prefill_ms = elapsedMs(metrics.request_start_ns, prefill_done_ns);
    const setup_ms = elapsedMs(prefill_done_ns, metrics.decode_start_ns);
    const decode_ms = elapsedMs(metrics.decode_start_ns, end_ns);
    const ttft_ms = if (metrics.first_emit_ns) |first| elapsedMs(metrics.request_start_ns, first) else 0;
    const emit_span_ms = if (metrics.first_emit_ns) |first| if (metrics.last_emit_ns) |last| elapsedMs(first, last) else 0 else 0;
    const itl_ms = if (generated_tokens > 1) emit_span_ms / @as(f64, @floatFromInt(generated_tokens - 1)) else 0;
    const tok_s = if (decode_ms > 0) @as(f64, @floatFromInt(generated_tokens)) * 1000.0 / decode_ms else 0;
    const emit_tok_s = if (emit_span_ms > 0 and generated_tokens > 1) @as(f64, @floatFromInt(generated_tokens - 1)) * 1000.0 / emit_span_ms else 0;
    const tokens_per_step = if (metrics.decode_steps > 0) @as(f64, @floatFromInt(generated_tokens)) / @as(f64, @floatFromInt(metrics.decode_steps)) else @as(f64, @floatFromInt(generated_tokens));
    const acceptance = if (metrics.attempted > 0) @as(f64, @floatFromInt(metrics.accepted)) / @as(f64, @floatFromInt(metrics.attempted)) else 0;
    // Cumulative prefix-cache token hit ratio: what fraction of all prompt
    // tokens (this process) were served from the cache vs computed fresh.
    const cache_hit_ratio = if (cache_stats) |cs| blk: {
        const served = cs.hit_tokens + cs.computed_tokens;
        break :blk if (served > 0) @as(f64, @floatFromInt(cs.hit_tokens)) / @as(f64, @floatFromInt(served)) else 0;
    } else 0;
    log.info(
        "trace: decode metrics mode={s} prompt_tokens={d} max_new_tokens={d} generated_tokens={d} prefill_ms={d:.3} setup_ms={d:.3} ttft_ms={d:.3} decode_ms={d:.3} tok_s={d:.3} itl_ms={d:.3} emit_tok_s={d:.3} decode_steps={d} tokens_per_step={d:.3} accepted={d} attempted={d} acceptance={d:.3}",
        .{
            mode,
            prompt_tokens,
            max_new_tokens,
            generated_tokens,
            prefill_ms,
            setup_ms,
            ttft_ms,
            decode_ms,
            tok_s,
            itl_ms,
            emit_tok_s,
            metrics.decode_steps,
            tokens_per_step,
            metrics.accepted,
            metrics.attempted,
            acceptance,
        },
    );
    if (cache_stats) |cs| {
        log.info(
            "trace: prefix cache stats hits={d} misses={d} hit_tokens={d} computed_tokens={d} token_hit_ratio={d:.3} entries={d} reserved_tokens={d}/{d} evictions={d}",
            .{ cs.hits, cs.misses, cs.hit_tokens, cs.computed_tokens, cache_hit_ratio, cs.entry_count, cs.reserved_tokens, cs.max_tokens, cs.evictions },
        );
    }
}

fn elapsedMs(start_ns: u64, end_ns: u64) f64 {
    if (start_ns == 0 or end_ns <= start_ns) return 0;
    return msFromNs(end_ns - start_ns);
}

/// Seed the MTP drafter's state from the target's normalized prompt hidden
/// states so decode can start without a full prompt replay through the target.
///
/// `prompt_hidden` already holds the target's normalized hidden rows for the
/// full prompt when prefill ran. When prefill was skipped because the entire
/// prompt was cached with a valid next token (the `initialNextTokenFromPrefix`
/// early return), the cached entry's hidden buffer is copied into
/// `prompt_hidden` first; if the cache has no hidden buffer (e.g. a v1 prefix
/// state file loaded without hiddens), MTP is disabled for this request.
///
/// The drafter pairs `normed_hidden[t]` with `embedding[t+1]` to predict
/// `token[t+1]`, so it consumes `prompt_ids[1..]` and the first `len-1`
/// hidden rows. Returns false when the drafter could not be seeded.
fn seedMtpDrafter(
    ctx: *Context,
    drafter: *mtp_mod.Drafter,
    prompt_ids: []const u32,
    prompt_hidden: metal.Buffer,
    mtp_state: *mtp_mod.State,
    prefix_match: ?prefix_state_cache.Match,
    reuse_len: usize,
) !bool {
    // The prompt-hidden buffer is populated by prefill for the suffix past the
    // reused prefix. When a prefix is reused, rows 0..reuse_len were not
    // recomputed (they came from the cache), so copy them from the cached
    // entry's hidden buffer. When the entire prompt was cached (prefill
    // skipped), all rows come from the cache.
    //
    // A cached entry may have an allocated-but-zero hidden buffer (a v3 file
    // written by a non-MTP run, or a prefix cached before MTP captured rows).
    // Gate on `entryHiddenValid` rather than nullness so all-zero hiddens don't
    // silently produce ~0% acceptance; fall back to greedy decode instead.
    if (reuse_len != 0) {
        if (prefix_match) |match| {
            if (ctx.prefix_cache.entryHiddenValid(match)) {
                if (ctx.prefix_cache.entryHidden(match)) |cached_hidden| {
                    const prefix_bytes = try hiddenRowsBytes(@intCast(reuse_len));
                    if (cached_hidden.length < prefix_bytes) {
                        log.warn("MTP decode disabled: cached hidden buffer too small", .{});
                        return false;
                    }
                    @memcpy(prompt_hidden.slice(u8)[0..prefix_bytes], cached_hidden.slice(u8)[0..prefix_bytes]);
                } else {
                    log.warn("MTP decode disabled for request: hidden_valid but no hidden buffer", .{});
                    return false;
                }
            } else {
                log.warn("MTP decode disabled for request: cached prefix has no real hidden states; rerun with --mtp after re-prewarming", .{});
                return false;
            }
        } else {
            log.warn("MTP decode disabled for request: reuse_len={d} with no cache match", .{reuse_len});
            return false;
        }
    }

    // Run the drafter prefill over prompt_ids[1..] using the target hiddens.
    // This is cheap (one drafter layer, no target forward) and populates the
    // drafter KV for the prompt so decode can advance from the prompt tail.
    if (prompt_ids.len < 2) return true;
    const drafter_tokens = prompt_ids[1..];
    var pos: usize = 0;
    const mtp_prompt_tokens = drafter_tokens.len;
    while (pos < mtp_prompt_tokens) {
        const chunk_end = @min(mtp_prompt_tokens, pos + ctx.prefill_chunk_tokens);
        const chunk = drafter_tokens[pos..chunk_end];
        if (chunk.len == 0) break;
        const chunk_len_u32 = std.math.cast(u32, chunk.len) orelse return error.SequenceTooLong;
        const pos_u32 = std.math.cast(u32, pos) orelse return error.SequenceTooLong;

        if (ctx.trace_prefill) {
            log.info(
                "trace: mtp drafter prefill chunk pos={d}..{d}/{d}",
                .{ pos, chunk_end, mtp_prompt_tokens },
            );
        }
        // The drafter consumes target_hidden[t] for token[t+1], so feed the
        // hidden rows aligned with `prompt_ids[pos]` (i.e. prompt_hidden at
        // row pos) and the drafter tokens `prompt_ids[pos+1..]`.
        const chunk_hidden_bytes = try hiddenRowsBytes(chunk_len_u32);
        const src_off = try hiddenRowsBytes(pos_u32);
        if (prompt_hidden.length < src_off + chunk_hidden_bytes) return error.InputBufferTooSmall;
        var chunk_hidden = try ctx.device.createPrivateBuffer(chunk_hidden_bytes);
        defer chunk_hidden.destroy();
        try ctx.queue.copyBuffer(prompt_hidden, src_off, chunk_hidden, 0, chunk_hidden_bytes);
        try drafter.forwardPrefill(
            ctx.device,
            ctx.queue,
            ctx.model,
            chunk,
            chunk_hidden,
            mtp_state,
            pos_u32,
            pos_u32,
        );
        pos = chunk_end;
    }
    return true;
}

fn resolveReusablePrefix(
    ctx: *Context,
    prompt_ids: []const u32,
    callback: ?DeviceModel.GeneratedTokenCallback,
    cache_store_limit: ?usize,
) !PrefixReuse {
    const cache = &ctx.prefix_cache;
    var prefix_match = cache.findPrefix(prompt_ids);
    if (prefix_match) |match| {
        if (match.len == prompt_ids.len and !cache.cachedNextTokenValid(match)) {
            cache.removeEntry(ctx.request_gpa, match.index);
            prefix_match = cache.findPrefix(prompt_ids);
        }
    }
    const reuse_len = if (prefix_match) |match| match.len else 0;
    const direct_fill_empty_cache = shouldDirectFillEmptyPromptCache(
        cache_store_limit,
        cache.entryCount(),
        reuse_len,
        prompt_ids.len,
        cache.max_tokens,
    );
    if (direct_fill_empty_cache) {
        try reportPrefillProgress(callback, 0, prompt_ids.len);
        prefix_match = try prefillStaticPrefixCacheDirect(ctx, prompt_ids, callback, false);
        return .{
            .match = prefix_match,
            .reuse_len = prompt_ids.len,
            .direct_fill_empty_cache = true,
        };
    }
    return .{
        .match = prefix_match,
        .reuse_len = reuse_len,
        .direct_fill_empty_cache = false,
    };
}

fn effectivePromptCacheStoreLimit(
    cache_store_limit: ?usize,
    direct_fill_empty_cache: bool,
    reuse_len: usize,
    cached_entry_count: usize,
) ?usize {
    const preserve_unmatched_cache = !direct_fill_empty_cache and
        reuse_len == 0 and
        shouldPreserveUnmatchedCache(cache_store_limit, cached_entry_count);
    return if (preserve_unmatched_cache) 0 else cache_store_limit;
}

fn recordPrefixAccess(cache: *prefix_state_cache.Cache, reused: usize, computed: usize) void {
    if (reused == 0) cache.recordMiss() else cache.recordHit(reused);
    cache.recordComputedTokens(computed);
}

fn copyReusablePrefixState(ctx: *Context, prefix_reuse: PrefixReuse, work_state: *ModelState) !void {
    const cache = &ctx.prefix_cache;
    const match = prefix_reuse.match orelse return;
    try work_state.copyLinearStateFrom(cache.entryState(match));
    if (!prefix_reuse.direct_fill_empty_cache) cache.touch(match);
}

fn initialNextTokenFromPrefix(
    ctx: *Context,
    prompt_ids: []const u32,
    prefix_match: ?prefix_state_cache.Match,
    reuse_len: usize,
    work_state: *ModelState,
    work_next_token: metal.Buffer,
    callback: ?DeviceModel.GeneratedTokenCallback,
    cache_store_limit: ?usize,
    pinned: bool,
    full_prompt_hidden: ?metal.Buffer,
) !InitialNextToken {
    const cache = &ctx.prefix_cache;
    if (prefix_match) |match| {
        if (reuse_len == prompt_ids.len and cache.cachedNextTokenValid(match)) {
            return .{ .prefix_match = match, .token = cache.cachedNextToken(match) };
        }
    }
    const decode_prefix_match = try prefillPromptWithPrefixCache(ctx, prompt_ids, prefix_match, work_state, work_next_token, callback, cache_store_limit, pinned, full_prompt_hidden);
    return .{ .prefix_match = decode_prefix_match, .token = work_next_token.slice(u32)[0] };
}

fn reportPrefillProgress(callback: ?DeviceModel.GeneratedTokenCallback, completed: usize, total: usize) !void {
    if (callback) |cb| {
        if (cb.progress) |progress| try progress(cb.context, completed, total);
    }
}

const StaticPrewarm = struct {
    limit: ?usize = null,
    computed: usize = 0,
};

fn prewarmStaticPromptTokenPrefixLocked(
    ctx: *Context,
    prompt_ids: []const u32,
    static_prefix_prompt: ?[]const u8,
    callback: ?DeviceModel.GeneratedTokenCallback,
) !StaticPrewarm {
    const prefix_prompt = static_prefix_prompt orelse return .{};
    const gpa = ctx.request_gpa;
    const static_ids = try ctx.tok.encode(gpa, prefix_prompt);
    defer gpa.free(static_ids);
    const prefix_len = prefix_matching.boundedStaticReuseLen(static_ids, prompt_ids, ctx.prefix_cache.max_tokens, ctx.max_total);
    if (prefix_len == 0) return .{};
    if (ctx.prefix_cache.containsPromptPrefix(prompt_ids, prefix_len)) return .{ .limit = prefix_len };
    const warm = prewarmPromptCacheLockedWithCallback(ctx, prompt_ids[0..prefix_len], prompt_ids.len, callback, false) catch |err| switch (err) {
        error.SequenceTooLong => {
            log.warn("static prefix cache is full; continuing request without static-prefix prewarm", .{});
            return .{};
        },
        else => return err,
    };
    return .{ .limit = prefix_len, .computed = warm.computed_tokens };
}

fn shouldPreserveUnmatchedCache(cache_store_limit: ?usize, cached_entry_count: usize) bool {
    return cache_store_limit == null and cached_entry_count != 0;
}

const hiddenRowsBytes = model_mod.dims.hiddenRowsBytes;

fn shouldDirectFillEmptyPromptCache(
    cache_store_limit: ?usize,
    cached_entry_count: usize,
    reuse_len: usize,
    prompt_len: usize,
    max_cache_tokens: usize,
) bool {
    return cache_store_limit == null and
        cached_entry_count == 0 and
        reuse_len == 0 and
        prompt_len != 0 and
        prompt_len <= max_cache_tokens;
}

fn prefillPromptWithPrefixCache(
    ctx: *Context,
    prompt_ids: []const u32,
    prefix_match: ?prefix_state_cache.Match,
    work_state: *ModelState,
    work_next_token: metal.Buffer,
    callback: ?DeviceModel.GeneratedTokenCallback,
    cache_store_limit: ?usize,
    pinned: bool,
    full_prompt_hidden: ?metal.Buffer,
) !?prefix_state_cache.Match {
    const cache = &ctx.prefix_cache;
    const prefix_len = if (prefix_match) |match| match.len else 0;
    const max_cache_target = @min(prompt_ids.len, cache.max_tokens);
    const cache_target = if (cache_store_limit) |limit|
        @max(prefix_len, @min(max_cache_target, limit))
    else
        max_cache_target;
    var decode_prefix_match = prefix_match;
    var prefix = cache.prefixState(decode_prefix_match);
    var pos = prefix_len;

    // When MTP hidden tracking is on, capture the target's normalized hidden
    // states so the drafter can be seeded from the cache instead of replaying
    // the full prompt. `full_prompt_hidden` covers the whole prompt; the
    // cacheable-prefix segment captures into it and a copy is stored in the
    // cache entry, the suffix segment captures the remainder for the drafter.
    const capture_hidden = full_prompt_hidden != null;

    if (pos < cache_target and prefixShouldStore(cache, prompt_ids[0..cache_target], prefix_match)) {
        try prefillPromptSegment(ctx, prompt_ids, work_state, prefix, work_next_token, prefix_len, pos, cache_target, callback, if (capture_hidden) full_prompt_hidden else null, pos);
        pos = cache_target;
        const stored = try storePromptPrefixCache(ctx, prompt_ids[0..cache_target], prefix_match, work_state, full_prompt_hidden, prefix_len, work_next_token, pinned);
        if (prefix_len != 0) {
            decode_prefix_match = .{ .index = stored.index, .len = prefix_len };
            prefix = cache.prefixState(decode_prefix_match);
        }
    }

    if (pos < prompt_ids.len) {
        try prefillPromptSegment(ctx, prompt_ids, work_state, prefix, work_next_token, prefix_len, pos, prompt_ids.len, callback, if (capture_hidden) full_prompt_hidden else null, pos);
    }
    return decode_prefix_match;
}

fn prefillPromptSegment(
    ctx: *Context,
    prompt_ids: []const u32,
    work_state: *ModelState,
    prefix: ?model_mod.DeviceModel.PrefixState,
    work_next_token: metal.Buffer,
    prefix_len: usize,
    start_pos: usize,
    end_pos: usize,
    callback: ?DeviceModel.GeneratedTokenCallback,
    hidden_output: ?metal.Buffer,
    hidden_output_base_rows: usize,
) !void {
    try prefill_mod.prefillSegment(ctx.model, ctx.device, ctx.queue, prompt_ids, work_state, prefix, work_next_token, .{
        .prefix_len = prefix_len,
        .start_pos = start_pos,
        .end_pos = end_pos,
        .chunk_tokens = ctx.prefill_chunk_tokens,
        .chunk_group_size = ctx.prefill_chunk_group_size,
        .trace = ctx.trace_prefill,
        .callback = callback,
        .hidden_output = hidden_output,
        .hidden_output_base_rows = hidden_output_base_rows,
    });
}

fn prefixShouldStore(cache: *const prefix_state_cache.Cache, desired_prefix: []const u32, prefix_match: ?prefix_state_cache.Match) bool {
    if (desired_prefix.len == 0) return false;
    const matched_len = if (prefix_match) |match| match.len else 0;
    if (prefix_match) |match| {
        const entry = &cache.entries.items[match.index];
        return entry.tokens.items.len != desired_prefix.len or matched_len < desired_prefix.len;
    }
    return true;
}

fn storePromptPrefixCache(
    ctx: *Context,
    prefix_ids: []const u32,
    prefix_match: ?prefix_state_cache.Match,
    work_state: *const ModelState,
    work_hidden: ?metal.Buffer,
    work_hidden_base_rows: usize,
    next_token: ?metal.Buffer,
    pinned: bool,
) !prefix_state_cache.Match {
    if (prefix_ids.len == 0) return error.EmptyInput;
    return ctx.prefix_cache.storePrefixFromWork(ctx.request_gpa, ctx.device, prefix_ids, prefix_match, work_state, work_hidden, work_hidden_base_rows, next_token, pinned);
}

const WarmupResult = struct {
    prompt_tokens: usize,
    cached_tokens: usize,
    reused_tokens: usize,
    computed_tokens: usize,
    cached_logits: bool,

    fn init(prompt_tokens: usize, prefix_len: usize, reused_tokens: usize, cached_logits: bool) WarmupResult {
        return .{
            .prompt_tokens = prompt_tokens,
            .cached_tokens = prefix_len,
            .reused_tokens = reused_tokens,
            .computed_tokens = prefix_len - reused_tokens,
            .cached_logits = cached_logits,
        };
    }
};

fn prewarmPromptCache(ctx: *Context, prompt: []const u8) !WarmupResult {
    return prewarmPromptCacheWithCallback(ctx, prompt, null);
}

fn prewarmPromptCacheWithCallback(ctx: *Context, prompt: []const u8, callback: ?DeviceModel.GeneratedTokenCallback) !WarmupResult {
    const gpa = ctx.request_gpa;
    const ids = try ctx.tok.encode(gpa, prompt);
    defer gpa.free(ids);
    if (ids.len == 0) return error.EmptyPrompt;

    const cache_len = @min(ids.len, ctx.prefix_cache.max_tokens, ctx.max_total);
    if (cache_len == 0) return error.EmptyPrompt;

    ctx.decode_lock.lockUncancelable(ctx.io);
    defer ctx.decode_lock.unlock(ctx.io);
    const warm = try prewarmPromptCacheLockedWithCallback(ctx, ids[0..cache_len], ids.len, callback, true);
    recordPrefixAccess(&ctx.prefix_cache, warm.reused_tokens, warm.computed_tokens);
    return warm;
}

fn prewarmPromptCacheLockedWithCallback(
    ctx: *Context,
    prefix_ids: []const u32,
    prompt_tokens: usize,
    callback: ?DeviceModel.GeneratedTokenCallback,
    pinned: bool,
) !WarmupResult {
    const cache = &ctx.prefix_cache;
    const prefix_match = cache.findPrefix(prefix_ids);
    const reuse_len = if (prefix_match) |match| match.len else 0;
    if (prefix_match) |match| {
        if (reuse_len == prefix_ids.len) {
            cache.touch(match);
            return WarmupResult.init(prompt_tokens, prefix_ids.len, reuse_len, cache.cachedNextTokenValid(match));
        }
    }

    if (prefix_match == null) {
        const stored = try prefillStaticPrefixCacheDirect(ctx, prefix_ids, callback, pinned);
        return WarmupResult.init(prompt_tokens, prefix_ids.len, reuse_len, cache.cachedNextTokenValid(stored));
    }

    const local_capacity = prefix_ids.len - reuse_len;
    var work_state = try ModelState.initBf16FullCaches(ctx.device, local_capacity);
    defer work_state.deinit();
    var work_next_token = try ctx.device.createSharedBuffer(@sizeOf(u32));
    defer work_next_token.destroy();

    std.debug.assert(reuse_len > 0);
    const match = prefix_match.?;
    try work_state.copyLinearStateFrom(cache.entryState(match));
    cache.touch(match);
    const stored = try prefillStaticPrefixCacheOnly(ctx, prefix_ids, match, &work_state, work_next_token, callback, pinned);
    return WarmupResult.init(prompt_tokens, prefix_ids.len, reuse_len, cache.cachedNextTokenValid(stored));
}

fn prefillStaticPrefixCacheDirect(
    ctx: *Context,
    prefix_ids: []const u32,
    callback: ?DeviceModel.GeneratedTokenCallback,
    pinned: bool,
) !prefix_state_cache.Match {
    const cache = &ctx.prefix_cache;
    const match = try cache.startDirectEntry(ctx.request_gpa, ctx.device, prefix_ids, pinned);
    var committed = false;
    errdefer if (!committed) cache.removeEntry(ctx.request_gpa, match.index);
    var next_token = try ctx.device.createSharedBuffer(@sizeOf(u32));
    defer next_token.destroy();
    var work_hidden: ?metal.Buffer = null;
    defer if (work_hidden) |*buf| buf.destroy();
    if (cache.hiddenTrackingEnabled()) {
        work_hidden = try ctx.device.createSharedBuffer(try hiddenRowsBytes(@intCast(prefix_ids.len)));
    }
    try prefillPromptSegment(ctx, prefix_ids, cache.entryStateMut(match), null, next_token, 0, 0, prefix_ids.len, callback, work_hidden, 0);
    try cache.finishDirectEntry(match, next_token);
    if (work_hidden) |buf| {
        try cache.setEntryHidden(ctx.device, match, buf);
    }
    committed = true;
    return match;
}

fn prefillStaticPrefixCacheOnly(
    ctx: *Context,
    prefix_ids: []const u32,
    prefix_match: prefix_state_cache.Match,
    work_state: *ModelState,
    work_next_token: metal.Buffer,
    callback: ?DeviceModel.GeneratedTokenCallback,
    pinned: bool,
) !prefix_state_cache.Match {
    const prefix_len = prefix_match.len;
    const prefix = ctx.prefix_cache.prefixState(prefix_match);
    var work_hidden: ?metal.Buffer = null;
    defer if (work_hidden) |*buf| buf.destroy();
    if (ctx.prefix_cache.hiddenTrackingEnabled() and prefix_ids.len > prefix_len) {
        const segment_rows = prefix_ids.len - prefix_len;
        work_hidden = try ctx.device.createSharedBuffer(try hiddenRowsBytes(@intCast(segment_rows)));
    }
    if (prefix_len < prefix_ids.len) {
        try prefillPromptSegment(ctx, prefix_ids, work_state, prefix, work_next_token, prefix_len, prefix_len, prefix_ids.len, callback, work_hidden, 0);
    }
    return storePromptPrefixCache(ctx, prefix_ids, prefix_match, work_state, work_hidden, 0, work_next_token, pinned);
}

fn complete(ctx: *Context, params: *const api_request.ChatParams) !struct { reply: Completion, metric: metrics_mod.Request } {
    const prompt = params.prompt;
    const stop = params.stop;
    const max_new = params.max_new_tokens;
    const gpa = ctx.request_gpa;
    const ids = try ctx.tok.encode(gpa, prompt);
    defer gpa.free(ids);
    if (ids.len == 0) return error.EmptyPrompt;
    const effective_max_new = try generation_limits.effectiveMaxNewTokens(ids.len, max_new, ctx.max_total);

    const gen = try gpa.alloc(u32, effective_max_new);
    defer gpa.free(gen);
    const stop_tokens = try params.encodeStops(gpa, ctx.tok);
    defer stop_sequences.freeTokenSequences(gpa, stop_tokens);

    var result = try generateWithStaticPrefixCache(ctx, ids, params, gen, null, stop_tokens);
    errdefer |e| result.metric.finishError(metrics_mod.errorKind(e));
    const n = result.n;
    const decoded = try ctx.tok.decode(gpa, gen[0..n]);
    errdefer gpa.free(decoded);
    const stopped = stop_sequences.apply(decoded, stop);
    const stopped_by_token_sequence = stop_sequences.generatedEndsWith(gen[0..n], stop_tokens);
    const text = if (stopped.text.len == decoded.len) decoded else blk: {
        const trimmed = try gpa.dupe(u8, stopped.text);
        gpa.free(decoded);
        break :blk trimmed;
    };
    return .{ .metric = result.metric, .reply = .{
        .text = text,
        .prompt_tokens = ids.len,
        .completion_tokens = n,
        .cached_tokens = result.reused,
        .cache_write_tokens = result.written,
        .reasoning_tokens = if (!params.thinking_disabled) api_response.reasoningTokens(ctx.tok, gen[0..n], .qwen35) else 0,
        .stop_sequence = stopped.sequence,
        .hit_max = n == effective_max_new and !stopped.stopped and !stopped_by_token_sequence,
    } };
}
