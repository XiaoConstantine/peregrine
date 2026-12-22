//! The OpenAI-compatible chat server for Qwen4-35B-A3B: GET /health,
//! /v1/models and /v1/models/{id}; text generation as JSON or SSE.
//! Greedy decode on mlx-lm's generate_step schedule, optional sampling
//! from target logits, and tool calls in the format of Qwen4's
//! template. With GPU lookup, active requests decode in batches. Prompts
//! resume from snapshots taken at 2048-token prefill boundaries of earlier
//! prompts, where a cold prefill starts a call too, so a cached request
//! matches a cold one bit for bit. Requests can share DFlash2 verification.

const std = @import("std");
const Io = std.Io;
const net = std.Io.net;
const http = std.http;
const metal = @import("../runtime/metal.zig");
const safetensors = @import("../model/safetensors.zig");
const Tokenizer = @import("../model/tokenizer.zig").Tokenizer;
const inventory = @import("../model/qwen4/inventory.zig");
const weights = @import("../model/qwen4/weights.zig");
const qwen4 = @import("../model/qwen4/model.zig");
const Sampler = @import("../model/qwen4/sampling.zig").Sampler;
const api_error = @import("../api/error.zig");
const api_request = @import("../api/request.zig");
const api_response = @import("../api/response.zig");
const errors = @import("errors.zig");
const generation_limits = @import("generation_limits.zig");
const repetition = @import("repetition.zig");
const LoopLog = @import("loop_log.zig");
const stop_sequences = @import("../stop_sequences.zig");
const qwen4_chat = @import("../qwen4_chat.zig");
const systemone = @import("../systemone.zig");
const DecisionCache = @import("decision_cache.zig");

const batch = @import("qwen4_batch.zig");
const CachePlan = @import("qwen4_cache_plan.zig");
const Status = @import("status.zig");
const dashboard = @import("dashboard.zig");
const metrics_mod = @import("metrics.zig");
const now = @import("../runtime/time.zig").monotonicNowNs;
const ms = @import("../runtime/time.zig").msFromNs;
const Disk = @import("qwen4_disk.zig");
const draft = @import("qwen4_draft.zig");
const multi = @import("../model/qwen4/spec_batch.zig");
pub const Sink = batch.Sink;
pub const Sequence = batch.Sequence;

const log = std.log.scoped(.peregrine_serve);

pub const max_context_tokens = inventory.max_context_tokens;
pub const default_context_tokens = 128 * 1024;
pub const default_batch = 8;
pub const default_keep_warm_seconds = 15;
const health_get = "peregrine ok (qwen4-35b-a3b) - GET /health, /v1/models, /v1/models/{id}, /v1/metrics, /v1/metrics/history";
const health_post = "; POST /v1/chat/completions, /v1/responses, /v1/responses/input_tokens, /v1/messages, /v1/messages/count_tokens, /v1/systemone\n";
const health_headers = api_error.cors_headers ++ [_]http.Header{
    .{ .name = "content-type", .value = "text/plain; charset=utf-8" },
    .{ .name = "vary", .value = "Accept" },
};

pub const max_batch = qwen4.max_batch;

pub const Options = struct {
    webui: bool = true,
    batch_limit: ?usize = null,
    max_thinking_tokens: ?u32 = null,
    thinking_transition: []const u8 = "",
    sample_thinking: bool = false,
    drop_reasoning_history: bool = false,
    tool_loop_threshold: u32 = 0,
    loop_log: ?[]const u8 = null,
    base_seed: ?u64 = null,
    keep_warm_seconds: u32 = default_keep_warm_seconds,
    warm_on_type: bool = true,
    no_dflash: bool = false,
    dflash_dir: ?[]const u8 = null,
    max_total_tokens: usize,
    default_new_tokens: u32,
    max_new_tokens: u32,
    /// Total snapshot tokens. Null chooses a budget after weight upload.
    prefix_cache_tokens: ?usize = null,
    prefix_cache_dir: ?[]const u8 = null,
    prefix_cache_disk_bytes: u64 = 32 << 30,
    max_active_connections: usize,
    socket_timeout_seconds: u32,

    fn usesDisk(self: Options) bool {
        return self.prefix_cache_dir != null and self.max_total_tokens > snapshot_step + 1 and
            (self.prefix_cache_tokens orelse snapshot_step) >= snapshot_step;
    }

    fn batchBytes(self: Options, width: usize) u64 {
        const n: u32 = @intCast(self.max_total_tokens);
        const disk = if (self.usesDisk()) Disk.reserve(n, width, self.prefix_cache_disk_bytes) else 0;
        return qwen4.Model.batchBytes(n, width) + disk;
    }
};

const Context = struct {
    status: Status = undefined, // initialized before accepting clients
    metrics: metrics_mod.MetricsState,
    io: Io,
    gpa: std.mem.Allocator,
    engine: batch.Engine,
    tok: *const Tokenizer,
    /// The tokenizer's added tokens, escaped in decision requests' text.
    specials: []const []const u8,
    /// The token of each decision option label, from labelIds.
    label_ids: [systemone.label_texts.len]u32,
    /// How decision questions are rendered and read, from decisionFormat.
    decision_format: systemone.Format = .plain,
    decisions: DecisionCache = .{},
    loop_log: ?LoopLog = null,
    options: Options,
    connection_slots: Io.Semaphore,

    fn caps(self: *const Context) errors.TokenCaps {
        return .{ .default_new = self.options.default_new_tokens, .max_new_cap = self.options.max_new_tokens, .max_total = self.options.max_total_tokens };
    }

    pub fn dashboardSnapshot(self: *Context) metrics_mod.Live {
        const v = self.engine.snapshot();
        return .{
            .busy = self.status.active.load(.monotonic) != 0,
            .cache = v.cache,
            .stats = v.stats,
            .config = .{
                .max_cache_tokens = v.cache.max_cache_tokens,
                .prefill_chunk_tokens = v.stats.prefill_chunk_tokens,
                .prefill_chunk_group_size = v.stats.prefill_chunk_group_size,
            },
            .qwen4 = .{
                .active_streams = v.active_streams,
                .batch_limit = self.status.settings.batch_limit,
                .dflash_enabled = self.engine.spec != null,
                .disk_bytes = v.disk_bytes,
                .disk_limit_bytes = self.status.settings.prefix_cache_disk_bytes,
                .parked_entries = v.parked_entries,
            },
        };
    }
};

const snapshot_step = qwen4.snapshot_step;

fn ceilMiB(bytes: u64) u64 {
    return std.mem.alignForward(u64, bytes, 1 << 20) >> 20;
}

// With GPU lookup, shrink only the implicit batch. An explicit width
// must fit alongside the cache or fail before listen. CPU lookup is serial.
fn fitBatch(options: Options, gpu_lookup: bool, working: u64, resident: u64) usize {
    if (!gpu_lookup) return 1;
    const limit = @min(options.max_active_connections, options.batch_limit orelse default_batch);
    if (options.batch_limit != null) return limit;
    var width = limit;
    while (width > 1) : (width -= 1) {
        const bytes = resident + options.batchBytes(width);
        if (bytes > working) continue;
        _ = CachePlan.init(working - bytes, options.prefix_cache_tokens, options.max_total_tokens) catch continue;
        break;
    }
    return width;
}

test "longer Qwen4 contexts trade automatic batch width for KV space" {
    var opt: Options = .{ .max_total_tokens = 128 * 1024, .default_new_tokens = 4096, .max_new_tokens = 4096, .max_active_connections = 32, .socket_timeout_seconds = 30 };
    const working = 83_494_174_720;
    const resident = 29 * (1 << 30) + (116 << 20);
    for ([_]usize{ 8, 8, 4, 2 }) |width| {
        try std.testing.expectEqual(width, fitBatch(opt, true, working, resident));
        opt.max_total_tokens *= 2;
    }
    opt.max_total_tokens = 256 * 1024;
    try std.testing.expectEqual(1, fitBatch(opt, true, working / 2, resident));
    try std.testing.expectEqual(1, fitBatch(opt, false, working, resident));
    opt.prefix_cache_tokens = 128 * 1024;
    try std.testing.expectEqual(7, fitBatch(opt, true, working, resident));
    opt.batch_limit = 8;
    try std.testing.expectEqual(8, fitBatch(opt, true, working, resident));
    opt.max_active_connections = 2;
    try std.testing.expectEqual(2, fitBatch(opt, true, working, resident));
}

test "wide Qwen4 batches require short contexts and enough connections" {
    var opt: Options = .{ .max_total_tokens = 8192, .default_new_tokens = 4096, .max_new_tokens = 4096, .max_active_connections = 32, .socket_timeout_seconds = 30, .batch_limit = 128 };
    const working = 83_494_174_720;
    const resident = 29 * (1 << 30) + (116 << 20);
    try std.testing.expectEqual(32, fitBatch(opt, true, working, resident));
    opt.max_active_connections = 128;
    try std.testing.expectEqual(128, fitBatch(opt, true, working, resident));
    try std.testing.expect(resident + opt.batchBytes(128) < working);
    opt.max_total_tokens = 16384;
    try std.testing.expect(resident + opt.batchBytes(128) > working);
    try std.testing.expectEqual(1, fitBatch(opt, false, working, resident));
}

test "Qwen4 cache keeps the admitted width and pre-draft floor across working sets" {
    // Metal working set in GiB, context in units of 1,024 tokens, stream
    // limit and initial cache size. The 24 GiB case uses CPU lookup.
    const profiles = [_]struct { u64, usize, usize, usize }{
        .{ 24, 128, 1, 45_056 },
        .{ 32, 64, 1, 6_144 },
        .{ 36, 256, 1, 8_192 },
        .{ 40, 64, 7, 2_048 },
        .{ 40, 128, 3, 34_816 },
        .{ 48, 128, 6, 30_720 },
        .{ 48, 256, 3, 40_960 },
        .{ 56, 512, 2, 106_496 },
        .{ 64, 256, 6, 43_008 },
        .{ 64, 1024, 1, 272_384 },
    };
    for (profiles) |profile| {
        const gib, const context_k, const streams, const floor = profile;
        const working = gib << 30;
        const gpu = gib != 24;
        const resident: u64 = if (gpu) 31_261_493_364 else 19_455_206_528;
        const opt: Options = .{
            .max_total_tokens = context_k * 1024,
            .default_new_tokens = 4096,
            .max_new_tokens = 4096,
            .max_active_connections = 32,
            .socket_timeout_seconds = 30,
        };
        const width = fitBatch(opt, gpu, working, resident);
        try std.testing.expectEqual(streams, width);
        const spare = working - resident - opt.batchBytes(width);
        const base = try CachePlan.init(spare, null, opt.max_total_tokens);
        try std.testing.expectEqual(floor, base.tokens);
        // Cover a missing draft as well as a draft using up all slack.
        for ([_]u64{ 0, base.remaining / 2, base.remaining }) |draft_bytes| {
            var plan = base;
            try plan.finish(draft_bytes, gpu, false);
            try std.testing.expect(plan.tokens >= floor and plan.bytes >= base.bytes);
            try std.testing.expect(CachePlan.cost(plan.tokens, 1) <= plan.bytes);
            const answers: u64 = if (plan.answers) DecisionCache.bytes else 0;
            try std.testing.expectEqual(spare, draft_bytes + answers + plan.state_bytes + plan.bytes + plan.remaining);
        }
    }
}

/// Pay Metal's first-use cost before Ready. Keep this outside the request
/// engine so no synthetic tokens enter the caches, counters or history.
fn warmUp(model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, context: usize) !void {
    const ids: [32]u32 = @splat(1);
    const prompt = ids[0..@min(ids.len, context)];
    var state = try model.initState(device, @intCast(prompt.len));
    defer state.deinit();
    try model.prefill(device, queue, &state, prompt);
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    _ = try model.step(device, queue, &pool, &state, prompt[prompt.len - 1]);
}

/// Serves the checkpoint in `repo` until the process exits.
pub fn run(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, repo: *const safetensors.Repository, listener: *net.Server, options: Options) !void {
    if (options.max_total_tokens > max_context_tokens) return error.ContextTooLarge;
    try inventory.validate(repo);
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var w = try weights.Weights.upload(gpa, &device, &queue, repo);
    defer w.deinit(gpa);
    std.debug.print("Preparing Metal kernels and the tokenizer…\n", .{});
    var model = try qwen4.Model.init(&device, library, &w, repo, std.math.cast(u32, options.max_total_tokens) orelse return error.SequenceTooLong);
    defer model.deinit();
    log.info("Qwen4 decode lookup: {s}", .{if (model.resident != null) "GPU" else "CPU"});
    var tok = try Tokenizer.load(gpa, io, model_dir);
    defer tok.deinit();
    const specials = try gpa.alloc([]const u8, tok.special_tokens.len);
    defer gpa.free(specials);
    for (specials, tok.special_tokens) |*s, t| s.* = t.content;
    api_response.served = api_response.qwen4_35b_a3b;
    const family = model.pipelines.linear.family;
    var arch: [64]u8 = undefined;
    log.info("GPU {s}; Qwen4 kernels for generation {d} class {c}", .{ device.architecture(&arch), family.gen, family.class });
    switch (family.prefill()) {
        .m5_ultra => log.info("qwen4 prefill uses M5 Ultra native Metal kernels (NAX)", .{}),
        .unsupported => log.warn("Qwen4 multi-token prompts return HTTP 501 on this GPU. Use Qwen3.5 for chat.", .{}),
        .metal => if (std.mem.eql(u8, device.architecture(&arch), "applegpu_g17d")) {
            log.warn("MLX_METAL_GPU_ARCH overrides M5 Ultra detection. Unset it to use native prefill.", .{});
        },
    }
    log.info("qwen4 weights resident: {d:.2} GiB", .{
        @as(f64, @floatFromInt(device.memory.current)) / (1 << 30),
    });

    // Only the target weights and lookup tables. The set never references
    // mutable sequences, scratch pools, draft state or the prefix cache.
    const typing = options.webui and options.warm_on_type;
    const enable_idle = family.m5Ultra() and model.resident != null and (options.keep_warm_seconds > 0 or typing);
    var idle = if (enable_idle) metal.IdleResidency.init(gpa, &device, &.{
        model.weights.owned.items, &model.resident.?.buffers,
    }) else null;
    defer if (idle) |*set| set.deinit();
    if (enable_idle and idle == null) log.warn("Metal idle refresh unavailable. Continuing without it.", .{});

    // Size ordinary serving first. A default draft may use spare memory,
    // but cannot cost a stream, shorten context or displace a snapshot.
    const working = device.recommendedWorkingSet();
    const resident = device.memory.current;
    const batch_limit = fitBatch(options, model.resident != null, working, resident);
    var required = resident + options.batchBytes(batch_limit);
    if (required > working) {
        log.err("Qwen4 needs {d} MiB for weights, scratch and {d} streams of {d} tokens. Metal allows {d} MiB. Reduce --qwen4-max-batch or --max-total-tokens.", .{
            ceilMiB(required), batch_limit, options.max_total_tokens, working >> 20,
        });
        return error.ContextTooLarge;
    }
    const spare = working - required;
    var cache = CachePlan.init(spare, options.prefix_cache_tokens, options.max_total_tokens) catch |err| {
        log.err("Qwen4 has {d} MiB free after reserving weights, batch state and scratch. Set --prefix-cache-tokens to at most {d} (1 disables caching), or reduce --qwen4-max-batch or --max-total-tokens.", .{
            spare >> 20, @max(1, spare / CachePlan.step_bytes * snapshot_step),
        });
        return err;
    };
    const available = cache.remaining;
    const format = try decisionFormat(gpa, io, model_dir);
    const use_draft = !options.no_dflash and (format == .plain or options.dflash_dir != null);
    const spec = if (use_draft) try draft.load(
        gpa,
        io,
        &model,
        &device,
        &queue,
        library,
        tok.id_to_token,
        options.dflash_dir,
        available,
    ) else null;
    defer if (spec) |engine| engine.destroy();
    var speculative: ?multi.Batch = null;
    defer if (speculative) |*group| group.deinit();
    if (spec != null and batch_limit >= 2 and batch_limit <= multi.max_streams) {
        const need = multi.Batch.bytes(batch_limit);
        const free = available - model.speculative_bytes;
        if (free >= need) {
            speculative = multi.Batch.init(spec.?, batch_limit) catch |err| blk: {
                log.warn("DFlash2 batch allocation failed ({s}). Using ordinary decode for concurrent requests.", .{@errorName(err)});
                break :blk null;
            };
            if (speculative) |*group| {
                var extra = need;
                if (free - need >= multi.Batch.wider_bytes) {
                    if (group.engine.chain.expandBatch()) {
                        extra += multi.Batch.wider_bytes;
                    } else |err| log.warn("Using the smaller DFlash2 verifier ({s}).", .{@errorName(err)});
                }
                model.speculative_bytes += extra;
                log.info("Qwen4 DFlash2 enabled for up to {d} concurrent streams ({d} MiB extra), {d} verifier rows", .{ batch_limit, ceilMiB(extra), group.engine.chain.capacity() });
            }
        }
    }
    try cache.finish(model.speculative_bytes, model.segmentLimit(17) != 0, options.usesDisk());
    const standby = if (spec != null and !options.usesDisk()) cache.reserveStandby() else 0;
    required += model.speculative_bytes;
    log.info("Qwen4 prefix cache: {d} tokens, up to {d} MiB. Reserved {d} of {d} MiB for inference.", .{
        cache.tokens, ceilMiB(cache.bytes), ceilMiB(required), working >> 20,
    });
    var ctx: Context = .{
        .io = io,
        .metrics = metrics_mod.MetricsState.init(io),
        .gpa = std.heap.smp_allocator,
        .engine = batch.Engine.init(io, std.heap.smp_allocator, &device, &queue, &model, cache.tokens, batch_limit),
        .tok = &tok,
        .specials = specials,
        .label_ids = try labelIds(gpa, &tok),
        .decision_format = format,
        .options = options,
        .connection_slots = .{ .permits = options.max_active_connections },
    };
    switch (ctx.decision_format) {
        .plain => {},
        .yev => |t| log.info("/v1/systemone uses the yev prompt (calibration.json): temperatures choice {d:.4}, noul {d:.4}, score {d:.4}", .{ t.get(.choice), t.get(.noul), t.get(.score) }),
    }

    if (cache.answers) ctx.decisions = DecisionCache.init(ctx.gpa) catch .{};
    defer ctx.decisions.deinit(ctx.gpa);
    if (cache.state_bytes != 0) log.info("System One state cache: up to {d} MiB in spare memory", .{ceilMiB(cache.state_bytes)});
    ctx.engine.cache.standby.context = standby;
    ctx.engine.cache.byte_limit = cache.bytes;
    ctx.engine.decision_states.limit = cache.decisions.headers;
    ctx.engine.decision_states.document.limit = cache.decisions.document;
    ctx.engine.spec = spec;
    if (speculative) |*group| ctx.engine.spec_batch = group;
    if (idle) |*set| {
        ctx.engine.residency = set;
        ctx.engine.keep_warm_seconds = options.keep_warm_seconds;
    }
    var disk: ?Disk = null;
    defer if (disk) |*d| {
        d.deinit();
        d.dir.close(io);
    };
    if (options.usesDisk()) {
        const dir = Io.Dir.cwd().openDir(io, options.prefix_cache_dir.?, .{}) catch |err| {
            log.err("Cannot open --prefix-cache-dir ({s}). Choose an existing writable directory.", .{@errorName(err)});
            return err;
        };
        disk = .{ .gpa = ctx.gpa, .io = io, .dir = dir, .limit = options.prefix_cache_disk_bytes, .context = @intCast(options.max_total_tokens) };
        // Returning a borrowed slot on cancellation must not allocate.
        try disk.?.parked.ensureTotalCapacity(ctx.gpa, batch_limit);
        dir.access(io, ".", .{ .write = true, .execute = true }) catch |err| {
            log.err("--prefix-cache-dir must be writable ({s})", .{@errorName(err)});
            return err;
        };
        ctx.engine.cache.disk = &disk.?;
        log.info("Qwen4 SSD prefix cache enabled, up to {d} GiB of evictions", .{options.prefix_cache_disk_bytes >> 30});
    }
    if (family.m5Ultra()) {
        std.debug.print("Warming up Qwen4 prefill and decode…\n", .{});
        const start = now();
        try warmUp(&model, &device, &queue, options.max_total_tokens);
        log.info("Qwen4 warm-up took {d:.1} ms", .{ms(now() - start)});
    }
    const worker = try ctx.engine.start();
    defer ctx.engine.shutdown(worker);
    if (options.loop_log) |path| {
        ctx.loop_log = LoopLog.create(io, Io.Dir.cwd(), path) catch |err| {
            log.err("Cannot create --loop-log ({s}). Choose a new file in a private directory.", .{@errorName(err)});
            return err;
        };
        std.debug.print("Sensitive logging enabled. On guard interventions --loop-log records replies from all clients, including reasoning and tool arguments.\n", .{});
    }
    defer if (ctx.loop_log) |*file| file.close();
    log.info("Qwen4 decode batch limit: {d}", .{ctx.engine.limit()});
    const calibrated = ctx.decision_format == .yev;
    const name: []const u8 = if (!calibrated) "Qwen4-35B-A3B (4-bit)" else if (std.mem.startsWith(u8, std.fs.path.basename(model_dir), "yev3")) "yev3-35B-A3B (4-bit)" else "Qwen4 (yev calibration)";
    ctx.status = try Status.start(listener, .{
        .webui = options.webui,
        .dashboard = options.webui,
        .model = api_response.served.id,
        .name = name,
        .max_total_tokens = options.max_total_tokens,
        .default_new_tokens = options.default_new_tokens,
        .max_new_tokens = options.max_new_tokens,
        .batch_limit = ctx.engine.limit(),
        .max_thinking_tokens = options.max_thinking_tokens,
        .sample_thinking = options.sample_thinking,
        .drop_reasoning_history = options.drop_reasoning_history,
        .tool_loop_threshold = options.tool_loop_threshold,
        .seed_per_prompt = options.base_seed != null,
        .max_active_connections = options.max_active_connections,
        .lookup = if (model.resident != null) "GPU" else "CPU",
        .keep_warm_seconds = ctx.engine.keep_warm_seconds,
        .warm_on_type = idle != null and typing,
        .draft = if (spec != null) "DFlash2" else "off",
        .dflash_streams = if (speculative != null) batch_limit else @intFromBool(spec != null),
        .systemone = if (calibrated) "yev" else "plain",
        .prefix_cache_tokens = ctx.engine.snapshot().cache.max_cache_tokens,
        .prefix_cache_disk_bytes = if (disk != null) options.prefix_cache_disk_bytes else 0,
        .metal_bytes_at_start = device.memory.current,
        .metal_budget_bytes = working,
    });
    while (true) {
        const stream = listener.accept(io) catch |e| {
            log.warn("accept failed: {}", .{e});
            continue;
        };
        ctx.connection_slots.waitUncancelable(io);
        const thread = std.Thread.spawn(.{}, connectionWorker, .{ stream, &ctx }) catch |e| {
            log.warn("spawn connection worker failed: {}", .{e});
            ctx.connection_slots.post(io);
            var s = stream;
            s.close(io);
            continue;
        };
        thread.detach();
    }
}

fn connectionWorker(stream: net.Stream, ctx: *Context) void {
    defer ctx.connection_slots.post(ctx.io);
    handleConnection(stream, ctx) catch |e| errors.logConnectionError(e);
}

fn handleConnection(stream: net.Stream, ctx: *Context) !void {
    var s = stream;
    defer s.close(ctx.io);
    var timeout: std.c.timeval = .{ .sec = @intCast(ctx.options.socket_timeout_seconds), .usec = 0 };
    for ([_]u32{ std.c.SO.RCVTIMEO, std.c.SO.SNDTIMEO }) |opt| try std.posix.setsockopt(s.socket.handle, std.c.SOL.SOCKET, opt, std.mem.asBytes(&timeout));
    var recv: [16 * 1024]u8 = undefined;
    var send: [16 * 1024]u8 = undefined;
    var reader = s.reader(ctx.io, &recv);
    var writer = s.writer(ctx.io, &send);
    var srv = http.Server.init(&reader.interface, &writer.interface);
    while (true) {
        var req = srv.receiveHead() catch |e| switch (e) {
            error.HttpConnectionClosing => return,
            else => return errors.socketError(e, &reader, &writer),
        };
        serveRequest(&req, ctx, s.socket.handle) catch |e| return errors.socketError(e, &reader, &writer);
    }
}

// Only the built-in chat page needs this. Require a bodyless same-origin
// fetch and keep it separate from the API's preflights and accounting.
fn typingHint(req: *http.Server.Request, ctx: *Context) !void {
    if (!ctx.status.settings.warm_on_type) return req.respond("", .{ .status = .not_found, .keep_alive = false });
    var same_origin = false;
    var hint = false;
    var headers = req.iterateHeaders();
    while (headers.next()) |header| {
        if (std.ascii.eqlIgnoreCase(header.name, "sec-fetch-site")) same_origin = std.mem.eql(u8, header.value, "same-origin");
        if (std.ascii.eqlIgnoreCase(header.name, "x-peregrine-warm")) hint = std.mem.eql(u8, header.value, "1");
    }
    if (req.head.method != .POST or !same_origin or !hint or (req.head.content_length orelse 0) != 0 or
        req.head.transfer_encoding != .none or req.head.expect != null or !std.mem.eql(u8, req.head.target, "/chat/warm"))
        return req.respond("", .{ .status = .forbidden, .keep_alive = false });
    ctx.engine.typingHint();
    return req.respond("", .{ .status = .no_content, .transfer_encoding = .none, .keep_alive = false });
}

fn serveRequest(req: *http.Server.Request, ctx: *Context, socket: std.posix.fd_t) !void {
    const gpa = ctx.gpa;
    const t = req.head.target;
    const path = t[0 .. std.mem.indexOfScalar(u8, t, '?') orelse t.len];
    if (std.mem.eql(u8, path, "/chat/warm")) return typingHint(req, ctx);
    if (req.head.method == .OPTIONS) return api_error.respondOptions(req);
    const model_prefix = "/v1/models/";
    const endpoint = api_request.Endpoint.fromPath(path);
    if (req.head.method == .GET) {
        if (try ctx.status.serveGet(gpa, req, path)) return;
        if (try dashboard.serveGet(req, path, gpa, ctx)) return;
        if (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/health")) {
            const health = if (ctx.status.settings.dashboard) health_get ++ ", /dashboard" ++ health_post else health_get ++ health_post;
            return req.respond(health, .{ .keep_alive = true, .extra_headers = &health_headers });
        }
        const body = if (std.mem.eql(u8, path, "/v1/models"))
            try api_response.buildModelListResponse(gpa, ctx.options.max_total_tokens)
        else if (std.mem.startsWith(u8, path, model_prefix))
            api_response.buildModelResponse(gpa, path[model_prefix.len..], ctx.options.max_total_tokens) catch |e| switch (e) {
                error.ModelNotFound => return errors.respondModelNotFound(gpa, req),
                else => return e,
            }
        else if (errors.isKnownUnsupportedOpenAIPath(path) or std.mem.eql(u8, path, "/v1/chat/completions"))
            return errors.respondUnsupportedOpenAIEndpoint(gpa, req)
        else if (endpoint != null)
            return errors.respondMethodNotAllowed(gpa, req)
        else
            return errors.respondNotFound(gpa, req);
        defer gpa.free(body);
        return req.respond(body, .{ .keep_alive = true, .extra_headers = &api_response.json_ct });
    }
    const decision = std.mem.eql(u8, path, "/v1/systemone");
    if (!decision and endpoint == null) {
        if (errors.isKnownUnsupportedOpenAIPath(path)) return errors.respondUnsupportedOpenAIEndpoint(gpa, req);
        if (std.mem.startsWith(u8, path, model_prefix)) return errors.respondMethodNotAllowed(gpa, req);
        return errors.respondNotFound(gpa, req);
    }
    if (req.head.method != .POST) return errors.respondMethodNotAllowed(gpa, req);
    // A full 1M-token chat routinely exceeds 1 MiB of UTF-8 and JSON.
    const ep = endpoint orelse .chat;
    const max_body = @max(1 << 20, 16 * ctx.options.max_total_tokens);
    if (req.head.content_length) |cl| if (cl > max_body) return errors.respondRequestBodyTooLarge(gpa, req, ep);
    var body_buf: [64 * 1024]u8 = undefined;
    const reader = try req.readerExpectContinue(&body_buf);
    const body = reader.allocRemaining(gpa, .limited(max_body)) catch |e| switch (e) {
        error.StreamTooLong => return errors.respondRequestBodyTooLarge(gpa, req, ep),
        else => return e,
    };
    defer gpa.free(body);
    const defaults: api_request.GenerationDefaults = .{
        .max_thinking_tokens = ctx.options.max_thinking_tokens,
        .thinking_transition = ctx.options.thinking_transition,
        .sample_thinking = ctx.options.sample_thinking,
        .drop_reasoning_history = ctx.options.drop_reasoning_history,
        .tool_loop_threshold = ctx.options.tool_loop_threshold,
    };
    if (ep.countOnly()) {
        const params = api_request.parseGenerationWithDefaults(gpa, body, ctx.options.default_new_tokens, ctx.options.max_new_tokens, .qwen4, ep, defaults) catch |e|
            return errors.respondRequestError(gpa, req, ctx.caps(), ep, e);
        defer params.deinit(gpa);
        return api_request.respondCount(gpa, req, ctx.tok, params);
    }
    ctx.status.begin(decision);
    defer ctx.status.end();
    var metric = ctx.metrics.beginRequest(0);
    metric.record.endpoint = ep;
    defer {
        const failure = metric.record.error_kind;
        if (failure == .none) metric.finish() else metric.finishError(failure);
    }
    if (decision) {
        metric.setMode(.systemone);
        metric.record.stream = false;
        var request = systemone.parse(gpa, body, api_response.isServedModelId, ctx.specials, ctx.decision_format) catch |e| {
            metric.record.error_kind = .validation;
            return errors.respondRequestError(gpa, req, ctx.caps(), ep, e);
        };
        defer request.deinit();
        return decide(req, ctx, &request, socket, &metric) catch |e| {
            metric.record.error_kind = metrics_mod.errorKind(e);
            if (e == error.WriteFailed or e == error.ConnectionResetByPeer) return e;
            log.warn("/v1/systemone failed: {s}", .{@errorName(e)});
            return errors.respondGenError(gpa, req, ctx.caps(), ep, e);
        };
    }
    const params = api_request.parseGenerationWithDefaults(gpa, body, ctx.options.default_new_tokens, ctx.options.max_new_tokens, .qwen4, ep, defaults) catch |e| {
        metric.record.error_kind = .validation;
        return errors.respondRequestError(gpa, req, ctx.caps(), ep, e);
    };
    defer params.deinit(gpa);
    metric.record.stream = params.stream;
    chat(req, ctx, &params, socket, &metric) catch |e| {
        metric.record.error_kind = metrics_mod.errorKind(e);
        if (e == error.WriteFailed or e == error.ConnectionResetByPeer) return e;
        return errors.respondGenError(gpa, req, ctx.caps(), ep, e);
    };
}

/// Qwen4's output split into the same blocks as mlx-lm's text reader:
/// reasoning (with thinking on) until the first </think>, then content.
/// With tools offered, each <tool_call>...</tool_call>, in content or
/// reasoning, is one call, stripped. An unfinished call is discarded, and
/// newlines right after a call or the reasoning are dropped. Any other marker, such as a
/// later <think>, stays text.
const Reader = struct {
    tools: bool,
    state: State,
    previous: State = .content,
    after_call: bool = false,
    held: std.ArrayList(u8) = .empty,
    call: std.ArrayList(u8) = .empty,

    const State = enum { reasoning, content, call };
    /// `next` null returns to the state the call started in.
    const Marker = struct { text: []const u8, next: ?State };

    /// What a read added.
    const Out = struct {
        content: std.ArrayList(u8) = .empty,
        reasoning: std.ArrayList(u8) = .empty,
        calls: std.ArrayList([]u8) = .empty,

        fn deinit(self: *Out, gpa: std.mem.Allocator) void {
            for (self.calls.items) |c| gpa.free(c);
            self.calls.deinit(gpa);
            self.reasoning.deinit(gpa);
            self.content.deinit(gpa);
        }
    };

    fn deinit(self: *Reader, gpa: std.mem.Allocator) void {
        self.call.deinit(gpa);
        self.held.deinit(gpa);
    }

    fn markers(self: *const Reader) []const Marker {
        const think_end: Marker = .{ .text = "</think>", .next = .content };
        const call_start: Marker = .{ .text = "<tool_call>", .next = .call };
        return switch (self.state) {
            .reasoning => if (self.tools) &.{ think_end, call_start } else &.{think_end},
            .content => if (self.tools) &.{call_start} else &.{},
            .call => &.{.{ .text = "</tool_call>", .next = null }},
        };
    }

    /// Reads `bytes`, holding back a tail that could start a marker.
    fn feed(self: *Reader, gpa: std.mem.Allocator, bytes: []const u8, out: *Out) !void {
        try self.held.appendSlice(gpa, bytes);
        const text = self.held.items;
        var pos: usize = 0;
        while (true) {
            var found: ?struct { index: usize, marker: Marker } = null;
            var hold: usize = 0;
            for (self.markers()) |m| {
                if (std.mem.indexOf(u8, text[pos..], m.text)) |i| {
                    if (found == null or i < found.?.index) found = .{ .index = i, .marker = m };
                }
                hold = @max(hold, partialMarkerLen(text[pos..], m.text));
            }
            const f = found orelse {
                try self.add(gpa, text[pos .. text.len - hold], out);
                pos = text.len - hold;
                break;
            };
            try self.add(gpa, text[pos..][0..f.index], out);
            pos += f.index + f.marker.text.len;
            const to = f.marker.next orelse self.previous;
            if (self.state == .call) try self.close(gpa, out);
            // mlx-lm drops the newlines after a block: a call, or with tools
            // the reasoning (without tools, content stays literal).
            self.after_call = to == .content and (self.state == .call or (self.state == .reasoning and self.tools));
            self.previous = self.state;
            self.state = to;
        }
        std.mem.copyForwards(u8, self.held.items, text[pos..]);
        self.held.items.len -= pos;
    }

    /// Only an explicit closing marker can publish a tool call.
    fn finish(self: *Reader, gpa: std.mem.Allocator, out: *Out) !void {
        if (self.state != .call) try self.add(gpa, self.held.items, out);
        self.held.clearRetainingCapacity();
    }

    fn add(self: *Reader, gpa: std.mem.Allocator, text: []const u8, out: *Out) !void {
        switch (self.state) {
            .reasoning => try out.reasoning.appendSlice(gpa, text),
            .call => try self.call.appendSlice(gpa, text),
            .content => {
                var t = text;
                if (self.after_call) {
                    while (t.len > 0 and (t[0] == '\r' or t[0] == '\n')) t = t[1..];
                    if (t.len > 0) self.after_call = false;
                }
                try out.content.appendSlice(gpa, t);
            },
        }
    }

    fn close(self: *Reader, gpa: std.mem.Allocator, out: *Out) !void {
        const t = qwen4_chat.trim(self.call.items);
        if (t.len > 0) {
            const owned = try gpa.dupe(u8, t);
            errdefer gpa.free(owned);
            try out.calls.append(gpa, owned);
        }
        self.call.clearRetainingCapacity();
    }

    /// The longest tail of `text` that starts `marker`.
    fn partialMarkerLen(text: []const u8, marker: []const u8) usize {
        var n = @min(text.len, marker.len - 1);
        while (n > 0) : (n -= 1) if (std.mem.endsWith(u8, text, marker[0..n])) return n;
        return 0;
    }
};

/// The response as it is generated, for JSON and SSE alike: each step's new
/// tokens are decoded, text a stop sequence could still start is held back,
/// and the rest goes through the Reader. With `sse` set, each piece is
/// streamed as it is read.
const Output = struct {
    gpa: std.mem.Allocator,
    tok: *const Tokenizer,
    stop: []const []const u8,
    /// The offered tools, which type the calls' arguments.
    tools: std.json.Value,
    reader: Reader,
    endpoint: api_request.Endpoint = .chat,
    single_tool: bool = false,
    thinking: bool = false,
    prompt: []const u32,
    detector: ?repetition.Detector,
    max_thinking_tokens: ?u32 = null,
    thinking_transition: []const u8 = "",
    context_room: usize = 0,
    replay_thought: bool = false,
    transition_tokens: u32 = 0,
    thinking_window: ?struct { limit: usize, last: usize, reserved: bool } = null,
    block_start: usize = 0,
    hit: ?repetition.Hit = null,
    loop: ?repetition.Report = null,
    tool_loop: ?@import("../api/tool_loop.zig").Report = null,
    collapsed_tokens: usize = 0,
    evidence: ?struct { file: *LoopLog, request_id: u64, started_unix_ms: i64 } = null,
    sse: ?struct { stream: *http.BodyWriter, metadata: *api_response.Stream } = null,
    pending: std.ArrayList(u8) = .empty,
    consumed: usize = 0,
    fed: usize = 0,
    /// Prompt tokens the prefix cache restored, for the usage.
    cached: usize = 0,
    cache_write_tokens: usize = 0,
    stop_seen: bool = false,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(api_response.ToolCall) = .empty,

    fn deinit(self: *Output) void {
        for (self.calls.items) |*c| c.deinit(self.gpa);
        self.calls.deinit(self.gpa);
        self.reasoning.deinit(self.gpa);
        self.content.deinit(self.gpa);
        self.pending.deinit(self.gpa);
        self.reader.deinit(self.gpa);
    }

    fn sink(self: *Output) Sink {
        return .{ .context = self, .emit = emit, .stopped = stopped };
    }

    fn emit(context: *anyopaque, generated: []const u32) anyerror!void {
        const self: *Output = @ptrCast(@alignCast(context));
        if (self.stop_seen) return;
        // consume() delivers every new ID in order, including when a whole
        // speculative block becomes available at once.
        const id = generated[generated.len - 1];
        if (id >= self.tok.id_to_token.len) return error.InvalidTokenId;
        const bytes = self.tok.id_to_token[id];
        // A code point can span four byte tokens. At a reserved boundary,
        // retire the job before starting one we might have to cut in half.
        if (self.thinking_window) |window| {
            if (window.reserved and self.consumed + 3 >= window.limit and
                self.reader.state == .reasoning and self.calls.items.len == 0 and
                !std.unicode.utf8ValidateSlice(bytes) and std.unicode.utf8ValidateSlice(self.pending.items))
            {
                self.hit = .{ .reason = .reasoning_budget, .at_token = self.consumed };
                return;
            }
        }
        self.consumed += 1;
        try self.pending.appendSlice(self.gpa, bytes);
        const previous = self.reader.state;
        const d = stop_sequences.streamEmitDecision(self.pending.items, self.stop);
        self.stop_seen = d.stop_seen;
        if (d.emit_len != 0) {
            var piece: Reader.Out = .{};
            defer piece.deinit(self.gpa);
            try self.reader.feed(self.gpa, self.pending.items[0..d.emit_len], &piece);
            self.fed += d.emit_len;
            std.mem.copyForwards(u8, self.pending.items, self.pending.items[d.emit_len..]);
            self.pending.items.len -= d.emit_len;
            try self.publish(&piece);
        }
        if (self.stop_seen or (self.detector == null and self.thinking_window == null)) return;
        if (previous != self.reader.state) {
            self.block_start = generated.len;
            if (self.detector) |*guard| guard.* = .{};
            return;
        }
        // A token can carry only the first bytes of a character. Wait for
        // the next complete character before ending a block or inserting text.
        if (self.pending.items.len != 0 and !std.unicode.utf8ValidateSlice(self.pending.items)) return;
        const text = switch (self.reader.state) {
            .reasoning => self.reasoning.items,
            .content => self.content.items,
            .call => self.reader.call.items,
        };
        const reasoning = self.reader.state == .reasoning;
        if (self.detector) |*guard| {
            if (guard.check(generated[self.block_start..], reasoning, text, self.prompt)) |p| {
                self.hit = .{ .period = p, .at_token = self.consumed };
                return;
            }
        }
        const window = self.thinking_window orelse return;
        // A split character or client stop can straddle the limit. Wait
        // for that boundary without spending the last two slots on a retry.
        if (self.consumed < window.limit or self.consumed > window.last) return;
        if (self.pending.items.len != 0 and (!window.reserved or self.consumed < window.last)) return;
        if (reasoning and self.calls.items.len == 0) {
            self.hit = .{ .reason = .reasoning_budget, .at_token = self.consumed };
        }
    }

    fn stopped(context: *anyopaque) bool {
        const self: *Output = @ptrCast(@alignCast(context));
        return self.stop_seen or self.hit != null;
    }

    fn consume(self: *Output, job: *batch.Request) !api_response.Completion {
        return self.consumeWith(job, batch.Request.submit);
    }

    fn hasAnswer(self: *const Output) bool {
        return self.calls.items.len != 0 or qwen4_chat.trim(self.content.items).len != 0;
    }

    fn canCloseThought(self: *const Output, job: *const batch.Request, n: usize) bool {
        // With the cycle guard off, only an explicit budget can trigger a close.
        if (self.detector == null and self.hit == null) return false;
        if (self.reader.state != .reasoning or self.hasAnswer()) return false;
        if (n + 1 >= job.out.len or self.stop_seen or stop_sequences.generatedEndsWith(job.out[0..n], job.stop_tokens)) return false;
        // A stop prefix can temporarily hide a completed thought or tool
        // call from the reader. Let finish release those bytes first.
        if (self.pending.items.len != 0) {
            if (!std.unicode.utf8ValidateSlice(self.pending.items)) return false;
            for (self.reader.markers()) |m| {
                if (std.mem.indexOf(u8, self.pending.items, m.text) != null or
                    (self.reader.held.items.len > 0 and std.mem.startsWith(u8, m.text, self.reader.held.items) and
                        std.mem.startsWith(u8, self.pending.items, m.text[self.reader.held.items.len..]))) return false;
            }
        }
        return true;
    }

    const Submit = fn (*batch.Request) anyerror!u32;

    /// Reserve the entire paragraph inside the existing thought budget.
    /// Leave at least one model token. Client stops take precedence.
    fn transitionIds(self: *const Output, limit: usize) ![]const u32 {
        if (self.thinking_transition.len == 0 or limit < 2) return &.{};
        const text = try std.mem.concat(self.gpa, u8, &.{ "\n\n", self.thinking_transition, "</think>" });
        defer self.gpa.free(text);
        if (stop_sequences.apply(text, self.stop).stopped) return &.{};
        const ids = try self.tok.encode(self.gpa, text[0 .. text.len - "</think>".len]);
        if (ids.len < limit) return ids;
        self.gpa.free(ids);
        return &.{};
    }

    fn consumeWith(self: *Output, job: *batch.Request, comptime submit: Submit) !api_response.Completion {
        var transition: []const u32 = &.{};
        defer self.gpa.free(transition);
        if (self.thinking) {
            const limit = repetition.thinkingLimit(job.out.len, .{
                .max_tokens = self.max_thinking_tokens,
                .tools = self.reader.tools,
                .guard = self.detector != null,
            });
            if (limit != null or self.detector != null)
                transition = try self.transitionIds(limit orelse job.out.len -| 2);
            if (limit) |l| self.thinking_window = .{
                .limit = l - transition.len,
                .last = if (transition.len == 0) job.out.len - 2 else l,
                .reserved = transition.len != 0,
            };
        }
        _ = try job.consume(self.sink());
        const n = self.consumed;
        // The worker consumes EOS without publishing it. A short first pass
        // still in reasoning can therefore end without ever hitting a guard.
        // Never override a client stop, or retry after a complete tool call.
        if (self.canCloseThought(job, n)) {
            self.loop = .{};
            const hit = self.hit orelse repetition.Hit{ .reason = .unclosed_thought, .at_token = n };
            try self.closeThought(job, n, hit, transition, submit);
        }
        if (self.hit) |stop| {
            if (self.loop == null) self.loop = .{};
            self.loop.?.stopped = stop;
        }
        var result = try self.finish(job.out[0..self.consumed], job.ids.len + self.collapsed_tokens, @intCast(job.out.len), job.stop_tokens);
        if (job.selection.sampler) |sampler| {
            if (sampler.options.stochastic()) result.sample_seed = sampler.initial;
        }
        return result;
    }

    /// With tools enabled the reader consumes matched tool tags. A closing
    /// tag left in reasoning at EOS has no opener. Keep it in the transcript
    /// and usage. Omit it from the context used for the retry.
    /// Only omit a trailing run of whole tokens. Never infer a tool or cut
    /// off a quote while the model is still generating.
    fn retryThought(self: *const Output, ids: []const u32) []const u32 {
        if (!self.reader.tools or self.reader.held.items.len != 0 or self.pending.items.len != 0) return ids;
        const text = self.reasoning.items;
        const tool = "</tool_call>";
        const function = "</function>";
        const param = "</parameter>";
        var prefix = std.mem.trimEnd(u8, text, " \r\n\t");
        if (!std.mem.endsWith(u8, prefix, tool)) return ids;
        prefix = std.mem.trimEnd(u8, prefix[0 .. prefix.len - tool.len], " \r\n\t");
        if (std.mem.endsWith(u8, prefix, function)) {
            prefix = std.mem.trimEnd(u8, prefix[0 .. prefix.len - function.len], " \r\n\t");
            // The orphaned first parameter closer can be followed by
            // complete parameter blocks, e.g. a timeout and a directory.
            while (std.mem.endsWith(u8, prefix, param)) {
                prefix = prefix[0 .. prefix.len - param.len];
                const open = std.mem.lastIndexOf(u8, prefix, "<parameter=") orelse break;
                if (std.mem.indexOf(u8, prefix[open..], param) != null) break;
                const prior = std.mem.trimEnd(u8, prefix[0..open], " \r\n\t");
                if (!std.mem.endsWith(u8, prior, param)) break;
                prefix = prior;
            }
        }
        var tail = text[prefix.len..];
        var n = ids.len;
        while (n != 0 and tail.len != 0) {
            n -= 1;
            const piece = self.tok.id_to_token[ids[n]];
            if (!std.mem.endsWith(u8, tail, piece)) return ids;
            tail = tail[0 .. tail.len - piece.len];
        }
        return if (tail.len == 0) ids[0..n] else ids;
    }

    /// A generated BPE split need not be the split the template will encode.
    /// Both thought markers are single special tokens, so only the text
    /// between them needs re-rendering. Never change a client's stop or
    /// consume answer space to accommodate a longer encoding.
    fn transitionThought(self: *const Output, n: usize, transition: []const u32) !?[]u32 {
        const suffix = try self.tok.decode(self.gpa, transition);
        defer self.gpa.free(suffix);
        const text = try std.mem.concat(self.gpa, u8, &.{
            self.reasoning.items, self.reader.held.items, self.pending.items, suffix, "</think>",
        });
        defer self.gpa.free(text);
        const tail = text[self.reasoning.items.len + self.reader.held.items.len ..];
        if (stop_sequences.apply(tail, self.stop).stopped) return null;
        var rendered: std.ArrayList(u8) = .empty;
        defer rendered.deinit(self.gpa);
        try qwen4_chat.appendThought(self.gpa, &rendered, text[0 .. text.len - "</think>".len]);
        const ids = try self.tok.encode(self.gpa, rendered.items);
        if (ids.len <= n + transition.len + self.context_room) return ids;
        self.gpa.free(ids);
        return null;
    }

    fn closeThought(self: *Output, job: *batch.Request, n: usize, hit: repetition.Hit, transition: []const u32, comptime submit: Submit) !void {
        // The reader may be behind an in-flight decode or a partially
        // consumed speculative round. consume stopped and retired that job.
        // Only consider accepted IDs, never the worker's lookahead.
        const last = if (self.thinking_window) |w| w.last else job.out.len - 2;
        // An unexpected EOS may need an orphaned tool suffix removed.
        // That repair has no relationship to a thinking limit or cycle.
        const eligible = hit.reason == .reasoning_budget or hit.reason == .repetition;
        const rendered = if (eligible and transition.len != 0 and n + transition.len <= last)
            try self.transitionThought(n, transition)
        else
            null;
        defer if (rendered) |ids| self.gpa.free(ids);
        const thought = rendered orelse if (hit.reason == .unclosed_thought) self.retryThought(job.out[0..n]) else job.out[0..n];
        const end = n + if (rendered != null) transition.len else 0;
        if (rendered != null) @memcpy(job.out[n..end], transition);
        job.out[end] = for (self.tok.special_tokens) |t| {
            if (std.mem.eql(u8, t.content, "</think>")) break t.id;
        } else return error.InvalidThinkingMarker;
        self.hit = null;
        self.loop.?.closed_thinking = hit;
        self.thinking_window = null;
        // Feed synthetic IDs through the ordinary stream and accounting
        // path. They cannot themselves trigger a second repetition.
        if (rendered != null) {
            const guarded = self.detector != null;
            self.detector = null;
            for (n..end) |i| try emit(self, job.out[0 .. i + 1]);
            if (guarded) self.detector = .{};
            self.transition_tokens = @intCast(end - n);
        }
        try emit(self, job.out[0 .. end + 1]);
        if (self.stop_seen) return;
        self.block_start = 0;
        if (self.detector) |*guard| guard.* = .{};
        const ids = try std.mem.concat(self.gpa, u32, &.{ job.ids, thought, job.out[end .. end + 1] });
        defer self.gpa.free(ids);
        if (job.selection.sampler) |sampler| sampler.reset(job.ids, job.out[0 .. end + 1]);
        var rest: batch.Request = .{
            .engine = job.engine,
            .socket = job.socket,
            .ids = ids,
            .original_prompt_len = job.ids.len,
            .replay_thought = self.replay_thought and hit.reason != .unclosed_thought,
            // Only the first prediction after an inserted </think> must
            // continue. A natural closer stays in the original request.
            .selection = .{ .sampler = job.selection.sampler, .suppress_eos = true },
            .out = job.out[end + 1 ..],
            .stop_tokens = job.stop_tokens,
        };
        _ = try submit(&rest);
        defer {
            rest.close();
            job.includeContinuation(&rest);
        }
        _ = try rest.consume(self.sink());
    }

    /// Reads the rest of the output, cut at a stop sequence, and closes it.
    fn finish(self: *Output, generated: []const u32, prompt_tokens: usize, max_new: u32, stop_tokens: []const []const u32) !api_response.Completion {
        const decoded = try self.tok.decode(self.gpa, generated);
        defer self.gpa.free(decoded);
        const cut = stop_sequences.apply(decoded, self.stop);
        var piece: Reader.Out = .{};
        defer piece.deinit(self.gpa);
        try self.reader.feed(self.gpa, cut.text[@min(self.fed, cut.text.len)..], &piece);
        try self.reader.finish(self.gpa, &piece);
        try self.publish(&piece);
        const hit_max = self.hit == null and generated.len == max_new and !cut.stopped and !stop_sequences.generatedEndsWith(generated, stop_tokens);
        // A client stop may deliberately cut all text, even on token one.
        // Only a user-supplied delimiter sets sequence. Internal stops such
        // as the single-call sentinel must not hide a malformed empty turn.
        if (cut.sequence == null and !hit_max and self.hit == null and !self.hasAnswer()) {
            if (self.loop == null) self.loop = .{};
            self.loop.?.stopped = .{ .reason = .no_answer, .at_token = generated.len };
        }
        if (self.evidence) |trace| {
            if (self.loop) |report| trace.file.record(self.gpa, .{
                .request_id = trace.request_id,
                .started_unix_ms = trace.started_unix_ms,
                .endpoint = @tagName(self.endpoint),
                .output_tokens = generated.len,
                .end_channel = @tagName(self.reader.state),
                .peregrine_loop = report,
                .reply = cut.text,
            });
        }
        return .{
            .text = self.content.items,
            .prompt_tokens = prompt_tokens,
            .completion_tokens = generated.len,
            .stop_sequence = cut.sequence,
            .hit_max = hit_max,
            .loop = self.loop,
            .tool_loop = self.tool_loop,
            .tool_calls = self.calls.items.len,
            .stopped_in_reasoning = self.hit != null and self.reader.state == .reasoning,
            .cached_tokens = self.cached,
            .cache_write_tokens = self.cache_write_tokens,
            .thinking_transition_tokens = if (self.thinking_transition.len != 0) self.transition_tokens else null,
            .reasoning_tokens = if (self.thinking) api_response.reasoningTokens(self.tok, generated, if (self.reader.tools) .qwen4_tools else .qwen4) else 0,
        };
    }

    fn publish(self: *Output, piece: *const Reader.Out) !void {
        if (self.single_tool and self.calls.items.len != 0) return;
        try self.content.appendSlice(self.gpa, piece.content.items);
        try self.reasoning.appendSlice(self.gpa, piece.reasoning.items);
        const first = self.calls.items.len;
        for (piece.calls.items) |text| {
            var call = try qwen4_chat.parseToolCall(self.gpa, text, self.tools, self.calls.items.len) orelse continue;
            errdefer call.deinit(self.gpa);
            try self.calls.append(self.gpa, call);
            if (self.single_tool) {
                self.stop_seen = true;
                break;
            }
        }
        const sse = self.sse orelse return;
        if (piece.reasoning.items.len > 0) try api_response.writeSseReasoning(self.gpa, sse.stream, sse.metadata, piece.reasoning.items);
        if (piece.content.items.len > 0) try api_response.writeSseContent(self.gpa, sse.stream, sse.metadata, piece.content.items);
        for (self.calls.items[first..], first..) |call, i| try api_response.writeSseToolCall(self.gpa, sse.stream, sse.metadata, call, i);
        if (piece.reasoning.items.len > 0 or piece.content.items.len > 0 or self.calls.items.len > first) try api_response.flushSse(sse.stream);
    }
};

/// Called on the connection after the worker retires the job. Decode time
/// covers the worker's decode interval, TTFT includes setup and queueing.
fn recordJob(metric: *metrics_mod.Request, job: *const batch.Request, consumed: usize) void {
    if (!job.done) return; // rejected before enqueue
    const r = &metric.record;
    metric.setCacheSnapshot(job.occupancy);
    r.setup_ms = ms(job.queued_ns -| r.started_mono_ns);
    const start = if (job.started_ns != 0) job.started_ns else job.finished_ns;
    r.queue_ms = ms(start -| job.queued_ns);
    r.prefill_ms = ms(job.admitted_ns -| start);
    if (job.decision != null) return;

    // An interrupted prefill has no known usage. A text stop can leave
    // the worker ahead of the connection, so count the consumed prefix.
    const cached = job.cached orelse return;
    const n: u32 = @intCast(consumed);
    const model_tokens: u32 = @intCast(job.ids.len);
    r.prompt_tokens = model_tokens + r.tool_loop_collapsed_tokens;
    r.reuse_tokens = cached;
    r.computed_tokens = model_tokens - cached;
    r.generated_tokens = n;
    r.batch_size = job.peak_batch;
    if (n != 0) r.ttft_ms = ms(job.first_ns -| r.started_mono_ns);
    r.decode_ms = ms(job.finished_ns -| job.admitted_ns);
    r.verify_rounds = job.rounds;
    r.draft_probes = job.probes;
    r.draft_paused_tokens = job.paused_tokens;
    r.draft_retired_tokens = job.retired_tokens;
    r.continuation_prefill_ms = ms(job.continuation_prefill_ns);
    r.continuation_computed_tokens = job.continuation_computed_tokens;
    if (r.decode_ms > 0) r.tok_s = @as(f64, @floatFromInt(n)) * 1000 / r.decode_ms;
    if (n > 1 and job.first_ns != 0 and job.finished_ns > job.first_ns) {
        r.itl_ms = ms(job.finished_ns - job.first_ns) / @as(f64, @floatFromInt(n - 1));
        r.emit_tok_s = 1000 / r.itl_ms;
    }
    // Each verify round replaces several serial steps. Include the seed
    // and any serial/batched suffix after a handoff. The verifier can
    // count EOS among its emitted tokens, whereas generation excludes it.
    r.decode_steps = if (job.rounds == 0) n else job.rounds + @max(1, n -| job.emitted);
    if (r.decode_steps != 0) r.tokens_per_step = @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(r.decode_steps));
    if (job.attempted != 0) {
        metric.setMode(.dflash);
        r.accepted = job.accepted;
        r.attempted = job.attempted;
        r.acceptance = @as(f64, @floatFromInt(job.accepted)) / @as(f64, @floatFromInt(job.attempted));
    } else if (job.rounds != 0) metric.setMode(.speculative);
}

fn chat(req: *http.Server.Request, ctx: *Context, params: *const api_request.ChatParams, socket: std.posix.fd_t, metric: *metrics_mod.Request) !void {
    const gpa = ctx.gpa;
    const ids = try ctx.tok.encode(gpa, params.prompt);
    defer gpa.free(ids);
    // Context admission and usage describe the client's full history.
    // Only model IDs reach the batch, cache, sampler and thought retry.
    const collapsed_tokens = try params.collapsedTokens(gpa, ctx.tok);
    const input_tokens = ids.len + collapsed_tokens;
    const max_new = try generation_limits.effectiveMaxNewTokens(input_tokens, params.max_new_tokens, ctx.options.max_total_tokens);
    metric.record.max_new_tokens = max_new;
    const gen = try gpa.alloc(u32, max_new);
    defer gpa.free(gen);
    const stop_tokens = try params.encodeStops(gpa, ctx.tok);
    defer stop_sequences.freeTokenSequences(gpa, stop_tokens);
    const thinking = !params.thinking_disabled;
    var tools: ?std.json.Parsed(std.json.Value) = if (params.tools) |t| try std.json.parseFromSlice(std.json.Value, gpa, t, .{}) else null;
    defer if (tools) |*t| t.deinit();
    var out: Output = .{
        .gpa = gpa,
        .tok = ctx.tok,
        .stop = params.stop,
        .tools = if (tools) |t| t.value else .null,
        .reader = .{ .tools = tools != null, .state = if (thinking) .reasoning else .content },
        .endpoint = params.endpoint,
        .single_tool = params.tool_mode == .single,
        .thinking = thinking,
        .prompt = ids,
        .max_thinking_tokens = params.max_thinking_tokens,
        .thinking_transition = params.thinking_transition,
        .context_room = ctx.options.max_total_tokens - input_tokens - max_new,
        .replay_thought = !params.drop_reasoning_history and params.tool_loop == null,
        .detector = if (params.repetition_guard) .{} else null,
        .tool_loop = params.tool_loop,
        .collapsed_tokens = collapsed_tokens,
        .evidence = if (ctx.loop_log) |*file| .{
            .file = file,
            .request_id = metric.record.request_id,
            .started_unix_ms = metric.record.started_unix_ms,
        } else null,
    };
    defer out.deinit();

    // A refusal during admission or prefill is still a plain HTTP error.
    var job: batch.Request = .{ .engine = &ctx.engine, .socket = socket, .ids = ids, .out = gen, .stop_tokens = stop_tokens };
    var sampler: Sampler = undefined;
    if (params.sampling.enabled()) {
        const sampling = params.samplerOptions(ctx.options.base_seed);
        sampler = try Sampler.init(gpa, ctx.io, sampling, inventory.vocab, ids);
        job.selection.sampler = &sampler;
        if (sampling.stochastic()) {
            metric.record.sampled = true;
            if (params.tool_loop) |loop| {
                metric.record.tool_loop_turns = loop.identical_turns;
                metric.record.tool_loop_collapsed_turns = loop.collapsed_turns;
                metric.record.tool_loop_collapsed_tokens = @intCast(collapsed_tokens);
            }
            metric.setMode(.sampled);
        }
    }
    defer if (job.selection.sampler != null) sampler.deinit(gpa);
    defer recordJob(metric, &job, out.consumed);
    out.cached = try job.submit();
    out.cache_write_tokens = job.cache_write_tokens;
    defer job.close();

    if (!params.stream) {
        const c = try out.consume(&job);
        metric.setReply(c);
        ctx.status.chatUsage(c.prompt_tokens, c.completion_tokens);
        return api_response.respondJsonOutput(gpa, req, params, c, .{
            .content = out.content.items,
            .reasoning_content = if (thinking) out.reasoning.items else null,
            .tool_calls = out.calls.items,
        });
    }

    var encoder = try api_response.Stream.init(gpa, params, input_tokens);
    defer encoder.deinit(gpa);
    const metadata = &encoder;
    var body_buf: [16 * 1024]u8 = undefined;
    var stream = try req.respondStreaming(&body_buf, .{ .respond_options = .{ .keep_alive = false, .extra_headers = &api_response.sse_ct } });
    out.sse = .{ .stream = &stream, .metadata = metadata };
    streamChat(&out, &job, params.stream_include_usage, &ctx.status, metric) catch |e| {
        metric.record.error_kind = metrics_mod.errorKind(e);
        if (e == error.WriteFailed or e == error.ConnectionResetByPeer) return e;
        try api_response.writeSseError(&stream, metadata, e);
    };
    try api_response.writeSseDone(&stream, metadata);
    // end() can finish the body and then fail flushing to a disconnected
    // client. Never retry it or send a second response on that socket.
    try stream.end();
}

/// Answers a System One request on the engine's worker, which reads each
/// question's option logits; normalizing them stays on this thread.
fn decide(req: *http.Server.Request, ctx: *Context, request: *const systemone.Request, socket: std.posix.fd_t, metric: *metrics_mod.Request) !void {
    const gpa = ctx.gpa;
    metric.record.questions = @intCast(request.questions.len);
    var answers = try answer(ctx, request, socket, metric);
    defer answers.deinit(gpa);
    ctx.status.decisionUsage(answers.input_tokens);
    const body = try systemone.writeResponse(gpa, api_response.served.id, request, answers.probabilities, answers.input_tokens);
    defer gpa.free(body);
    try req.respond(body, .{ .keep_alive = true, .extra_headers = &api_response.json_ct });
}

/// Each question's option probabilities, in question and option order.
const Answers = struct {
    flat: []f64,
    probabilities: [][]const f64,
    input_tokens: usize,

    fn deinit(self: *Answers, gpa: std.mem.Allocator) void {
        gpa.free(self.flat);
        gpa.free(self.probabilities);
    }
};

fn answer(ctx: *Context, request: *const systemone.Request, socket: std.posix.fd_t, metric: *metrics_mod.Request) !Answers {
    const gpa = ctx.gpa;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var option_count: usize = 0;
    for (request.questions) |q| option_count += q.options.len;
    var out: Answers = .{ .flat = try gpa.alloc(f64, option_count), .probabilities = undefined, .input_tokens = 0 };
    errdefer gpa.free(out.flat);
    out.probabilities = try gpa.alloc([]const f64, request.questions.len);
    errdefer gpa.free(out.probabilities);

    // The worker sees only misses. Each carries its own output destination,
    // so clients can reorder or rename questions and reuse individual ones.
    const Miss = struct { key: DecisionCache.Key, dest: []f64 };
    var misses: [systemone.max_questions]Miss = undefined;
    var suffixes: [systemone.max_questions][]const u32 = undefined;
    var labels: [systemone.max_questions][]const u32 = undefined;
    var count: usize = 0;
    var at: usize = 0;
    var prefix_tokens: usize = 0;
    var reused: usize = 0;
    var missing_values: usize = 0;
    var owner: DecisionCache.Pending = .{};
    defer ctx.decisions.release(ctx.io, &owner);
    questions: for (request.questions, out.probabilities) |q, *probabilities| {
        const ids = try a.alloc(u32, q.options.len);
        for (ids, q.options) |*id, o| id.* = ctx.label_ids[systemone.labelIndex(o.label)];
        const key = DecisionCache.Key{ .prefix = request.prefix, .suffix = q.suffix, .labels = ids, .temperature = q.temperature };
        const dest = out.flat[at..][0..ids.len];
        at += ids.len;
        probabilities.* = dest;
        // Duplicate questions use a single score vector. Keep their
        // original names, option keys and logical input-token accounting.
        for (misses[0..count], suffixes[0..count]) |prior, suffix| {
            if (!key.eql(prior.key)) continue;
            probabilities.* = prior.dest;
            out.input_tokens += suffix.len;
            reused += suffix.len;
            continue :questions;
        }
        if (ctx.decisions.lookup(ctx.io, key, dest, &owner)) |usage| {
            prefix_tokens = usage.prefix;
            out.input_tokens += usage.suffix;
            reused += usage.suffix;
            metric.record.cached_questions += 1;
            continue;
        }
        suffixes[count] = try ctx.tok.encode(a, q.suffix);
        out.input_tokens += suffixes[count].len;
        labels[count] = ids;
        misses[count] = .{ .key = key, .dest = dest };
        missing_values += ids.len;
        count += 1;
    }
    if (count != 0) {
        const prefix = try ctx.tok.encode(a, request.prefix);
        prefix_tokens = prefix.len;
        const all = count == request.questions.len;
        const logits = if (all) out.flat else try a.alloc(f64, missing_values);
        const decision: batch.Decision = .{ .prefix = prefix, .suffixes = suffixes[0..count], .labels = labels[0..count], .logits = logits };
        if (decision.capacity() > ctx.options.max_total_tokens) return error.DecisionTooLong;
        var job: batch.Request = .{ .engine = &ctx.engine, .socket = socket, .ids = prefix, .out = &.{}, .stop_tokens = &.{}, .decision = &decision };
        defer recordJob(metric, &job, 0);
        reused += job.submit() catch |e| return switch (e) {
            error.ContextTooLarge => error.DecisionTooLong,
            else => e,
        };
        job.close();
        at = 0;
        for (misses[0..count]) |m| {
            if (!all) @memcpy(m.dest, logits[at..][0..m.dest.len]);
            at += m.dest.len;
            systemone.normalize(m.dest, m.key.temperature);
            for (m.dest) |v| if (std.math.isNan(v)) return error.InvalidModelOutput;
        }
        for (misses[0..count], suffixes[0..count]) |m, suffix|
            ctx.decisions.put(ctx.io, m.key, m.dest, .{ .prefix = prefix_tokens, .suffix = suffix.len });
    } else {
        // No job was enqueued. Charge the shared prefix once, as in usage.
        reused += prefix_tokens;
        metric.setCacheSnapshot(ctx.engine.snapshot().cache);
    }
    out.input_tokens += prefix_tokens;
    metric.setPromptStats(@intCast(out.input_tokens), 0, @intCast(reused), @intCast(out.input_tokens - reused));
    return out;
}

/// The yev format when the checkpoint ships yev's calibration.json, whose
/// per-type temperatures it reads; the plain format otherwise.
fn decisionFormat(gpa: std.mem.Allocator, io: Io, model_dir: []const u8) !systemone.Format {
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{});
    defer dir.close(io);
    const bytes = dir.readFileAlloc(io, "calibration.json", gpa, .limited(1 << 20)) catch |e| switch (e) {
        error.FileNotFound => return .plain,
        else => return e,
    };
    defer gpa.free(bytes);
    return systemone.formatFromCalibration(gpa, bytes);
}

/// The token of each of systemone.label_texts. Fails when one is more than
/// one token, so the server refuses to start rather than every request.
fn labelIds(gpa: std.mem.Allocator, tok: *const Tokenizer) ![systemone.label_texts.len]u32 {
    var out: [systemone.label_texts.len]u32 = undefined;
    for (systemone.label_texts, &out) |text, *id| {
        const ids = try tok.encode(gpa, text);
        defer gpa.free(ids);
        if (ids.len != 1) return error.MultiTokenDecisionLabel;
        id.* = ids[0];
    }
    return out;
}

fn streamChat(out: *Output, job: *batch.Request, include_usage: bool, status: *Status, metric: *metrics_mod.Request) !void {
    const sse = out.sse.?;
    try api_response.writeSseRole(out.gpa, sse.stream, sse.metadata);
    try api_response.flushSse(sse.stream);
    const c = try out.consume(job);
    metric.setReply(c);
    try api_response.writeSseFinish(out.gpa, sse.stream, sse.metadata, api_response.finishReason(c), c, include_usage);
    status.chatUsage(c.prompt_tokens, c.completion_tokens);
}

test "chat metrics account for an interrupted prefill, speculative EOS and handoff" {
    var state = metrics_mod.MetricsState.init(std.testing.io);
    var metric = state.beginRequest(16);
    const start = metric.record.started_mono_ns;
    var job: batch.Request = .{
        .engine = undefined,
        .socket = -1,
        .ids = &.{ 1, 2, 3 },
        .out = &.{},
        .stop_tokens = &.{},
        .done = true,
        .queued_ns = start + std.time.ns_per_ms,
        .started_ns = start + 3 * std.time.ns_per_ms,
        .finished_ns = start + 19 * std.time.ns_per_ms,
        .occupancy = std.mem.zeroes(metrics_mod.CacheSnapshot),
    };
    recordJob(&metric, &job, 0);
    try std.testing.expectEqual(0, metric.record.prompt_tokens);
    try std.testing.expectEqual(0, metric.record.ttft_ms);
    job.admitted_ns = start + 7 * std.time.ns_per_ms;
    job.first_ns = start + 9 * std.time.ns_per_ms;
    job.cached = 2;
    job.rounds = 2;
    job.emitted = 5;
    job.attempted = 7;
    job.accepted = 3;
    recordJob(&metric, &job, 5); // seed and four visible tokens plus a discarded EOS
    try std.testing.expectEqual(3, metric.record.decode_steps);
    try std.testing.expectEqual(2, metric.record.queue_ms);
    try std.testing.expectEqual(4, metric.record.prefill_ms);
    try std.testing.expectEqual(9, metric.record.ttft_ms);
    try std.testing.expectEqual(12, metric.record.decode_ms);
    try std.testing.expectEqual(1, metric.record.computed_tokens);
    metric.record.tool_loop_collapsed_tokens = 30;
    recordJob(&metric, &job, 10); // seed, five speculative outputs, four in batch
    try std.testing.expectEqual(7, metric.record.decode_steps);
    try std.testing.expectEqual(33, metric.record.prompt_tokens);
    try std.testing.expectEqual(2, metric.record.reuse_tokens);
    try std.testing.expectEqual(1, metric.record.computed_tokens);

    var continuation = job;
    continuation.ids = &.{ 1, 2, 3, 4, 5, 6 };
    continuation.cached = 4;
    continuation.started_ns = start + 20 * std.time.ns_per_ms;
    continuation.admitted_ns = start + 25 * std.time.ns_per_ms;
    continuation.finished_ns = start + 30 * std.time.ns_per_ms;
    continuation.probes = 1;
    continuation.paused_tokens = 3;
    continuation.retired_tokens = 2;
    job.includeContinuation(&continuation);
    recordJob(&metric, &job, 15);
    try std.testing.expectEqual(1, metric.record.draft_probes);
    try std.testing.expectEqual(3, metric.record.draft_paused_tokens);
    try std.testing.expectEqual(2, metric.record.draft_retired_tokens);
    try std.testing.expectEqual(4, metric.record.verify_rounds);
    try std.testing.expectEqual(2, metric.record.continuation_computed_tokens);
    try std.testing.expectEqual(5, metric.record.continuation_prefill_ms);
    try std.testing.expectEqual(23, metric.record.decode_ms);
    try std.testing.expectEqual(1, metric.record.computed_tokens);
}

test "Qwen4 tokenizes tags quoted in user source like mlx-lm" {
    const gpa = std.testing.allocator;
    // The two delimiter declarations from revision-45-edit. The end tags
    // are in the user's code, separate from the assistant's empty thought.
    const params = try api_request.parseQwen4ChatParams(gpa,
        \\{"messages":[{"role":"user","content":"const close = \"</think>\";\nconst close = \"</tool_call>\";"}],"enable_thinking":false}
    , 512, 4096);
    defer params.deinit(gpa);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" ++
            "<|im_start|>user\nconst close = \"</think>\";\nconst close = \"</tool_call>\";<|im_end|>\n" ++
            "<|im_start|>assistant\n<think></think>",
        params.prompt,
    );

    // With the checkpoint, check the entire apply_chat_template result.
    // Splitting a tag into ordinary pieces can even leave the count unchanged.
    const dir = std.c.getenv("PEREGRINE_QWEN4_DIR") orelse return;
    var tok = try Tokenizer.load(gpa, std.testing.io, std.mem.span(dir));
    defer tok.deinit();
    const ids = try tok.encode(gpa, params.prompt);
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(u32, &.{
        248045, 8678,   198,  24342,  286,  4879,   369,   716,    310,    974,    13,  248046, 198,
        248045, 846,    198,  989,    3160, 283,    328,   248069, 4961,   198,    989, 3160,   283,
        328,    248059, 4961, 248046, 198,  248045, 74455, 198,    248068, 248069,
    }, ids);
}

test "Reader splits reasoning, content and tool calls as mlx-lm does" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { text: []const u8, tools: bool, thinking: bool, reasoning: []const u8, content: []const u8, calls: []const []const u8 }{
        .{ .text = "Let me check.\n\n<tool_call>\n<function=f>\n</function>\n</tool_call>\r\n\nDone", .tools = true, .thinking = false, .reasoning = "", .content = "Let me check.\n\nDone", .calls = &.{"<function=f>\n</function>"} },
        .{ .text = "R<tool_call>x</tool_call>\nS</think>A<tool_call>y</tool_call><tool_call>  </tool_call>", .tools = true, .thinking = true, .reasoning = "R\nS", .content = "A", .calls = &.{ "x", "y" } },
        .{ .text = "A<tool_call>\n<function=f>\n", .tools = true, .thinking = false, .reasoning = "", .content = "A", .calls = &.{} },
        .{ .text = "<tool_call>x</tool_call>", .tools = false, .thinking = false, .reasoning = "", .content = "<tool_call>x</tool_call>", .calls = &.{} },
        .{ .text = "R</think>A<think>B</think>C<tool_call", .tools = true, .thinking = true, .reasoning = "R", .content = "A<think>B</think>C<tool_call", .calls = &.{} },
        .{ .text = "R</think>\r\n\n Done", .tools = true, .thinking = true, .reasoning = "R", .content = " Done", .calls = &.{} },
        .{ .text = "R</think>\n<tool_call><function=f></function></tool_call>\nDone", .tools = true, .thinking = true, .reasoning = "R", .content = "Done", .calls = &.{"<function=f></function>"} },
        .{ .text = "R</think>\n\nDone", .tools = false, .thinking = true, .reasoning = "R", .content = "\n\nDone", .calls = &.{} },
    };
    for (cases) |c| for ([_]usize{ c.text.len, 1 }) |step| {
        var reader: Reader = .{ .tools = c.tools, .state = if (c.thinking) .reasoning else .content };
        defer reader.deinit(gpa);
        var out: Reader.Out = .{};
        defer out.deinit(gpa);
        var i: usize = 0;
        while (i < c.text.len) : (i += step) try reader.feed(gpa, c.text[i..@min(i + step, c.text.len)], &out);
        try reader.finish(gpa, &out);
        try std.testing.expectEqualStrings(c.reasoning, out.reasoning.items);
        try std.testing.expectEqualStrings(c.content, out.content.items);
        try std.testing.expectEqual(c.calls.len, out.calls.items.len);
        for (c.calls, out.calls.items) |want, got| try std.testing.expectEqualStrings(want, got);
    };
}

/// Runs `request` on the worker's decision path without a worker thread or
/// socket, and returns each question's normalized probabilities.
fn testAnswer(engine: *batch.Engine, tok: *const Tokenizer, label_ids: *const [systemone.label_texts.len]u32, request: *const systemone.Request, rewind: bool) ![]f64 {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const suffixes = try a.alloc([]const u32, request.questions.len);
    const labels = try a.alloc([]const u32, request.questions.len);
    var count: usize = 0;
    for (request.questions, suffixes, labels) |q, *s, *l| {
        s.* = try tok.encode(a, q.suffix);
        const ids = try a.alloc(u32, q.options.len);
        for (ids, q.options) |*id, o| id.* = label_ids[systemone.labelIndex(o.label)];
        l.* = ids;
        count += q.options.len;
    }
    const logits = try gpa.alloc(f64, count);
    errdefer gpa.free(logits);
    const decision: batch.Decision = .{ .prefix = try tok.encode(a, request.prefix), .suffixes = suffixes, .labels = labels, .logits = logits, .rewind = rewind };
    _ = try decision.run(gpa, engine.model, engine.device, engine.queue, &engine.pools[0], &engine.pools[1], &engine.cache, {});
    var at: usize = 0;
    for (request.questions) |q| {
        systemone.normalize(logits[at..][0..q.options.len], q.temperature);
        at += q.options.len;
    }
    return logits;
}

// Needs the real checkpoint: PEREGRINE_QWEN4_DIR names it. A question
// starts at the prefix end from the same state whether it runs alone, after
// another on the rewound state, after another from the shared snapshot (no
// rewind, room in the cache budget), or after another from a fresh prefill
// of the prefix (no rewind, no room), so its answer must be the same.
test "a decision question answers the same alone and after another" {
    const dir = std.mem.span(std.c.getenv("PEREGRINE_QWEN4_DIR") orelse return error.SkipZigTest);
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var repo = try safetensors.Repository.open(gpa, io, dir);
    defer repo.deinit();
    try inventory.validate(&repo);
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var w = try weights.Weights.upload(gpa, &device, &queue, &repo);
    defer w.deinit(gpa);
    var model = try qwen4.Model.init(&device, library, &w, &repo, 4096);
    defer model.deinit();
    var tok = try Tokenizer.load(gpa, io, dir);
    defer tok.deinit();
    const label_ids = try labelIds(gpa, &tok);
    // The engine's pools and cache, without starting its worker.
    const engine = try gpa.create(batch.Engine);
    defer gpa.destroy(engine);
    engine.* = batch.Engine.init(io, gpa, &device, &queue, &model, 0, 1);
    defer for (&engine.pools) |*pl| pl.deinit();
    defer engine.cache.deinit(gpa);
    const state = "\"I was charged twice for order #4411 and the app still shows it as unpaid.\"";
    const team = "\"team\":{\"type\":\"choice\",\"instructions\":\"Which team should handle this ticket?\",\"criteria\":{\"billing\":\"Payments and refunds\",\"shipping\":\"Delivery\",\"technical\":\"App and login\"}}";
    const urgent = "\"urgent\":{\"type\":\"noul\",\"instructions\":\"Should this ticket be answered today?\"}";
    // The prefix and a suffix are tokenized apart: together they must give
    // the whole prompt's tokens, which the model was trained on.
    for ([_]systemone.Format{ .plain, .{ .yev = .initFill(1) } }) |format| {
        var r = try systemone.parse(gpa, "{\"state\":" ++ state ++ ",\"questions\":{" ++ team ++ "}}", api_response.isServedModelId, &.{}, format);
        defer r.deinit();
        const whole = try std.mem.concat(gpa, u8, &.{ r.prefix, r.questions[0].suffix });
        defer gpa.free(whole);
        const whole_ids = try tok.encode(gpa, whole);
        defer gpa.free(whole_ids);
        const prefix_ids = try tok.encode(gpa, r.prefix);
        defer gpa.free(prefix_ids);
        const suffix_ids = try tok.encode(gpa, r.questions[0].suffix);
        defer gpa.free(suffix_ids);
        const split = try std.mem.concat(gpa, u32, &.{ prefix_ids, suffix_ids });
        defer gpa.free(split);
        try std.testing.expectEqualSlices(u32, whole_ids, split);
    }
    const Mode = struct { rewind: bool, budget: usize };
    for ([_]Mode{ .{ .rewind = true, .budget = 0 }, .{ .rewind = false, .budget = 0 }, .{ .rewind = false, .budget = 8192 } }) |mode| {
        engine.cache.budget = mode.budget;
        var both = try systemone.parse(gpa, "{\"state\":" ++ state ++ ",\"questions\":{" ++ urgent ++ "," ++ team ++ "}}", api_response.isServedModelId, &.{}, .plain);
        defer both.deinit();
        var alone = try systemone.parse(gpa, "{\"state\":" ++ state ++ ",\"questions\":{" ++ team ++ "}}", api_response.isServedModelId, &.{}, .plain);
        defer alone.deinit();
        const after = try testAnswer(engine, &tok, &label_ids, &both, mode.rewind);
        defer gpa.free(after);
        const first = try testAnswer(engine, &tok, &label_ids, &alone, mode.rewind);
        defer gpa.free(first);
        // urgent has two options; team's three follow.
        try std.testing.expectEqualSlices(f64, first, after[2..5]);
        // Billing, the team question's first option.
        try std.testing.expect(after[2] > 0.5);
    }
}

test "Qwen4 token pieces preserve split characters and literal special tokens" {
    const dir = std.testing.environ.getPosix("PEREGRINE_QWEN4_DIR") orelse return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var tok = try Tokenizer.load(gpa, std.testing.io, dir);
    defer tok.deinit();
    const original = "龘 𠮷 🐦 🦅 🧑🏽‍💻 <think>Q</think> <|fim_prefix|>hello<|fim_suffix|> <tool_call></tool_call>";
    const ids = try tok.encode(gpa, original);
    defer gpa.free(ids);
    const decoded = try tok.decode(gpa, ids);
    defer gpa.free(decoded);
    try std.testing.expectEqualStrings(original, decoded);
    var split = false;
    var special = false;
    for (ids) |id| {
        const bytes = tok.id_to_token[id];
        split = split or !std.unicode.utf8ValidateSlice(bytes);
        special = special or std.mem.eql(u8, bytes, "</think>");
    }
    try std.testing.expect(split and special);
    for ([_]api_request.Endpoint{ .chat, .responses, .messages }) |endpoint| {
        var out: Output = .{
            .gpa = gpa,
            .tok = &tok,
            .stop = &.{},
            .tools = .null,
            .reader = .{ .tools = false, .state = .content },
            .prompt = &.{},
            .detector = .{},
            .endpoint = endpoint,
        };
        defer out.deinit();
        for (1..ids.len + 1) |n| {
            try Output.emit(&out, ids[0..n]);
            try std.testing.expect(std.unicode.utf8ValidateSlice(out.content.items));
        }
        try std.testing.expectEqual(null, out.hit);
        try std.testing.expectEqual(0, out.pending.items.len);
        try std.testing.expectEqualStrings(decoded, out.content.items);
    }
}

// CPU-only completed worker buffer. Generation.token consumes EOS
// without publishing that ID to the connection. Only the continuation
// submission is replaced, so the real reader sees both end-of-pass events.
fn immediateEos(rest: *batch.Request) !u32 {
    try std.testing.expect(rest.original_prompt_len != null);
    try std.testing.expect(rest.selection.suppress_eos);
    try std.testing.expect(rest.out.len > 0);
    rest.produced = 0;
    rest.done = true;
    rest.cached = 0;
    return 0;
}

fn replayJob(engine: *batch.Engine, prompt: []const u32, ids: []u32, n: usize) batch.Request {
    return .{
        .engine = engine,
        .socket = -1,
        .ids = prompt,
        .out = ids,
        .stop_tokens = &.{},
        .done = true,
        .produced = n,
        .cached = 0,
    };
}

fn replayOutput(tok: *const Tokenizer, job: *const batch.Request, endpoint: api_request.Endpoint) Output {
    return .{
        .gpa = job.engine.gpa,
        .tok = tok,
        .stop = &.{},
        .tools = .null,
        .reader = .{ .tools = true, .state = .reasoning },
        .prompt = job.ids,
        .thinking = true,
        .detector = .{},
        .endpoint = endpoint,
    };
}

const Replay = struct { result: api_response.Completion, bytes: []u8 };

fn replayWire(out: *Output, job: *batch.Request, streaming: bool) !Replay {
    return replayWireWith(out, job, streaming, immediateEos);
}

fn replayWireWith(out: *Output, job: *batch.Request, streaming: bool, comptime submit: Output.Submit) !Replay {
    const a = out.gpa;
    const params: api_request.ChatParams = .{
        .endpoint = out.endpoint,
        .prompt = &.{},
        .stop = &.{},
        .max_new_tokens = @intCast(job.out.len),
        .stream = streaming,
        .stream_include_usage = true,
        .thinking_disabled = !out.thinking,
        .response_format_validation = .none,
    };
    var wire: Io.Writer.Allocating = .init(a);
    defer wire.deinit();
    var buf: [256]u8 = undefined;
    var stream: http.BodyWriter = .{
        .http_protocol_output = &wire.writer,
        .state = .none,
        .writer = .{ .buffer = &buf, .vtable = &.{ .drain = http.BodyWriter.noneDrain } },
    };
    var encoder = try api_response.Stream.init(a, &params, job.ids.len + out.collapsed_tokens);
    defer encoder.deinit(a);
    defer out.sse = null;
    if (streaming) {
        out.sse = .{ .stream = &stream, .metadata = &encoder };
        try api_response.writeSseRole(a, &stream, &encoder);
    }
    const c = try out.consumeWith(job, submit);
    if (streaming) {
        try api_response.writeSseFinish(a, &stream, &encoder, api_response.finishReason(c), c, true);
        try api_response.writeSseDone(&stream, &encoder);
        try stream.end();
        return .{ .result = c, .bytes = try wire.toOwnedSlice() };
    }
    return .{ .result = c, .bytes = try api_response.buildJsonOutput(a, &params, c, .{
        .content = c.text,
        .reasoning_content = if (out.thinking) out.reasoning.items else null,
        .tool_calls = out.calls.items,
    }) };
}

// A byte vocabulary with one merge. Exercises the real tokenizer and
// reader without a model, including partial UTF-8 and noncanonical IDs.
fn transitionTokenizer() !Tokenizer {
    var t: Tokenizer = .{
        .arena = .init(std.testing.allocator),
        .byte_ids = undefined,
        .id_to_token = undefined,
        .special_tokens = undefined,
        .special_start = [_]bool{false} ** 256,
        .vocab = .empty,
        .merges = .empty,
        .eos_id = 259,
        .nfc = false,
    };
    errdefer t.deinit();
    const a = t.arena.allocator();
    const bytes = try a.alloc(u8, 256);
    t.id_to_token = try a.alloc([]const u8, 261);
    for (bytes, 0..) |*b, i| {
        b.* = @intCast(i);
        t.byte_ids[i] = b.*;
        t.id_to_token[i] = bytes[i..][0..1];
    }
    t.special_tokens = try a.alloc(@TypeOf(t.special_tokens[0]), 4);
    t.special_start['<'] = true;
    for ([_][]const u8{ "</think>", "<think>", "<|im_start|>", "<|im_end|>" }, 256..) |s, id| {
        t.id_to_token[id] = s;
        t.special_tokens[id - 256] = .{ .content = s, .id = @intCast(id) };
    }
    t.id_to_token[260] = "go";
    try t.vocab.put(a, "go", 260);
    return t;
}

test "Qwen4 thinking transition rewinds sampled lookahead, counts and streams the whole phrase once" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok = try transitionTokenizer();
    defer tok.deinit();
    const Worker = struct {
        fn answer(rest: *batch.Request) !u32 {
            try std.testing.expectEqual(2, rest.original_prompt_len.?);
            // The speculative worker generated g and o separately. The
            // continuation must read the single merged ID used in history.
            try std.testing.expectEqualSlices(u32, &.{ 'P', 257, 260, '\n', '\n', 'A', 256 }, rest.ids);
            try std.testing.expectEqual(10, rest.out.len);
            const s = rest.selection.sampler.?;
            var rng = std.Random.SplitMix64.init(53);
            for (0..6) |_| _ = rng.next();
            try std.testing.expectEqual(rng, s.rng);
            try std.testing.expectEqual(0, s.counts['?']);
            try std.testing.expectEqual(2, s.counts['\n']);
            try std.testing.expectEqual(1, s.counts['A']);
            try std.testing.expectEqual(1, s.counts[256]);
            _ = try immediateEos(rest);
            var logits = [_]u16{0} ** 261;
            logits['Y'] = 0x4100;
            logits['Z'] = 0x4100;
            rest.out[0] = s.next(&logits);
            rest.produced = 1;
            return 0;
        }
    };
    var first_answer: ?u32 = null;
    for ([_]bool{ false, true }) |stream| {
        var ids = [_]u32{'?'} ** 16;
        ids[0..2].* = .{ 'g', 'o' };
        var job = replayJob(engine, &.{ 'P', 257 }, &ids, if (stream) ids.len else 2);
        var s = try Sampler.init(a, std.testing.io, .{ .seed = 53, .temperature = 1, .top_k = 2, .frequency_penalty = 0.5 }, tok.id_to_token.len, job.ids);
        defer s.deinit(a);
        s.reset(job.ids, ids[0..job.produced]);
        job.selection.sampler = &s;
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        out.detector = null;
        out.thinking_transition = "A";
        out.max_thinking_tokens = 5;
        const reply = try replayWireWith(&out, &job, stream, Worker.answer);
        defer a.free(reply.bytes);
        const c = reply.result;
        try std.testing.expectEqual(53, c.sample_seed.?);
        try std.testing.expectEqual(3, c.thinking_transition_tokens.?);
        try std.testing.expectEqual(5, c.reasoning_tokens);
        try std.testing.expectEqual(7, c.completion_tokens);
        try std.testing.expectEqual(.reasoning_budget, c.loop.?.closed_thinking.?.reason);
        try std.testing.expectEqual(2, c.loop.?.closed_thinking.?.at_token);
        try std.testing.expectEqualStrings("go\n\nA", out.reasoning.items);
        if (first_answer) |id| try std.testing.expectEqual(id, ids[6]);
        first_answer = ids[6];
        if (stream) {
            try std.testing.expectEqual(5, std.mem.count(u8, reply.bytes, "event: response.reasoning_summary_text.delta\n"));
            try std.testing.expectEqual(1, std.mem.count(u8, reply.bytes, "\"delta\":\"A\""));
        }
        for ([_][]const u8{ "summary_text", "reasoning_text" }) |kind| {
            const want = try std.fmt.allocPrint(a, "\"type\":\"{s}\",\"text\":\"go\\n\\nA\"", .{kind});
            defer a.free(want);
            try std.testing.expect(std.mem.indexOf(u8, reply.bytes, want) != null);
        }
    }
}

test "Qwen4 thinking transition covers cycles, preserves the answer reserve and respects stops and EOS" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok = try transitionTokenizer();
    defer tok.deinit();
    const Worker = struct {
        fn answer(rest: *batch.Request) !u32 {
            _ = try immediateEos(rest);
            rest.out[0] = 'y';
            rest.produced = 1;
            return 0;
        }
    };
    const Case = struct {
        first: []const u32 = &.{},
        n: usize = 512,
        limit: ?u32 = null,
        guard: bool = true,
        stop: []const []const u8 = &.{},
        reason: ?repetition.Reason,
        inserted: usize,
        reasoning: usize,
    };
    for ([_]Case{
        .{ .reason = .repetition, .inserted = 3, .reasoning = 259 },
        .{ .n = 2, .reason = .unclosed_thought, .inserted = 0, .reasoning = 2 },
        .{ .first = &.{ 'x', 256, 'y' }, .n = 3, .reason = null, .inserted = 0, .reasoning = 1 },
        .{ .limit = 3, .reason = .reasoning_budget, .inserted = 0, .reasoning = 3 },
        .{ .limit = 8, .stop = &.{"go"}, .reason = .reasoning_budget, .inserted = 0, .reasoning = 8 },
        .{ .limit = 8, .first = &.{ 'x', 'x', 'x', 'x', 0xf0, 0x9f, 0xa6, 0x85 }, .reason = .reasoning_budget, .inserted = 3, .reasoning = 7 },
        .{ .limit = 8, .first = &.{ 'x', 'x', 'x', 'x', 'x', 'g', 'o' }, .reason = .reasoning_budget, .inserted = 3, .reasoning = 8 },
        .{ .limit = 8, .first = &.{ 'x', 'S', 'T' }, .stop = &.{"ST"}, .reason = null, .inserted = 0, .reasoning = 3 },
        .{ .limit = 8, .first = &.{ 'x', 'x', 'x', 'x', 'S', 'T', 'O', 'P' }, .stop = &.{"STOP"}, .reason = null, .inserted = 0, .reasoning = 8 },
        .{ .limit = 8, .first = &.{ 'x', 'x', 'x', 'x', 'S', 'n' }, .stop = &.{"STOP"}, .reason = .reasoning_budget, .inserted = 0, .reasoning = 6 },
        .{ .limit = 8, .first = &.{ 'x', 'x', 'x', 'x', 258 }, .reason = .reasoning_budget, .inserted = 0, .reasoning = 5 },
        .{ .n = 512, .guard = false, .reason = null, .inserted = 0, .reasoning = 512 },
    }) |t| {
        var ids = [_]u32{'x'} ** 512;
        @memcpy(ids[0..t.first.len], t.first);
        var job = replayJob(engine, &.{257}, &ids, t.n);
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        out.thinking_transition = "go";
        out.max_thinking_tokens = t.limit;
        out.stop = t.stop;
        if (!t.guard) out.detector = null;
        const c = try out.consumeWith(&job, Worker.answer);
        try std.testing.expectEqual(t.reason, if (c.loop) |l| l.closed_thinking.?.reason else null);
        try std.testing.expectEqual(t.inserted, c.thinking_transition_tokens.?);
        try std.testing.expectEqual(t.reasoning, c.reasoning_tokens);
        try std.testing.expectEqual(t.inserted != 0, std.mem.endsWith(u8, out.reasoning.items, "\n\ngo"));
        try std.testing.expect(std.unicode.utf8ValidateSlice(out.reasoning.items));
        if (t.reason != null) try std.testing.expectEqualStrings("y", c.text);
    }
}

test "Qwen4 thinking transition matches the replayed Responses prompt token for token" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok = if (std.testing.environ.getPosix("PEREGRINE_QWEN4_DIR")) |dir|
        try Tokenizer.load(a, std.testing.io, dir)
    else
        try transitionTokenizer();
    defer tok.deinit();
    const user = .{ .role = "user", .content = " Hello" ** 2100 };
    const effort = .{ .effort = "xhigh" };
    const body = try std.json.Stringify.valueAlloc(a, .{ .input = .{user}, .reasoning = effort, .thinking_transition = "Act. 走。" }, .{});
    defer a.free(body);
    const params = try api_request.parseGeneration(a, body, 256, 256, .qwen4, .responses);
    defer params.deinit(a);
    const prompt = try tok.encode(a, params.prompt);
    defer a.free(prompt);
    try std.testing.expect(prompt.len > 2048);
    // Leading space is trimmed, a quoted marker escaped, and the reader
    // still holds a partial closing tag at the intervention boundary.
    const prelude = "  go <|im_start|>🦅 after</thi";
    const thought = try tok.encode(a, prelude);
    defer a.free(thought);
    const suffix = try tok.encode(a, "\n\nAct. 走。");
    defer a.free(suffix);
    const Worker = struct {
        var seen: []u32 = undefined;
        var reply_id: u32 = undefined;
        fn answer(rest: *batch.Request) !u32 {
            _ = try immediateEos(rest);
            seen = try std.testing.allocator.dupe(u32, rest.ids);
            rest.out[0] = reply_id;
            rest.produced = 1;
            return 0;
        }
    };
    Worker.reply_id = tok.byte_ids['Y'];
    var ids = [_]u32{0} ** 256;
    @memcpy(ids[0..thought.len], thought);
    var job = replayJob(engine, prompt, &ids, thought.len);
    var out = replayOutput(&tok, &job, .responses);
    defer out.deinit();
    out.context_room = 32;
    out.thinking_transition = params.thinking_transition;
    out.max_thinking_tokens = @intCast(thought.len + suffix.len);
    const reply = try replayWireWith(&out, &job, false, Worker.answer);
    defer a.free(reply.bytes);
    defer a.free(Worker.seen);
    try std.testing.expectEqualStrings(prelude ++ "\n\nAct. 走。", out.reasoning.items);
    try std.testing.expectEqual(suffix.len, reply.result.thinking_transition_tokens.?);
    try std.testing.expectEqual(thought.len + suffix.len, reply.result.reasoning_tokens);
    const json = try std.json.parseFromSlice(std.json.Value, a, reply.bytes, .{});
    defer json.deinit();
    const items = json.value.object.get("output").?.array.items;
    try std.testing.expectEqual(2, items.len);
    for ([_]bool{ false, true }) |drop| {
        const next = try std.json.Stringify.valueAlloc(a, .{
            .input = .{ user, items[0], items[1], .{ .role = "user", .content = "Next" } },
            .reasoning = effort,
            .drop_reasoning_history = drop,
        }, .{});
        defer a.free(next);
        const follow = try api_request.parseGeneration(a, next, 256, 256, .qwen4, .responses);
        defer follow.deinit(a);
        const continued = try tok.encode(a, follow.prompt);
        defer a.free(continued);
        try std.testing.expectEqualSlices(u32, prompt, continued[0..prompt.len]);
        try std.testing.expectEqual(@as(usize, @intFromBool(!drop)), std.mem.count(u8, follow.prompt, "Act. 走。"));
        if (!drop) {
            try std.testing.expectEqualSlices(u32, Worker.seen, continued[0..Worker.seen.len]);
            try std.testing.expect(std.mem.indexOf(u8, follow.prompt, "<think>go <\\|im_start|>") != null);
        } else {
            try std.testing.expect(std.mem.startsWith(u8, follow.prompt[params.prompt.len..], "</think>Y"));
        }
    }
}

test "Qwen4 thinking limit gives a long tool argument the remaining output budget" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    // Distinct IDs with a period greater than the cycle detector's window.
    var pieces = [_][]const u8{"x"} ** 1030;
    pieces[1025..].* = .{ "</think>", "<tool_call>", "<function=note_write>\n<parameter=text>\n", "\n</parameter>\n</function>", "</tool_call>" };
    var tok: Tokenizer = undefined;
    var specials = [_]@TypeOf(tok.special_tokens[0]){.{ .content = "</think>", .id = 1025 }};
    tok.id_to_token = &pieces;
    tok.special_tokens = &specials;
    const Worker = struct {
        fn note(rest: *batch.Request) !u32 {
            try std.testing.expectEqual(1025, rest.ids[rest.ids.len - 1]);
            try std.testing.expectEqual(16384, rest.ids.len - rest.original_prompt_len.? + rest.out.len);
            _ = try immediateEos(rest);
            // A 2,487-ID call plus the marker needs 2,488 output slots.
            rest.produced = @min(2487, rest.out.len);
            for (rest.out[0..rest.produced], 0..) |*id, i| id.* = switch (i) {
                0 => 1026,
                1 => 1027,
                2485 => 1028,
                2486 => 1029,
                else => @intCast(i % 1025),
            };
            return 0;
        }
    };
    const ids = try a.alloc(u32, 16384);
    defer a.free(ids);
    // Explicitly request the previous 14K limit, then use the new default.
    for ([_]?u32{ 14336, null }) |limit| {
        for (ids, 0..) |*id, i| id.* = @intCast(i % 1025);
        var job = replayJob(engine, &.{0}, ids, ids.len);
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        out.max_thinking_tokens = limit;
        const c = try out.consumeWith(&job, Worker.note);
        const hit = c.loop.?.closed_thinking.?;
        try std.testing.expectEqual(.reasoning_budget, hit.reason);
        try std.testing.expectEqual(hit.at_token, c.reasoning_tokens);
        try std.testing.expectEqual(null, c.loop.?.stopped);
        if (limit != null) {
            try std.testing.expect(c.hit_max);
            try std.testing.expectEqual(14336, c.reasoning_tokens);
            try std.testing.expectEqual(16384, c.completion_tokens);
            try std.testing.expectEqual(0, c.tool_calls);
        } else {
            try std.testing.expect(!c.hit_max);
            try std.testing.expectEqual(12288, c.reasoning_tokens);
            try std.testing.expectEqual(12288 + 2488, c.completion_tokens);
            try std.testing.expectEqual(1, c.tool_calls);
            try std.testing.expectEqualStrings("note_write", out.calls.items[0].name);
            const args = try std.json.parseFromSlice(std.json.Value, a, out.calls.items[0].arguments_json, .{});
            defer args.deinit();
            try std.testing.expectEqual(2483, args.value.object.get("text").?.string.len);
        }
    }
}

test "Qwen4 thinking limit preserves stop, tool and usage semantics across APIs" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok: Tokenizer = undefined;
    var pieces = [_][]const u8{ "thinking", "</think>", "ok", "<tool_call>", "<function=f></function>", "</tool_call>", "stop" };
    var specials = [_]@TypeOf(tok.special_tokens[0]){.{ .content = "</think>", .id = 1 }};
    tok.id_to_token = &pieces;
    tok.special_tokens = &specials;
    const Worker = struct {
        fn answer(rest: *batch.Request) !u32 {
            try std.testing.expectEqualSlices(u32, &.{ 2, 0, 0, 1 }, rest.ids);
            _ = try immediateEos(rest);
            rest.out[0] = 2;
            rest.produced = 1;
            return 0;
        }
    };
    for ([_]api_request.Endpoint{ .chat, .responses, .messages }) |ep| {
        for ([_]bool{ false, true }) |streaming| {
            for ([_]bool{ false, true }) |guard| {
                var ids = [_]u32{0} ** 9;
                var job = replayJob(engine, &.{2}, &ids, ids.len);
                var out = replayOutput(&tok, &job, ep);
                defer out.deinit();
                if (!guard) out.detector = null;
                out.max_thinking_tokens = 2;
                const replay = try replayWireWith(&out, &job, streaming, Worker.answer);
                defer a.free(replay.bytes);
                try std.testing.expectEqual(guard, out.detector != null);
                try std.testing.expectEqual(2, replay.result.reasoning_tokens);
                try std.testing.expectEqual(4, replay.result.completion_tokens);
                try std.testing.expectEqualStrings("ok", replay.result.text);
                try std.testing.expectEqual(1, std.mem.count(u8, replay.bytes, "\"reason\":\"reasoning_budget\""));
                if (ep != .messages) try std.testing.expect(std.mem.indexOf(u8, replay.bytes, "\"reasoning_tokens\":2") != null);
            }
        }
    }
    // The marker, tool, and client stop take precedence on the limit ID.
    for ([_][5]u32{ .{ 0, 1, 2, 2, 2 }, .{ 0, 3, 4, 5, 1 }, .{ 0, 6, 2, 2, 2 } }) |input| {
        var ids = input;
        var job = replayJob(engine, &.{2}, &ids, ids.len);
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        out.stop = &.{"stop"};
        out.max_thinking_tokens = 2;
        const c = try out.consumeWith(&job, Worker.answer);
        try std.testing.expectEqual(null, c.loop);
        if (input[1] == 3) {
            try std.testing.expectEqual(1, c.tool_calls);
            try std.testing.expectEqual(1, c.reasoning_tokens);
        }
        if (input[1] == 6) try std.testing.expectEqualStrings("stop", c.stop_sequence.?);
    }
}

test "Qwen4 recovered thoughts finish their Responses summary before the answer" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok: Tokenizer = undefined;
    var pieces = [_][]const u8{ "x", "</think>", "answer" };
    var specials = [_]@TypeOf(tok.special_tokens[0]){.{ .content = "</think>", .id = 1 }};
    tok.id_to_token = &pieces;
    tok.special_tokens = &specials;
    const Worker = struct {
        fn answer(rest: *batch.Request) !u32 {
            try std.testing.expectEqual(1, rest.ids[rest.ids.len - 1]);
            _ = try immediateEos(rest);
            rest.out[0] = 2;
            rest.produced = 1;
            return 0;
        }
    };
    for ([_]repetition.Reason{ .reasoning_budget, .repetition, .unclosed_thought }) |reason| {
        var ids = [_]u32{0} ** 512;
        var job = replayJob(engine, &.{2}, &ids, if (reason == .unclosed_thought) 3 else ids.len);
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        if (reason == .reasoning_budget) out.max_thinking_tokens = 2;
        const replay = try replayWireWith(&out, &job, true, Worker.answer);
        defer a.free(replay.bytes);
        try std.testing.expectEqual(reason, replay.result.loop.?.closed_thinking.?.reason);
        try std.testing.expectEqualStrings("answer", replay.result.text);
        try std.testing.expectEqual(replay.result.reasoning_tokens, std.mem.count(u8, replay.bytes, "event: response.reasoning_summary_text.delta\n"));
        var rest = replay.bytes;
        // Match frame headers, including the boundary between thought and answer.
        for ([_][]const u8{
            "event: response.reasoning_summary_part.added\n",
            "event: response.reasoning_summary_text.delta\n",
            "event: response.reasoning_summary_text.done\n",
            "event: response.reasoning_summary_part.done\n",
            "event: response.output_item.done\n",
            "event: response.output_text.delta\n",
            "event: response.completed\n",
        }) |header| {
            const pos = std.mem.indexOf(u8, rest, header) orelse return error.MissingResponseEvent;
            rest = rest[pos + header.len ..];
        }
    }
}

test "Qwen4 thinking limit preserves split characters and multi-token client stops" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok: Tokenizer = undefined;
    var pieces = [_][]const u8{ "\xf0\x9f", "\xa6\x85", "</think>", "ok", "ST", "OP" };
    var specials = [_]@TypeOf(tok.special_tokens[0]){.{ .content = "</think>", .id = 2 }};
    tok.id_to_token = &pieces;
    tok.special_tokens = &specials;
    const Worker = struct {
        fn answer(rest: *batch.Request) !u32 {
            _ = try immediateEos(rest);
            rest.out[0] = 3;
            rest.produced = 1;
            return 0;
        }
    };
    for ([_]usize{ 3, 5 }) |cap| {
        var ids = [_]u32{ 0, 1, 3, 3, 3 };
        var job = replayJob(engine, &.{3}, ids[0..cap], cap);
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        out.max_thinking_tokens = 1;
        const c = try out.consumeWith(&job, Worker.answer);
        if (cap == 3) {
            try std.testing.expect(c.hit_max and c.loop == null);
            try std.testing.expectEqualStrings("🦅ok", out.reasoning.items);
        } else {
            try std.testing.expectEqual(2, c.loop.?.closed_thinking.?.at_token);
            try std.testing.expectEqualStrings("🦅", out.reasoning.items);
            try std.testing.expectEqualStrings("ok", c.text);
        }
    }
    var ids = [_]u32{ 4, 5, 3, 3, 3 };
    var job = replayJob(engine, &.{3}, &ids, ids.len);
    var out = replayOutput(&tok, &job, .responses);
    defer out.deinit();
    out.stop = &.{"STOP"};
    out.max_thinking_tokens = 1;
    const c = try out.consumeWith(&job, Worker.answer);
    try std.testing.expectEqual(null, c.loop);
    try std.testing.expectEqualStrings("STOP", c.stop_sequence.?);
    try std.testing.expectEqual(2, c.completion_tokens);
}

// Replay a target row with both turn endings ranked above the answer.
// The retry goes through the same reader and accounting as a live request.
fn endRankedFirst(comptime alternative: u32) Output.Submit {
    return struct {
        fn answer(rest: *batch.Request) !u32 {
            _ = try immediateEos(rest);
            const a = std.testing.allocator;
            const logits = try a.alloc(u16, inventory.vocab);
            defer a.free(logits);
            @memset(logits, 0);
            logits[248046] = 0x42c8; // 100
            logits[248044] = 0x42c6; // 99
            logits[alternative] = 0x4248; // 50
            while (rest.produced < rest.out.len) {
                const id = rest.selection.at(rest.produced).pick(logits, 248046);
                if (id == 248046 or id == 248044) break;
                rest.out[rest.produced] = id;
                rest.produced += 1;
                if (stop_sequences.generatedEndsWith(rest.out[0..rest.produced], rest.stop_tokens)) break;
            }
            return 0;
        }
    }.answer;
}

fn checkForcedClose(sampled: bool) !void {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok = try transitionTokenizer();
    defer tok.deinit();
    for ([_]repetition.Reason{ .reasoning_budget, .repetition, .unclosed_thought }) |reason| {
        var ids = [_]u32{'x'} ** 512;
        var job = replayJob(engine, &.{257}, &ids, if (reason == .unclosed_thought) 2 else ids.len);
        var sampler = try Sampler.init(a, std.testing.io, .{ .temperature = 1, .top_k = 2, .seed = 17 }, inventory.vocab, job.ids);
        defer sampler.deinit(a);
        if (sampled) job.selection.sampler = &sampler;
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        if (reason == .reasoning_budget) out.max_thinking_tokens = 2;
        const reply = try replayWireWith(&out, &job, sampled, endRankedFirst('Y'));
        defer a.free(reply.bytes);
        const c = reply.result;
        try std.testing.expect(!job.selection.suppress_eos);
        try std.testing.expect(std.mem.indexOf(u8, reply.bytes, "\"status\":\"completed\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, reply.bytes, "\"status\":\"incomplete\"") == null);
        try std.testing.expectEqual(reason, c.loop.?.closed_thinking.?.reason);
        try std.testing.expectEqualStrings("Y", c.text);
        try std.testing.expect(c.loop.?.stopped == null and !c.hit_max);
    }
}

test "Qwen4 forced close prevents immediate greedy EOS for exactly one token" {
    try checkForcedClose(false);
}

test "Qwen4 forced close excludes both end tokens before sampling" {
    try checkForcedClose(true);
}

test "Qwen4 forced close spends the last position once and honors a client stop" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok = try transitionTokenizer();
    defer tok.deinit();
    for ([_]bool{ false, true }) |stop| {
        var ids = [_]u32{ 'x', 'x', 'x' };
        var job = replayJob(engine, &.{257}, &ids, ids.len);
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        out.max_thinking_tokens = 1;
        if (stop) {
            job.stop_tokens = &.{&.{'Y'}};
            out.stop = &.{"Y"};
        }
        const reply = try replayWireWith(&out, &job, false, endRankedFirst('Y'));
        defer a.free(reply.bytes);
        const c = reply.result;
        const finish = if (stop) "\"status\":\"completed\"" else "\"reason\":\"max_output_tokens\"";
        try std.testing.expect(std.mem.indexOf(u8, reply.bytes, finish) != null);
        try std.testing.expectEqual(3, c.completion_tokens);
        try std.testing.expectEqual(!stop, c.hit_max);
        try std.testing.expect(c.loop.?.stopped == null);
        try std.testing.expectEqualStrings(if (stop) "" else "Y", c.text);
        if (stop) try std.testing.expectEqualStrings("Y", c.stop_sequence.?);
    }

    // A space uses the protected position. An EOS immediately after it
    // still ends the retry and the reader must report an empty result.
    var ids = [_]u32{'x'} ** 4;
    var job = replayJob(engine, &.{257}, &ids, ids.len);
    var out = replayOutput(&tok, &job, .responses);
    defer out.deinit();
    out.max_thinking_tokens = 1;
    const c = try out.consumeWith(&job, endRankedFirst(' '));
    try std.testing.expectEqual(3, c.completion_tokens);
    try std.testing.expect(c.noAnswer() and !c.hit_max);
}

test "Qwen4 unclosed thought reports an empty retry on every wire format" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok: Tokenizer = undefined;
    var pieces = [_][]const u8{ "thinking", "</function>\n</tool_call>", "</think>" };
    var specials = [_]@TypeOf(tok.special_tokens[0]){.{ .content = "</think>", .id = 2 }};
    tok.id_to_token = &pieces;
    tok.special_tokens = &specials;
    for ([_]api_request.Endpoint{ .chat, .responses, .messages }) |ep| {
        for ([_]bool{ false, true }) |streaming| {
            var ids: [16]u32 = undefined;
            ids[0..2].* = .{ 0, 1 };
            var job = replayJob(engine, &.{0}, &ids, 2);
            var sampler = try Sampler.init(a, std.testing.io, .{ .temperature = 1, .seed = std.math.maxInt(u64) }, pieces.len, job.ids);
            defer sampler.deinit(a);
            job.selection.sampler = &sampler;
            var out = replayOutput(&tok, &job, ep);
            defer out.deinit();
            out.tool_loop = .{ .identical_turns = 3, .collapsed_turns = 1 };
            out.collapsed_tokens = 10;
            const replay = try replayWire(&out, &job, streaming);
            const c = replay.result;
            const bytes = replay.bytes;
            defer a.free(bytes);
            try std.testing.expectEqualStrings("thinking</function>\n</tool_call>", out.reasoning.items);
            try std.testing.expectEqual(0, c.tool_calls);
            try std.testing.expectEqual(0, c.text.len);
            try std.testing.expectEqual(3, c.completion_tokens);
            try std.testing.expectEqual(11, c.prompt_tokens);
            const usage = if (ep == .chat) "\"prompt_tokens\":11" else "\"input_tokens\":11";
            try std.testing.expect(std.mem.indexOf(u8, bytes, usage) != null);
            try std.testing.expectEqual(2, ids[2]);
            try std.testing.expectEqual(2, c.loop.?.closed_thinking.?.at_token);
            try std.testing.expectEqual(3, c.loop.?.stopped.?.at_token);
            try std.testing.expectEqual(1, std.mem.count(u8, bytes, "\"peregrine_seed\":\"18446744073709551615\""));
            try std.testing.expectEqual(1, std.mem.count(u8, bytes, "\"peregrine_tool_loop\":{\"identical_turns\":3,\"action\":\"sample\",\"collapsed_turns\":1}"));
            if (ep == .messages) try std.testing.expect(std.mem.indexOf(u8, bytes, "thinking</function>") == null);
            try std.testing.expect(std.mem.indexOf(u8, bytes, "\"reason\":\"unclosed_thought\"") != null);
            try std.testing.expect(std.mem.indexOf(u8, bytes, "\"reason\":\"no_answer\"") != null);
            const result = switch (ep) {
                .chat => "\"finish_reason\":\"no_answer\"",
                .messages => "\"stop_reason\":\"no_answer\"",
                .responses => "\"incomplete_details\":{\"reason\":\"no_answer\"}",
                else => unreachable,
            };
            try std.testing.expect(std.mem.indexOf(u8, bytes, result) != null);
            if (ep == .responses) {
                try std.testing.expect(std.mem.indexOf(u8, bytes, "\"status\":\"incomplete\"") != null);
                try std.testing.expect(std.mem.indexOf(u8, bytes, "response.completed") == null);
                if (streaming) try std.testing.expect(std.mem.indexOf(u8, bytes, "event: response.incomplete") != null);
            }
        }
    }
}

test "loop evidence includes an incomplete call without the request or any ordinary reply" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var evidence = try LoopLog.create(io, tmp.dir, "test.jsonl");
    defer evidence.close();
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(io, a, undefined, undefined, undefined, 0, 1);
    var tok: Tokenizer = undefined;
    var pieces = [_][]const u8{ " again", "<tool_call>", "private request", "</think>ordinary reply" };
    tok.id_to_token = &pieces;
    tok.special_tokens = &.{};
    for ([_]bool{ false, true }) |streaming| {
        for ([_]bool{ false, true }) |looping| {
            var ids = [_]u32{0} ** 512;
            ids[0] = if (looping) 1 else 3;
            var job = replayJob(engine, &.{2}, &ids, if (looping) ids.len else 1);
            var out = replayOutput(&tok, &job, .responses);
            defer out.deinit();
            out.evidence = .{ .file = &evidence, .request_id = if (streaming) 72 else 70, .started_unix_ms = 5 };
            const reply = try replayWire(&out, &job, streaming);
            defer a.free(reply.bytes);
            try std.testing.expectEqual(looping, reply.result.loop != null);
            try std.testing.expectEqual(0, reply.result.tool_calls);
            try std.testing.expect(std.mem.indexOf(u8, reply.bytes, " again") == null);
        }
    }
    const bytes = try tmp.dir.readFileAlloc(io, "test.jsonl", a, .limited(16384));
    defer a.free(bytes);
    try std.testing.expect(std.mem.indexOf(u8, bytes, "private request") == null);
    try std.testing.expect(std.mem.indexOf(u8, bytes, "ordinary reply") == null);
    var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
    for ([_]u64{ 70, 72 }) |id| {
        const row = try std.json.parseFromSlice(LoopLog.Entry, a, lines.next().?, .{});
        defer row.deinit();
        try std.testing.expectEqual(id, row.value.request_id);
        try std.testing.expectEqualStrings("call", row.value.end_channel);
        try std.testing.expect(std.mem.startsWith(u8, row.value.reply, "<tool_call> again"));
        try std.testing.expectEqual(row.value.peregrine_loop.stopped.?.at_token, row.value.output_tokens);
    }
    try std.testing.expect(lines.next() == null);
}

test "Qwen4 client stop before the first text keeps the requested finish reason" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok: Tokenizer = undefined;
    var pieces = [_][]const u8{ "STOP", "STOP inside one token", "ST", "OP" };
    tok.id_to_token = &pieces;
    tok.special_tokens = &.{};
    for ([_]api_request.Endpoint{ .chat, .messages }) |ep| {
        for ([_]bool{ false, true }) |streaming| {
            for ([_][]const u32{ &.{0}, &.{1}, &.{ 2, 3 } }) |input| {
                var ids: [2]u32 = undefined;
                @memcpy(ids[0..input.len], input);
                var job = replayJob(engine, &.{0}, &ids, input.len);
                job.stop_tokens = &.{&.{0}};
                var out = replayOutput(&tok, &job, ep);
                defer out.deinit();
                out.thinking = false;
                out.reader = .{ .tools = false, .state = .content };
                out.stop = &.{"STOP"};
                const replay = try replayWire(&out, &job, streaming);
                defer a.free(replay.bytes);
                try std.testing.expectEqualStrings("", replay.result.text);
                try std.testing.expectEqualStrings("STOP", replay.result.stop_sequence.?);
                try std.testing.expect(!replay.result.hit_max);
                try std.testing.expect(replay.result.loop == null);
                const want = if (ep == .chat) "\"finish_reason\":\"stop\"" else "\"stop_reason\":\"stop_sequence\"";
                try std.testing.expect(std.mem.indexOf(u8, replay.bytes, want) != null);
                if (ep == .messages) try std.testing.expect(std.mem.indexOf(u8, replay.bytes, "\"stop_sequence\":\"STOP\"") != null);
                try std.testing.expect(std.mem.indexOf(u8, replay.bytes, "peregrine_loop") == null);
                try std.testing.expect(std.mem.indexOf(u8, replay.bytes, "peregrine_tool_loop") == null);
            }
        }
    }
}

test "Qwen4 complete tool call survives a loop only in trailing reasoning" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok: Tokenizer = undefined;
    var pieces = [_][]const u8{ " again", "<tool_call>", "<function=f></function>", "</tool_call>", "</think>" };
    var specials = [_]@TypeOf(tok.special_tokens[0]){.{ .content = "</think>", .id = 4 }};
    tok.id_to_token = &pieces;
    tok.special_tokens = &specials;
    for ([_]bool{ false, true }) |streaming| {
        for ([_]Reader.State{ .reasoning, .content, .call }) |state| {
            var ids = [_]u32{0} ** 512;
            ids[0..3].* = .{ 1, 2, 3 };
            ids[3] = switch (state) {
                .reasoning => 0,
                .content => 4,
                .call => 1,
            };
            var job = replayJob(engine, &.{2}, &ids, ids.len);
            var out = replayOutput(&tok, &job, .responses);
            defer out.deinit();
            const replay = try replayWire(&out, &job, streaming);
            defer a.free(replay.bytes);
            const c = replay.result;
            try std.testing.expectEqual(state, out.reader.state);
            try std.testing.expectEqual(1, c.tool_calls);
            try std.testing.expect(c.loop.?.closed_thinking == null);
            try std.testing.expectEqual(.repetition, c.loop.?.stopped.?.reason);
            try std.testing.expectEqual(@as(usize, if (state == .reasoning) 259 else 388), c.completion_tokens);
            try std.testing.expect(std.mem.indexOf(u8, replay.bytes, "\"type\":\"function_call\"") != null);
            try std.testing.expect(std.mem.indexOf(u8, replay.bytes, "\"reason\":\"repetition\"") != null);
            const complete = state == .reasoning;
            if (streaming) {
                const event = if (complete) "event: response.completed" else "event: response.incomplete";
                try std.testing.expect(std.mem.indexOf(u8, replay.bytes, event) != null);
            } else {
                const json = try std.json.parseFromSlice(std.json.Value, a, replay.bytes, .{});
                defer json.deinit();
                const response = json.value.object;
                try std.testing.expectEqualStrings(if (complete) "completed" else "incomplete", response.get("status").?.string);
                try std.testing.expectEqual(complete, response.get("incomplete_details").? == .null);
            }
        }
    }
}

test "Qwen4 unclosed thought respects stops, the output cap, guard opt-out and complete calls" {
    const a = std.testing.allocator;
    const engine = try a.create(batch.Engine);
    defer a.destroy(engine);
    engine.* = batch.Engine.init(std.testing.io, a, undefined, undefined, undefined, 0, 1);
    var tok: Tokenizer = undefined;
    var pieces = [_][]const u8{
        "reasoning", "</think>", " \n", "42", "<tool_call><function=f></function>", "</tool_call>", "STOP",
    };
    var specials = [_]@TypeOf(tok.special_tokens[0]){.{ .content = "</think>", .id = 1 }};
    tok.id_to_token = &pieces;
    tok.special_tokens = &specials;
    const Worker = struct {
        fn answer(rest: *batch.Request) !u32 {
            try std.testing.expectEqualSlices(u32, &.{ 3, 0, 1 }, rest.ids);
            _ = try immediateEos(rest);
            rest.out[0] = 3;
            rest.produced = 1;
            return 0;
        }
    };
    const Case = struct {
        ids: []const u32,
        cap: usize = 16,
        guard: bool = true,
        stop: []const u8 = "STOP",
        want: enum { empty, length, tool, text, stopped, recovered } = .empty,
    };
    for ([_]Case{
        .{ .ids = &.{0}, .cap = 3, .want = .recovered },
        .{ .ids = &.{ 0, 5 }, .want = .recovered },
        .{ .ids = &.{ 0, 5, 1, 3 }, .want = .text },
        .{ .ids = &.{0}, .cap = 2 },
        .{ .ids = &.{0}, .cap = 1, .want = .length },
        .{ .ids = &.{0}, .guard = false },
        .{ .ids = &.{ 0, 6 }, .want = .stopped },
        // A natural </think> may still be followed by immediate EOS.
        .{ .ids = &.{ 0, 1 } },
        .{ .ids = &.{ 0, 1, 2 } },
        .{ .ids = &.{ 0, 1, 4 } },
        .{ .ids = &.{ 0, 4, 5 }, .want = .tool },
        .{ .ids = &.{ 0, 1, 3 }, .want = .text },
        .{ .ids = &.{ 0, 1, 3 }, .want = .text, .stop = "</think>42end" },
    }) |case| {
        var ids: [16]u32 = undefined;
        @memcpy(ids[0..case.ids.len], case.ids);
        var job = replayJob(engine, &.{3}, ids[0..case.cap], case.ids.len);
        job.stop_tokens = &.{&.{6}};
        var out = replayOutput(&tok, &job, .chat);
        out.stop = &.{case.stop};
        if (!case.guard) out.detector = null;
        defer out.deinit();
        const c = try out.consumeWith(&job, Worker.answer);
        if (case.want == .recovered) {
            try std.testing.expectEqual(.unclosed_thought, c.loop.?.closed_thinking.?.reason);
            try std.testing.expectEqualStrings("42", c.text);
            try std.testing.expectEqual(case.ids.len + 2, c.completion_tokens);
            try std.testing.expectEqual(case.cap == c.completion_tokens, c.hit_max);
            try std.testing.expect(!c.loopStopped());
        } else {
            try std.testing.expectEqual(case.ids.len, c.completion_tokens);
            try std.testing.expect(c.loop == null or c.loop.?.closed_thinking == null);
            try std.testing.expectEqual(case.want == .empty, c.noAnswer());
            try std.testing.expectEqual(case.want == .stopped, c.stop_sequence != null);
            try std.testing.expectEqual(case.want == .length, c.hit_max);
            try std.testing.expectEqual(@as(usize, @intFromBool(case.want == .tool)), c.tool_calls);
            try std.testing.expectEqualStrings(if (case.want == .text) "42" else "", qwen4_chat.trim(c.text));
        }
    }
}

// Replay private evidence without copying prompts, output or model data
// into the repository. Re-encoding whole thoughts merges IDs across delta
// boundaries. The traces only contain text.
test "Qwen4 unclosed thought replays the captured 13603-token response" {
    const path = std.testing.environ.getPosix("PEREGRINE_QWEN4_UNCLOSED_SSE") orelse return error.SkipZigTest;
    try replayUnclosed(path, null, 13603, 13597, 55151, 55);
}

test "Qwen4 unclosed thought replays the captured 1351-token response and full request" {
    const path = std.testing.environ.getPosix("PEREGRINE_QWEN4_ORPHAN_SSE") orelse return error.SkipZigTest;
    const req = std.testing.environ.getPosix("PEREGRINE_QWEN4_ORPHAN_REQUEST") orelse return error.SkipZigTest;
    try replayUnclosed(path, req, 1351, 1348, 5498, 9);
}

fn replayUnclosed(path: []const u8, request: ?[]const u8, comptime tokens: usize, delta_count: usize, byte_count: usize, comptime tail: usize) !void {
    const dir = std.testing.environ.getPosix("PEREGRINE_QWEN4_DIR") orelse return error.SkipZigTest;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try Tokenizer.load(a, io, dir);
    defer tok.deinit();
    const capture = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20));
    var lines = std.mem.tokenizeAny(u8, capture, "\r\n");
    var text: std.ArrayList(u8) = .empty;
    const ids = try a.alloc(u32, 16384);
    var n: usize = 0;
    var deltas: usize = 0;
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {\"type\":\"response.reasoning_text.delta\"")) continue;
        const data = try std.json.parseFromSliceLeaky(struct { delta: []const u8 }, a, line[6..], .{ .ignore_unknown_fields = true });
        try text.appendSlice(a, data.delta);
        const part = try tok.encode(a, data.delta);
        if (n + part.len > ids.len) return error.UnexpectedTokenCount;
        @memcpy(ids[n..][0..part.len], part);
        n += part.len;
        deltas += 1;
    }
    try std.testing.expectEqual(delta_count, deltas);
    try std.testing.expectEqual(tokens, n);
    try std.testing.expectEqual(byte_count, text.items.len);
    const engine = try a.create(batch.Engine);
    engine.* = batch.Engine.init(io, a, undefined, undefined, undefined, 0, 1);
    const input = if (request) |file| try Io.Dir.cwd().readFileAlloc(io, file, a, .limited(1 << 20)) else "{\"input\":\"test\"}";
    const previous = api_response.served;
    api_response.served = api_response.qwen4_35b_a3b;
    defer api_response.served = previous;
    const params = try api_request.parseGeneration(a, input, 16384, 16384, .qwen4, .responses);
    defer params.deinit(a);
    const prompt = if (request != null) try tok.encode(a, params.prompt) else &.{};
    const tools = if (params.tools) |json| try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) else std.json.Value.null;
    if (request != null) {
        try std.testing.expectEqual(15651, prompt.len);
        try std.testing.expect(!params.thinking_disabled and params.tools != null);
        try std.testing.expectEqual(15, tools.array.items.len);
        const sampled = try api_request.parseGenerationWithDefaults(a, input, 16384, 16384, .qwen4, .responses, .{ .sample_thinking = true });
        defer sampled.deinit(a);
        try std.testing.expect(!params.sampling.enabled() and sampled.sampling.stochastic());
        try std.testing.expect(std.mem.eql(u8, params.prompt, sampled.prompt));
        const one = sampled.sampling.withBaseSeed(101, sampled.prompt).seed.?;
        const two = sampled.sampling.withBaseSeed(102, sampled.prompt).seed.?;
        try std.testing.expect(one != two);
    }
    const Worker = struct {
        fn submit(rest: *batch.Request) !u32 {
            try std.testing.expectEqual(tokens - tail + 1, rest.ids.len - rest.original_prompt_len.?);
            try std.testing.expectEqual(16384 - tokens - 1, rest.out.len);
            return immediateEos(rest);
        }
    };
    for ([_]bool{ true, false }) |guard| {
        var job = replayJob(engine, prompt, ids, n);
        var out = replayOutput(&tok, &job, .responses);
        out.tools = tools;
        out.stop = params.stop;
        // Exercise EOS at the original budget even if the automatic tool
        // reserve would now close this thought before it reaches the tail.
        if (guard) out.max_thinking_tokens = 14336 else out.detector = null;
        defer out.deinit();
        const c = try out.consumeWith(&job, Worker.submit);
        try std.testing.expect(std.mem.eql(u8, text.items, out.reasoning.items));
        try std.testing.expectEqual(n, c.reasoning_tokens);
        try std.testing.expectEqual(n + @as(usize, @intFromBool(guard)), c.completion_tokens);
        try std.testing.expectEqual(0, c.tool_calls);
        try std.testing.expect(c.noAnswer());
        try std.testing.expectEqual(guard, c.loop.?.closed_thinking != null);
        if (guard) {
            try std.testing.expectEqual(.unclosed_thought, c.loop.?.closed_thinking.?.reason);
            try std.testing.expectEqual(n, c.loop.?.closed_thinking.?.at_token);
        }
        const body = try api_response.buildJsonOutput(a, &params, c, .{ .content = c.text, .reasoning_content = out.reasoning.items });
        const json = (try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{})).object;
        try std.testing.expectEqualStrings("incomplete", json.get("status").?.string);
        try std.testing.expect(!json.contains("peregrine_seed"));
        try std.testing.expectEqualStrings("no_answer", json.get("incomplete_details").?.object.get("reason").?.string);
        std.debug.print("Qwen4 replay: {d} deltas, {d} reasoning tokens, guard={}, {d} output, {d} orphan tokens omitted from retry, incomplete/no_answer\n", .{ deltas, n, guard, c.completion_tokens, if (guard) @as(usize, tail) else 0 });
    }
    if (tokens > 12288) {
        var job = replayJob(engine, prompt, ids, n);
        var out = replayOutput(&tok, &job, .responses);
        defer out.deinit();
        const c = try out.consumeWith(&job, immediateEos);
        try std.testing.expectEqual(.reasoning_budget, c.loop.?.closed_thinking.?.reason);
        try std.testing.expectEqual(12288, c.reasoning_tokens);
        try std.testing.expectEqual(4095, job.out.len - c.completion_tokens);
    }
}

// Exercise the same reader, cancellation and continuation paths as a slow
// client consuming a completed worker buffer. Only the reasoning is supplied.
// The answer must come from the checkpoint, including after a cache boundary.
test "a looping thought closes once and leaves room for a real Qwen4 answer" {
    const dir = std.mem.span(std.c.getenv("PEREGRINE_QWEN4_DIR") orelse return error.SkipZigTest);
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var repo = try safetensors.Repository.open(gpa, io, dir);
    defer repo.deinit();
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var weights_ = try weights.Weights.upload(gpa, &device, &queue, &repo);
    defer weights_.deinit(gpa);
    var model = try qwen4.Model.init(&device, library, &weights_, &repo, 4096);
    defer model.deinit();
    var tok = try Tokenizer.load(gpa, io, dir);
    defer tok.deinit();
    const engine = try gpa.create(batch.Engine);
    defer gpa.destroy(engine);
    engine.* = batch.Engine.init(io, gpa, &device, &queue, &model, 8192, 1);
    const worker = try engine.start();
    defer engine.shutdown(worker);

    const params = try api_request.parseGeneration(gpa,
        \\{"input":"What is six times seven? Reply with the number only.","reasoning":{"effort":"xhigh"}}
    , 4096, 4096, .qwen4, .responses);
    defer params.deinit(gpa);
    const prompt = try tok.encode(gpa, params.prompt);
    defer gpa.free(prompt);
    const stop = try params.encodeStops(gpa, &tok);
    defer stop_sequences.freeTokenSequences(gpa, stop);
    var prelude: std.ArrayList(u8) = .empty;
    defer prelude.deinit(gpa);
    for (0..200) |i| try prelude.print(gpa, "Calculation {d} also gives 42.\n", .{i});
    const unclosed = try tok.encode(gpa, prelude.items);
    defer gpa.free(unclosed);
    try prelude.appendSlice(gpa, " The result is 42. I should just give the number." ** 42);
    const thought = try tok.encode(gpa, prelude.items);
    defer gpa.free(thought);
    const buffer = try gpa.alloc(u32, thought.len + 512);
    defer gpa.free(buffer);
    // Nonperiodic prelude, then an exact cycle. Exercise the boundary
    // without sending an extra prompt or committing a reasoning snapshot.
    const Case = struct { cap: usize, ids: []const u32, natural_eos: bool = false };
    for ([_]Case{
        .{ .cap = buffer.len, .ids = thought },
        .{ .cap = 1024, .ids = thought },
        .{ .cap = buffer.len, .ids = unclosed, .natural_eos = true },
    }) |case| {
        const cap = case.cap;
        const initial = case.ids;
        @memcpy(buffer[0..initial.len], initial);
        var job: batch.Request = .{
            .engine = engine,
            .socket = -1,
            .ids = prompt,
            .out = buffer[0..cap],
            .stop_tokens = stop,
            .produced = @min(cap, initial.len),
            .done = true,
            .cached = 0,
        };
        var out: Output = .{
            .gpa = gpa,
            .tok = &tok,
            .stop = params.stop,
            .tools = .null,
            .reader = .{ .tools = false, .state = .reasoning },
            .prompt = prompt,
            .thinking = true,
            .detector = .{},
            .endpoint = .responses,
        };
        defer out.deinit();
        const c = try out.consume(&job);
        const loop = c.loop orelse return error.MissingLoop;
        const hit = loop.closed_thinking orelse return error.MissingRecovery;
        if (case.natural_eos) {
            try std.testing.expect(hit.reason == .unclosed_thought);
            try std.testing.expectEqual(unclosed.len, hit.at_token);
        } else if (cap == 1024) {
            try std.testing.expect(hit.reason == .reasoning_budget);
            try std.testing.expectEqual(896, hit.at_token);
        } else {
            try std.testing.expect(hit.reason == .repetition);
            try std.testing.expect(hit.at_token > 2048 and hit.at_token < job.produced);
        }
        try std.testing.expectEqual(null, loop.stopped);
        try std.testing.expectEqual(hit.at_token, c.reasoning_tokens);
        try std.testing.expect(c.completion_tokens > hit.at_token + 1 and !c.hit_max);
        try std.testing.expectEqualStrings("42", std.mem.trim(u8, c.text, " \r\n\t"));
        const snapshot = engine.snapshot();
        try std.testing.expectEqual(0, snapshot.cache.cached_tokens);
        try std.testing.expectEqual(0, snapshot.stats.hits + snapshot.stats.misses);
        std.debug.print("Qwen4 recovered from {s} at {d} reasoning tokens, answer {s}\n", .{ @tagName(hit.reason), hit.at_token, c.text });
    }
}

// The private SSE file stays outside the tree. Encoding the concatenation
// alone is insufficient: a delta may include a previously held marker prefix.
// Replay one ID at a time through the actual streaming reader and check every
// delta, including the remainder after the first hit.
test "Qwen4 replays the captured 65536-token reasoning stream" {
    const path = std.testing.environ.getPosix("PEREGRINE_QWEN4_LOOP_SSE") orelse return error.SkipZigTest;
    const dir = std.testing.environ.getPosix("PEREGRINE_QWEN4_DIR") orelse return error.SkipZigTest;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try Tokenizer.load(a, io, dir);
    defer tok.deinit();
    const archive = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20));
    var in: Io.Reader = .fixed(archive);
    var gz: std.compress.flate.Decompress = .init(&in, .gzip, try a.alloc(u8, 65536));
    const stream = try gz.reader.allocRemaining(a, .limited(64 << 20));
    var lines = std.mem.tokenizeAny(u8, stream, "\r\n");
    var text: std.ArrayList(u8) = .empty;
    var ends: std.ArrayList(usize) = .empty;
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {\"type\":\"response.reasoning_text.delta\"")) continue;
        const data = try std.json.parseFromSliceLeaky(struct { delta: []const u8 }, a, line[6..], .{ .ignore_unknown_fields = true });
        try text.appendSlice(a, data.delta);
        try ends.append(a, text.items.len);
    }
    const ids = try tok.encode(a, text.items);
    try std.testing.expectEqual(65536, ids.len);
    try std.testing.expectEqual(ids.len, ends.items.len);
    var out: Output = .{ .gpa = a, .tok = &tok, .stop = &.{}, .tools = .null, .reader = .{ .tools = true, .state = .reasoning }, .prompt = &.{}, .thinking = true, .detector = .{}, .endpoint = .responses };
    defer out.deinit();
    for (ends.items, 1..) |end, n| {
        try Output.emit(&out, ids[0..n]);
        try std.testing.expectEqual(end, out.reasoning.items.len);
        if (out.hit != null) out.detector = null;
    }
    try std.testing.expect(std.mem.eql(u8, text.items, out.reasoning.items));
    const hit = out.hit orelse return error.MissingLoop;
    try std.testing.expectEqual(7536, hit.at_token);
    try std.testing.expectEqual(380, hit.period.?);
    std.debug.print("Qwen4 recorded replay: {d} deltas match, detected period {d} at output {d}\n", .{ ids.len, hit.period.?, hit.at_token });
}
