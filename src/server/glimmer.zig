//! Muse Glimmer 1.5 serving. Each stream owns its KV and draft.
//! A batch shares one forward workspace, without holding the queue for
//! tokenization, client I/O, or dashboard reads.
const std = @import("std");
const Io = std.Io;
const metal = @import("../runtime/metal.zig");
const Family = @import("../model/qwen4/gpu.zig").Family;
const Repository = @import("../model/safetensors.zig").Repository;
const Tokenizer = @import("../model/tokenizer.zig").Tokenizer;
const Template = @import("../glimmer_chat.zig").Template;
const gl = @import("../model/glimmer/model.zig");
const config = @import("../model/glimmer/config.zig");
const gen = @import("../model/glimmer/generate.zig");
const Batch = @import("glimmer_batch.zig");
const Disk = @import("glimmer_disk.zig");
const image = @import("../model/glimmer/image.zig");
const vision = @import("../model/glimmer/vision.zig");
const ImageCache = @import("glimmer_vision.zig");
const Speech = @import("glimmer_speech.zig");
const systemone = @import("../systemone.zig");
const decision = @import("../model/glimmer/decision.zig");
const scoring = @import("glimmer_decision.zig");
const fmt = @import("../model/glimmer/format.zig");
const api = @import("../api/response.zig");
const request = @import("../api/request.zig");
const Output = @import("glimmer_output.zig");
const Reject = @import("glimmer_reject.zig");
const Status = @import("status.zig");
const metrics = @import("metrics.zig");
const errors = @import("errors.zig");
const transport = @import("generation_http.zig");
const now = @import("../runtime/time.zig").monotonicNowNs;
const ms = @import("../runtime/time.zig").msFromNs;
const effective = @import("generation_limits.zig").effectiveMaxNewTokens;
const WarmWindow = @import("warm_window.zig").WarmWindow;
const A = std.mem.Allocator;
const S = []const u8;
const Request = std.http.Server.Request;
const Socket = std.posix.fd_t;

pub const Options = struct {
    bits: config.Bits,
    decode: config.Decode = .auto,
    reject_dir: ?S = null,
    batch_limit: usize,
    tiled: bool = false,
    vision: bool = false,
    speech_locale: ?S = null,
    speech_engine: @import("../api/audio.zig").Engine = .tinyasr,
    cache_retries: bool = false,
    pack_decisions: bool = false,
    combined_draft: bool = false,
    share_prefix: bool = false,
    kv_pool_tokens: ?usize = null,
    webui: bool,
    max_total_tokens: usize,
    default_new_tokens: u32,
    max_new_tokens: u32,
    max_thinking_tokens: ?u32,
    drop_reasoning_history: bool,
    base_seed: ?u64,
    prefix_cache_tokens: usize,
    prefix_cache_dir: ?S,
    prefix_cache_disk_bytes: u64,
    max_active_connections: usize,
    socket_timeout_seconds: u32,
    keep_warm_seconds: u32,
    warm_on_type: bool,
    no_dflash: bool,
    dflash_dir: ?S,
};

const Context = struct {
    gpa: A,
    io: Io,
    options: Options,
    rejects: ?*Reject,
    revision: ?S,
    status: Status,
    metrics: metrics.MetricsState,
    connection_slots: Io.Semaphore,
    tok: *const Tokenizer,
    prompt_template: *const Template,
    model: *gl.Model,
    images: ?*ImageCache,
    speech: ?*Speech,
    batch: Batch,
    disk: ?*Disk,
    decisions: scoring.Lane,
    cache_limit: u32,
    closer: []const u32,
    direct: []const u32,
    publication: Io.Mutex = .init,
    admission: Io.Mutex = .init,
    cached: u32 = 0,
    entries: u32 = 0,
    logits_entries: u32 = 0,
    stats: metrics.CumulativeCacheStats = .{
        .hits = 0,
        .misses = 0,
        .hit_tokens = 0,
        .computed_tokens = 0,
        .evictions = 0,
        .prefill_chunk_tokens = config.chunk,
        .prefill_chunk_group_size = 1,
    },
    idle: ?*metal.IdleResidency,
    window: WarmWindow = .{},
    ready: Io.Event = .unset,
    stopping: bool = false,

    pub const template = request.Template.glimmer;
    pub const serveChat = chat;

    const WarmResult = struct {
        object: S = "prefix.warmup",
        status: enum { ready, busy, no_space, superseded },
        prompt_tokens: usize = 0,
        cached_tokens: usize = 0,
        computed_tokens: usize = 0,
        reused_tokens: usize = 0,
        cached_logits: bool = false,
        image_tokens: usize = 0,
        image_cache_hits: u32 = 0,
        image_prefix_hits: u32 = 0,
        image_encode_ms: f64 = 0,
        image_max_stage_ms: f64 = 0,
        prefill_ms: f64 = 0,
        prefill_yields: usize = 0,
    };

    /// Accept the Chat envelope so the checkpoint has the same template,
    /// visual identities and token boundaries as an ordinary prompt.
    pub fn serveWarmup(self: *Context, req: *Request, body: S, socket: Socket) !void {
        const cache = self.images orelse return errors.respondRequestError(self.gpa, req, self.caps(), .chat, error.VisionDisabled);
        var defaults = self.generationDefaults();
        defaults.speech = null;
        const params = request.parseGenerationWithDefaults(self.gpa, body, self.options.default_new_tokens, self.options.max_new_tokens, template, .chat, defaults) catch |e|
            return errors.respondRequestError(self.gpa, req, self.caps(), .chat, e);
        defer params.deinit(self.gpa);
        if (params.images.len == 0 or params.stream)
            return errors.respondRequestError(self.gpa, req, self.caps(), .chat, error.InvalidImageWarmup);

        const report: WarmResult = self.prepareFrame(cache, &params, socket) catch |e| switch (e) {
            error.PreviewBusy => .{ .status = .busy },
            error.PreviewSuperseded => .{ .status = .superseded },
            error.PreviewNoSpace => .{ .status = .no_space },
            error.Canceled => return error.ConnectionResetByPeer,
            else => return errors.respondGenError(self.gpa, req, self.caps(), .chat, e),
        };
        // A slow reader never keeps a preview lease or GPU ticket.
        const result = try std.json.Stringify.valueAlloc(self.gpa, report, .{});
        defer self.gpa.free(result);
        try req.respond(result, .{ .keep_alive = true, .extra_headers = &api.json_ct });
    }

    fn prepareFrame(self: *Context, cache: *ImageCache, params: *const request.ChatParams, socket: Socket) !WarmResult {
        const prompt = try self.tok.encode(self.gpa, params.prompt);
        defer self.gpa.free(prompt);
        _ = try effective(prompt.len, 1, self.options.max_total_tokens);
        if (!Batch.connected(socket)) return error.Canceled;
        var job = cache.preview(&self.status);
        job.transfer = params.images.len == 1 and params.images[0].key.grid.tokens() <= ImageCache.compact_rows;
        job.lock();
        defer job.unlock();
        try job.check();
        const slot = try self.batch.tryPreview(prompt.len, self.status.active.load(.monotonic));
        defer self.batch.release(slot);
        // Very small contexts do not allocate private activations.
        // Never interrupt a decoder with an unsplittable prompt.
        if (self.batch.activeStreams() != 0 and slot.stream.state.activations == null) return error.PreviewBusy;
        defer self.afterWork();

        const keys = try self.gpa.dupe(u32, prompt);
        defer self.gpa.free(keys);
        var buf: [image.max_images]usize = undefined;
        const starts = buf[0..params.images.len];
        try cache.bind(keys, params.images, starts);
        var prepared = try cache.prepare(&self.batch, socket, params.images, starts, slot.stream.state.reusable(keys), job);
        defer prepared.deinit(self.gpa);
        errdefer |err| {
            const interrupted = err == error.PreviewBusy and job.oneQuestion() and Batch.connected(socket);
            if (interrupted) prepared.offerProjection();
            if (!interrupted or !slot.retainPreview(keys, starts[0] - 1)) slot.stream.state.invalidate();
            self.publish(slot, null, 0, null);
        }
        const pre = try self.prefill(slot, socket, prompt, keys, &prepared, null);
        if (!Batch.connected(socket)) return error.Canceled;
        try job.check();
        prepared.commitPreview();
        slot.preview = keys[starts[starts.len - 1] - 1];
        self.publish(slot, pre, prompt.len, null);
        var result = WarmResult{
            .status = .ready,
            .prompt_tokens = prompt.len,
            .cached_tokens = slot.published,
            .computed_tokens = prompt.len - pre.reused,
            .reused_tokens = pre.reused,
            .cached_logits = slot.published_logits,
            .image_cache_hits = prepared.hits,
            .image_prefix_hits = prepared.prefix_hits,
            .image_encode_ms = ms(prepared.work_ns),
            .image_max_stage_ms = ms(prepared.max_stage_ns),
            .prefill_ms = ms(pre.elapsed_ns),
            .prefill_yields = pre.yields,
        };
        for (params.images) |im| result.image_tokens += im.key.grid.tokens();
        return result;
    }

    pub fn serveDecision(self: *Context, req: *Request, body: S, socket: Socket, metric: *metrics.Request) !void {
        metric.setMode(.systemone);
        metric.record.stream = false;
        var parsed = systemone.parseUser(self.gpa, body, api.isServedModelId) catch |err| {
            metric.record.error_kind = .validation;
            return errors.respondRequestError(self.gpa, req, self.caps(), .chat, err);
        };
        defer parsed.deinit();
        metric.record.questions = @intCast(parsed.questions.len);
        self.decide(req, &parsed, socket, metric) catch |err| {
            metric.record.error_kind = metrics.errorKind(err);
            if (metric.record.error_kind == .client_disconnect) return err;
            return errors.respondGenError(self.gpa, req, self.caps(), .chat, err);
        };
    }

    fn decide(self: *Context, req: *Request, parsed: *systemone.Request, socket: Socket, metric: *metrics.Request) !void {
        if (!Batch.connected(socket)) return error.ConnectionResetByPeer;
        if (self.decisions.limit == 0) return error.DecisionCapacity;
        const a = parsed.arena.allocator();
        const input = try decision.prepare(a, self.tok, self.prompt_template, parsed, self.options.max_total_tokens, null);
        metric.record.setup_ms = ms(now() -| metric.record.started_mono_ns);
        var target = scoring.Target{ .model = self.model, .socket = socket, .pack = self.options.pack_decisions };
        const timing = self.decisions.run(&self.batch, &target, parsed.questions, input) catch |err| switch (err) {
            error.BufferCreateFailed => return error.DecisionCapacity,
            else => return err,
        };
        if (timing.forwarded != 0) self.afterWork();
        metric.record.queue_ms = ms(timing.queue_ns);
        metric.record.prefill_ms = ms(timing.score_ns);
        metric.record.prefill_yields = @intCast(timing.yields);
        metric.record.batch_size = @intCast(timing.width);
        metric.record.cached_questions = @intCast(timing.cached);
        // Usage charges the input exactly once. Physical work can include
        // a recomputed partial tile or a repeated question's cached logits.
        metric.record.decision_prefill_tokens = @intCast(timing.forwarded);
        metric.setPromptStats(@intCast(input.input_tokens), 0, @intCast(timing.reused), @intCast(input.input_tokens - timing.reused));
        self.publication.lockUncancelable(self.io);
        metric.setCacheSnapshot(self.snapshot());
        self.publication.unlock(self.io);
        const result = try systemone.writeResponse(a, api.served.id, parsed, input.probabilities, input.input_tokens);
        self.status.decisionUsage(input.input_tokens);
        try req.respond(result, .{ .keep_alive = true, .extra_headers = &api.json_ct });
    }

    pub fn caps(self: *const Context) errors.TokenCaps {
        return .{ .default_new = self.options.default_new_tokens, .max_new_cap = self.options.max_new_tokens, .max_total = self.options.max_total_tokens };
    }

    pub fn generationDefaults(self: *const Context) request.GenerationDefaults {
        return .{
            .glimmer = self.prompt_template,
            .max_thinking_tokens = self.options.max_thinking_tokens,
            .drop_reasoning_history = self.options.drop_reasoning_history,
            .image_probe = if (self.images != null) vision.probe else null,
            .speech = if (self.speech) |backend| backend.backend() else null,
        };
    }

    // Keep the weights resident for a bounded time after use. A typing
    // hint carries no text. Neither timer nor hint can interrupt a forward.
    pub fn typingHint(self: *Context) void {
        self.publication.lockUncancelable(self.io);
        defer self.publication.unlock(self.io);
        self.window.hint(now());
        self.ready.set(self.io);
    }

    fn afterWork(self: *Context) void {
        if (self.idle == null) return;
        self.publication.lockUncancelable(self.io);
        defer self.publication.unlock(self.io);
        self.window.afterWork(now(), self.options.keep_warm_seconds);
        self.ready.set(self.io);
    }

    fn standby(self: *Context) void {
        while (true) {
            self.publication.lockUncancelable(self.io);
            const stop = self.stopping;
            const delay = self.window.delay(now());
            if (delay == 0) self.window.next = now() + WarmWindow.interval;
            self.ready.reset();
            self.publication.unlock(self.io);
            if (stop) return;
            if (delay) |ns| {
                if (ns == 0) {
                    if (self.batch.tryStandby()) {
                        defer self.batch.leave();
                        if (!self.idle.?.refresh(&self.model.queue)) {
                            std.log.warn("Glimmer Metal idle refresh failed. Disabling it.", .{});
                            return;
                        }
                    }
                } else self.ready.waitTimeout(self.io, .{ .duration = .{ .clock = .awake, .raw = .fromNanoseconds(ns) } }) catch {};
            } else self.ready.waitUncancelable(self.io);
        }
    }

    fn stopStandby(self: *Context, thread: std.Thread) void {
        self.publication.lockUncancelable(self.io);
        self.stopping = true;
        self.ready.set(self.io);
        self.publication.unlock(self.io);
        thread.join();
    }

    fn snapshot(self: *Context) metrics.CacheSnapshot {
        return .{
            .cached_tokens = self.cached,
            .max_cache_tokens = self.cache_limit,
            .resident_entries = self.entries,
            .reserved_tokens = self.cache_limit,
            .resident_tokens = self.cached,
            .pinned_entries = 0,
            .cached_logits = self.logits_entries != 0,
            .evictions_total = self.stats.evictions,
        };
    }

    fn claim(self: *Context, prompt: []const u32, cap: usize, socket: Socket, metric: *metrics.Request) !*Batch.Slot {
        if (self.batch.pool == 0) return self.batch.reserveTurn(prompt, cap, socket);
        // One waiter owns the next admission. It can wait for active streams
        // to finish without blocking decode, publication or slot release.
        self.admission.lockUncancelable(self.io);
        defer self.admission.unlock(self.io);
        const slot = try self.batch.reserveTurn(prompt, cap, socket);
        defer self.batch.leave();
        errdefer self.batch.release(slot);
        const state = &slot.stream.state;
        try self.cover(slot, state.reserved, state.prefillStripes(prompt.len), metric);
        return slot;
    }

    // Only the queue owner may expand a physical grant. Publish it once
    // all trims succeed, even if a peer releases mid-fence.
    fn cover(self: *Context, slot: *Batch.Slot, through: usize, preferred: usize, metric: *metrics.Request) !void {
        const plan = try self.batch.plan(slot, through, preferred);
        const keep = plan.keep;
        // No scheduler mutex during a mapping fence or metrics publication.
        // Only this slot and idle slots can be trimmed.
        for (self.batch.slots, 0..) |*s, i| {
            const state = &s.stream.state;
            if (keep[i] >= state.sparse.?.count) continue;
            const prior = state.resident();
            try state.trim(keep[i]);
            if (prior != state.resident()) self.publish(s, null, 0, metric);
        }
        slot.stream.state.reserved = plan.through;
    }

    fn prefill(self: *Context, slot: *Batch.Slot, socket: Socket, prompt: []const u32, keys: []const u32, prepared: *const ImageCache.Prepared, disk_stats: ?*Disk.Stats) !gl.Prefill {
        const job = prepared.job;
        // Slot addresses are stable for the life of the server. Read
        // their checkpoints only inside a GPU turn, like sparse trimming.
        var peers: [config.max_streams]*const gl.State = undefined;
        var n: usize = 0;
        if (allowPeerImport(self.status.settings.glimmer_share_prefix orelse false, job, keys.len)) {
            for (self.batch.slots) |*other| {
                if (other == slot) continue;
                peers[n] = &other.stream.state;
                n += 1;
            }
        }
        // Image keys include process-local registry tags. Never look them
        // up on disk, even when every image row was already in RAM.
        const disk = if (disk_stats != null) self.disk else null;
        if (disk) |d| try d.restore(&slot.stream.state, keys, peers[0..n], disk_stats.?);
        var result: gl.Prefill = .{ .cache_ids = keys, .images = prepared.spans[0..prepared.count], .background = job != null };
        var first = true;
        var claimant: ?Socket = null;
        while (true) {
            const competing = if (job) |preview| blk: {
                if (claimant == null) {
                    self.batch.beginPreview(preview, socket) catch |err| {
                        if (err != error.PreviewBusy or !preview.oneQuestion() or result.layer == 0 or
                            slot.stream.state.retry == null or !self.model.kernels.native or self.model.bits != .q8 or
                            prepared.count != 1) return err;
                        claimant = self.batch.finishFor(
                            keys,
                            prepared.spans[0].start - 1,
                            slot.stream.state.pos.length,
                            result.layer,
                            result.shared,
                        ) orelse return err;
                    };
                }
                if (claimant != null) {
                    // Continue the original forward on the original slot.
                    // A foreground turn can start on groups of four layers.
                    // Stay at preview granularity until the next such group.
                    result.background = result.layer % 4 != 0;
                    self.batch.beginChunk();
                }
                break :blk true;
            } else if (n != 0 and result.layer == 0)
                self.batch.joinPrompt(slot, keys, first)
            else
                self.batch.beginPrompt();
            var pending: ?gl.State.PendingPrefix = null;
            defer self.batch.leavePrompt(slot, pending);
            if (claimant) |client| {
                if (!job.?.oneQuestion() or !Batch.connected(client)) return error.PreviewBusy;
            } else if (job) |preview| {
                // A question can arrive between the grant and this check.
                // Return the unused ticket before trying finishFor. The chat
                // counter only advances, so beginPreview will see the arrival.
                if (try preview.yieldToQuestion(result.layer)) continue;
            }
            // A busy slot is never trimmed. A peer loan can only extend
            // its restore. Check under the ticket before relying on either.
            if (first and prepared.through != 0 and slot.stream.state.reusable(keys) < prepared.through)
                return error.ImageTokenMismatch;
            if (!Batch.connected(socket)) return error.Canceled;
            const before = result.elapsed_ns;
            var done = try self.model.prefillTurn(&slot.stream.state, prompt, first, &result, peers[0..n], competing);
            // A preview can import once under its first GPU ticket. It
            // never joins a producer or advertises its own unfinished work.
            if (job != null) n = 0;
            // No new chunk or scalar tail for an interrupted preview.
            if (claimant != null and result.layer == 0) return error.PreviewBusy;
            // Keep the scalar tail on a short image turn. It still uses
            // its own verify pass. Peers must rejoin at every boundary.
            if (!done and competing and n == 0 and job == null and
                finishImagePrompt(prepared.image_rows, prompt.len, slot.stream.state.pos.length, result.layer, result.elapsed_ns - before))
            {
                if (!Batch.connected(socket)) return error.Canceled;
                done = try self.model.prefillTurn(&slot.stream.state, prompt, false, &result, &.{}, true);
            }
            if (done) {
                result.images = &.{};
                result.cache_ids = null;
                break;
            }
            if (n != 0 and result.layer != 0) pending = slot.stream.state.pendingPrefix(keys);
            first = false;
        }
        // Disk I/O runs outside the prompt ticket. The slot remains ours
        // until the request ends, so its checkpoint cannot be trimmed.
        if (disk) |d| {
            if (!Batch.connected(socket)) return error.Canceled;
            d.save(&slot.stream.state, disk_stats.?);
            if (!Batch.connected(socket)) return error.Canceled;
            result.elapsed_ns += disk_stats.?.restore_ns + disk_stats.?.write_ns;
        }
        return result;
    }

    fn publish(self: *Context, slot: *Batch.Slot, pre: ?gl.Prefill, count: usize, metric: ?*metrics.Request) void {
        self.publication.lockUncancelable(self.io);
        defer self.publication.unlock(self.io);
        if (slot.published != 0) {
            if (metric != null and (pre == null or pre.?.reused == 0)) self.stats.evictions += 1;
            self.cached -= slot.published;
            self.entries -= 1;
        }
        self.logits_entries -= @intFromBool(slot.published_logits);
        const state = &slot.stream.state;
        slot.published = @intCast(state.resident());
        slot.published_logits = state.retry != null and state.retry.?.terminal != null;
        self.logits_entries += @intFromBool(slot.published_logits);
        self.cached += slot.published;
        self.entries += @intFromBool(slot.published != 0);
        const record = metric orelse return;
        if (pre) |p| {
            if (p.reused > 0) self.stats.hits += 1 else self.stats.misses += 1;
            self.stats.hit_tokens += p.reused;
            self.stats.computed_tokens += count - p.reused;
        }
        record.setCacheSnapshot(self.snapshot());
    }

    pub fn dashboardSnapshot(self: *Context) metrics.Live {
        self.publication.lockUncancelable(self.io);
        defer self.publication.unlock(self.io);
        return .{
            .busy = self.status.active.load(.monotonic) != 0,
            .glimmer = .{ .active_streams = self.batch.activeStreams(), .limit = self.batch.slots.len, .draft = self.model.draft != null, .pool = self.batch.poolUsage() },
            .glimmer_disk = if (self.disk) |d| blk: {
                const usage = d.usage();
                break :blk .{ .bytes = usage.bytes, .entries = usage.entries, .limit = d.limit };
            } else null,
            .cache = self.snapshot(),
            .stats = self.stats,
            .config = .{ .max_cache_tokens = self.cache_limit, .prefill_chunk_tokens = config.chunk, .prefill_chunk_group_size = 1 },
        };
    }
};

// A local model path can contain private information. Only record a
// recognizable Hugging Face snapshot hash, never its parent directories.
fn snapshotRevision(dir: S) ?S {
    const name = std.fs.path.basename(dir);
    if (name.len != 40 or !std.mem.eql(u8, std.fs.path.basename(std.fs.path.dirname(dir) orelse return null), "snapshots")) return null;
    for (name) |ch| if (!std.ascii.isHex(ch)) return null;
    return name;
}

fn allowPeerImport(enabled: bool, job: ?ImageCache.Preview, len: usize) bool {
    if (!enabled) return false;
    // Keep background copies bounded. Prompt generation keeps the
    // normal scheduler, including long-context sharing at each boundary.
    if (job) |preview| return preview.transfer and len <= 2 * config.chunk;
    return true;
}

test "only opt-in compact previews may borrow an aligned header from another frame" {
    const t = std.testing;
    var cache = ImageCache{ .a = t.allocator, .io = t.io };
    var status = Status{ .settings = undefined, .started = 0 };
    var job = cache.preview(&status);
    try t.expect(!allowPeerImport(true, job, 2000));
    job.transfer = true;
    try t.expect(!allowPeerImport(false, job, 2165));
    try t.expect(allowPeerImport(true, job, 2165));
    try t.expect(!allowPeerImport(true, job, 2 * config.chunk + 1));
    try t.expect(allowPeerImport(true, null, 3 * config.chunk));
    try t.expect(!allowPeerImport(false, null, 2165));

    var saved = [_]u32{10} ** 2635;
    const tag = 1647;
    saved[tag] = image.Registry.first_tag;
    @memset(saved[tag + 1 ..][0..510], image.patch_id);
    var frame = saved;
    frame[tag] += 1;
    var source: gl.State = undefined;
    source.checkpoint = saved.len - 1;
    source.prefix = &saved;
    source.retry = .{};
    var destination: gl.State = undefined;
    destination.checkpoint = 0;
    destination.limit = 4096;
    destination.retry = .{};
    const keys = frame[0..2165];
    const loan = destination.bestPeer(keys, true, &.{&source}) orelse return error.MissingHeader;
    try t.expect(loan.source == &source and !loan.terminal and loan.first_tile);
    try t.expectEqual(1632, loan.through);
    frame[0] += 1;
    try t.expect(destination.bestPeer(keys, true, &.{&source}) == null);
    frame[0] -= 1;
    source.retry.?.gap = 1;
    try t.expect(destination.bestPeer(keys, true, &.{&source}) == null);
}

// The last token takes a separate weight sweep. Only admit it when
// a short prompt has finished every other row in a short GPU turn.
fn finishImagePrompt(rows: usize, len: usize, position: usize, layer: usize, elapsed: u64) bool {
    return rows != 0 and rows <= ImageCache.compact_rows and len <= config.chunk and
        layer == 0 and position + 1 == len and elapsed <= 48 * std.time.ns_per_ms;
}

test "short image prefill may finish one scalar row on the same turn" {
    const t = std.testing;
    const limit = 48 * std.time.ns_per_ms;
    try t.expect(finishImagePrompt(510, 682, 681, 0, limit));
    try t.expect(finishImagePrompt(512, config.chunk, config.chunk - 1, 0, 1));
    try t.expect(!finishImagePrompt(510, 682, 681, 0, limit + 1));
    try t.expect(!finishImagePrompt(510, 682, 681, 48, 1));
    try t.expect(!finishImagePrompt(510, 682, 680, 0, 1));
    try t.expect(!finishImagePrompt(510, config.chunk + 1, config.chunk, 0, 1));
    try t.expect(!finishImagePrompt(0, 682, 681, 0, 1));
    try t.expect(!finishImagePrompt(513, 682, 681, 0, 1));
}

// Also called on the automatic fallback. A failed draft must leave
// neither a tree pipeline nor a wide verifier in the target-only run.
fn configureDraft(cfg: *gl.Config, dir: ?S, combine: bool) void {
    cfg.draft_dir = dir;
    cfg.global_tree = cfg.tile_q8 and dir != null;
    // Use the same lossless tile layout and the existing draft width.
    // Target-only fallback must not load either verification pipeline.
    cfg.fused_gate = cfg.global_tree;
    cfg.compact_tiles = cfg.global_tree;
    cfg.wide_verifier = cfg.global_tree and combine;
    // A prompt match needs no assistant tree. The target can verify
    // another 16 tokens in the same weight sweep, even with one slot.
    cfg.long_copy = cfg.global_tree;
}

test "tiled Glimmer keeps its target layout if the automatic assistant is unavailable" {
    for ([_]bool{ true, false }) |tiled| {
        var cfg = gl.Config{ .tile_q8 = tiled, .capacity = 8192, .cache_tokens = 4096, .streams = 4 };
        configureDraft(&cfg, "assistant", true);
        try std.testing.expectEqual(tiled, cfg.wide_verifier);
        try std.testing.expectEqual(tiled, cfg.global_tree);
        try std.testing.expectEqual(tiled, cfg.fused_gate);
        try std.testing.expectEqual(tiled, cfg.compact_tiles);
        try std.testing.expectEqual(tiled, cfg.long_copy);
        configureDraft(&cfg, "assistant", false);
        try std.testing.expectEqual(tiled, cfg.long_copy);
        try std.testing.expect(!cfg.wide_verifier);
        try std.testing.expectEqual(tiled, cfg.global_tree);
        try std.testing.expectEqual(tiled, cfg.fused_gate);
        try std.testing.expectEqual(tiled, cfg.compact_tiles);
        configureDraft(&cfg, null, true);
        try std.testing.expect(!cfg.wide_verifier and !cfg.global_tree and !cfg.long_copy and cfg.draft_dir == null);
        try std.testing.expect(!cfg.fused_gate and !cfg.compact_tiles);
        try std.testing.expectEqual(tiled, cfg.tile_q8);
    }
}

pub fn run(a: A, io: Io, dir: S, repo: *const Repository, listener: *Io.net.Server, options: Options) !void {
    api.served = if (options.bits == .q8) api.glimmer_q8 else api.glimmer_q4;
    var speech = if (options.speech_locale) |locale| try Speech.start(a, io, options.speech_engine, locale) else null;
    defer if (speech) |*s| s.deinit(a);
    if (options.vision) try vision.open(a, io, dir, repo);
    defer if (options.vision) vision.close();
    var tok = try Tokenizer.loadGlimmer(a, io, dir);
    defer tok.deinit();
    var template = try Template.load(a, io, dir);
    defer template.deinit();
    const labels = decision.labelIds(a, &tok) catch |err| {
        std.log.err("Glimmer System One requires each label to be a distinct single token after the user-recipient header ({s}).", .{@errorName(err)});
        return err;
    };
    const pin = comptime std.mem.trimEnd(u8, @embedFile("../model/glimmer/dflash-revision.txt"), "\r\n");
    const snapshot = "models--exa-quants--Muse-Glimmer-1.5-30B-assistant-MLX-8bit/snapshots/" ++ pin;
    const cached = if (options.no_dflash or options.dflash_dir != null) null else @import("hf_snapshot.zig").path(a, io, snapshot) catch null;
    defer if (cached) |p| a.free(p);
    var cfg = gl.Config{
        .decode = if (options.tiled) .nax else options.decode,
        .capacity = options.max_total_tokens,
        .streams = options.batch_limit,
        .kv_pool_tokens = options.kv_pool_tokens,
        .cache_tokens = options.prefix_cache_tokens,
        .disk_staging_bytes = if (options.prefix_cache_dir != null) Disk.staging_bytes else 0,
        .tile_q8 = options.tiled,
        .cache_retries = options.cache_retries,
        .vision = options.vision,
    };
    configureDraft(&cfg, options.dflash_dir orelse cached, options.combined_draft);
    const model = gl.Model.open(a, io, repo, options.bits, cfg) catch |err| blk: {
        // A bad or oversized automatic draft must not prevent target-only use.
        // An explicit directory is a requirement and its error reaches the CLI.
        if (cached == null or err == error.RequiresM5Glimmer8Bit or err == error.PlacementSparseUnavailable or err == error.InvalidGlimmerPool) return err;
        std.log.warn("Automatic Glimmer DFlash2 unavailable ({s}). Using ordinary decoding.", .{@errorName(err)});
        configureDraft(&cfg, null, false);
        break :blk try gl.Model.open(a, io, repo, options.bits, cfg);
    };
    defer model.close();
    if (options.vision) try vision.load(a, repo);
    const images = if (options.vision) try ImageCache.create(a, io) else null;
    defer if (images) |cache| cache.destroy();
    const decision_limit = scoring.Lane.capacity(cfg.capacity, model.limits.total(), model.working_set);
    if (options.pack_decisions and (model.kernels.decode != .nax or decision_limit < gl.State.decision_rows)) {
        std.log.err("--glimmer-pack-decisions needs native M5 8-bit decode and room for 1024 decision tokens.", .{});
        return error.InvalidServerOptions;
    }
    const share = options.share_prefix and model.kernels.native;
    if (options.share_prefix and !share)
        std.log.warn("Sharing Glimmer prompt tiles needs native M5 prefill. Using private checkpoints.", .{});
    const combined = options.combined_draft and model.draft != null and model.kernels.decode == .nax;
    if (options.combined_draft and !combined)
        std.log.warn("Combined drafting needs native 8-bit DFlash2. Using independent streams.", .{});
    const policy: gen.BatchPolicy = if (!combined) .independent else if (cfg.wide_verifier) .combined32 else .combined;
    const slots = try a.alloc(Batch.Slot, cfg.streams);
    defer a.free(slots);
    var initialized: usize = 0;
    defer for (slots[0..initialized]) |*slot| slot.stream.deinit();
    for (slots, 0..) |*slot, i| {
        slot.* = .{ .stream = try gen.Stream.init(model, cfg, if (i == 0) null else &slots[0].stream) };
        initialized += 1;
    }
    const cache_limit = @min(slots[0].stream.state.limit * cfg.streams, cfg.kv_pool_tokens orelse std.math.maxInt(usize));
    const direct = try tok.encode(a, "<|eom|><|start|>assistant to=user<|message|>");
    defer a.free(direct);
    const closer = try tok.encode(a, "<|eom|><|start|>assistant");
    defer a.free(closer);
    const typing = options.warm_on_type and options.webui;
    const warm = Family.of(&model.device).m5Ultra() and (typing or options.keep_warm_seconds > 0);
    var idle = if (warm) metal.IdleResidency.init(a, &model.device, &.{model.weights.owned.items}) else null;
    defer if (idle) |*set| set.deinit();

    // Initialize the command queue and scratch pool before reporting Ready.
    // A one-token prompt creates no cache entry or usage record.
    _ = try model.prefill(&slots[0].stream.state, &.{fmt.bos});
    var rejects = Reject.start(io, options.reject_dir);
    defer if (rejects) |*store| store.close();
    var disk = if (options.prefix_cache_dir) |path| Disk.open(io, model, null, path, options.prefix_cache_disk_bytes) catch |err| {
        std.log.err("Cannot open Glimmer SSD cache in {s} ({s}). Use a private, writable directory without symlinks.", .{ path, @errorName(err) });
        return err;
    } else null;
    defer if (disk) |*d| d.close();
    var ctx: Context = .{
        .disk = if (disk) |*d| d else null,
        .rejects = if (rejects) |*store| store else null,
        .revision = snapshotRevision(dir),
        .images = images,
        .speech = if (speech) |*backend| backend else null,
        .gpa = a,
        .io = io,
        .options = options,
        .metrics = metrics.MetricsState.init(io),
        .tok = &tok,
        .prompt_template = &template,
        .model = model,
        .batch = .{ .io = io, .slots = slots, .policy = policy, .pool = (cfg.kv_pool_tokens orelse 0) / config.chunk },
        .decisions = .{ .limit = decision_limit, .labels = labels },
        .cache_limit = @intCast(cache_limit),
        .closer = closer,
        .direct = direct,
        .connection_slots = .{ .permits = options.max_active_connections },
        .idle = if (idle) |*set| set else null,
        .status = try Status.start(listener, .{
            .webui = options.webui,
            .dashboard = options.webui,
            .model = api.served.id,
            .name = if (options.vision) "Muse Glimmer 1.5 30B (8-bit, images)" else if (options.bits == .q8) "Muse Glimmer 1.5 30B (8-bit text)" else "Muse Glimmer 1.5 30B (4-bit text)",
            .max_total_tokens = options.max_total_tokens,
            .default_new_tokens = options.default_new_tokens,
            .max_new_tokens = options.max_new_tokens,
            .max_thinking_tokens = options.max_thinking_tokens,
            .batch_limit = cfg.streams,
            .max_active_connections = options.max_active_connections,
            .drop_reasoning_history = options.drop_reasoning_history,
            .seed_per_prompt = options.base_seed != null,
            .sample_thinking = true,
            .lookup = "GPU",
            .systemone = if (decision_limit == 0) "off" else "plain",
            .systemone_max_tokens = decision_limit,
            .glimmer_decode = @tagName(model.kernels.decode),
            .glimmer_tiled = cfg.tile_q8,
            .glimmer_vision = options.vision,
            .glimmer_speech = if (speech) |s| s.locale else null,
            .glimmer_speech_engine = if (speech) |s| @tagName(s.engine) else null,
            .glimmer_speech_languages = if (speech) |*s| s.languages() else null,
            .glimmer_cache_retries = cfg.cache_retries,
            .glimmer_pack_decisions = options.pack_decisions,
            .glimmer_combined_draft = combined,
            .glimmer_batch_rows = if (combined) (if (cfg.wide_verifier) config.wide_rows else config.proposals) else null,
            .glimmer_share_prefix = share,
            .glimmer_kv_pool_tokens = cfg.kv_pool_tokens,
            .draft = if (model.draft != null) "DFlash2" else "off",
            .dflash_streams = if (model.draft != null) cfg.streams else 0,
            .keep_warm_seconds = if (idle != null) options.keep_warm_seconds else 0,
            .warm_on_type = idle != null and typing,
            .prefix_cache_tokens = cache_limit,
            .prefix_cache_disk_bytes = if (disk != null) options.prefix_cache_disk_bytes else 0,
            .metal_bytes_at_start = model.device.memory.current + @as(usize, if (options.vision) image.weight_bytes else 0),
            .metal_budget_bytes = model.working_set,
        }),
    };
    if (disk) |*d| d.batch = &ctx.batch;
    ctx.decisions.initCache(a, cfg.capacity, cfg.cache_tokens, model.limits.total(), model.working_set);
    defer ctx.decisions.deinit(a);
    const thread = if (idle != null) try std.Thread.spawn(.{}, Context.standby, .{&ctx}) else null;
    defer if (thread) |t| ctx.stopStandby(t);
    ctx.afterWork();
    return transport.serve(listener, &ctx);
}

fn chat(req: *Request, ctx: *Context, params: *const request.ChatParams, socket: Socket, metric: *metrics.Request) !void {
    const gpa = ctx.gpa;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try ctx.tok.encode(gpa, params.prompt);
    defer gpa.free(prompt);
    const cap = try effective(prompt.len, params.max_new_tokens, ctx.options.max_total_tokens);
    var encoder = try api.Stream.init(gpa, params, prompt.len);
    defer encoder.deinit(gpa);
    var output = try Output.init(gpa, a, params, &encoder, cap);
    const ids = try a.alloc(u32, cap);
    var sampler = if (params.sampling.enabled()) try gl.sampling.Sampler.init(gpa, ctx.io, params.samplerOptions(ctx.options.base_seed), config.vocab, prompt) else null;
    defer if (sampler) |*s| s.deinit(gpa);

    // Register before acquire so release runs first on every exit. Only
    // the request arena and immutable tokenizer table back the evidence.
    var rejected: ?Reject.Entry = null;
    defer if (rejected) |entry| ctx.rejects.?.record(entry);

    var starts: [image.max_images]usize = undefined;
    const keys = if (params.images.len == 0) prompt else blk: {
        const cache = ctx.images orelse return error.VisionDisabled;
        const keys = try a.dupe(u32, prompt);
        try cache.bind(keys, params.images, starts[0..params.images.len]);
        break :blk keys;
    };
    const queued = now();
    const slot = try ctx.claim(keys, cap, socket, metric);
    defer ctx.batch.release(slot);
    if (params.images.len == 0) {
        if (ctx.images) |cache| cache.skipTransfer();
    }
    const started = now();
    metric.record.setup_ms = ms(queued -| metric.record.started_mono_ns);
    metric.record.queue_ms = ms(started -| queued);
    if (!Batch.connected(socket)) return error.ConnectionResetByPeer;
    defer ctx.afterWork();
    var disk_stats: Disk.Stats = .{ .client = socket };
    const pre = blk: {
        var prepared: ImageCache.Prepared = if (params.images.len == 0) .{} else ctx.images.?.prepare(&ctx.batch, socket, params.images, starts[0..params.images.len], slot.stream.state.reusable(keys), null) catch |err|
            return if (err == error.Canceled) error.ConnectionResetByPeer else err;
        defer prepared.deinit(gpa);
        if (params.images.len > 0) {
            metric.record.images = @intCast(params.images.len);
            metric.record.image_cache_hits = prepared.hits;
            metric.record.image_prefix_hits = prepared.prefix_hits;
            metric.record.image_resumed_stages = prepared.resumed_stages;
            metric.record.image_resumed_ms = ms(prepared.resumed_ns);
            metric.record.image_encode_ms = ms(prepared.work_ns);
            metric.record.image_max_stage_ms = ms(prepared.max_stage_ns);
            for (params.images) |im| metric.record.image_tokens += @intCast(im.key.grid.tokens());
        }
        var result = ctx.prefill(slot, socket, prompt, keys, &prepared, if (params.images.len == 0) &disk_stats else null) catch |err| {
            ctx.publish(slot, null, prompt.len, metric);
            return if (err == error.Canceled) error.ConnectionResetByPeer else err;
        };
        result.elapsed_ns += prepared.work_ns;
        break :blk result;
    };
    metric.record.queue_ms += ms((now() -| started) -| pre.elapsed_ns);
    ctx.publish(slot, pre, prompt.len, metric);
    metric.setPromptStats(@intCast(prompt.len), cap, @intCast(pre.reused), @intCast(prompt.len - pre.reused));
    metric.record.prefill_ms = ms(pre.elapsed_ns);
    metric.record.disk_prefix_tokens = @intCast(disk_stats.restored);
    metric.record.disk_read_bytes = disk_stats.read;
    metric.record.disk_write_bytes = disk_stats.written;
    metric.record.disk_restore_ms = ms(disk_stats.restore_ns);
    metric.record.disk_write_ms = ms(disk_stats.write_ns);
    metric.record.shared_prefix_tokens = @intCast(pre.shared);
    metric.record.prefill_yields = @intCast(pre.yields);
    metric.record.batch_size = 1;
    metric.record.sampled = params.sampling.stochastic();
    metric.setMode(if (metric.record.sampled) .sampled else .greedy);
    var generation = slot.stream.generation(ctx.model, prompt, if (sampler) |*s| s else null);
    const driver = ctx.batch.beginDecode(slot);
    var pooled = PooledDriver{ .ctx = ctx, .slot = slot, .metric = metric, .driver = driver };
    generation.driver = if (ctx.batch.pool == 0) driver else .{ .context = &pooled, .submit = PooledDriver.submit };
    var turn = Turn{
        .ctx = ctx,
        .socket = socket,
        .metric = metric,
        .out = &output,
        .prompt = prompt,
        .ids = ids,
        .generation = generation,
        .result = .{
            .prompt_tokens = prompt.len,
            .completion_tokens = 0,
            .hit_max = false,
            .text = "",
            .cached_tokens = pre.reused,
            .cache_write_tokens = pre.saved -| pre.reused,
            .sample_seed = if (metric.record.sampled) sampler.?.initial else null,
        },
    };
    const audio_headers = params.speech_report.headers();
    if (!params.stream) {
        errdefer |err| rejected = turn.rejection(err);
        try turn.runDecode();
        const body = try output.json(turn.result);
        defer gpa.free(body);
        const headers = api.json_ct ++ audio_headers;
        return req.respond(body, .{ .keep_alive = true, .extra_headers = if (params.speech_report.len > 0) &headers else &api.json_ct });
    }
    var buffer: [16 * 1024]u8 = undefined;
    const headers = api.sse_ct ++ audio_headers;
    var stream = try req.respondStreaming(&buffer, .{ .respond_options = .{
        .keep_alive = false,
        .extra_headers = if (params.speech_report.len > 0) &headers else &api.sse_ct,
    } });
    output.writer = &stream;
    turn.streamDecode(&stream) catch |err| {
        rejected = turn.rejection(err);
        metric.record.error_kind = metrics.errorKind(err);
        if (err == error.WriteFailed or err == error.ConnectionResetByPeer) return err;
        try api.writeSseError(&stream, &encoder, err);
    };
    try api.writeSseDone(&stream, &encoder);
    try stream.end();
}

// Grow only at a stripe crossing, before joining the batch. A shared
// verifier can shorten this block, never extend it. Another decoder may
// take the next ticket, but an active slot's covered rows stay protected.
const PooledDriver = struct {
    ctx: *Context,
    slot: *Batch.Slot,
    metric: *metrics.Request,
    driver: gen.Driver,

    fn submit(ptr: *anyopaque, step: gen.Step) !void {
        const self: *PooledDriver = @ptrCast(@alignCast(ptr));
        const state = step.seq.state;
        std.debug.assert(state == &self.slot.stream.state);
        const through = config.stripes(state.pos.length + step.wanted);
        if (through > state.reserved) {
            self.ctx.batch.beginGrowth();
            defer self.ctx.batch.leave();
            try self.ctx.cover(self.slot, through, through, self.metric);
        }
        return self.driver.submit(self.driver.context, step);
    }
};

test "Glimmer pool covers a speculative crossing before submitting to the verifier" {
    const Verifier = struct {
        submitted: usize = 0,
        fn submit(ptr: *anyopaque, step: gen.Step) !void {
            const counter: *@This() = @ptrCast(@alignCast(ptr));
            const state = step.seq.state;
            try std.testing.expect(config.stripes(state.pos.length + step.wanted) <= state.reserved);
            counter.submitted += 1;
        }
    };
    var verifier = Verifier{};
    var slots = [_]Batch.Slot{.{ .stream = undefined, .busy = true, .reserved = 2 }};
    const state = &slots[0].stream.state;
    state.reserved = 1;
    state.sparse = .{ .handle = undefined, .device = undefined, .limit = 2, .stripe_bytes = 0, .count = 1 };
    state.checkpoint = 0;
    state.retry = null;
    state.pos = .{ .length = config.chunk - 16 };
    var ctx: Context = undefined;
    ctx.batch = .{ .slots = &slots, .io = std.testing.io, .pool = 2, .active = 1, .reserved = 2 };
    var metric: metrics.Request = undefined;
    var driver = PooledDriver{
        .ctx = &ctx,
        .slot = &slots[0],
        .metric = &metric,
        .driver = .{ .context = &verifier, .submit = Verifier.submit },
    };
    var seq = gen.Generation{ .model = undefined, .state = state };
    try PooledDriver.submit(&driver, .{ .seq = &seq, .wanted = 16 });
    try std.testing.expectEqual(0, ctx.batch.issued);
    try PooledDriver.submit(&driver, .{ .seq = &seq, .wanted = 32 });
    try std.testing.expectEqual(1, ctx.batch.issued);
    try std.testing.expectEqual(2, state.reserved);
    state.pos.length = 2 * config.chunk - 1;
    try PooledDriver.submit(&driver, .{ .seq = &seq, .wanted = 1 });
    try std.testing.expectError(error.KvReservationExceeded, PooledDriver.submit(&driver, .{ .seq = &seq, .wanted = 2 }));
    try std.testing.expectEqual(ctx.batch.issued, ctx.batch.serving);
    try std.testing.expectEqual(3, verifier.submitted);
}

const Turn = struct {
    ctx: *Context,
    socket: Socket,
    metric: *metrics.Request,
    out: *Output,
    prompt: []const u32,
    ids: []u32,
    generation: gen.Generation,
    result: api.Completion,
    first: u64 = 0,
    forced: bool = false,

    fn rejection(t: *Turn, err: anyerror) ?Reject.Entry {
        if (t.ctx.rejects == null) return null;
        const st = t.generation.stats;
        const r = &t.metric.record;
        return t.out.rejection(err, t.ids[0..t.result.completion_tokens], t.ctx.tok.id_to_token, .{
            .request_id = r.request_id,
            .started_unix_ms = r.started_unix_ms,
            .model_revision = t.ctx.revision,
            .decode = @tagName(t.ctx.model.kernels.decode),
            .dflash = t.ctx.model.draft != null,
            .seed = t.result.sample_seed,
            .batch_size = st.last_batch,
            .peak_batch_size = st.max_batch,
            .verify_rows = st.last_rows,
            .forced = t.forced,
        });
    }

    fn streamDecode(t: *Turn, w: *std.http.BodyWriter) !void {
        try api.writeSseRole(t.ctx.gpa, w, t.out.encoder);
        try api.flushSse(w);
        try t.runDecode();
        try api.writeSseFinish(t.ctx.gpa, w, t.out.encoder, api.finishReason(t.result), t.result, t.out.params.stream_include_usage);
    }

    fn runDecode(t: *Turn) !void {
        const start = now();
        defer t.record(start, now());
        var inject: []const u32 = &.{};
        for (t.ids, 0..) |*slot, i| {
            if (i % 8 == 0 and !Batch.connected(t.socket)) return error.ConnectionResetByPeer;
            if (t.out.close) {
                inject = if (t.out.force_user) t.ctx.direct else t.ctx.closer;
                t.out.close = false;
            }
            t.forced = inject.len != 0;
            slot.* = try t.generation.next(t.ids.len - i, if (t.forced) inject[0] else null);
            if (i == 0) t.first = now();
            const accepted = t.ids[0 .. i + 1];
            if (inject.len != 0) {
                inject = inject[1..];
                if (inject.len == 0) {
                    if (t.generation.sampler) |s| s.reset(t.prompt, accepted);
                }
            }
            t.result.completion_tokens = accepted.len;
            try t.out.feed(t.prompt, accepted, t.ctx.tok.id_to_token[slot.*]);
            if (t.out.stopped) break;
        }
        try t.out.finish(&t.result);
        t.metric.setReply(t.result);
        t.ctx.status.chatUsage(t.prompt.len, t.result.completion_tokens);
    }

    fn record(t: *Turn, start: u64, end: u64) void {
        const r = &t.metric.record;
        const st = t.generation.stats;
        const count = t.result.completion_tokens;
        r.generated_tokens = @intCast(count);
        r.batch_size = @intCast(st.max_batch);
        if (t.first != 0) r.ttft_ms = ms(t.first -| r.started_mono_ns);
        r.decode_ms = ms(end -| start);
        if (r.decode_ms > 0) r.tok_s = @as(f64, @floatFromInt(count)) * 1000 / r.decode_ms;
        if (count > 1 and end > t.first) {
            r.itl_ms = ms(end - t.first) / @as(f64, @floatFromInt(count - 1));
            r.emit_tok_s = 1000 / r.itl_ms;
        }
        r.decode_steps = @intCast(st.steps + @intFromBool(count > 0));
        if (r.decode_steps != 0) r.tokens_per_step = @as(f64, @floatFromInt(count)) / @as(f64, @floatFromInt(r.decode_steps));
        r.verify_rounds = @intCast(st.rounds);
        r.combined_draft_rounds = @intCast(st.combined_rounds);
        r.long_copy_rounds = @intCast(st.long_copy_rounds);
        if (st.drafted != 0) {
            t.metric.setMode(.dflash);
            r.accepted = @intCast(st.accepted);
            r.attempted = @intCast(st.drafted);
            r.acceptance = @as(f64, @floatFromInt(st.accepted)) / @as(f64, @floatFromInt(st.drafted));
        }
    }
};
