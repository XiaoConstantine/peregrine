//! Structured in-process inference metrics for the dashboard.
//!
//! Cumulative process-local totals are kept as atomics so dashboard polling
//! never contends with the generation path. A small bounded ring buffer of
//! recent completed-request records is guarded by a separate mutex so charts
//! and request logs can show per-request trends without holding the decode
//! lock.
//!
//! Only counts, timings, and fixed API, mode and outcome categories are stored.
//! Prompts, completions, tool arguments, and decoded text are never recorded.

const std = @import("std");
const Io = std.Io;
const runtime_time = @import("../runtime/time.zig");
const Completion = @import("../api/response.zig").Completion;
const repetition = @import("repetition.zig");

const monotonicNowNs = runtime_time.monotonicNowNs;
const unixNowMs = runtime_time.unixNowMs;

pub const HISTORY_CAPACITY: usize = 256;

/// How a request was served. System One scores options without decoding.
pub const DecodeMode = enum {
    mtp,
    greedy,
    sampled,
    dflash,
    speculative, // local proposals only
    systemone,

    pub fn jsonStringValue(self: DecodeMode, writer: anytype) !void {
        try writer.print("\"{s}\"", .{@tagName(self)});
    }
};

/// Failure category for a request. `none` means the request completed normally.
pub const ErrorKind = enum {
    none,
    validation,
    generation,
    client_disconnect,
    internal,

    pub fn jsonStringValue(self: ErrorKind, writer: anytype) !void {
        try writer.print("\"{s}\"", .{@tagName(self)});
    }
};

pub fn errorKind(err: anyerror) ErrorKind {
    return switch (err) {
        error.EmptyPrompt, error.EmptyInput, error.SequenceTooLong, error.ContextTooLarge, error.DecisionTooLong, error.InvalidServerOptions => .validation,
        error.BrokenPipe, error.WriteFailed, error.ConnectionResetByPeer, error.EndOfStream => .client_disconnect,
        else => .generation,
    };
}

const Reply = struct {
    reasoning_tokens: u32,
    thinking_transition_tokens: ?u32,
    closed_thinking_reason: ?repetition.Reason,
    stop_reason: Stop,

    const Stop = enum { stop, stop_sequence, length, tool_calls, repetition, no_answer, reasoning_budget, unclosed_thought };

    fn from(c: Completion) Reply {
        const loop: repetition.Report = c.loop orelse .{};
        return .{
            .reasoning_tokens = @intCast(c.reasoning_tokens),
            .thinking_transition_tokens = c.thinking_transition_tokens,
            .closed_thinking_reason = if (loop.closed_thinking) |h| h.reason else null,
            .stop_reason = if (loop.stopped) |h| switch (h.reason) {
                inline else => |reason| @field(Stop, @tagName(reason)),
            } else if (c.hit_max)
                .length
            else if (c.stop_sequence != null)
                .stop_sequence
            else if (c.tool_calls > 0)
                .tool_calls
            else
                .stop,
        };
    }
};

/// Fixed-size record for one completed (or failed) generation attempt. Stored
/// verbatim in the ring; no prompt/completion text is retained.
pub const RequestMetricsRecord = struct {
    /// Monotonic process-local id assigned at generation-path entry. Starts at
    /// 1. Not stable across restarts.
    request_id: u64,

    /// Monotonic timestamps (runtime_time.monotonicNowNs) used for internal
    /// duration math. Zero when the request failed before prefill timing began.
    started_mono_ns: u64,
    completed_mono_ns: u64,

    /// Wall-clock timestamps for dashboard labels, in milliseconds since the
    /// Unix epoch. Milliseconds avoid the JavaScript number-precision problems
    /// of nanosecond epoch values.
    started_unix_ms: i64,
    completed_unix_ms: i64,

    ok: bool,
    error_kind: ErrorKind,
    mode: DecodeMode,
    /// Selection is independent of the draft used to propose candidates.
    sampled: bool = false,
    /// Nonzero only on requests sampled for repeated calls and results.
    tool_loop_turns: u32 = 0,
    tool_loop_collapsed_turns: u32 = 0,
    /// Included in prompt_tokens, neither computed nor restored from cache.
    tool_loop_collapsed_tokens: u32 = 0,
    endpoint: @import("../api/agent_input.zig").Endpoint = .chat,
    /// Unset if validation failed before the request options were known.
    stream: ?bool = null,

    prompt_tokens: u32,
    max_new_tokens: u32,
    generated_tokens: u32,
    /// A forced close and a terminal stop can occur in the same reply.
    /// Only bounded counters and enums survive in the ring.
    reply: ?Reply = null,

    /// Prompt tokens reused from the prefix cache. For System One this
    /// includes the logical input covered by saved answers.
    reuse_tokens: u32,
    /// Subset of reuse_tokens copied from another Glimmer slot.
    shared_prefix_tokens: u32 = 0,
    disk_prefix_tokens: u32 = 0,
    disk_read_bytes: u64 = 0,
    disk_write_bytes: u64 = 0,
    disk_restore_ms: f64 = 0,
    disk_write_ms: f64 = 0,
    /// Image data, fingerprints and sizes never enter request history.
    images: u32 = 0,
    image_tokens: u32 = 0,
    image_cache_hits: u32 = 0,
    image_prefix_hits: u32 = 0,
    image_encode_ms: f64 = 0,
    image_resumed_stages: u32 = 0,
    image_resumed_ms: f64 = 0,
    image_max_stage_ms: f64 = 0,
    /// Prompt tokens computed fresh for this request. For a direct fill of an
    /// empty cache, the full prompt is counted as computed even though it
    /// becomes a future cache hit.
    computed_tokens: u32,

    /// Peak concurrent decode streams, including this one. Zero outside
    /// Qwen4 chat. Questions count logical questions, even on a cache hit.
    batch_size: u32 = 0,
    questions: u32 = 0,
    cached_questions: u32 = 0,
    decision_prefill_tokens: ?u32 = null,
    queue_ms: f64 = 0,
    prefill_ms: f64,
    setup_ms: f64,
    /// Time to first emitted token. Approximately prefill_ms + setup_ms when
    /// the decode path reported a first-emit timestamp; zero otherwise.
    ttft_ms: f64,
    decode_ms: f64,
    tok_s: f64,
    itl_ms: f64,
    /// Throughput over the first-to-last emitted token span. Kept because it
    /// can differ from decode_ms-based tok_s.
    emit_tok_s: f64,

    decode_steps: u32,
    /// Qwen4 phase counters. Continuation prefill is part of decode_ms.
    verify_rounds: u32 = 0,
    combined_draft_rounds: u32 = 0,
    long_copy_rounds: u32 = 0,
    prefill_yields: u32 = 0,
    draft_probes: u32 = 0,
    draft_paused_tokens: u32 = 0,
    draft_retired_tokens: u32 = 0,
    continuation_prefill_ms: f64 = 0,
    continuation_computed_tokens: u32 = 0,
    tokens_per_step: f64,
    accepted: u32,
    attempted: u32,
    /// accepted / attempted for MTP or DFlash2. Zero when attempted == 0; rendered as
    /// `null` in JSON when attempted == 0.
    acceptance: f64,

    /// Nullable in JSON. Recorded separately from setup_ms because it isolates
    /// MTP drafter-prefill cost from verifier/setup cost. Null when no MTP
    /// drafter seed was measured.
    drafter_seed_ms: ?f64,

    /// Occupancy copied by the cache owner, never by a polling thread.
    cache_cached_tokens: u32,
    cache_max_cache_tokens: u32,
    cache_resident_entries: u32,
    cache_reserved_tokens: u32,
    cache_resident_tokens: u32,
    cache_pinned_entries: u32,
    cache_cached_logits: bool,
    /// Cumulative process-local evictions as of request completion.
    cache_evictions_total: u64,

    fn durationMs(self: *const RequestMetricsRecord) f64 {
        return runtime_time.msFromNs(self.completed_mono_ns -| self.started_mono_ns);
    }
};

/// In-flight request handle. Created at generation-path entry and consumed at
/// completion/failure to populate a `RequestMetricsRecord` and append it.
///
/// Timing fields (`prefill_ms`, `setup_ms`, `ttft_ms`, `decode_ms`, ...) are
/// filled in by the server as the request progresses; the handle carries the
/// start timestamps and identity. Use `setDecodeMetrics` once the decode loop
/// returns, then `finish` (or `finishError`) to append the record.
pub const Request = struct {
    metrics: *MetricsState,
    record: RequestMetricsRecord,

    pub fn setReply(self: *Request, c: Completion) void {
        self.record.reply = Reply.from(c);
    }

    pub fn setMode(self: *Request, mode: DecodeMode) void {
        self.record.mode = mode;
    }

    /// Populate the timing/throughput/MTP fields from values computed by the
    /// server's decode-metrics path. `drafter_seed_ms` is nullable.
    pub fn setDecodeMetrics(
        self: *Request,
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
        drafter_seed_ms: ?f64,
        generated_tokens: u32,
    ) void {
        self.record.prefill_ms = prefill_ms;
        self.record.setup_ms = setup_ms;
        self.record.ttft_ms = ttft_ms;
        self.record.decode_ms = decode_ms;
        self.record.tok_s = tok_s;
        self.record.itl_ms = itl_ms;
        self.record.emit_tok_s = emit_tok_s;
        self.record.decode_steps = decode_steps;
        self.record.tokens_per_step = tokens_per_step;
        self.record.accepted = accepted;
        self.record.attempted = attempted;
        self.record.acceptance = acceptance;
        self.record.drafter_seed_ms = drafter_seed_ms;
        self.record.generated_tokens = generated_tokens;
    }

    /// Record the prompt-side fields known after prefix resolution.
    pub fn setPromptStats(
        self: *Request,
        prompt_tokens: u32,
        max_new_tokens: u32,
        reuse_tokens: u32,
        computed_tokens: u32,
    ) void {
        self.record.prompt_tokens = prompt_tokens;
        self.record.max_new_tokens = max_new_tokens;
        self.record.reuse_tokens = reuse_tokens;
        self.record.computed_tokens = computed_tokens;
    }

    /// Record a cache-occupancy snapshot taken while the decode lock is held.
    pub fn setCacheSnapshot(self: *Request, snap: CacheSnapshot) void {
        self.record.cache_cached_tokens = snap.cached_tokens;
        self.record.cache_max_cache_tokens = snap.max_cache_tokens;
        self.record.cache_resident_entries = snap.resident_entries;
        self.record.cache_reserved_tokens = snap.reserved_tokens;
        self.record.cache_resident_tokens = snap.resident_tokens;
        self.record.cache_pinned_entries = snap.pinned_entries;
        self.record.cache_cached_logits = snap.cached_logits;
        self.record.cache_evictions_total = snap.evictions_total;
    }

    /// Append the record as successful. Consumes the request.
    pub fn finish(self: *Request) void {
        self.record.ok = true;
        self.record.error_kind = .none;
        self.record.completed_mono_ns = monotonicNowNs();
        self.record.completed_unix_ms = unixNowMs();
        self.metrics.appendRecord(self.record);
    }

    /// Append the record as failed with the given category. Consumes the
    /// request. Safe to call before `setDecodeMetrics` (missing timing fields
    /// stay zero and render as zero / null in JSON).
    pub fn finishError(self: *Request, kind: ErrorKind) void {
        self.record.ok = false;
        self.record.error_kind = kind;
        self.record.completed_mono_ns = monotonicNowNs();
        self.record.completed_unix_ms = unixNowMs();
        self.metrics.appendRecord(self.record);
    }
};

/// Cache occupancy snapshot copied out while the decode lock is held.
pub const CacheSnapshot = struct {
    cached_tokens: u32,
    max_cache_tokens: u32,
    resident_entries: u32,
    reserved_tokens: u32,
    resident_tokens: u32,
    pinned_entries: u32,
    cached_logits: bool,
    evictions_total: u64,
};

pub const MetricsState = struct {
    io: Io,
    next_request_id: std.atomic.Value(u64) = .init(1),

    requests_total: std.atomic.Value(u64) = .init(0),
    requests_failed: std.atomic.Value(u64) = .init(0),
    prompt_tokens_total: std.atomic.Value(u64) = .init(0),
    generated_tokens_total: std.atomic.Value(u64) = .init(0),
    reuse_tokens_total: std.atomic.Value(u64) = .init(0),
    computed_tokens_total: std.atomic.Value(u64) = .init(0),
    decisions: std.atomic.Value(u64) = .init(0),
    questions: std.atomic.Value(u64) = .init(0),
    cached_questions: std.atomic.Value(u64) = .init(0),

    history_lock: Io.Mutex = .init,
    history: [HISTORY_CAPACITY]RequestMetricsRecord = undefined,
    /// Index of the next write slot. Used modulo HISTORY_CAPACITY.
    history_head: usize = 0,
    /// Number of valid records stored (caps at HISTORY_CAPACITY).
    history_count: usize = 0,

    pub fn init(io: Io) MetricsState {
        return .{ .io = io };
    }

    /// Allocate a request id and capture start timestamps. Called when a
    /// generation attempt reaches the model path.
    pub fn beginRequest(self: *MetricsState, max_new_tokens: u32) Request {
        const id = self.next_request_id.fetchAdd(1, .monotonic);
        const started_mono = monotonicNowNs();
        const started_unix = unixNowMs();
        _ = self.requests_total.fetchAdd(1, .monotonic);
        return .{
            .metrics = self,
            .record = .{
                .request_id = id,
                .started_mono_ns = started_mono,
                .completed_mono_ns = 0,
                .started_unix_ms = started_unix,
                .completed_unix_ms = 0,
                .ok = false,
                .error_kind = .none,
                .mode = .greedy,
                .prompt_tokens = 0,
                .max_new_tokens = max_new_tokens,
                .generated_tokens = 0,
                .reuse_tokens = 0,
                .computed_tokens = 0,
                .prefill_ms = 0,
                .setup_ms = 0,
                .ttft_ms = 0,
                .decode_ms = 0,
                .tok_s = 0,
                .itl_ms = 0,
                .emit_tok_s = 0,
                .decode_steps = 0,
                .tokens_per_step = 0,
                .accepted = 0,
                .attempted = 0,
                .acceptance = 0,
                .drafter_seed_ms = null,
                .cache_cached_tokens = 0,
                .cache_max_cache_tokens = 0,
                .cache_resident_entries = 0,
                .cache_reserved_tokens = 0,
                .cache_resident_tokens = 0,
                .cache_pinned_entries = 0,
                .cache_cached_logits = false,
                .cache_evictions_total = 0,
            },
        };
    }

    /// Append a completed record to the ring and bump cumulative totals.
    /// O(1); no JSON formatting or allocation. Called by `Request.finish` and
    /// `Request.finishError`.
    fn appendRecord(self: *MetricsState, record: RequestMetricsRecord) void {
        if (!record.ok) _ = self.requests_failed.fetchAdd(1, .monotonic);
        if (record.mode == .systemone) {
            _ = self.decisions.fetchAdd(1, .monotonic);
            _ = self.questions.fetchAdd(record.questions, .monotonic);
            _ = self.cached_questions.fetchAdd(record.cached_questions, .monotonic);
        }
        _ = self.prompt_tokens_total.fetchAdd(record.prompt_tokens, .monotonic);
        _ = self.generated_tokens_total.fetchAdd(record.generated_tokens, .monotonic);
        _ = self.reuse_tokens_total.fetchAdd(record.reuse_tokens, .monotonic);
        _ = self.computed_tokens_total.fetchAdd(record.computed_tokens, .monotonic);

        self.history_lock.lockUncancelable(self.io);
        defer self.history_lock.unlock(self.io);
        self.history[self.history_head] = record;
        self.history_head = (self.history_head + 1) % HISTORY_CAPACITY;
        if (self.history_count < HISTORY_CAPACITY) self.history_count += 1;
    }

    /// Copy the current history into a caller-provided slice (oldest-first)
    /// and return the number of records copied. The lock is held only long
    /// enough to copy; the caller renders JSON after release.
    pub fn snapshotHistory(self: *MetricsState, out: []RequestMetricsRecord) usize {
        self.history_lock.lockUncancelable(self.io);
        defer self.history_lock.unlock(self.io);
        const n = @min(out.len, self.history_count);
        if (n == 0) return 0;
        // The ring is full: oldest is at history_head (the next overwrite
        // slot). Otherwise oldest is at index 0.
        const start: usize = if (self.history_count == HISTORY_CAPACITY)
            self.history_head
        else
            0;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            out[i] = self.history[(start + i) % HISTORY_CAPACITY];
        }
        return n;
    }

    /// Cumulative counters as a value struct (atomic loads).
    pub const Totals = struct {
        requests_total: u64,
        requests_failed: u64,
        prompt_tokens_total: u64,
        generated_tokens_total: u64,
        reuse_tokens_total: u64,
        computed_tokens_total: u64,
        decisions: u64,
        questions: u64,
        cached_questions: u64,
    };

    pub fn totals(self: *const MetricsState) Totals {
        return .{
            .requests_total = self.requests_total.load(.monotonic),
            .requests_failed = self.requests_failed.load(.monotonic),
            .prompt_tokens_total = self.prompt_tokens_total.load(.monotonic),
            .generated_tokens_total = self.generated_tokens_total.load(.monotonic),
            .reuse_tokens_total = self.reuse_tokens_total.load(.monotonic),
            .computed_tokens_total = self.computed_tokens_total.load(.monotonic),
            .decisions = self.decisions.load(.monotonic),
            .questions = self.questions.load(.monotonic),
            .cached_questions = self.cached_questions.load(.monotonic),
        };
    }

    /// Aggregate and label one copy of the ring, in completion order.
    pub const Recent = struct {
        window_capacity: usize,
        window_count: usize,
        oldest_id: ?u64,
        newest_id: ?u64,
        decode_tok_s_avg: ?f64,
        ttft_ms_avg: ?f64,
        prefix_hit_ratio_avg: ?f64,
        mtp_acceptance: ?f64,
        dflash_acceptance: ?f64,
        systemone_ms_avg: ?f64,
        tokens_per_step: ?f64,
    };

    pub fn recent(self: *MetricsState) Recent {
        var buf: [HISTORY_CAPACITY]RequestMetricsRecord = undefined;
        const n = self.snapshotHistory(&buf);
        var tok_s_sum: f64 = 0;
        var tok_s_n: usize = 0;
        var ttft_sum: f64 = 0;
        var ttft_n: usize = 0;
        var hit_ratio_sum: f64 = 0;
        var hit_ratio_n: usize = 0;
        var accepted_sum: u64 = 0;
        var attempted_sum: u64 = 0;
        var dflash_accepted: u64 = 0;
        var dflash_attempted: u64 = 0;
        var decision_ms: f64 = 0;
        var decisions: usize = 0;
        var gen_sum: u64 = 0;
        var steps_sum: u64 = 0;
        for (buf[0..n]) |r| {
            if (!r.ok) continue;
            if (r.mode == .systemone) {
                decision_ms += r.durationMs();
                decisions += 1;
                continue;
            }
            if (r.generated_tokens > 1 and r.tok_s > 0) {
                tok_s_sum += r.tok_s;
                tok_s_n += 1;
            }
            if (r.ttft_ms > 0) {
                ttft_sum += r.ttft_ms;
                ttft_n += 1;
            }
            if (r.prompt_tokens > 0) {
                hit_ratio_sum += @as(f64, @floatFromInt(r.reuse_tokens)) / @as(f64, @floatFromInt(r.prompt_tokens));
                hit_ratio_n += 1;
            }
            if (r.mode == .dflash) {
                dflash_accepted += r.accepted;
                dflash_attempted += r.attempted;
            } else if (r.mode == .mtp) {
                accepted_sum += r.accepted;
                attempted_sum += r.attempted;
            }
            if (r.decode_steps > 0) {
                gen_sum += r.generated_tokens;
                steps_sum += r.decode_steps;
            }
        }
        return .{
            .window_capacity = HISTORY_CAPACITY,
            .window_count = n,
            .oldest_id = if (n != 0) buf[0].request_id else null,
            .newest_id = if (n != 0) buf[n - 1].request_id else null,
            .decode_tok_s_avg = if (tok_s_n > 0) tok_s_sum / @as(f64, @floatFromInt(tok_s_n)) else null,
            .ttft_ms_avg = if (ttft_n > 0) ttft_sum / @as(f64, @floatFromInt(ttft_n)) else null,
            .prefix_hit_ratio_avg = if (hit_ratio_n > 0) hit_ratio_sum / @as(f64, @floatFromInt(hit_ratio_n)) else null,
            .mtp_acceptance = if (attempted_sum > 0) @as(f64, @floatFromInt(accepted_sum)) / @as(f64, @floatFromInt(attempted_sum)) else null,
            .dflash_acceptance = if (dflash_attempted > 0) @as(f64, @floatFromInt(dflash_accepted)) / @as(f64, @floatFromInt(dflash_attempted)) else null,
            .systemone_ms_avg = if (decisions > 0) decision_ms / @as(f64, @floatFromInt(decisions)) else null,
            .tokens_per_step = if (steps_sum > 0) @as(f64, @floatFromInt(gen_sum)) / @as(f64, @floatFromInt(steps_sum)) else null,
        };
    }
};

/// Wall-clock milliseconds since the Unix epoch. Re-exported from
/// runtime/time.zig for dashboard labels.
pub const unixNowMsFn = runtime_time.unixNowMs;

// ---------------------------------------------------------------------------
// JSON rendering
// ---------------------------------------------------------------------------

/// Static prefix-cache config known without reading mutable cache internals.
/// Used to keep known fields non-null in the busy path.
pub const BusyPrefixCacheConfig = struct {
    max_cache_tokens: u32,
    prefill_chunk_tokens: u32,
    prefill_chunk_group_size: u32,
};

/// Qwen3.5 can only read its cache when idle. Qwen4 publishes a numeric
/// copy at admission and retirement, so a busy worker can still report it.
pub const Live = struct {
    busy: bool,
    cache: ?CacheSnapshot = null,
    stats: ?CumulativeCacheStats = null,
    config: BusyPrefixCacheConfig,
    qwen4: ?Qwen4 = null,
    glimmer: ?struct { active_streams: u32, limit: usize, draft: bool, pool: ?Pool = null } = null,

    glimmer_disk: ?struct { bytes: u64, entries: usize, limit: u64 } = null,

    pub const Pool = struct { capacity: usize, reserved: usize, mapped: usize };

    const Qwen4 = struct {
        active_streams: u32,
        batch_limit: usize,
        dflash_enabled: bool,
        disk_bytes: u64 = 0,
        disk_limit_bytes: u64 = 0,
        parked_entries: usize = 0,
    };
};

pub fn renderMetricsSnapshot(
    out: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    totals: MetricsState.Totals,
    recent_aggr: MetricsState.Recent,
    live: Live,
) !void {
    try out.print(gpa, "{{\"object\":\"metrics.snapshot\",\"busy\":{},", .{live.busy});
    try out.print(gpa, "\"requests_total\":{d},\"requests_failed\":{d},", .{ totals.requests_total, totals.requests_failed });
    try out.print(gpa, "\"prompt_tokens_total\":{d},\"generated_tokens_total\":{d},", .{ totals.prompt_tokens_total, totals.generated_tokens_total });
    try out.print(gpa, "\"reuse_tokens_total\":{d},\"computed_tokens_total\":{d},", .{ totals.reuse_tokens_total, totals.computed_tokens_total });

    if (live.qwen4) |q| {
        try out.print(gpa, "\"batch\":{{\"active_streams\":{d},\"limit\":{d}}},\"dflash_enabled\":{},", .{ q.active_streams, q.batch_limit, q.dflash_enabled });
    }
    const has_systemone = live.qwen4 != null or live.glimmer != null;
    if (has_systemone) {
        try out.print(gpa, "\"systemone\":{{\"requests\":{d},\"questions\":{d},\"cached_questions\":{d}}},", .{ totals.decisions, totals.questions, totals.cached_questions });
    }

    if (live.glimmer) |g| {
        if (g.pool) |p| try out.print(gpa, "\"kv_pool\":{{\"capacity_tokens\":{d},\"reserved_tokens\":{d},\"mapped_tokens\":{d}}},", .{ p.capacity, p.reserved, p.mapped });
        try out.print(gpa, "\"batch\":{{\"active_streams\":{d},\"limit\":{d}}},\"dflash_enabled\":{},", .{ g.active_streams, g.limit, g.draft });
    }

    // recent
    try out.print(gpa, "\"recent\":{{\"window_capacity\":{d},\"window_count\":{d},", .{ recent_aggr.window_capacity, recent_aggr.window_count });
    try writeNullableF64(out, gpa, "decode_tok_s_avg", recent_aggr.decode_tok_s_avg, true);
    try writeNullableF64(out, gpa, "ttft_ms_avg", recent_aggr.ttft_ms_avg, true);
    try writeNullableF64(out, gpa, "prefix_hit_ratio_avg", recent_aggr.prefix_hit_ratio_avg, true);
    try writeNullableF64(out, gpa, "mtp_acceptance", recent_aggr.mtp_acceptance, true);
    if (live.qwen4 != null or live.glimmer != null)
        try writeNullableF64(out, gpa, "dflash_acceptance", recent_aggr.dflash_acceptance, true);
    if (has_systemone)
        try writeNullableF64(out, gpa, "systemone_ms_avg", recent_aggr.systemone_ms_avg, true);
    try writeNullableF64(out, gpa, "tokens_per_step", recent_aggr.tokens_per_step, false);
    try out.appendSlice(gpa, "},\"prefix_cache\":");

    if (live.cache) |snap| {
        try renderPrefixCacheObject(out, gpa, snap, live);
    } else {
        try renderBusyPrefixCache(out, gpa, live.config);
    }
    try out.appendSlice(gpa, ",\"history\":{");
    try out.print(gpa, "\"capacity\":{d},\"count\":{d},", .{ HISTORY_CAPACITY, recent_aggr.window_count });
    if (recent_aggr.oldest_id) |id| {
        try out.print(gpa, "\"oldest_request_id\":{d},", .{id});
    } else {
        try out.appendSlice(gpa, "\"oldest_request_id\":null,");
    }
    if (recent_aggr.newest_id) |id| {
        try out.print(gpa, "\"newest_request_id\":{d}", .{id});
        try out.appendSlice(gpa, "}}");
    } else {
        try out.appendSlice(gpa, "\"newest_request_id\":null}}");
    }
}

/// Cumulative cache counters for the `prefix_cache` object. These come from
/// `prefix_state_cache.Cache.Stats` plus the per-record snapshot fields.
pub const CumulativeCacheStats = struct {
    hits: u64,
    misses: u64,
    hit_tokens: u64,
    computed_tokens: u64,
    evictions: u64,
    prefill_chunk_tokens: u32,
    prefill_chunk_group_size: u32,
};

fn renderBusyPrefixCache(out: *std.ArrayList(u8), gpa: std.mem.Allocator, cfg: BusyPrefixCacheConfig) !void {
    try out.appendSlice(gpa, "{\"object\":\"prefix.status\",\"busy\":true,");
    try out.appendSlice(gpa, "\"cached_tokens\":null,");
    try out.print(gpa, "\"max_cache_tokens\":{d},", .{cfg.max_cache_tokens});
    try out.appendSlice(gpa, "\"resident_entries\":null,\"reserved_tokens\":null,");
    try out.appendSlice(gpa, "\"resident_tokens\":null,\"pinned_entries\":null,");
    try out.appendSlice(gpa, "\"cached_logits\":null,\"hits\":null,\"misses\":null,");
    try out.appendSlice(gpa, "\"hit_tokens\":null,\"computed_tokens\":null,");
    try out.appendSlice(gpa, "\"token_hit_ratio\":null,\"evictions\":null,");
    try out.print(gpa, "\"prefill_chunk_tokens\":{d},\"prefill_chunk_group_size\":{d}", .{ cfg.prefill_chunk_tokens, cfg.prefill_chunk_group_size });
    try out.appendSlice(gpa, "}");
}

fn renderPrefixCacheObject(
    out: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    snap: CacheSnapshot,
    live: Live,
) !void {
    try out.appendSlice(gpa, "{\"object\":\"prefix.status\",\"busy\":false,");
    try out.print(gpa, "\"cached_tokens\":{d},\"max_cache_tokens\":{d},", .{ snap.cached_tokens, snap.max_cache_tokens });
    try out.print(gpa, "\"resident_entries\":{d},\"reserved_tokens\":{d},", .{ snap.resident_entries, snap.reserved_tokens });
    try out.print(gpa, "\"resident_tokens\":{d},\"pinned_entries\":{d},", .{ snap.resident_tokens, snap.pinned_entries });
    try out.print(gpa, "\"cached_logits\":{},", .{snap.cached_logits});
    if (live.qwen4) |q| {
        try out.print(gpa, "\"disk_bytes\":{d},\"disk_limit_bytes\":{d},\"parked_entries\":{d},", .{ q.disk_bytes, q.disk_limit_bytes, q.parked_entries });
    } else if (live.glimmer_disk) |d| {
        try out.print(gpa, "\"disk_bytes\":{d},\"disk_limit_bytes\":{d},\"disk_entries\":{d},", .{ d.bytes, d.limit, d.entries });
    }
    if (live.stats) |cs| {
        const served = cs.hit_tokens + cs.computed_tokens;
        const ratio: ?f64 = if (served > 0) @as(f64, @floatFromInt(cs.hit_tokens)) / @as(f64, @floatFromInt(served)) else null;
        try out.print(gpa, "\"hits\":{d},\"misses\":{d},\"hit_tokens\":{d},\"computed_tokens\":{d},", .{ cs.hits, cs.misses, cs.hit_tokens, cs.computed_tokens });
        try writeNullableF64(out, gpa, "token_hit_ratio", ratio, true);
        try out.print(gpa, "\"evictions\":{d},", .{cs.evictions});
        try out.print(gpa, "\"prefill_chunk_tokens\":{d},\"prefill_chunk_group_size\":{d}", .{ cs.prefill_chunk_tokens, cs.prefill_chunk_group_size });
        try out.appendSlice(gpa, "}");
    } else {
        try out.appendSlice(gpa, "\"hits\":null,\"misses\":null,\"hit_tokens\":null,\"computed_tokens\":null,\"token_hit_ratio\":null,\"evictions\":null,\"prefill_chunk_tokens\":null,\"prefill_chunk_group_size\":null}");
    }
}

/// Render `GET /v1/metrics/history` as JSON into `out`. `records` is
/// oldest-first.
pub fn renderMetricsHistory(
    out: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    records: []const RequestMetricsRecord,
) !void {
    try out.print(gpa, "{{\"object\":\"metrics.history\",\"capacity\":{d},\"count\":{d},\"records\":[", .{ HISTORY_CAPACITY, records.len });
    for (records, 0..) |r, i| {
        if (i > 0) try out.appendSlice(gpa, ",");
        try renderRecord(out, gpa, r);
    }
    try out.appendSlice(gpa, "]}");
}

fn renderRecord(out: *std.ArrayList(u8), gpa: std.mem.Allocator, r: RequestMetricsRecord) !void {
    try out.print(gpa, "{{\"request_id\":{d},", .{r.request_id});
    try out.print(gpa, "\"started_unix_ms\":{d},\"completed_unix_ms\":{d},", .{ r.started_unix_ms, r.completed_unix_ms });
    try out.print(gpa, "\"duration_ms\":{d:.3},", .{r.durationMs()});
    try out.print(gpa, "\"ok\":{},\"error_kind\":", .{r.ok});
    if (r.ok) {
        try out.appendSlice(gpa, "null,");
    } else {
        try out.print(gpa, "\"{s}\",", .{@tagName(r.error_kind)});
    }
    try out.print(gpa, "\"mode\":\"{s}\",", .{@tagName(r.mode)});
    if (r.sampled) try out.appendSlice(gpa, "\"sampled\":true,");
    if (r.tool_loop_turns != 0) try out.print(gpa, "\"tool_loop_turns\":{d},\"tool_loop_collapsed_turns\":{d},\"tool_loop_collapsed_tokens\":{d},", .{
        r.tool_loop_turns, r.tool_loop_collapsed_turns, r.tool_loop_collapsed_tokens,
    });
    const api = if (r.mode == .systemone) "systemone" else @tagName(r.endpoint);
    try out.print(gpa, "\"api\":\"{s}\",\"stream\":{f},", .{ api, std.json.fmt(r.stream, .{}) });
    try out.print(gpa, "\"prompt_tokens\":{d},\"max_new_tokens\":{d},\"generated_tokens\":{d},", .{ r.prompt_tokens, r.max_new_tokens, r.generated_tokens });
    if (r.reply) |reply| {
        try out.print(gpa, "\"draft_paused_tokens\":{d},\"draft_retired_tokens\":{d},", .{ r.draft_paused_tokens, r.draft_retired_tokens });
        if (r.combined_draft_rounds > 0)
            try out.print(gpa, "\"combined_draft_rounds\":{d},", .{r.combined_draft_rounds});
        try out.print(gpa, "\"verify_rounds\":{d},\"draft_probes\":{d},\"continuation_prefill_ms\":{d:.3},\"continuation_computed_tokens\":{d},", .{
            r.verify_rounds, r.draft_probes, r.continuation_prefill_ms, r.continuation_computed_tokens,
        });
        if (reply.thinking_transition_tokens) |n| try out.print(gpa, "\"thinking_transition_tokens\":{d},", .{n});
        try out.print(gpa, "\"reasoning_tokens\":{d},\"closed_thinking_reason\":{f},\"stop_reason\":\"{s}\",", .{
            reply.reasoning_tokens, std.json.fmt(reply.closed_thinking_reason, .{}), @tagName(reply.stop_reason),
        });
    }
    if (r.images != 0)
        try out.print(gpa, "\"images\":{d},\"image_tokens\":{d},\"image_cache_hits\":{d},\"image_encode_ms\":{d:.3},\"image_max_stage_ms\":{d:.3},\"image_prefix_hits\":{d},", .{
            r.images, r.image_tokens, r.image_cache_hits, r.image_encode_ms, r.image_max_stage_ms, r.image_prefix_hits,
        });
    if (r.image_resumed_stages > 0)
        try out.print(gpa, "\"image_resumed_stages\":{d},\"image_resumed_ms\":{d:.3},", .{ r.image_resumed_stages, r.image_resumed_ms });
    if (r.prefill_yields > 0)
        try out.print(gpa, "\"prefill_yields\":{d},", .{r.prefill_yields});
    if (r.long_copy_rounds > 0)
        try out.print(gpa, "\"long_copy_rounds\":{d},", .{r.long_copy_rounds});
    if (r.disk_read_bytes > 0 or r.disk_write_bytes > 0)
        try out.print(gpa, "\"disk_prefix_tokens\":{d},\"disk_read_bytes\":{d},\"disk_write_bytes\":{d},\"disk_restore_ms\":{d:.3},\"disk_write_ms\":{d:.3},", .{
            r.disk_prefix_tokens, r.disk_read_bytes, r.disk_write_bytes, r.disk_restore_ms, r.disk_write_ms,
        });
    if (r.shared_prefix_tokens > 0)
        try out.print(gpa, "\"shared_prefix_tokens\":{d},", .{r.shared_prefix_tokens});
    try out.print(gpa, "\"reuse_tokens\":{d},\"computed_tokens\":{d},", .{ r.reuse_tokens, r.computed_tokens });
    if (r.mode != .systemone and r.prompt_tokens > 0) {
        const ratio = @as(f64, @floatFromInt(r.reuse_tokens)) / @as(f64, @floatFromInt(r.prompt_tokens));
        try out.print(gpa, "\"prefix_hit_ratio\":{d:.3},", .{ratio});
    } else {
        try out.appendSlice(gpa, "\"prefix_hit_ratio\":null,");
    }
    if (r.mode == .systemone) {
        // The worker scores all uncached questions in the admission phase.
        try out.print(gpa, "\"prefill_ms\":null,\"score_ms\":{d:.3},", .{r.prefill_ms});
    } else {
        try out.print(gpa, "\"prefill_ms\":{d:.3},", .{r.prefill_ms});
    }
    try out.print(gpa, "\"setup_ms\":{d:.3},", .{r.setup_ms});
    try writeNullableF64(out, gpa, "drafter_seed_ms", r.drafter_seed_ms, true);
    if (r.batch_size != 0 or r.mode == .systemone) {
        try out.print(gpa, "\"queue_ms\":{d:.3},\"batch_size\":{d},", .{ r.queue_ms, r.batch_size });
    }
    if (r.mode == .systemone) {
        if (r.decision_prefill_tokens) |n| try out.print(gpa, "\"decision_prefill_tokens\":{d},", .{n});
        try out.print(gpa, "\"questions\":{d},\"cached_questions\":{d},", .{ r.questions, r.cached_questions });
        try out.appendSlice(gpa, "\"ttft_ms\":null,\"decode_ms\":null,\"tok_s\":null,\"itl_ms\":null,\"emit_tok_s\":null,");
    } else if (r.generated_tokens < 2) {
        // Prefill can supply the only token. Dividing by the few
        // microseconds of bookkeeping would report a fictitious rate.
        try writeNullableF64(out, gpa, "ttft_ms", if (r.ttft_ms > 0) r.ttft_ms else null, true);
        try out.appendSlice(gpa, "\"decode_ms\":null,\"tok_s\":null,\"itl_ms\":null,\"emit_tok_s\":null,");
    } else {
        try out.print(gpa, "\"ttft_ms\":{d:.3},\"decode_ms\":{d:.3},\"tok_s\":{d:.3},\"itl_ms\":{d:.3},\"emit_tok_s\":{d:.3},", .{ r.ttft_ms, r.decode_ms, r.tok_s, r.itl_ms, r.emit_tok_s });
    }
    try out.print(gpa, "\"decode_steps\":{d},\"tokens_per_step\":", .{r.decode_steps});
    if (r.decode_steps > 0) {
        try out.print(gpa, "{d:.3},", .{r.tokens_per_step});
    } else {
        try out.appendSlice(gpa, "null,");
    }
    try out.print(gpa, "\"accepted\":{d},\"attempted\":{d},\"acceptance\":", .{ r.accepted, r.attempted });
    if (r.attempted > 0) {
        try out.print(gpa, "{d:.3},", .{r.acceptance});
    } else {
        try out.appendSlice(gpa, "null,");
    }
    try out.print(gpa, "\"cache_cached_tokens\":{d},\"cache_max_cache_tokens\":{d},", .{ r.cache_cached_tokens, r.cache_max_cache_tokens });
    try out.print(gpa, "\"cache_resident_entries\":{d},\"cache_reserved_tokens\":{d},", .{ r.cache_resident_entries, r.cache_reserved_tokens });
    try out.print(gpa, "\"cache_resident_tokens\":{d},\"cache_pinned_entries\":{d},", .{ r.cache_resident_tokens, r.cache_pinned_entries });
    try out.print(gpa, "\"cache_cached_logits\":{},\"cache_evictions_total\":{d}", .{ r.cache_cached_logits, r.cache_evictions_total });
    try out.appendSlice(gpa, "}");
}

/// Write `"name":value,` or `"name":null,` depending on `v`. `trailing_comma`
/// controls whether a trailing comma is emitted.
fn writeNullableF64(
    out: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    name: []const u8,
    v: ?f64,
    trailing_comma: bool,
) !void {
    if (v) |val| {
        try out.print(gpa, "\"{s}\":{d:.3}", .{ name, val });
    } else {
        try out.print(gpa, "\"{s}\":null", .{name});
    }
    if (trailing_comma) try out.appendSlice(gpa, ",");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn testIo() Io {
    // Tests need an Io for the history mutex (futex-based). A single-threaded
    // Threaded Io is cheap and sufficient for lock/unlock without spawning
    // worker threads.
    const t = struct {
        var threaded: std.Io.Threaded = undefined;
    };
    t.threaded = std.Io.Threaded.init(std.heap.page_allocator, .{});
    return t.threaded.io();
}

test "MetricsState ring stores records oldest-first and caps at capacity" {
    var state = MetricsState.init(testIo());
    var i: u32 = 0;
    while (i < HISTORY_CAPACITY + 5) : (i += 1) {
        var req = state.beginRequest(256);
        req.setPromptStats(i + 1, 256, i, 1);
        req.setMode(.greedy);
        req.finish();
    }
    var buf: [HISTORY_CAPACITY]RequestMetricsRecord = undefined;
    const n = state.snapshotHistory(&buf);
    try std.testing.expectEqual(@as(usize, HISTORY_CAPACITY), n);
    // The oldest surviving record should be request id 6 (we wrote 261, cap 256).
    try std.testing.expectEqual(@as(u64, 6), buf[0].request_id);
    // Newest should be id 261.
    try std.testing.expectEqual(@as(u64, 261), buf[HISTORY_CAPACITY - 1].request_id);
}

test "MetricsState totals track cumulative counts" {
    var state = MetricsState.init(testIo());
    var req = state.beginRequest(256);
    req.setPromptStats(100, 256, 80, 20);
    req.setDecodeMetrics(10, 5, 15, 100, 24, 40, 24, 50, 1.5, 40, 50, 0.8, null, 75);
    req.setMode(.mtp);
    req.finish();

    const t = state.totals();
    try std.testing.expectEqual(@as(u64, 1), t.requests_total);
    try std.testing.expectEqual(@as(u64, 0), t.requests_failed);
    try std.testing.expectEqual(@as(u64, 100), t.prompt_tokens_total);
    try std.testing.expectEqual(@as(u64, 75), t.generated_tokens_total);
    try std.testing.expectEqual(@as(u64, 80), t.reuse_tokens_total);
    try std.testing.expectEqual(@as(u64, 20), t.computed_tokens_total);
}

test "MetricsState failed requests increment requests_failed" {
    var state = MetricsState.init(testIo());
    var req = state.beginRequest(256);
    req.finishError(.generation);
    const t = state.totals();
    try std.testing.expectEqual(@as(u64, 1), t.requests_total);
    try std.testing.expectEqual(@as(u64, 1), t.requests_failed);
    var buf: [HISTORY_CAPACITY]RequestMetricsRecord = undefined;
    const n = state.snapshotHistory(&buf);
    try std.testing.expectEqual(@as(usize, 1), n);
    try std.testing.expectEqual(false, buf[0].ok);
    try std.testing.expectEqual(ErrorKind.generation, buf[0].error_kind);
}

test "MetricsState recent aggregates average over successful records" {
    var state = MetricsState.init(testIo());
    // Two successful MTP requests with known tok_s and ttft.
    {
        var req = state.beginRequest(256);
        req.setPromptStats(1000, 256, 900, 100);
        req.setDecodeMetrics(900, 100, 1000, 4000, 24.0, 40, 24.0, 100, 1.8, 80, 100, 0.8, 50.0, 180);
        req.setMode(.mtp);
        req.finish();
    }
    {
        var req = state.beginRequest(256);
        req.setPromptStats(500, 256, 400, 100);
        req.setDecodeMetrics(500, 50, 550, 2000, 30.0, 20, 30.0, 60, 2.0, 50, 60, 0.833, 25.0, 120);
        req.setMode(.mtp);
        req.finish();
    }
    // One failed request; should not contribute to tok_s / ttft averages.
    {
        var req = state.beginRequest(256);
        req.finishError(.generation);
    }
    const r = state.recent();
    try std.testing.expectEqual(@as(usize, 3), r.window_count);
    try std.testing.expectEqual(@as(usize, HISTORY_CAPACITY), r.window_capacity);
    // tok_s avg = (24 + 30) / 2 = 27
    try std.testing.expectApproxEqAbs(@as(f64, 27.0), r.decode_tok_s_avg.?, 1e-6);
    // ttft avg = (1000 + 550) / 2 = 775
    try std.testing.expectApproxEqAbs(@as(f64, 775.0), r.ttft_ms_avg.?, 1e-6);
    // hit ratio avg = (0.9 + 0.8) / 2 = 0.85
    try std.testing.expectApproxEqAbs(@as(f64, 0.85), r.prefix_hit_ratio_avg.?, 1e-6);
    // mtp acceptance = (80+50)/(100+60) = 130/160 = 0.8125
    try std.testing.expectApproxEqAbs(@as(f64, 0.8125), r.mtp_acceptance.?, 1e-6);
    // tokens_per_step = (180+120)/(100+60) = 300/160 = 1.875
    try std.testing.expectApproxEqAbs(@as(f64, 1.875), r.tokens_per_step.?, 1e-6);
}

test "one token provides a first-token time but no decode rate" {
    var state = MetricsState.init(testIo());
    var one = state.beginRequest(1);
    one.setDecodeMetrics(5, 1, 6, 0.01, 100000, 0, 0, 0, 0, 0, 0, 0, null, 1);
    one.finish();
    const recent = state.recent();
    try std.testing.expectEqual(@as(f64, 6), recent.ttft_ms_avg.?);
    try std.testing.expect(recent.decode_tok_s_avg == null);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    try renderMetricsHistory(&out, std.testing.allocator, &.{one.record});
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.items, .{});
    defer parsed.deinit();
    const r = parsed.value.object.get("records").?.array.items[0].object;
    try std.testing.expect(r.get("tok_s").? == .null);
    try std.testing.expect(r.get("ttft_ms").? != .null);
    var many = state.beginRequest(16);
    many.setDecodeMetrics(5, 1, 6, 160, 100, 10, 100, 8, 2, 0, 0, 0, null, 16);
    many.finish();
    try std.testing.expectEqual(@as(f64, 100), state.recent().decode_tok_s_avg.?);
    try std.testing.expectEqual(@as(f64, 2), state.recent().tokens_per_step.?);
}

test "MetricsState recent returns nulls when no successful records" {
    var state = MetricsState.init(testIo());
    {
        var req = state.beginRequest(256);
        req.finishError(.generation);
    }
    const r = state.recent();
    try std.testing.expectEqual(@as(usize, 1), r.window_count);
    try std.testing.expect(r.decode_tok_s_avg == null);
    try std.testing.expect(r.ttft_ms_avg == null);
    try std.testing.expect(r.prefix_hit_ratio_avg == null);
    try std.testing.expect(r.mtp_acceptance == null);
    try std.testing.expect(r.tokens_per_step == null);
}

test "decisions and failed drafts stay out of chat averages and acceptance" {
    var state = MetricsState.init(std.testing.io);
    var decision = state.beginRequest(0);
    decision.setMode(.systemone);
    decision.record.questions = 3;
    decision.record.cached_questions = 2;
    decision.setPromptStats(90, 0, 70, 20);
    for ([_]u32{ 4, 6, 20 }, 0..) |attempted, i| {
        var draft = state.beginRequest(32);
        draft.setMode(.dflash);
        draft.setPromptStats(100, 32, 20, 80);
        draft.record.accepted = 3;
        draft.record.attempted = attempted;
        draft.record.acceptance = 3.0 / @as(f64, @floatFromInt(attempted));
        if (i == 2) draft.finishError(.client_disconnect) else draft.finish();
    }
    decision.finish();
    const recent = state.recent();
    try std.testing.expectEqual(2, recent.oldest_id.?);
    try std.testing.expectEqual(1, recent.newest_id.?);
    try std.testing.expect(recent.systemone_ms_avg != null and recent.mtp_acceptance == null);
    try std.testing.expectApproxEqAbs(0.6, recent.dflash_acceptance.?, 1e-6);
    try std.testing.expectApproxEqAbs(0.2, recent.prefix_hit_ratio_avg.?, 1e-6);
    try std.testing.expectEqual(2, state.totals().cached_questions);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    try renderMetricsHistory(&out, std.testing.allocator, &.{decision.record});
    const json = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.items, .{});
    defer json.deinit();
    const row = json.value.object.get("records").?.array.items[0].object;
    for ([_][]const u8{ "ttft_ms", "tok_s", "decode_ms", "prefix_hit_ratio", "prefill_ms" }) |key|
        try std.testing.expect(row.get(key).? == .null);
    try std.testing.expectEqual(3, row.get("questions").?.integer);
}

test "Glimmer decisions expose scoring work without adding generated tokens or chat cache hits" {
    const a = std.testing.allocator;
    var state = MetricsState.init(testIo());
    var request = state.beginRequest(0);
    request.setMode(.systemone);
    request.record.questions = 3;
    request.record.batch_size = 1;
    request.record.prefill_ms = 8.125;
    request.record.decision_prefill_tokens = 4321;
    request.setPromptStats(4096, 0, 0, 4096);
    request.finish();

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try renderMetricsHistory(&out, a, &.{request.record});
    const history = try std.json.parseFromSlice(std.json.Value, a, out.items, .{});
    defer history.deinit();
    const row = history.value.object.get("records").?.array.items[0].object;
    try std.testing.expectEqualStrings("systemone", row.get("api").?.string);
    try std.testing.expectEqual(4096, row.get("prompt_tokens").?.integer);
    try std.testing.expectEqual(4321, row.get("decision_prefill_tokens").?.integer);
    try std.testing.expectEqual(8.125, row.get("score_ms").?.float);
    try std.testing.expectEqual(0, row.get("generated_tokens").?.integer);
    try std.testing.expect(row.get("ttft_ms").? == .null);

    out.clearRetainingCapacity();
    try renderMetricsSnapshot(&out, a, state.totals(), state.recent(), .{
        .busy = true,
        .config = .{ .max_cache_tokens = 8192, .prefill_chunk_tokens = 2048, .prefill_chunk_group_size = 1 },
        .glimmer = .{ .active_streams = 4, .limit = 4, .draft = true },
    });
    const snapshot = try std.json.parseFromSlice(std.json.Value, a, out.items, .{});
    defer snapshot.deinit();
    const stats = snapshot.value.object.get("systemone").?.object;
    try std.testing.expectEqual(1, stats.get("requests").?.integer);
    try std.testing.expectEqual(3, stats.get("questions").?.integer);
    try std.testing.expectEqual(0, stats.get("cached_questions").?.integer);
    const recent = snapshot.value.object.get("recent").?.object;
    const average = recent.get("systemone_ms_avg") orelse return error.MissingSystemOneAverage;
    try std.testing.expectEqual(row.get("duration_ms").?.float, average.float);
    try std.testing.expectEqual(4, snapshot.value.object.get("batch").?.object.get("active_streams").?.integer);
}

test "Glimmer SSD occupancy stays distinct from parked Qwen4 slots" {
    const a = std.testing.allocator;
    var state = MetricsState.init(testIo());
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var live: Live = .{
        .busy = true,
        .config = .{ .max_cache_tokens = 8192, .prefill_chunk_tokens = 2048, .prefill_chunk_group_size = 1 },
        .cache = std.mem.zeroes(CacheSnapshot),
        .glimmer = .{ .active_streams = 2, .limit = 4, .draft = true },
    };
    try renderMetricsSnapshot(&out, a, state.totals(), state.recent(), live);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"disk_bytes\"") == null);
    out.clearRetainingCapacity();
    live.glimmer_disk = .{ .bytes = 1048576, .entries = 3, .limit = 32 << 30 };
    try renderMetricsSnapshot(&out, a, state.totals(), state.recent(), live);
    const snapshot = try std.json.parseFromSlice(std.json.Value, a, out.items, .{});
    defer snapshot.deinit();
    const cache = snapshot.value.object.get("prefix_cache").?.object;
    try std.testing.expectEqual(1048576, cache.get("disk_bytes").?.integer);
    try std.testing.expectEqual(32 << 30, cache.get("disk_limit_bytes").?.integer);
    try std.testing.expectEqual(3, cache.get("disk_entries").?.integer);
    try std.testing.expect(!cache.contains("parked_entries"));
}

test "renderMetricsHistory produces valid JSON with expected fields" {
    var state = MetricsState.init(testIo());
    {
        var req = state.beginRequest(256);
        req.setPromptStats(100, 256, 80, 20);
        req.record.shared_prefix_tokens = 64;
        req.record.disk_prefix_tokens = 16;
        req.record.disk_read_bytes = 42;
        req.record.disk_write_bytes = 35;
        req.record.disk_restore_ms = 4.5;
        req.record.disk_write_ms = 3.5;
        req.setDecodeMetrics(10, 5, 15, 100, 24, 40, 24, 50, 1.5, 40, 50, 0.8, 2.5, 75);
        req.setMode(.mtp);
        req.record.endpoint = .responses;
        req.record.stream = true;
        const snap: CacheSnapshot = .{
            .cached_tokens = 1000,
            .max_cache_tokens = 24576,
            .resident_entries = 2,
            .reserved_tokens = 1500,
            .resident_tokens = 1000,
            .pinned_entries = 1,
            .cached_logits = true,
            .evictions_total = 0,
        };
        req.setCacheSnapshot(snap);
        req.finish();
    }
    {
        var req = state.beginRequest(128);
        req.setMode(.dflash);
        req.record.sampled = true;
        req.record.long_copy_rounds = 2;
        req.record.prefill_yields = 12;
        req.record.images = 2;
        req.record.image_tokens = 64;
        req.record.image_cache_hits = 1;
        req.record.image_prefix_hits = 1;
        req.record.image_encode_ms = 9.75;
        req.record.image_resumed_stages = 19;
        req.record.image_resumed_ms = 42.5;
        req.record.image_max_stage_ms = 1.25;
        req.record.tool_loop_turns = 7;
        req.record.tool_loop_collapsed_turns = 5;
        req.record.tool_loop_collapsed_tokens = 45;
        req.finish();
    }
    var buf: [HISTORY_CAPACITY]RequestMetricsRecord = undefined;
    const n = state.snapshotHistory(&buf);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    try renderMetricsHistory(&out, std.testing.allocator, buf[0..n]);
    // Spot-check key fields are present.
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"object\":\"metrics.history\"") != null);
    try std.testing.expectEqual(1, std.mem.count(u8, out.items, "\"long_copy_rounds\":2"));
    try std.testing.expectEqual(1, std.mem.count(u8, out.items, "\"prefill_yields\":12"));
    try std.testing.expectEqual(1, std.mem.count(u8, out.items, "\"images\":2,\"image_tokens\":64,\"image_cache_hits\":1,\"image_encode_ms\":9.750,\"image_max_stage_ms\":1.250,\"image_prefix_hits\":1"));
    try std.testing.expectEqual(1, std.mem.count(u8, out.items, "\"image_resumed_stages\":19,\"image_resumed_ms\":42.500"));
    try std.testing.expectEqual(1, std.mem.count(u8, out.items, "\"disk_prefix_tokens\":"));
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"disk_prefix_tokens\":16,\"disk_read_bytes\":42,\"disk_write_bytes\":35,\"disk_restore_ms\":4.500,\"disk_write_ms\":3.500") != null);
    try std.testing.expectEqual(1, std.mem.count(u8, out.items, "\"shared_prefix_tokens\":"));
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"shared_prefix_tokens\":64,\"reuse_tokens\":80,\"computed_tokens\":20") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"request_id\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"mode\":\"mtp\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"api\":\"responses\",\"stream\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"drafter_seed_ms\":2.500") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"acceptance\":0.800") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"cache_evictions_total\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"prefix_hit_ratio\":0.800") != null);
    // Validate the JSON actually parses (catches trailing commas, missing
    // commas, bad nullability rendering).
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, arena.allocator(), out.items, .{});
    const rows = parsed.value.object.get("records").?.array.items;
    try std.testing.expect(!rows[0].object.contains("sampled"));
    try std.testing.expect(rows[1].object.get("sampled").?.bool);
    try std.testing.expect(!rows[0].object.contains("tool_loop_turns"));
    try std.testing.expectEqual(7, rows[1].object.get("tool_loop_turns").?.integer);
    try std.testing.expectEqual(5, rows[1].object.get("tool_loop_collapsed_turns").?.integer);
    try std.testing.expectEqual(45, rows[1].object.get("tool_loop_collapsed_tokens").?.integer);
    try std.testing.expectEqualStrings("dflash", rows[1].object.get("mode").?.string);
}

test "reply metrics keep the forced close and final stop separate without saving text" {
    var state = MetricsState.init(testIo());
    var c = Completion{
        .text = "private reply",
        .prompt_tokens = 100,
        .completion_tokens = 16384,
        .reasoning_tokens = 14336,
        .hit_max = true,
        .loop = .{ .closed_thinking = .{ .at_token = 14336, .reason = .reasoning_budget } },
    };
    const record = struct {
        fn add(s: *MetricsState, result: Completion) void {
            var req = s.beginRequest(16384);
            req.record.generated_tokens = @intCast(result.completion_tokens);
            req.setReply(result);
            req.finish();
        }
    }.add;
    record(&state, c);
    c.hit_max = false;
    c.tool_calls = 1;
    c.reasoning_tokens = 12288;
    c.thinking_transition_tokens = 15;
    c.completion_tokens = 14776;
    c.loop.?.closed_thinking.?.at_token = 12288 - 15;
    record(&state, c);
    c.tool_calls = 0;
    c.thinking_transition_tokens = 0;
    c.loop = .{
        .closed_thinking = .{ .reason = .unclosed_thought, .at_token = 12288 },
        .stopped = .{ .reason = .repetition, .at_token = 14776 },
    };
    record(&state, c);
    c.loop = .{ .stopped = .{ .reason = .no_answer, .at_token = 0 } };
    c.reasoning_tokens = 0;
    c.completion_tokens = 0;
    record(&state, c);
    c.loop = null;
    c.stop_sequence = "private stop";
    record(&state, c);
    c.stop_sequence = null;
    record(&state, c);
    var decision = state.beginRequest(0);
    decision.setMode(.systemone);
    decision.finish();

    var buf: [HISTORY_CAPACITY]RequestMetricsRecord = undefined;
    const n = state.snapshotHistory(&buf);
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try renderMetricsHistory(&out, a, buf[0..n]);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "private") == null);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.items, .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("records").?.array.items;
    try std.testing.expectEqual(7, rows.len);
    for (rows[0..6], [_][]const u8{ "length", "tool_calls", "repetition", "no_answer", "stop_sequence", "stop" }) |r, stop| {
        try std.testing.expectEqualStrings(stop, r.object.get("stop_reason").?.string);
    }
    try std.testing.expectEqual(14336, rows[0].object.get("reasoning_tokens").?.integer);
    try std.testing.expect(!rows[0].object.contains("thinking_transition_tokens"));
    try std.testing.expectEqual(15, rows[1].object.get("thinking_transition_tokens").?.integer);
    try std.testing.expectEqual(0, rows[2].object.get("thinking_transition_tokens").?.integer);
    try std.testing.expectEqual(16384, rows[0].object.get("generated_tokens").?.integer);
    for (rows[0..2]) |r| try std.testing.expectEqualStrings("reasoning_budget", r.object.get("closed_thinking_reason").?.string);
    try std.testing.expectEqualStrings("unclosed_thought", rows[2].object.get("closed_thinking_reason").?.string);
    try std.testing.expectEqual(.null, rows[5].object.get("closed_thinking_reason").?);
    try std.testing.expectEqual(0, rows[5].object.get("reasoning_tokens").?.integer);
    try std.testing.expect(!rows[6].object.contains("stop_reason"));
}

test "renderMetricsSnapshot output is valid JSON (busy and non-busy)" {
    var state = MetricsState.init(testIo());
    const t = state.totals();
    const r = state.recent();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    // Busy path
    {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(std.testing.allocator);
        try renderMetricsSnapshot(&out, std.testing.allocator, t, r, .{ .busy = true, .config = .{ .max_cache_tokens = 24576, .prefill_chunk_tokens = 1600, .prefill_chunk_group_size = 10 } });
        _ = try std.json.parseFromSlice(std.json.Value, arena.allocator(), out.items, .{});
    }
    // Non-busy path with live cache fields
    {
        const snap: CacheSnapshot = .{
            .cached_tokens = 12345,
            .max_cache_tokens = 24576,
            .resident_entries = 3,
            .reserved_tokens = 14000,
            .resident_tokens = 12345,
            .pinned_entries = 1,
            .cached_logits = true,
            .evictions_total = 2,
        };
        const cs: CumulativeCacheStats = .{
            .hits = 17,
            .misses = 4,
            .hit_tokens = 99212,
            .computed_tokens = 45678,
            .evictions = 2,
            .prefill_chunk_tokens = 1600,
            .prefill_chunk_group_size = 10,
        };
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(std.testing.allocator);
        try renderMetricsSnapshot(&out, std.testing.allocator, t, r, .{ .cache = snap, .stats = cs, .busy = false, .config = .{ .max_cache_tokens = 24576, .prefill_chunk_tokens = 1600, .prefill_chunk_group_size = 10 } });
        _ = try std.json.parseFromSlice(std.json.Value, arena.allocator(), out.items, .{});
    }
}

test "renderMetricsSnapshot busy path emits null cache fields" {
    var state = MetricsState.init(testIo());
    const t = state.totals();
    const r = state.recent();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    try renderMetricsSnapshot(&out, std.testing.allocator, t, r, .{ .busy = true, .config = .{ .max_cache_tokens = 24576, .prefill_chunk_tokens = 1600, .prefill_chunk_group_size = 10 } });
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"busy\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"cached_tokens\":null") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"hits\":null") != null);
}

test "renderMetricsSnapshot non-busy path emits live cache fields" {
    var state = MetricsState.init(testIo());
    const t = state.totals();
    const r = state.recent();
    const snap: CacheSnapshot = .{
        .cached_tokens = 12345,
        .max_cache_tokens = 24576,
        .resident_entries = 3,
        .reserved_tokens = 14000,
        .resident_tokens = 12345,
        .pinned_entries = 1,
        .cached_logits = true,
        .evictions_total = 2,
    };
    const cs: CumulativeCacheStats = .{
        .hits = 17,
        .misses = 4,
        .hit_tokens = 99212,
        .computed_tokens = 45678,
        .evictions = 2,
        .prefill_chunk_tokens = 1600,
        .prefill_chunk_group_size = 10,
    };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    try renderMetricsSnapshot(&out, std.testing.allocator, t, r, .{ .cache = snap, .stats = cs, .busy = false, .config = .{ .max_cache_tokens = 24576, .prefill_chunk_tokens = 1600, .prefill_chunk_group_size = 10 } });
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"busy\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"cached_tokens\":12345") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"hits\":17") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"token_hit_ratio\":") != null);
}
