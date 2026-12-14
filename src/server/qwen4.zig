//! The OpenAI-compatible chat server for Qwen4-35B-A3B: GET /health,
//! /v1/models and /v1/models/{id}; POST /v1/chat/completions, as JSON or
//! SSE. Greedy decode on mlx-lm's generate_step schedule, so the output
//! matches mlx-lm token for token, and tool calls in the format of Qwen4's
//! template. One sequence decodes at a time, under the decode lock. Prompts
//! resume from snapshots taken at 2048-token prefill boundaries of earlier
//! prompts, where a cold prefill starts a call too, so a cached request
//! matches a cold one bit for bit. No MTP yet.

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
const api_error = @import("../api/error.zig");
const api_request = @import("../api/request.zig");
const api_response = @import("../api/response.zig");
const errors = @import("errors.zig");
const generation_limits = @import("generation_limits.zig");
const stop_sequences = @import("../stop_sequences.zig");
const qwen4_chat = @import("../qwen4_chat.zig");

const log = std.log.scoped(.peregrine_serve);

/// generation_config.json's eos_token_id: <|im_end|>, <|endoftext|>.
const eos = [_]u32{ 248046, 248044 };
const max_body = 1 << 20;
const health_body = "peregrine ok (qwen4-35b-a3b) - GET /health, /v1/models, /v1/models/{id}; POST /v1/chat/completions\n";
const health_headers = api_error.cors_headers ++ [_]http.Header{.{ .name = "content-type", .value = "text/plain; charset=utf-8" }};

pub const Options = struct {
    max_total_tokens: usize,
    default_new_tokens: u32,
    max_new_tokens: u32,
    /// Snapshot tokens the prefix cache keeps in all.
    prefix_cache_tokens: usize,
    max_active_connections: usize,
    socket_timeout_seconds: u32,
};

const Context = struct {
    io: Io,
    gpa: std.mem.Allocator,
    device: *metal.Device,
    queue: *metal.Queue,
    model: *const qwen4.Model,
    tok: *const Tokenizer,
    options: Options,
    connection_slots: Io.Semaphore,
    decode_lock: Io.Mutex = .init,
    /// The decode scratch, used under decode_lock.
    pools: [2]metal.ScratchPool = .{ .{}, .{} },
    /// Used under decode_lock.
    cache: PrefixCache,

    fn caps(self: *const Context) errors.TokenCaps {
        return .{ .default_new = self.options.default_new_tokens, .max_new_cap = self.options.max_new_tokens, .max_total = self.options.max_total_tokens };
    }
};

/// Serves the checkpoint in `repo` until the process exits.
pub fn run(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, repo: *const safetensors.Repository, host: []const u8, port: u16, options: Options) !void {
    try inventory.validate(repo);
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var w = try weights.Weights.upload(gpa, &device, &queue, repo);
    defer w.deinit(gpa);
    var model = try qwen4.Model.init(&device, library, &w, repo, std.math.cast(u32, options.max_total_tokens) orelse return error.SequenceTooLong);
    defer model.deinit();
    log.info("Qwen4 decode lookup: {s}", .{if (model.resident != null) "GPU" else "CPU"});
    var tok = try Tokenizer.load(gpa, io, model_dir);
    defer tok.deinit();
    api_response.served = api_response.qwen4_35b_a3b;
    const family = model.pipelines.linear.family;
    var arch: [64]u8 = undefined;
    log.info("GPU {s}; Qwen4 kernels for generation {d} class {c}", .{ device.architecture(&arch), family.gen, family.class });
    if (family.m5Ultra()) {
        log.info("qwen4 prefill uses M5 Ultra native Metal kernels (NAX)", .{});
    } else if (family.nax()) {
        log.warn("qwen4 prefill of more than one token is not ported to this GPU; those prompts return 501", .{});
    } else if (std.mem.eql(u8, device.architecture(&arch), "applegpu_g17d")) {
        log.info("MLX_METAL_GPU_ARCH overrides M5 Ultra detection. Unset it to use native prefill.", .{});
    }
    log.info("qwen4 weights resident: {d:.2} GiB; sequences up to {d} tokens fit this GPU", .{
        @as(f64, @floatFromInt(device.memory.current)) / (1 << 30),
        model.maxCapacity(&device),
    });

    var ctx: Context = .{
        .io = io,
        .gpa = std.heap.smp_allocator,
        .device = &device,
        .queue = &queue,
        .model = &model,
        .tok = &tok,
        .options = options,
        .connection_slots = .{ .permits = options.max_active_connections },
        .cache = .{ .budget = options.prefix_cache_tokens },
    };
    defer for (&ctx.pools) |*pl| pl.deinit();
    defer ctx.cache.deinit(ctx.gpa);

    const address = try net.IpAddress.parse(host, port);
    var server = try address.listen(io, .{ .reuse_address = true });
    defer server.close(io);
    log.info("listening on http://{s}:{d} (max_total_tokens={d}, max_new_tokens={d})", .{ host, port, options.max_total_tokens, options.max_new_tokens });
    while (true) {
        const stream = server.accept(io) catch |e| {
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
    handleConnection(stream, ctx) catch |e| log.warn("connection error: {}", .{e});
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
            else => return e,
        };
        try serveRequest(&req, ctx);
    }
}

fn serveRequest(req: *http.Server.Request, ctx: *Context) !void {
    const gpa = ctx.gpa;
    const t = req.head.target;
    const path = t[0 .. std.mem.indexOfScalar(u8, t, '?') orelse t.len];
    if (req.head.method == .OPTIONS) return api_error.respondOptions(req);
    const model_prefix = "/v1/models/";
    if (req.head.method == .GET) {
        if (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/health")) {
            return req.respond(health_body, .{ .keep_alive = true, .extra_headers = &health_headers });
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
        else
            return errors.respondNotFound(gpa, req);
        defer gpa.free(body);
        return req.respond(body, .{ .keep_alive = true, .extra_headers = &api_response.json_ct });
    }
    if (!std.mem.eql(u8, path, "/v1/chat/completions")) {
        if (errors.isKnownUnsupportedOpenAIPath(path)) return errors.respondUnsupportedOpenAIEndpoint(gpa, req);
        if (std.mem.startsWith(u8, path, model_prefix)) return errors.respondMethodNotAllowed(gpa, req);
        return errors.respondNotFound(gpa, req);
    }
    if (req.head.method != .POST) return errors.respondMethodNotAllowed(gpa, req);
    if (req.head.content_length) |cl| if (cl > max_body) return errors.respondRequestBodyTooLarge(gpa, req);
    var body_buf: [64 * 1024]u8 = undefined;
    const reader = try req.readerExpectContinue(&body_buf);
    const body = reader.allocRemaining(gpa, .limited(max_body)) catch |e| switch (e) {
        error.StreamTooLong => return errors.respondRequestBodyTooLarge(gpa, req),
        else => return e,
    };
    defer gpa.free(body);
    const params = api_request.parseQwen4ChatParams(gpa, body, ctx.options.default_new_tokens, ctx.options.max_new_tokens) catch |e| {
        return errors.respondRequestError(gpa, req, ctx.caps(), e);
    };
    defer params.deinit(gpa);
    chat(req, ctx, &params) catch |e| return errors.respondGenError(gpa, req, ctx.caps(), e);
}

/// Receives the ids generated so far after each step, and says when their
/// text has reached a stop sequence.
pub const Sink = struct {
    context: *anyopaque,
    emit: *const fn (context: *anyopaque, generated: []const u32) anyerror!void,
    stopped: *const fn (context: *anyopaque) bool,
};

/// Qwen4's output split as mlx-lm's text reader splits it with tools:
/// reasoning (with thinking on) until the first </think>, then content.
/// With tools offered, each <tool_call>...</tool_call>, in content or
/// reasoning, is one call, stripped; one left open ends with the output; and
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

    /// Reads the held tail and closes an open call.
    fn finish(self: *Reader, gpa: std.mem.Allocator, out: *Out) !void {
        try self.add(gpa, self.held.items, out);
        self.held.clearRetainingCapacity();
        try self.close(gpa, out);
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
    sse: ?struct { stream: *http.BodyWriter, metadata: api_response.ChatSseMetadata } = null,
    pending: std.ArrayList(u8) = .empty,
    consumed: usize = 0,
    fed: usize = 0,
    /// Prompt tokens the prefix cache restored, for the usage.
    cached: usize = 0,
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
        const decoded = try self.tok.decode(self.gpa, generated[self.consumed..]);
        defer self.gpa.free(decoded);
        self.consumed = generated.len;
        try self.pending.appendSlice(self.gpa, decoded);
        const d = stop_sequences.streamEmitDecision(self.pending.items, self.stop);
        self.stop_seen = d.stop_seen;
        if (d.emit_len == 0) return;
        var piece: Reader.Out = .{};
        defer piece.deinit(self.gpa);
        try self.reader.feed(self.gpa, self.pending.items[0..d.emit_len], &piece);
        self.fed += d.emit_len;
        std.mem.copyForwards(u8, self.pending.items, self.pending.items[d.emit_len..]);
        self.pending.items.len -= d.emit_len;
        try self.publish(&piece);
    }

    fn stopped(context: *anyopaque) bool {
        const self: *Output = @ptrCast(@alignCast(context));
        return self.stop_seen;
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
        return .{
            .text = self.content.items,
            .prompt_tokens = prompt_tokens,
            .completion_tokens = generated.len,
            .hit_max = generated.len == max_new and !cut.stopped and !stop_sequences.generatedEndsWith(generated, stop_tokens),
            .tool_calls = self.calls.items.len,
            .cached_tokens = self.cached,
        };
    }

    fn publish(self: *Output, piece: *const Reader.Out) !void {
        try self.content.appendSlice(self.gpa, piece.content.items);
        try self.reasoning.appendSlice(self.gpa, piece.reasoning.items);
        const first = self.calls.items.len;
        for (piece.calls.items) |text| {
            var call = try qwen4_chat.parseToolCall(self.gpa, text, self.tools, self.calls.items.len) orelse continue;
            errdefer call.deinit(self.gpa);
            try self.calls.append(self.gpa, call);
        }
        const sse = self.sse orelse return;
        if (piece.reasoning.items.len > 0) try api_response.writeSseReasoning(self.gpa, sse.stream, sse.metadata, piece.reasoning.items);
        if (piece.content.items.len > 0) try api_response.writeSseContent(self.gpa, sse.stream, sse.metadata, piece.content.items);
        for (self.calls.items[first..], first..) |call, i| try api_response.writeSseToolCall(self.gpa, sse.stream, sse.metadata, call, i);
        if (piece.reasoning.items.len > 0 or piece.content.items.len > 0 or self.calls.items.len > first) try api_response.flushSse(sse.stream);
    }
};

/// Snapshots of recent prompts at prefill boundaries, keyed by the tokens
/// before them, least recently used first; up to `budget` snapshot tokens
/// in all.
const PrefixCache = struct {
    budget: usize,
    entries: std.ArrayList(Entry) = .empty,
    tokens: usize = 0,

    const Entry = struct { ids: []u32, snap: qwen4.Snapshot };

    fn deinit(self: *PrefixCache, gpa: std.mem.Allocator) void {
        for (self.entries.items) |*e| free(gpa, e);
        self.entries.deinit(gpa);
    }

    fn free(gpa: std.mem.Allocator, e: *Entry) void {
        gpa.free(e.ids);
        e.snap.deinit(gpa);
    }

    /// The longest snapshot that `ids` continues with at least one more
    /// token, now the most recently used.
    fn lookup(self: *PrefixCache, ids: []const u32) ?*const qwen4.Snapshot {
        var best: ?usize = null;
        for (self.entries.items, 0..) |e, i| {
            if (e.ids.len >= ids.len or !std.mem.startsWith(u32, ids, e.ids)) continue;
            if (best == null or e.ids.len > self.entries.items[best.?].ids.len) best = i;
        }
        const e = self.entries.orderedRemove(best orelse return null);
        self.entries.appendAssumeCapacity(e);
        return &self.entries.items[self.entries.items.len - 1].snap;
    }

    /// Evicts the entry for `ids`, then the least recently used, until a
    /// snapshot after `ids` fits the budget; false, evicting nothing, when
    /// none can. Call before taking the snapshot, so memory peaks at the
    /// budget.
    fn makeRoom(self: *PrefixCache, gpa: std.mem.Allocator, ids: []const u32) bool {
        if (ids.len > self.budget) return false;
        for (self.entries.items, 0..) |e, i| if (std.mem.eql(u32, e.ids, ids)) {
            self.remove(gpa, i);
            break;
        };
        while (self.tokens + ids.len > self.budget) self.remove(gpa, 0);
        return true;
    }

    fn remove(self: *PrefixCache, gpa: std.mem.Allocator, i: usize) void {
        const e = &self.entries.items[i];
        self.tokens -= e.ids.len;
        free(gpa, e);
        _ = self.entries.orderedRemove(i);
    }

    /// Keeps `snap`, the state after `ids`, which makeRoom made room for.
    /// Takes ownership; a failed allocation leaves it uncached, since the
    /// cache only speeds requests up.
    fn insert(self: *PrefixCache, gpa: std.mem.Allocator, ids: []const u32, snap: qwen4.Snapshot) void {
        var e: Entry = .{ .ids = gpa.dupe(u32, ids) catch &.{}, .snap = snap };
        if (e.ids.len != ids.len) return free(gpa, &e);
        self.entries.append(gpa, e) catch return free(gpa, &e);
        self.tokens += ids.len;
    }
};

/// A prefilled sequence, ready to decode its first token.
pub const Sequence = struct {
    state: qwen4.State,
    last: u32,
    /// Prompt tokens restored from the cache.
    cached: u32 = 0,

    /// Admits a sequence of `ids` plus up to `max_new` generated tokens and
    /// prefills all of `ids` but the last, as generate_step does: from the
    /// longest cached snapshot it continues, stopping at the last
    /// 2048-token boundary to snapshot it. Refuses before any response when
    /// the GPU cannot hold it or a route is not ported.
    pub fn start(gpa: std.mem.Allocator, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, cache: *PrefixCache, ids: []const u32, max_new: u32) !Sequence {
        if (ids.len == 0) return error.EmptyInput;
        if (ids[ids.len - 1] >= inventory.vocab) return error.InvalidToken;
        var state = try model.initState(device, std.math.cast(u32, ids.len + max_new) orelse return error.SequenceTooLong);
        errdefer state.deinit();
        if (cache.lookup(ids)) |snap| try state.restore(snap);
        const cached = state.pos;
        // The whole rest is checked before either part runs, so a refused
        // request computes and caches nothing.
        try model.checkPrefill(&state, ids[state.pos..]);
        const boundary = (ids.len - 1) / qwen4.snapshot_step * qwen4.snapshot_step;
        if (boundary > state.pos and cache.makeRoom(gpa, ids[0..boundary])) {
            try model.prefill(device, queue, &state, ids[state.pos .. boundary + 1]);
            if (state.snapshot(gpa)) |snap| cache.insert(gpa, ids[0..boundary], snap) else |_| {}
        }
        try model.prefill(device, queue, &state, ids[state.pos..]);
        return .{ .state = state, .last = ids[ids.len - 1], .cached = cached };
    }

    pub fn deinit(self: *Sequence) void {
        self.state.deinit();
    }

    /// Greedy tokens into `out` until an EOS (not kept), `out` is full, or a
    /// stop sequence ends the output's tokens or the sink's text. Returns how
    /// many it wrote.
    pub fn decode(self: *Sequence, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, pools: *[2]metal.ScratchPool, out: []u32, stop_tokens: []const []const u32, sink: Sink) !usize {
        if (out.len == 0) return 0;
        var gen: struct {
            out: []u32,
            stop_tokens: []const []const u32,
            sink: Sink,
            n: usize = 0,
            pub fn token(g: *@This(), t: u32) !bool {
                if (std.mem.indexOfScalar(u32, &eos, t) != null) return false;
                g.out[g.n] = t;
                g.n += 1;
                try g.sink.emit(g.sink.context, g.out[0..g.n]);
                return g.n < g.out.len and !g.sink.stopped(g.sink.context) and !stop_sequences.generatedEndsWith(g.out[0..g.n], g.stop_tokens);
            }
        } = .{ .out = out, .stop_tokens = stop_tokens, .sink = sink };
        try model.decodeBounded(device, queue, pools, &self.state, self.last, out.len, &gen);
        return gen.n;
    }
};

fn chat(req: *http.Server.Request, ctx: *Context, params: *const api_request.ChatParams) !void {
    const gpa = ctx.gpa;
    const ids = try ctx.tok.encode(gpa, params.prompt);
    defer gpa.free(ids);
    const max_new = try generation_limits.effectiveMaxNewTokens(ids.len, params.max_new_tokens, ctx.options.max_total_tokens);
    const gen = try gpa.alloc(u32, max_new);
    defer gpa.free(gen);
    const stop_tokens = try stop_sequences.encode(gpa, ctx.tok, params.stop);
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
    };
    defer out.deinit();

    ctx.decode_lock.lockUncancelable(ctx.io);
    defer ctx.decode_lock.unlock(ctx.io);
    // Admission and prefill come first, so a refusal is a plain HTTP error.
    var seq = try Sequence.start(gpa, ctx.model, ctx.device, ctx.queue, &ctx.cache, ids, max_new);
    defer seq.deinit();
    out.cached = seq.cached;

    if (!params.stream) {
        const n = try seq.decode(ctx.model, ctx.device, ctx.queue, &ctx.pools, gen, stop_tokens, out.sink());
        const c = try out.finish(gen[0..n], ids.len, max_new, stop_tokens);
        return api_response.respondChatJsonOutput(gpa, req, c, .{
            .content = out.content.items,
            .reasoning_content = if (thinking) out.reasoning.items else null,
            .tool_calls = out.calls.items,
        });
    }

    var body_buf: [16 * 1024]u8 = undefined;
    var stream = try req.respondStreaming(&body_buf, .{ .respond_options = .{ .keep_alive = false, .extra_headers = &api_response.sse_ct } });
    var ended = false;
    defer if (!ended) stream.end() catch |e| log.warn("failed to end chat SSE stream: {}", .{e});
    var metadata = try api_response.initChatSseMetadata(gpa);
    defer metadata.deinit(gpa);
    try api_response.writeSseRole(gpa, &stream, metadata);
    try api_response.flushSse(&stream);
    out.sse = .{ .stream = &stream, .metadata = metadata };
    const n = seq.decode(ctx.model, ctx.device, ctx.queue, &ctx.pools, gen, stop_tokens, out.sink()) catch |e| {
        return finishWithError(&stream, &ended, e);
    };
    finish(&out, gen[0..n], ids.len, max_new, params.stream_include_usage, stop_tokens) catch |e| {
        return finishWithError(&stream, &ended, e);
    };
    ended = true;
}

fn finishWithError(stream: *http.BodyWriter, ended: *bool, e: anyerror) !void {
    try api_response.writeSseError(stream, e);
    try api_response.writeSseDone(stream);
    try stream.end();
    ended.* = true;
}

fn finish(out: *Output, generated: []const u32, prompt_tokens: usize, max_new: u32, include_usage: bool, stop_tokens: []const []const u32) !void {
    const sse = out.sse.?;
    const c = try out.finish(generated, prompt_tokens, max_new, stop_tokens);
    try api_response.writeSseFinish(out.gpa, sse.stream, sse.metadata, api_response.finishReason(c));
    if (include_usage) try api_response.writeSseUsage(out.gpa, sse.stream, sse.metadata, c);
    try api_response.writeSseDone(sse.stream);
    try sse.stream.end();
}

test "Reader splits reasoning, content and tool calls as mlx-lm does" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { text: []const u8, tools: bool, thinking: bool, reasoning: []const u8, content: []const u8, calls: []const []const u8 }{
        .{ .text = "Let me check.\n\n<tool_call>\n<function=f>\n</function>\n</tool_call>\r\n\nDone", .tools = true, .thinking = false, .reasoning = "", .content = "Let me check.\n\nDone", .calls = &.{"<function=f>\n</function>"} },
        .{ .text = "R<tool_call>x</tool_call>\nS</think>A<tool_call>y</tool_call><tool_call>  </tool_call>", .tools = true, .thinking = true, .reasoning = "R\nS", .content = "A", .calls = &.{ "x", "y" } },
        .{ .text = "A<tool_call>\n<function=f>\n", .tools = true, .thinking = false, .reasoning = "", .content = "A", .calls = &.{"<function=f>"} },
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

test "PrefixCache returns the longest continued prefix and evicts the least recently used" {
    const gpa = std.testing.allocator;
    var cache: PrefixCache = .{ .budget = 6 };
    defer cache.deinit(gpa);
    const put = struct {
        fn f(c: *PrefixCache, ids: []const u32) !void {
            try std.testing.expect(c.makeRoom(std.testing.allocator, ids));
            c.insert(std.testing.allocator, ids, .{ .pos = @intCast(ids.len), .history = .{ 0, 0 }, .bytes = try std.testing.allocator.alloc(u8, 1) });
        }
    }.f;
    try put(&cache, &.{ 1, 2 });
    try put(&cache, &.{ 1, 2, 3, 4 });
    // A prompt must continue past a snapshot by at least its last token.
    try std.testing.expectEqual(@as(u32, 2), cache.lookup(&.{ 1, 2, 3, 4 }).?.pos);
    try std.testing.expectEqual(@as(u32, 4), cache.lookup(&.{ 1, 2, 3, 4, 5 }).?.pos);
    try std.testing.expect(cache.lookup(&.{ 1, 9, 3 }) == null);
    // {1,2} was used last; fitting 3 more tokens evicts {1,2,3,4}.
    _ = cache.lookup(&.{ 1, 2, 7 });
    try put(&cache, &.{ 5, 6, 7 });
    try std.testing.expectEqual(@as(usize, 5), cache.tokens);
    try std.testing.expectEqual(@as(u32, 2), cache.lookup(&.{ 1, 2, 3, 4, 5 }).?.pos);
    // Replacing the most recently used entry evicts nothing else.
    _ = cache.lookup(&.{ 5, 6, 7, 8 });
    try put(&cache, &.{ 5, 6, 7 });
    try std.testing.expectEqual(@as(usize, 5), cache.tokens);
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
    // A prefix over the budget is refused before any snapshot or eviction.
    try std.testing.expect(!cache.makeRoom(gpa, &.{ 1, 2, 3, 4, 5, 6, 7 }));
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
}
