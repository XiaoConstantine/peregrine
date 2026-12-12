//! The OpenAI-compatible chat server for Qwen4-35B-A3B: GET /health,
//! /v1/models and /v1/models/{id}; POST /v1/chat/completions, as JSON or
//! SSE. Greedy decode on mlx-lm's generate_step schedule, so the output
//! matches mlx-lm token for token. One sequence decodes at a time, under the
//! decode lock; it has no prefix cache, MTP or tools yet.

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
const ple = @import("../model/qwen4/ple.zig");
const api_error = @import("../api/error.zig");
const api_request = @import("../api/request.zig");
const api_response = @import("../api/response.zig");
const errors = @import("errors.zig");
const generation_limits = @import("generation_limits.zig");
const stop_sequences = @import("../stop_sequences.zig");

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
    pool: metal.ScratchPool = .{},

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
    var model: qwen4.Model = .{ .weights = &w, .embed = try qwen4.Embed.init(repo), .tables = try ple.tables(repo), .pipelines = try qwen4.Pipelines.init(&device, library) };
    defer model.pipelines.deinit();
    var tok = try Tokenizer.load(gpa, io, model_dir);
    defer tok.deinit();
    api_response.served = api_response.qwen4_35b_a3b;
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
    };
    defer ctx.pool.deinit();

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
            try api_response.buildModelListResponse(gpa)
        else if (std.mem.startsWith(u8, path, model_prefix))
            api_response.buildModelResponse(gpa, path[model_prefix.len..]) catch |e| switch (e) {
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

/// The JSON response's sink: decodes the new tokens and finds a stop
/// sequence in the bytes they could complete.
const TextStop = struct {
    gpa: std.mem.Allocator,
    tok: *const Tokenizer,
    stop: []const []const u8,
    bytes: std.ArrayList(u8) = .empty,
    consumed: usize = 0,
    seen: bool = false,

    fn emit(context: *anyopaque, generated: []const u32) anyerror!void {
        const self: *TextStop = @ptrCast(@alignCast(context));
        const decoded = try self.tok.decode(self.gpa, generated[self.consumed..]);
        defer self.gpa.free(decoded);
        self.consumed = generated.len;
        const old = self.bytes.items.len;
        try self.bytes.appendSlice(self.gpa, decoded);
        for (self.stop) |s| {
            if (s.len == 0) continue;
            if (std.mem.indexOfPos(u8, self.bytes.items, old -| (s.len - 1), s) != null) self.seen = true;
        }
    }

    fn stopped(context: *anyopaque) bool {
        const self: *TextStop = @ptrCast(@alignCast(context));
        return self.seen;
    }
};

fn sinkStopped(context: *anyopaque) bool {
    const sink: *api_response.ChatTokenSink = @ptrCast(@alignCast(context));
    return sink.stop_seen;
}

/// The generated text split as the SSE stream emits it: with thinking on,
/// everything before the first `</think>` is reasoning, kept raw, and the
/// rest content; with it off, all content.
fn split(text: []const u8, thinking: bool) api_response.AssistantOutput {
    if (!thinking) return .{ .content = text };
    const close = "</think>";
    const end = std.mem.indexOf(u8, text, close) orelse return .{ .content = "", .reasoning_content = text };
    return .{ .content = text[end + close.len ..], .reasoning_content = text[0..end] };
}

/// A prefilled sequence, ready to decode its first token.
pub const Sequence = struct {
    state: qwen4.State,
    last: u32,

    /// Admits a sequence of `ids` plus up to `max_new` generated tokens and
    /// prefills all of `ids` but the last, as generate_step does. Refuses
    /// before writing anything when the GPU cannot hold it or a route is not
    /// ported.
    pub fn start(model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, ids: []const u32, max_new: u32) !Sequence {
        if (ids.len == 0) return error.EmptyInput;
        if (ids[ids.len - 1] >= inventory.vocab) return error.InvalidToken;
        var state = try model.initState(device, std.math.cast(u32, ids.len + max_new) orelse return error.SequenceTooLong);
        errdefer state.deinit();
        try model.prefill(device, queue, &state, ids);
        return .{ .state = state, .last = ids[ids.len - 1] };
    }

    pub fn deinit(self: *Sequence) void {
        self.state.deinit();
    }

    /// Greedy tokens into `out` until an EOS (not kept), `out` is full, or a
    /// stop sequence ends the output's tokens or the sink's text. Returns how
    /// many it wrote.
    pub fn decode(self: *Sequence, model: *const qwen4.Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, out: []u32, stop_tokens: []const []const u32, sink: Sink) !usize {
        var n: usize = 0;
        var t = self.last;
        while (n < out.len) {
            t = try model.step(device, queue, pool, &self.state, t);
            if (std.mem.indexOfScalar(u32, &eos, t) != null) break;
            out[n] = t;
            n += 1;
            try sink.emit(sink.context, out[0..n]);
            if (sink.stopped(sink.context) or stop_sequences.generatedEndsWith(out[0..n], stop_tokens)) break;
        }
        return n;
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

    ctx.decode_lock.lockUncancelable(ctx.io);
    defer ctx.decode_lock.unlock(ctx.io);
    // Admission and prefill come first, so a refusal is a plain HTTP error.
    var seq = try Sequence.start(ctx.model, ctx.device, ctx.queue, ids, max_new);
    defer seq.deinit();

    if (!params.stream) {
        var text_stop: TextStop = .{ .gpa = gpa, .tok = ctx.tok, .stop = params.stop };
        defer text_stop.bytes.deinit(gpa);
        const n = try seq.decode(ctx.model, ctx.device, ctx.queue, &ctx.pool, gen, stop_tokens, .{ .context = &text_stop, .emit = TextStop.emit, .stopped = TextStop.stopped });
        const decoded = try ctx.tok.decode(gpa, gen[0..n]);
        defer gpa.free(decoded);
        const stopped = stop_sequences.apply(decoded, params.stop);
        const c: api_response.Completion = .{
            .text = stopped.text,
            .prompt_tokens = ids.len,
            .completion_tokens = n,
            .hit_max = n == max_new and !stopped.stopped and !stop_sequences.generatedEndsWith(gen[0..n], stop_tokens),
        };
        return api_response.respondChatJsonOutput(gpa, req, c, split(stopped.text, thinking));
    }

    var body_buf: [16 * 1024]u8 = undefined;
    var stream = try req.respondStreaming(&body_buf, .{ .respond_options = .{ .keep_alive = false, .extra_headers = &api_response.sse_ct } });
    var ended = false;
    defer if (!ended) stream.end() catch |e| log.warn("failed to end chat SSE stream: {}", .{e});
    var metadata = try api_response.initChatSseMetadata(gpa);
    defer metadata.deinit(gpa);
    try api_response.writeSseRole(gpa, &stream, metadata);
    try api_response.flushSse(&stream);
    var sink: api_response.ChatTokenSink = .{
        .gpa = gpa,
        .tok = ctx.tok,
        .stream = &stream,
        .metadata = metadata,
        .stop_sequences = params.stop,
        .expose_reasoning = thinking,
        .assistant_state = if (thinking) .reasoning else .visible,
        .literal_visible = true,
    };
    defer sink.deinit();
    const n = seq.decode(ctx.model, ctx.device, ctx.queue, &ctx.pool, gen, stop_tokens, .{ .context = &sink, .emit = api_response.ChatTokenSink.emitOpaque, .stopped = sinkStopped }) catch |e| {
        return finishWithError(&stream, &ended, e);
    };
    finish(gpa, ctx, &stream, metadata, &sink, gen[0..n], ids.len, max_new, params, thinking, stop_tokens) catch |e| {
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

fn finish(
    gpa: std.mem.Allocator,
    ctx: *Context,
    stream: *http.BodyWriter,
    metadata: api_response.ChatSseMetadata,
    sink: *api_response.ChatTokenSink,
    generated: []const u32,
    prompt_tokens: usize,
    max_new: u32,
    params: *const api_request.ChatParams,
    thinking: bool,
    stop_tokens: []const []const u32,
) !void {
    const decoded = try ctx.tok.decode(gpa, generated);
    defer gpa.free(decoded);
    const stopped = stop_sequences.apply(decoded, params.stop);
    const c: api_response.Completion = .{
        .text = stopped.text,
        .prompt_tokens = prompt_tokens,
        .completion_tokens = generated.len,
        .hit_max = generated.len == max_new and !stopped.stopped and !stop_sequences.generatedEndsWith(generated, stop_tokens),
    };
    const assistant = split(stopped.text, thinking);
    try sink.flushFinal();
    if (assistant.reasoning_content) |reasoning| if (sink.reasoning_emitted_len < reasoning.len) {
        try api_response.writeSseReasoning(gpa, stream, metadata, reasoning[sink.reasoning_emitted_len..]);
    };
    if (!sink.stop_seen and sink.emitted_len < assistant.content.len) {
        try api_response.writeSseContent(gpa, stream, metadata, assistant.content[sink.emitted_len..]);
    }
    try api_response.writeSseFinish(gpa, stream, metadata, api_response.finishReason(c));
    if (params.stream_include_usage) try api_response.writeSseUsage(gpa, stream, metadata, c);
    try api_response.writeSseDone(stream);
    try stream.end();
}
