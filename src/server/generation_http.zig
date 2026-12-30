//! HTTP transport shared by the Qwen4 and Glimmer generation engines.
//! The context supplies the template, model-specific defaults and decode path.
const std = @import("std");
const net = std.Io.net;
const http = std.http;
const api_error = @import("../api/error.zig");
const api_request = @import("../api/request.zig");
const api_response = @import("../api/response.zig");
const dashboard = @import("dashboard.zig");
const connection = @import("connection.zig");
const errors = @import("errors.zig");
const metrics_mod = @import("metrics.zig");
const log = std.log.scoped(.peregrine_serve);

const health_headers = api_error.cors_headers ++ [_]http.Header{
    .{ .name = "content-type", .value = "text/plain; charset=utf-8" },
    .{ .name = "vary", .value = "Accept" },
};

pub fn serve(listener: *net.Server, ctx: anytype) !void {
    const io = ctx.io;
    while (true) {
        const stream = listener.accept(io) catch |e| {
            log.warn("accept failed: {}", .{e});
            continue;
        };
        ctx.connection_slots.waitUncancelable(io);
        const thread = std.Thread.spawn(.{}, connectionWorker, .{ stream, ctx }) catch |e| {
            log.warn("spawn connection worker failed: {}", .{e});
            ctx.connection_slots.post(io);
            var s = stream;
            s.close(io);
            continue;
        };
        thread.detach();
    }
}

fn connectionWorker(stream: net.Stream, ctx: anytype) void {
    defer ctx.connection_slots.post(ctx.io);
    connection.serve(ctx.io, stream, .fromSeconds(ctx.options.socket_timeout_seconds), ctx, serveRequest) catch |e| errors.logConnectionError(e);
}

// Only the built-in chat page needs this. Require a bodyless same-origin
// fetch and keep it separate from the API's preflights and accounting.
fn typingHint(req: *http.Server.Request, ctx: anytype) !void {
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
    ctx.typingHint();
    return req.respond("", .{ .status = .no_content, .transfer_encoding = .none, .keep_alive = false });
}

fn serveRequest(req: *http.Server.Request, ctx: anytype, socket: std.posix.fd_t) !void {
    const Ctx = @TypeOf(ctx.*);
    const gpa = ctx.gpa;
    const t = req.head.target;
    const path = t[0 .. std.mem.indexOfScalar(u8, t, '?') orelse t.len];
    if (std.mem.eql(u8, path, "/chat/warm")) return typingHint(req, ctx);
    if (req.head.method == .OPTIONS) return api_error.respondOptions(req);
    const model_prefix = "/v1/models/";
    const endpoint = api_request.Endpoint.fromPath(path);
    const warmup = @hasDecl(Ctx, "serveWarmup") and std.mem.eql(u8, path, "/v1/prefix/warmup");
    if (Ctx.template == .glimmer and @import("glimmer_speech.zig").handles(path))
        return @import("glimmer_speech.zig").serve(gpa, req, ctx.caps(), ctx.speech, socket);
    if (req.head.method == .GET) {
        if (warmup) return errors.respondMethodNotAllowed(gpa, req);
        if (try ctx.status.serveGet(gpa, req, path)) return;
        if (try dashboard.serveGet(req, path, gpa, ctx)) return;
        if (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/health")) {
            const health_get = "peregrine ok (" ++ (if (Ctx.template == .glimmer) "muse-glimmer-1.5-30b" else "qwen4-35b-a3b") ++ ") - GET /health, /v1/models, /v1/models/{id}, /v1/metrics, /v1/metrics/history";
            const health_post = "; POST /v1/chat/completions, /v1/responses, /v1/responses/input_tokens, /v1/messages, /v1/messages/count_tokens" ++ (if (@hasDecl(Ctx, "serveDecision")) ", /v1/systemone\n" else "\n");
            const health = if (ctx.status.settings.dashboard) health_get ++ ", /dashboard" ++ health_post else health_get ++ health_post;
            var buf: [512]u8 = undefined;
            const reply = try std.fmt.bufPrint(&buf, "{s}{s}{s}{s}", .{
                health,
                if (Ctx.template == .glimmer and ctx.speech != null) "POST /v1/audio/transcriptions\n" else "",
                if (Ctx.template == .glimmer and ctx.speech != null and ctx.speech.?.engine == .tinyasr) "WebSocket /v1/audio/transcriptions/stream\n" else "",
                if (Ctx.template == .glimmer and ctx.options.vision) "POST /v1/prefix/warmup\n" else "",
            });
            return req.respond(reply, .{ .keep_alive = true, .extra_headers = &health_headers });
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
    const decision = @hasDecl(Ctx, "serveDecision") and std.mem.eql(u8, path, "/v1/systemone");
    if (!decision and !warmup and endpoint == null) {
        if (errors.isKnownUnsupportedOpenAIPath(path)) return errors.respondUnsupportedOpenAIEndpoint(gpa, req);
        if (std.mem.startsWith(u8, path, model_prefix)) return errors.respondMethodNotAllowed(gpa, req);
        return errors.respondNotFound(gpa, req);
    }
    if (req.head.method != .POST) return errors.respondMethodNotAllowed(gpa, req);
    // A full 1M-token chat routinely exceeds 1 MiB of UTF-8 and JSON.
    const ep = endpoint orelse .chat;
    const inline_limit: usize = if (Ctx.template == .glimmer and !decision)
        @as(usize, if (ctx.options.vision) @import("../model/glimmer/image.zig").body_limit else 0) +
            @as(usize, if (ctx.speech != null and ep == .chat) 12 << 20 else 0)
    else
        0;
    const max_body = @max(1 << 20, 16 * ctx.options.max_total_tokens, inline_limit);
    if (req.head.content_length) |cl| if (cl > max_body) return errors.respondRequestBodyTooLarge(gpa, req, ep);
    var body_buf: [64 * 1024]u8 = undefined;
    const reader = try req.readerExpectContinue(&body_buf);
    const body = reader.allocRemaining(gpa, .limited(max_body)) catch |e| switch (e) {
        error.StreamTooLong => return errors.respondRequestBodyTooLarge(gpa, req, ep),
        else => return e,
    };
    defer gpa.free(body);
    if (comptime @hasDecl(Ctx, "serveWarmup")) {
        if (warmup) return ctx.serveWarmup(req, body, socket);
    }
    var defaults = ctx.generationDefaults();
    if (defaults.speech) |*speech| speech.client = socket;
    if (ep.countOnly()) {
        const params = api_request.parseGenerationWithDefaults(gpa, body, ctx.options.default_new_tokens, ctx.options.max_new_tokens, Ctx.template, ep, defaults) catch |e|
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
    if (comptime @hasDecl(Ctx, "serveDecision")) {
        if (decision) return ctx.serveDecision(req, body, socket, &metric);
    }
    const params = api_request.parseGenerationWithDefaults(gpa, body, ctx.options.default_new_tokens, ctx.options.max_new_tokens, Ctx.template, ep, defaults) catch |e| {
        if (e == error.ConnectionResetByPeer) {
            metric.record.error_kind = .client_disconnect;
            return e;
        }
        metric.record.error_kind = .validation;
        return errors.respondRequestError(gpa, req, ctx.caps(), ep, e);
    };
    defer params.deinit(gpa);
    metric.record.stream = params.stream;
    Ctx.serveChat(req, ctx, &params, socket, &metric) catch |e| {
        metric.record.error_kind = metrics_mod.errorKind(e);
        if (e == error.WriteFailed or e == error.ConnectionResetByPeer) return e;
        return errors.respondGenError(gpa, req, ctx.caps(), ep, e);
    };
}
