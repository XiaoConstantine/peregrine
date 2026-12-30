//! Common server startup and live inspection. Keep a snapshot of settings,
//! never a reference to mutable model buffers or the text of a request.
const std = @import("std");
const Io = std.Io;
const net = Io.net;
const http = std.http;
const web = @import("web.zig");
const now = @import("../runtime/time.zig").monotonicNowNs;
const Status = @This();
const Counter = std.atomic.Value(u64);

pub const Settings = struct {
    webui: bool = true,
    dashboard: bool = false,
    model: []const u8,
    name: []const u8,
    max_total_tokens: usize,
    default_new_tokens: u32,
    max_new_tokens: u32,
    batch_limit: usize,
    max_active_connections: usize,
    lookup: []const u8,
    glimmer_decode: ?[]const u8 = null,
    glimmer_tiled: ?bool = null,
    glimmer_vision: ?bool = null,
    glimmer_speech: ?[]const u8 = null,
    glimmer_speech_engine: ?[]const u8 = null,
    glimmer_speech_languages: ?[]const []const u8 = null,
    glimmer_cache_retries: ?bool = null,
    glimmer_pack_decisions: ?bool = null,
    glimmer_combined_draft: ?bool = null,
    glimmer_batch_rows: ?usize = null,
    glimmer_share_prefix: ?bool = null,
    glimmer_kv_pool_tokens: ?usize = null,
    max_thinking_tokens: ?u32 = null,
    sample_thinking: bool = false,
    drop_reasoning_history: bool = false,
    tool_loop_threshold: u32 = 0,
    seed_per_prompt: bool = false,
    keep_warm_seconds: u32 = 0,
    warm_on_type: bool = false,
    draft: []const u8 = "off",
    dflash_streams: usize = 0,
    systemone: []const u8 = "off",
    systemone_max_tokens: ?usize = null,
    prefix_cache_tokens: usize,
    prefix_cache_disk_bytes: u64 = 0,
    metal_bytes_at_start: u64,
    metal_budget_bytes: u64,
};

settings: Settings,
started: u64,
chats: Counter = .init(0),
decisions: Counter = .init(0),
active: Counter = .init(0),
chat_input: Counter = .init(0),
chat_output: Counter = .init(0),
decision_input: Counter = .init(0),

/// Reserve before uploading weights. Io.net.listen(reuse_address=true)
/// also enables SO_REUSEPORT on Darwin, which can send successive requests
/// to different models. Reuse only closed connections, never a live port.
/// Do not listen until startup, including any prewarm, has succeeded.
pub fn reserve(host: []const u8, port: u16) !net.Server {
    const address = try net.IpAddress.parse(host, port);
    const fd = std.c.socket(Io.Threaded.posixAddressFamily(&address), std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketUnavailable;
    errdefer _ = std.c.close(fd);
    const one: c_int = 1;
    try std.posix.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.REUSEADDR, std.mem.asBytes(&one));
    var storage: Io.Threaded.PosixAddress = undefined;
    var len = Io.Threaded.addressToPosix(&address, &storage);
    switch (std.posix.errno(std.c.bind(fd, &storage.any, len))) {
        .SUCCESS => {},
        .ADDRINUSE => return error.AddressInUse,
        .ADDRNOTAVAIL => return error.AddressUnavailable,
        .ACCES => return error.AccessDenied,
        else => return error.BindFailed,
    }
    if (std.c.getsockname(fd, &storage.any, &len) != 0) return error.BindFailed;
    return .{ .socket = .{ .handle = fd, .address = Io.Threaded.addressFromPosix(&storage) }, .options = {} };
}

pub fn start(server: *net.Server, s: Settings) !Status {
    const address = server.socket.address;
    const loopback = switch (address) {
        .ip4 => |ip| ip.bytes[0] == 127,
        .ip6 => |ip| std.mem.eql(u8, &ip.bytes, &net.Ip6Address.loopback(0).bytes),
    };
    const url: net.IpAddress = switch (address) {
        .ip4 => |ip| if (std.mem.allEqual(u8, &ip.bytes, 0)) .{ .ip4 = .loopback(ip.port) } else address,
        .ip6 => |ip| if (std.mem.allEqual(u8, &ip.bytes, 0)) .{ .ip6 = .loopback(ip.port) } else address,
    };
    switch (std.posix.errno(std.c.listen(server.socket.handle, 128))) {
        .SUCCESS => {},
        .ADDRINUSE => return error.AddressInUse,
        else => return error.ListenFailed,
    }
    if (!loopback) std.debug.print("Warning: listening on {f} without authentication. Use --host 127.0.0.1 for local access only.\n", .{address});
    var ssd_buf: [48]u8 = undefined;
    const ssd = if (s.prefix_cache_disk_bytes == 0) "off" else try std.fmt.bufPrint(&ssd_buf, "{d} GiB", .{s.prefix_cache_disk_bytes >> 30});
    std.debug.print(
        \\
        \\Ready  {s}
        \\  Model     {s}
        \\  Context   {d} tokens   Output up to {d}   Batch up to {d}
        \\  Metal     {d:.2} GiB at startup   {s} lookup
        \\
    , .{ s.name, s.model, s.max_total_tokens, s.max_new_tokens, s.batch_limit, @as(f64, @floatFromInt(s.metal_bytes_at_start)) / (1 << 30), s.lookup });
    if (s.systemone_max_tokens) |limit| {
        if (limit == 0) {
            std.debug.print("  Decisions Off (no spare KV memory)\n", .{});
        } else std.debug.print("  Decisions /v1/systemone   Up to {d} tokens per question including state\n", .{limit});
    }
    if (s.glimmer_decode) |mode| std.debug.print("  Decode    {s}   Change with --glimmer-decode\n", .{mode});
    if (s.dflash_streams != 0) {
        std.debug.print("  Draft     {s}   Up to {d} stream{s}   Disable with --no-dflash\n", .{ s.draft, s.dflash_streams, if (s.dflash_streams == 1) "" else "s" });
    } else std.debug.print("  Draft     {s}\n", .{s.draft});
    if (s.max_thinking_tokens) |n| std.debug.print("  Thinking  Up to {d} tokens, subject to the output limit\n", .{n});
    if (s.glimmer_kv_pool_tokens) |tokens| std.debug.print("  KV pool   {d} global BF16 positions across {d} slots\n", .{ tokens, s.batch_limit });
    if (s.glimmer_share_prefix orelse false) std.debug.print("  Prefix    Copy matching prompt tiles between slots\n", .{});
    if (s.glimmer_pack_decisions orelse false) std.debug.print("  Decisions Pack compatible questions (experimental)\n", .{});
    if (s.glimmer_cache_retries orelse false) std.debug.print("  Retries   Reuse unsampled logits for identical prompts\n", .{});
    if (s.glimmer_speech) |locale| {
        if (std.mem.eql(u8, s.glimmer_speech_engine orelse "", "tinyasr")) {
            std.debug.print("  Speech    TinyASR (en, zh, automatic), /v1/audio/transcriptions, live dictation and Chat\n", .{});
        } else std.debug.print("  Speech    Apple SpeechAnalyzer ({s}), /v1/audio/transcriptions and Chat\n", .{locale});
    }
    if (s.glimmer_vision orelse false) std.debug.print("  Vision    Inline PNG and JPEG (up to 4 images per request)\n", .{});
    if (s.glimmer_tiled orelse false) std.debug.print("  Layout    Tiled 8-bit projections (experimental)\n", .{});
    if (s.glimmer_batch_rows) |n| std.debug.print("  Draft     Combined across active streams (up to {d} rows)\n", .{n});
    if (s.glimmer_decode != null) {
        std.debug.print("  Sampling  Model preset (temperature 1, top-k 64, top-p 0.95)\n", .{});
    } else if (s.sample_thinking) {
        std.debug.print("  Sampling  Model preset for thinking requests\n", .{});
    }
    if (s.drop_reasoning_history) std.debug.print("  History   Omit prior reasoning\n", .{});
    if (s.tool_loop_threshold != 0) std.debug.print("  Tool loop Keep two copies and sample after {d} identical tool turns\n", .{s.tool_loop_threshold});
    if (s.seed_per_prompt) std.debug.print("  Seeds     Repeatable per prompt when sampling\n", .{});
    std.debug.print("  Cache     {d} tokens   SSD {s}\n", .{ s.prefix_cache_tokens, ssd });
    if (s.keep_warm_seconds != 0 or s.warm_on_type) {
        std.debug.print("  Warm      {d}s after requests   Typing hints {s}\n", .{ s.keep_warm_seconds, if (s.warm_on_type) "on" else "off" });
    }
    if (s.webui) {
        std.debug.print("  Chat      http://{f}/chat\n", .{url});
        if (s.dashboard) std.debug.print("  Dashboard http://{f}/dashboard\n", .{url});
    }
    std.debug.print(
        \\  API       http://{f}/v1
        \\  Status    http://{f}/status
        \\
        \\Keep this terminal open. Press Ctrl+C to stop.
        \\
    , .{ url, url });
    return .{ .settings = s, .started = now() };
}

pub fn begin(self: *Status, decision: bool) void {
    const kind = if (decision) &self.decisions else &self.chats;
    _ = kind.fetchAdd(1, .monotonic);
    _ = self.active.fetchAdd(1, .monotonic);
}

pub fn end(self: *Status) void {
    _ = self.active.fetchSub(1, .monotonic);
}

/// Count usage once per finished generation, including prompt cache hits.
/// Updating here keeps counters off the per-token and GPU paths.
pub fn chatUsage(self: *Status, input: usize, output: usize) void {
    _ = self.chat_input.fetchAdd(input, .monotonic);
    _ = self.chat_output.fetchAdd(output, .monotonic);
}

pub fn decisionUsage(self: *Status, input: usize) void {
    _ = self.decision_input.fetchAdd(input, .monotonic);
}

fn json(self: *const Status, gpa: std.mem.Allocator) ![]u8 {
    return std.json.Stringify.valueAlloc(gpa, .{
        .service = "peregrine",
        .ready = true,
        .uptime_seconds = (now() -| self.started) / std.time.ns_per_s,
        .settings = self.settings,
        .requests = .{
            .in_flight = self.active.load(.monotonic),
            .chat = self.chats.load(.monotonic),
            .systemone = self.decisions.load(.monotonic),
        },
        .tokens = .{
            .chat_input = self.chat_input.load(.monotonic),
            .chat_output = self.chat_output.load(.monotonic),
            .systemone_input = self.decision_input.load(.monotonic),
        },
    }, .{});
}

fn metrics(self: *const Status, gpa: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(gpa,
        \\# TYPE peregrine_requests_total counter
        \\peregrine_requests_total{{route="chat"}} {d}
        \\peregrine_requests_total{{route="systemone"}} {d}
        \\# TYPE peregrine_requests_in_flight gauge
        \\peregrine_requests_in_flight {d}
        \\# TYPE peregrine_context_tokens gauge
        \\peregrine_context_tokens {d}
        \\# TYPE peregrine_batch_limit gauge
        \\peregrine_batch_limit {d}
        \\# TYPE peregrine_tokens_total counter
        \\peregrine_tokens_total{{route="chat",direction="input"}} {d}
        \\peregrine_tokens_total{{route="chat",direction="output"}} {d}
        \\peregrine_tokens_total{{route="systemone",direction="input"}} {d}
        \\
    , .{
        self.chats.load(.monotonic),       self.decisions.load(.monotonic),      self.active.load(.monotonic),
        self.settings.max_total_tokens,    self.settings.batch_limit,            self.chat_input.load(.monotonic),
        self.chat_output.load(.monotonic), self.decision_input.load(.monotonic),
    });
}

pub fn serveGet(self: *const Status, gpa: std.mem.Allocator, req: *http.Server.Request, path: []const u8) !bool {
    if (self.settings.webui and try web.serve(req, path, self.settings.dashboard)) return true;
    const is_metrics = std.mem.eql(u8, path, "/metrics");
    const ready = std.mem.eql(u8, path, "/ready");
    if (!ready and !is_metrics and !std.mem.eql(u8, path, "/status")) return false;
    const body = if (ready) "{\"ready\":true}" else if (is_metrics) try self.metrics(gpa) else try self.json(gpa);
    defer if (!ready) gpa.free(body);
    const headers = [_]http.Header{
        .{ .name = "content-type", .value = if (is_metrics) "text/plain; version=0.0.4; charset=utf-8" else "application/json" },
        .{ .name = "cache-control", .value = "no-store" },
    };
    // Each open connection consumes a serving slot. An idle browser polling
    // /status must not monopolize the only slot on a one-connection server.
    try req.respond(body, .{ .keep_alive = false, .extra_headers = &headers });
    return true;
}

test "inspection uses effective settings and counts only inference requests" {
    const gpa = std.testing.allocator;
    var status: Status = .{ .started = now(), .settings = .{
        .model = "test",
        .name = "Qwen4",
        .max_total_tokens = 8192,
        .default_new_tokens = 4096,
        .max_new_tokens = 4096,
        .max_thinking_tokens = 2048,
        .systemone = "plain",
        .systemone_max_tokens = 6144,
        .batch_limit = 3,
        .max_active_connections = 32,
        .lookup = "GPU",
        .prefix_cache_tokens = 2048,
        .metal_bytes_at_start = 120,
        .metal_budget_bytes = 512,
    } };
    status.begin(true);
    status.begin(false);
    status.decisionUsage(16);
    status.end();
    const result = try status.json(gpa);
    defer gpa.free(result);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, result, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expect(root.get("ready").?.bool);
    try std.testing.expectEqual(6144, root.get("settings").?.object.get("systemone_max_tokens").?.integer);
    try std.testing.expectEqual(4096, root.get("settings").?.object.get("default_new_tokens").?.integer);
    try std.testing.expectEqual(2048, root.get("settings").?.object.get("max_thinking_tokens").?.integer);
    try std.testing.expectEqual(2048, root.get("settings").?.object.get("prefix_cache_tokens").?.integer);
    try std.testing.expectEqual(3, root.get("settings").?.object.get("batch_limit").?.integer);
    try std.testing.expectEqual(1, root.get("requests").?.object.get("in_flight").?.integer);
    try std.testing.expectEqual(16, root.get("tokens").?.object.get("systemone_input").?.integer);
    status.chatUsage(8, 3);
    status.end();
    const text = try status.metrics(gpa);
    defer gpa.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "peregrine_requests_total{route=\"systemone\"} 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "peregrine_requests_in_flight 0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "peregrine_tokens_total{route=\"chat\",direction=\"output\"} 3\n") != null);
}

test "a reserved TCP port belongs to exactly one model, even during startup" {
    var first = try reserve("127.0.0.1", 0);
    defer first.deinit(std.testing.io);
    const port = first.socket.address.getPort();
    try std.testing.expect(port != 0);
    try std.testing.expectError(error.AddressInUse, reserve("127.0.0.1", port));
    try std.testing.expectEqual(0, std.c.listen(first.socket.handle, 1));
    try std.testing.expectError(error.AddressInUse, reserve("127.0.0.1", port));
}
