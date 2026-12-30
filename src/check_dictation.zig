//! Local test fixture for scripts/check-tinyasr. Use the real speech and
//! prompt paths, returning only a digest of the prompt instead of generating.
const std = @import("std");
const Speech = @import("server/glimmer_speech.zig");
const request = @import("api/request.zig");
const errors = @import("server/errors.zig");
const glimmer = @import("glimmer_chat.zig");
const connection = @import("server/connection.zig");
const caps = errors.TokenCaps{ .max_total = 4096, .max_new_cap = 128, .default_new = 128 };
const gpa = std.heap.smp_allocator;

fn handle(req: *std.http.Server.Request, speech: *Speech, fd: std.posix.fd_t) !void {
    var it = std.mem.splitScalar(u8, req.head.target, '?');
    const path = it.first();
    if (Speech.handles(path)) return Speech.serve(gpa, req, caps, speech, fd);
    if (req.head.method != .POST or !std.mem.eql(u8, path, "/v1/chat/completions"))
        return errors.respondNotFound(gpa, req);
    var buf: [16384]u8 = undefined;
    const rd = try req.readerExpectContinue(&buf);
    const body = try rd.allocRemaining(gpa, .limited(12 << 20));
    defer gpa.free(body);
    const template: glimmer.Template = .{ .arena = undefined, .tools_intro = "", .tools_examples = "", .recipients = "", .tool_recipient = "", .user_recipient = "" };
    var backend = speech.backend();
    backend.client = fd;
    const params = request.parseGenerationWithDefaults(gpa, body, 128, 128, .glimmer, .chat, .{
        .glimmer = &template,
        .date = "2026-12-30",
        .speech = backend,
    }) catch |err| return errors.respondRequestError(gpa, req, caps, .chat, err);
    defer params.deinit(gpa);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(params.prompt, &digest, .{});
    const headers = params.speech_report.headers();
    try req.respond(&std.fmt.bytesToHex(digest, .lower), .{ .extra_headers = if (params.speech_report.len > 0) &headers else &.{} });
}

fn connectionThread(stream: std.Io.net.Stream, speech: *Speech, slots: *std.Io.Semaphore) void {
    defer slots.post(speech.io);
    connection.serve(speech.io, stream, .fromSeconds(10), speech, handle) catch |err| errors.logConnectionError(err);
}

pub fn main(init: std.process.Init) !void {
    var speech = try Speech.start(gpa, init.io, .tinyasr, "auto");
    defer speech.deinit(gpa);
    var slots: std.Io.Semaphore = .{ .permits = 4 };
    var server = try std.Io.net.IpAddress.listen(&.{ .ip4 = .loopback(0) }, init.io, .{});
    defer server.deinit(init.io);
    const port = server.socket.address.getPort();
    if (port == 8080) return error.UnexpectedPort;
    var buf: [24]u8 = undefined;
    try std.Io.File.stdout().writeStreamingAll(init.io, try std.fmt.bufPrint(&buf, "{d}\n", .{port}));
    while (true) {
        const stream = try server.accept(init.io);
        slots.waitUncancelable(init.io);
        const thread = try std.Thread.spawn(.{}, connectionThread, .{ stream, &speech, &slots });
        thread.detach();
    }
}
