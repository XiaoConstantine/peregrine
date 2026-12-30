//! HTTP transport for one accepted TCP stream, shared by all model servers.
//! Zig 0.16's threaded stream I/O treats EAGAIN as a programming error,
//! including EAGAIN from SO_RCVTIMEO/SO_SNDTIMEO. Wait only on a blocked
//! operation. This also avoids setting options on a socket that a peer may
//! already have reset (EINVAL on Darwin).
const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const now = @import("../runtime/time.zig").monotonicNowNs;
const Connection = @This();

io: Io,
fd: posix.fd_t,
timeout_ms: i32,
reader: Io.Reader,
writer: Io.Writer,
failure: ?anyerror = null,
upgrade_deadline: ?u64 = null,

/// Only an upgraded session has a hard lifetime across all reads, pings
/// and writes. Slow trickles must not pin the single speech slot.
pub fn limitUpgrade(req: *std.http.Server.Request, deadline: u64) !void {
    const r = req.server.reader.in;
    if (r.vtable.stream != read) return error.UnsupportedStream;
    const self: *Connection = @alignCast(@fieldParentPtr("reader", r));
    self.upgrade_deadline = deadline;
    req.server.reader.state = .closing;
}

/// Takes ownership of the accepted stream. Timeouts apply to each blocked
/// socket operation, never to request processing or generation.
pub fn serve(io: Io, stream: Io.net.Stream, timeout: Io.Duration, ctx: anytype, comptime handle: anytype) !void {
    defer stream.close(io);
    const fd = stream.socket.handle;
    // Darwin can still block in sendmsg with MSG_DONTWAIT. This worker
    // owns the accepted socket until close, so set it nonblocking once.
    const flags = posix.system.fcntl(fd, posix.F.GETFL, @as(usize, 0));
    if (flags < 0) return posix.unexpectedErrno(posix.errno(flags));
    const nonblock: u32 = @bitCast(posix.O{ .NONBLOCK = true });
    const rc = posix.system.fcntl(fd, posix.F.SETFL, @as(u32, @intCast(flags)) | nonblock);
    if (rc < 0) return posix.unexpectedErrno(posix.errno(rc));

    var recv: [16 * 1024]u8 = undefined;
    var send: [16 * 1024]u8 = undefined;
    var conn: Connection = .{
        .io = io,
        .fd = fd,
        .timeout_ms = @intCast(timeout.toMilliseconds()),
        .reader = .{ .buffer = &recv, .seek = 0, .end = 0, .vtable = &.{ .stream = read } },
        .writer = .{ .buffer = &send, .vtable = &.{ .drain = drain } },
    };
    var srv = std.http.Server.init(&conn.reader, &conn.writer);
    while (true) {
        var req = srv.receiveHead() catch |err| {
            if (err == error.HttpConnectionClosing) return;
            const cause = conn.socketError(err);
            // receiveHead keeps all bytes until the whole head is parsed,
            // including a pipelined prefix read with the previous request.
            if (conn.reader.bufferedLen() == 0) switch (cause) {
                error.RequestReadTimeout, error.ConnectionResetByPeer, error.SocketUnconnected => return,
                else => {},
            };
            return cause;
        };
        const keep_alive = req.head.keep_alive;
        handle(&req, ctx, fd) catch |err| return conn.socketError(err);
        // HTTP can convert a failed body discard into Connection: close.
        if (conn.failure) |err| return err;
        if (!keep_alive or srv.reader.state == .closing) return;
    }
}

fn socketError(self: *const Connection, err: anyerror) anyerror {
    return switch (err) {
        error.ReadFailed, error.WriteFailed => self.failure orelse err,
        else => err,
    };
}

fn read(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
    const self: *Connection = @alignCast(@fieldParentPtr("reader", r));
    const dest = limit.slice(try w.writableSliceGreedy(1));
    if (dest.len == 0) return 0;
    const n = self.transfer(.read, dest) catch |err| {
        self.failure = err;
        return error.ReadFailed;
    };
    if (n == 0) return error.EndOfStream;
    w.advance(n);
    return n;
}

fn drain(w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
    const self: *Connection = @alignCast(@fieldParentPtr("writer", w));
    // Preserve scatter writes for headers and large bodies. A partial
    // drain is valid, including when the last slice is repeated.
    var vec: [8]posix.iovec_const = undefined;
    var count: usize = 0;
    if (w.end != 0) {
        vec[0] = .{ .base = w.buffer.ptr, .len = w.end };
        count = 1;
    }
    for (data, 0..) |bytes, i| {
        if (bytes.len == 0) continue;
        const copies = if (i + 1 == data.len) splat else 1;
        const end = count + @min(copies, vec.len - count);
        @memset(vec[count..end], .{ .base = bytes.ptr, .len = bytes.len });
        count = end;
        if (count == vec.len) break;
    }
    if (count == 0) return 0;
    const msg: posix.msghdr_const = .{
        .name = null,
        .namelen = 0,
        .iov = &vec,
        .iovlen = @intCast(count),
        .control = null,
        .controllen = 0,
        .flags = 0,
    };
    const n = self.transfer(.write, &msg) catch |err| {
        self.failure = err;
        return error.WriteFailed;
    };
    return w.consume(n);
}

fn transfer(self: *const Connection, comptime op: enum { read, write }, buf: anytype) !usize {
    const timeout = if (op == .read) error.RequestReadTimeout else error.ResponseWriteTimeout;
    const events = if (op == .read) posix.POLL.IN else posix.POLL.OUT;
    var wait_start: ?Io.Timestamp = null;
    while (true) {
        const session_left = if (self.upgrade_deadline) |deadline|
            @as(i64, @intCast((deadline -| now()) / std.time.ns_per_ms))
        else
            std.math.maxInt(i64);
        if (session_left <= 0) return timeout;
        const rc = if (op == .read)
            std.c.recv(self.fd, buf.ptr, buf.len, 0)
        else
            std.c.sendmsg(self.fd, buf, posix.MSG.NOSIGNAL);
        switch (posix.errno(rc)) {
            .SUCCESS => return if (op == .write and rc == 0) error.SocketUnconnected else @intCast(rc),
            .INTR => continue,
            .AGAIN => {
                // Readiness alone is not progress. A spurious wakeup must
                // not restart the timeout or let a stalled peer hold a slot.
                if (wait_start == null) wait_start = .now(self.io, .awake);
                const left = @min(session_left, self.timeout_ms - wait_start.?.untilNow(self.io, .awake).toMilliseconds());
                if (left <= 0) return timeout;
                var fds = [_]posix.pollfd{.{ .fd = self.fd, .events = events, .revents = 0 }};
                if (try posix.poll(&fds, @intCast(left)) == 0) return timeout;
                // Retry on hangup, too. A read half-close can leave data
                // queued and the client still waiting for our response.
            },
            .TIMEDOUT => return timeout,
            .CONNRESET, .CONNABORTED => return error.ConnectionResetByPeer,
            .NOTCONN, .PIPE => return error.SocketUnconnected,
            .NOBUFS, .NOMEM => return error.SystemResources,
            .NETDOWN => return error.NetworkDown,
            else => |err| return posix.unexpectedErrno(err),
        }
    }
}

const testing = std.testing;
const Test = struct {
    const get = "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const short_ms = 50;
    requests: usize = 0,

    fn pair(request: []const u8) !struct { Io.net.Stream, Io.net.Stream } {
        const address: Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        var listener = try address.listen(testing.io, .{});
        defer listener.deinit(testing.io);
        const client = try listener.socket.address.connect(testing.io, .{ .mode = .stream });
        errdefer client.close(testing.io);
        const server = try listener.accept(testing.io);
        errdefer server.close(testing.io);
        var writer = client.writer(testing.io, &.{});
        try writer.interface.writeAll(request);
        return .{ client, server };
    }

    fn handle(req: *std.http.Server.Request, self: *Test, _: posix.fd_t) !void {
        self.requests += 1;
        if (std.mem.eql(u8, req.head.target, "/discard")) return req.respond("", .{});
        if (req.head.method == .POST) {
            var buf: [128]u8 = undefined;
            const reader = try req.readerExpectContinue(&buf);
            const body = try reader.allocRemaining(testing.allocator, .limited(1024));
            defer testing.allocator.free(body);
            return req.respond(body, .{});
        }
        if (std.mem.eql(u8, req.head.target, "/fail")) return error.Unexpected;
        if (std.mem.eql(u8, req.head.target, "/large")) {
            var buf: [128]u8 = undefined;
            var stream = try req.respondStreaming(&buf, .{});
            const chunk = [_]u8{'a'} ** 16384;
            for (0..1024) |_| try stream.writer.writeAll(&chunk);
            return stream.end();
        }
        try req.respond("ok", .{});
    }

    fn serveOne(self: *Test, server: Io.net.Stream) !void {
        try serve(testing.io, server, .fromMilliseconds(short_ms), self, handle);
    }
};

test "HTTP idle keep-alive expires quietly after a complete request" {
    const client, const server = try Test.pair(Test.get);
    defer client.close(testing.io);
    var ctx: Test = .{};
    const start = Io.Timestamp.now(testing.io, .awake);
    try ctx.serveOne(server);
    try testing.expect(start.durationTo(.now(testing.io, .awake)).toMilliseconds() >= Test.short_ms / 2);
    try testing.expectEqual(1, ctx.requests);
    var reader = client.reader(testing.io, &.{});
    const reply = try reader.interface.allocRemaining(testing.allocator, .limited(4096));
    defer testing.allocator.free(reply);
    try testing.expect(std.mem.endsWith(u8, reply, "\r\n\r\nok"));
}

test "HTTP immediate reset and clean close need no request or warning" {
    for ([_]bool{ true, false }) |reset| {
        const client, const server = try Test.pair("");
        if (reset) {
            const linger: std.c.linger = .{ .onoff = 1, .linger = 0 };
            try posix.setsockopt(client.socket.handle, posix.SOL.SOCKET, posix.SO.LINGER, std.mem.asBytes(&linger));
        }
        client.close(testing.io);
        // Reproduce the reset before the worker even sets up the socket.
        var fds = [_]posix.pollfd{.{ .fd = server.socket.handle, .events = posix.POLL.IN, .revents = 0 }};
        try testing.expectEqual(1, try posix.poll(&fds, 1000));
        var ctx: Test = .{};
        try ctx.serveOne(server);
        try testing.expectEqual(0, ctx.requests);
    }
}

test "HTTP timeout after a partial head, pipelined head or body is a request failure" {
    for ([_][]const u8{
        "GET / HTTP/",
        Test.get ++ "GET /next HTTP/",
        "POST / HTTP/1.1\r\nContent-Length: 20\r\n\r\nshort",
        "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab",
        "POST /discard HTTP/1.1\r\nContent-Length: 20\r\n\r\nshort",
    }, 0..) |request, i| {
        const client, const server = try Test.pair(request);
        defer client.close(testing.io);
        var ctx: Test = .{};
        try testing.expectError(error.RequestReadTimeout, ctx.serveOne(server));
        try testing.expectEqual(@as(usize, @intFromBool(i != 0)), ctx.requests);
    }
}

test "HTTP timeout writing to a stalled client is a response failure" {
    const client, const server = try Test.pair("GET /large HTTP/1.1\r\n\r\n");
    defer client.close(testing.io);
    const size: c_int = 4096;
    try posix.setsockopt(server.socket.handle, posix.SOL.SOCKET, posix.SO.SNDBUF, std.mem.asBytes(&size));
    try posix.setsockopt(client.socket.handle, posix.SOL.SOCKET, posix.SO.RCVBUF, std.mem.asBytes(&size));
    var ctx: Test = .{};
    try testing.expectError(error.ResponseWriteTimeout, ctx.serveOne(server));
    try testing.expectEqual(1, ctx.requests);
}

test "HTTP preserves pipelined requests on a half-closed socket" {
    const client, const server = try Test.pair("POST / HTTP/1.1\r\nContent-Length: 4\r\n\r\nbody" ++ Test.get);
    defer client.close(testing.io);
    try client.shutdown(testing.io, .send);
    var ctx: Test = .{};
    try ctx.serveOne(server);
    try testing.expectEqual(2, ctx.requests);
    var reader = client.reader(testing.io, &.{});
    const reply = try reader.interface.allocRemaining(testing.allocator, .limited(4096));
    defer testing.allocator.free(reply);
    try testing.expect(std.mem.indexOf(u8, reply, "\r\n\r\nbodyHTTP/1.1 200") != null);
    try testing.expect(std.mem.endsWith(u8, reply, "\r\n\r\nok"));
}

test "HTTP unexpected handler errors propagate to the connection logger" {
    const client, const server = try Test.pair("GET /fail HTTP/1.1\r\n\r\n");
    defer client.close(testing.io);
    var ctx: Test = .{};
    try testing.expectError(error.Unexpected, ctx.serveOne(server));
}
