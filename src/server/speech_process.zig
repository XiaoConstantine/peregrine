//! Bound both directions of the pipe to an isolated CPU helper:
//! a worker can hang before reading input, during recognition or after EOF.
const std = @import("std");
const now = @import("../runtime/time.zig").monotonicNowNs;
const Io = std.Io;
const posix = std.posix;
const Self = @This();
const S = []const u8;

io: Io,
child: std.process.Child,
client: ?posix.fd_t,
deadline: u64,
limit: u64 = 512 << 20,
last_check: u64 = 0,

// Darwin sys/resource.h rusage_info_v0. Physical footprint includes
// compressed pages. Only inspect the child we spawned and have not reaped.
const Usage = extern struct {
    uuid: [16]u8,
    times_and_pages: [7]u64,
    footprint: u64,
    start_and_exit: [2]u64,
};
extern "c" fn proc_pid_rusage(pid: posix.pid_t, version: c_int, result: *Usage) c_int;
extern "c" fn waitid(idtype: c_uint, id: c_uint, info: *std.c.siginfo_t, flags: c_int) c_int;

pub fn start(io: Io, argv: []const S, client: ?posix.fd_t) !Self {
    // No API credentials or inherited TinyASR kernel / decoder overrides.
    // Both helpers use absolute paths and need only their pipes and argv.
    const environment = std.process.Environ.Map.init(std.heap.page_allocator);
    var child = std.process.spawn(io, .{
        .argv = argv,
        .environ_map = &environment,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .ignore,
    }) catch return error.SpeechUnavailable;
    errdefer child.kill(io);
    const f = std.c.F;
    for ([_]posix.fd_t{ child.stdin.?.handle, child.stdout.?.handle }) |fd| {
        const flags = std.c.fcntl(fd, f.GETFL, @as(usize, 0));
        const nonblock: u32 = @bitCast(posix.O{ .NONBLOCK = true });
        if (flags < 0 or std.c.fcntl(fd, f.SETFL, @as(u32, @intCast(flags)) | nonblock) < 0)
            return error.SpeechRecognitionFailed;
    }
    if (std.c.fcntl(child.stdin.?.handle, f.SETNOSIGPIPE, @as(c_int, 1)) < 0)
        return error.SpeechRecognitionFailed;
    return .{ .io = io, .child = child, .client = client, .deadline = now() + 90 * std.time.ns_per_s };
}

pub fn deinit(self: *Self) void {
    // If the worker failed to exit on its own, even a stopped process or
    // one ignoring SIGTERM must not keep the only speech slot forever.
    if (self.child.id) |pid| _ = std.c.kill(pid, .KILL);
    self.child.kill(self.io);
}

// Only an idle TinyASR worker with a completely drained reply can be
// reused. HUP/EOF or unexpected bytes require a fresh process. Never retry a
// request after sending any of it to a failed worker.
pub fn resumeRequest(self: *Self, client: ?posix.fd_t) bool {
    var fds = [_]posix.pollfd{.{ .fd = self.child.stdout.?.handle, .events = posix.POLL.IN, .revents = 0 }};
    if ((posix.poll(&fds, 0) catch return false) != 0) return false;
    self.client = client;
    self.last_check = 0;
    self.deadline = now() + 90 * std.time.ns_per_s;
    return true;
}

pub fn park(self: *Self) !void {
    self.last_check = 0;
    try self.check();
    self.client = null;
}

fn check(self: *Self) !void {
    const time = now();
    if (time >= self.deadline) return error.SpeechRecognitionFailed;
    if (time -| self.last_check < 20 * std.time.ns_per_ms) return;
    self.last_check = time;
    if (self.client) |client| {
        // Match Glimmer generation. Read EOF may mean a valid client
        // half-closed its request but is still waiting for the response.
        var fds = [_]posix.pollfd{.{ .fd = client, .events = posix.POLL.OUT, .revents = 0 }};
        _ = try posix.poll(&fds, 0);
        if (fds[0].revents & (posix.POLL.ERR | posix.POLL.HUP | posix.POLL.NVAL) != 0)
            return error.ConnectionResetByPeer;
    }
    var usage: Usage = undefined;
    // An already exited helper may no longer have a task to inspect.
    const rc = proc_pid_rusage(self.child.id.?, 0, &usage);
    if (rc == 0) {
        if (usage.footprint > self.limit) return error.SpeechRecognitionFailed;
    } else if (posix.errno(rc) != .SRCH) return error.SpeechRecognitionFailed;
}

fn transfer(self: *Self, comptime writing: bool, data: if (writing) S else []u8) !usize {
    const fd = if (writing) self.child.stdin.?.handle else self.child.stdout.?.handle;
    while (true) {
        try self.check();
        const count = if (writing) std.c.write(fd, data.ptr, data.len) else std.c.read(fd, data.ptr, data.len);
        switch (posix.errno(count)) {
            .SUCCESS => return @intCast(count),
            .INTR => continue,
            .AGAIN => {
                var fds = [_]posix.pollfd{.{ .fd = fd, .events = if (writing) posix.POLL.OUT else posix.POLL.IN, .revents = 0 }};
                _ = try posix.poll(&fds, 25);
            },
            else => return error.SpeechRecognitionFailed,
        }
    }
}

pub fn send(self: *Self, data: S) !void {
    var rest = data;
    while (rest.len != 0) {
        const count = try self.transfer(true, rest);
        if (count == 0) return error.SpeechRecognitionFailed;
        rest = rest[count..];
    }
}

pub fn closeInput(self: *Self) void {
    self.child.stdin.?.close(self.io);
    self.child.stdin = null;
}

pub fn readExact(self: *Self, data: []u8) !void {
    var rest = data;
    while (rest.len != 0) {
        const count = try self.transfer(false, rest);
        if (count == 0) {
            try self.finish();
            return error.SpeechRecognitionFailed;
        }
        rest = rest[count..];
    }
}

pub fn finish(self: *Self) !void {
    // P_PID, WEXITED | WNOWAIT | WNOHANG, then let Zig clean up the pipes.
    while (true) {
        try self.check();
        var info: std.c.siginfo_t = undefined;
        info.pid = 0;
        switch (posix.errno(waitid(1, @intCast(self.child.id.?), &info, 4 | 32 | 1))) {
            .SUCCESS => if (info.pid != 0) break,
            .INTR => continue,
            else => return error.SpeechRecognitionFailed,
        }
        _ = try posix.poll(&.{}, 1);
    }
    try checkTerm(self.child.wait(self.io) catch return error.SpeechRecognitionFailed);
}

pub fn checkTerm(term: std.process.Child.Term) !void {
    if (term != .exited) return error.SpeechRecognitionFailed;
    switch (term.exited) {
        0 => {},
        64 => return error.SpeechUnavailable,
        65 => return error.InvalidAudio,
        66 => return error.AudioTooLarge,
        67 => return error.NoSpeech,
        else => return error.SpeechRecognitionFailed,
    }
}

pub fn run(a: std.mem.Allocator, io: Io, client: ?posix.fd_t, argv: []const S, bytes: S, limit: usize) ![]u8 {
    var process = try start(io, argv, client);
    defer process.deinit();
    try process.send(bytes);
    process.closeInput();
    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(a);
    var buffer: [16384]u8 = undefined;
    while (true) {
        const n = try process.transfer(false, &buffer);
        if (n == 0) break;
        if (n > limit - output.items.len) return error.SpeechRecognitionFailed;
        try output.appendSlice(a, buffer[0..n]);
    }
    try process.finish();
    if (bytes.len > 0 and output.items.len == 0) return error.NoSpeech;
    return output.toOwnedSlice(a);
}

test "hung helpers cannot hold the speech slot even after closing stdout" {
    const t = std.testing;
    for ([_]S{ "exec sleep 10", "exec 1>&-; exec sleep 10" }) |command| {
        var process = try start(t.io, &.{ "/bin/sh", "-c", command }, null);
        defer process.deinit();
        process.deadline = now() + 60 * std.time.ns_per_ms;
        var data: [16]u8 = undefined;
        try t.expectError(error.SpeechRecognitionFailed, process.readExact(&data));
    }
}

test "the parent stops a helper exceeding its physical footprint" {
    const t = std.testing;
    var process = try start(t.io, &.{ "/bin/sleep", "1" }, null);
    defer process.deinit();
    process.limit = 1;
    var data: [16]u8 = undefined;
    try t.expectError(error.SpeechRecognitionFailed, process.readExact(&data));
    try t.expect(process.child.id != null);
}

test "the child does not inherit the parent environment" {
    const t = std.testing;
    const output = try run(t.allocator, t.io, null, &.{"/usr/bin/env"}, "", 0);
    defer t.allocator.free(output);
    try t.expectEqual(0, output.len);
}
