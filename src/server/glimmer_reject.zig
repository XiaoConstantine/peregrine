//! Private, opt-in evidence for invalid_model_output. This store never sees
//! the request, prompt IDs, tool schemas, or unaccepted draft proposals.
const std = @import("std");
const Io = std.Io;
const S = []const u8;
const Store = @This();
const options = std.json.Stringify.Options{ .emit_nonportable_numbers_as_strings = true };
const file_limit = 64;
const byte_limit = 64 << 20;

io: Io,
dir: Io.Dir,
mutex: Io.Mutex = .init,
warned: bool = false,

pub fn open(io: Io, base: Io.Dir, path: S) !Store {
    return .{ .io = io, .dir = try openPrivate(io, base, path) };
}

pub fn openPrivate(io: Io, base: Io.Dir, path: S) !Io.Dir {
    var dir = try walk(io, base, path, true);
    errdefer dir.close(io);
    try checkPrivate(dir);
    // Only one server can spend this directory's budget at a time.
    if (std.c.flock(dir.handle, std.c.LOCK.EX | std.c.LOCK.NB) != 0) return error.DirectoryLockUnavailable;
    return dir;
}

/// Open each component relative to the previous descriptor. NOFOLLOW on
/// the entire path would still follow symlinks in ancestor directories.
pub fn walk(io: Io, base: Io.Dir, path: S, create: bool) !Io.Dir {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.BadPath;
    const opts = Io.Dir.OpenOptions{ .iterate = true, .follow_symlinks = false };
    var dir = try base.openDir(io, if (std.fs.path.isAbsolute(path)) "/" else ".", opts);
    errdefer dir.close(io);
    var components = std.mem.tokenizeScalar(u8, path, '/');
    while (components.next()) |part| {
        const next = dir.openDir(io, part, opts) catch |err| switch (err) {
            error.FileNotFound => blk: {
                if (!create) return err;
                dir.createDir(io, part, .fromMode(0o700)) catch |e| if (e != error.PathAlreadyExists) return e;
                break :blk try dir.openDir(io, part, opts);
            },
            else => return err,
        };
        dir.close(io);
        dir = next;
    }
    return dir;
}

pub fn checkPrivate(dir: Io.Dir) !void {
    var st: std.c.Stat = undefined;
    if (std.c.fstat(dir.handle, &st) != 0 or st.uid != std.c.geteuid() or st.mode & 0o7777 != 0o700)
        return error.NeedPrivateDirectory;
}

pub fn start(io: Io, path: ?S) ?Store {
    const name = path orelse return null;
    const store = open(io, .cwd(), name) catch |err| {
        std.log.warn("Glimmer rejected-reply capture disabled for {s} ({s}). Use a private 0700 directory without symlinks.", .{ name, @errorName(err) });
        return null;
    };
    std.debug.print("Glimmer rejected-reply capture on at {s} (private, includes reasoning, 64 files / 64 MiB).\n", .{name});
    return store;
}

pub fn close(self: *Store) void {
    self.dir.close(self.io);
}

/// Count existing entries as well, including interrupted writes. Never
/// rotate or remove files the operator may still need.
fn available(self: *Store) !u64 {
    try checkPrivate(self.dir);
    var left: u64 = byte_limit;
    var count: usize = 0;
    var it = self.dir.iterate();
    while (try it.next(self.io)) |entry| {
        count += 1;
        if (count >= file_limit) return error.DirectoryFull;
        const st = try self.dir.statFile(self.io, entry.name, .{ .follow_symlinks = false });
        if (st.kind != .file) return error.UnexpectedDirectoryEntry;
        if (st.size >= left) return error.DirectoryFull;
        left -= st.size;
    }
    return left;
}

pub const Entry = struct {
    version: u8 = 1,
    error_code: S = "invalid_model_output",
    error_name: S,
    request_id: u64,
    started_unix_ms: i64,
    rejected_unix_ms: i64,
    model: S,
    model_revision: ?S,
    decode: S,
    dflash: bool,
    endpoint: S,
    stream: bool,
    sampling: @import("../model/qwen4/sampling.zig").Options,
    batch_size: usize,
    peak_batch_size: usize,
    verify_rows: usize,
    forced: bool,
    parser_state: S,
    parser_state_after: S,
    rejected_token_index: ?usize,
    token_ids: []const u32,
    output_base64: RawOutput,
};

// Token boundaries need not be UTF-8 or even Base64 block boundaries.
// Process fixed-size multiples of three bytes, with padding only at EOF.
const RawOutput = struct {
    ids: []const u32,
    pieces: []const S,

    pub fn jsonStringify(self: RawOutput, j: *std.json.Stringify) !void {
        try j.beginWriteRaw();
        try j.writer.writeByte('"');
        var raw: [3072]u8 = undefined;
        var encoded: [4096]u8 = undefined;
        var used: usize = 0;
        for (self.ids) |id| {
            if (id >= self.pieces.len) return error.WriteFailed;
            var rest = self.pieces[id];
            while (rest.len != 0) {
                const n = @min(raw.len - used, rest.len);
                @memcpy(raw[used..][0..n], rest[0..n]);
                used += n;
                rest = rest[n..];
                if (used == raw.len) {
                    try j.writer.writeAll(std.base64.standard.Encoder.encode(&encoded, &raw));
                    used = 0;
                }
            }
        }
        try j.writer.writeAll(std.base64.standard.Encoder.encode(&encoded, raw[0..used]));
        try j.writer.writeByte('"');
        j.endWriteRaw();
    }
};

/// Called on the connection worker, after releasing its GPU slot. No
/// evidence failure may replace the original generation error.
pub fn record(self: *Store, entry: Entry) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    self.write(entry) catch |err| {
        if (!self.warned and !@import("builtin").is_test)
            std.log.warn("Skipped Glimmer rejected-reply capture ({s}). Serving continues.", .{@errorName(err)});
        self.warned = true;
    };
}

fn write(self: *Store, entry: Entry) !void {
    const left = try self.available();
    // Size the complete file before writing anything. The sizing pass
    // counts bytes without allocating another copy of a long reply.
    var buf: [8192]u8 = undefined;
    var counter = Io.Writer.Discarding.init(&buf);
    try std.json.Stringify.value(entry, options, &counter.writer);
    if (counter.fullCount() > left) return error.DirectoryFull;

    var nonce: [16]u8 = undefined;
    self.io.random(&nonce);
    try self.publish(entry, &buf, nonce);
}

fn publish(self: *Store, entry: Entry, buf: []u8, nonce: [16]u8) !void {
    const hex = std.fmt.bytesToHex(nonce, .lower);
    const tmp = "." ++ hex ++ ".part";
    const name = "reject-" ++ hex ++ ".json";
    const file = try self.dir.createFile(self.io, tmp, .{ .exclusive = true, .truncate = false, .permissions = .fromMode(0o600) });
    errdefer self.dir.deleteFile(self.io, tmp) catch {};
    {
        defer file.close(self.io);
        if ((try file.stat(self.io)).permissions.toMode() & 0o7777 != 0o600) return error.NeedPrivateFile;
        var output = file.writer(self.io, buf);
        try std.json.Stringify.value(entry, options, &output.interface);
        try output.interface.flush();
    }
    try self.dir.renamePreserve(tmp, self.dir, name, self.io);
}

const test_entry: Entry = .{
    .error_name = "InvalidModelOutput",
    .request_id = 189,
    .started_unix_ms = 1234,
    .rejected_unix_ms = 2345,
    .model = "glimmer-8bit",
    .model_revision = null,
    .decode = "nax",
    .dflash = true,
    .endpoint = "responses",
    .stream = true,
    .sampling = .{},
    .batch_size = 1,
    .peak_batch_size = 2,
    .verify_rows = 16,
    .forced = false,
    .parser_state = "header",
    .parser_state_after = "header",
    .rejected_token_index = 1,
    .token_ids = &.{ 0, 1 },
    .output_base64 = .{ .ids = &.{ 0, 1 }, .pieces = &.{ "?", "<|message|>" } },
};

test "Glimmer rejection storage refuses shared paths and symlinks at every level" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try std.testing.expect(start(io, null) == null);
    var store = try open(io, tmp.dir, "private/evidence");
    defer store.close();
    try std.testing.expectEqual(0o700, (try store.dir.stat(io)).permissions.toMode() & 0o7777);
    try std.testing.expectError(error.DirectoryLockUnavailable, open(io, tmp.dir, "private/evidence"));
    try tmp.dir.symLink(io, "private", "link", .{ .is_directory = true });
    try std.testing.expectError(error.FileNotFound, walk(io, tmp.dir, "private/missing", false));
    if (walk(io, tmp.dir, "link/evidence", false)) |bad| {
        bad.close(io);
        return error.FollowedSymlink;
    } else |_| {}
    for ([_]S{ "link", "link/other" }) |path| {
        if (open(io, tmp.dir, path)) |bad| {
            bad.dir.close(io);
            return error.FollowedSymlink;
        } else |_| {}
    }
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "private/other", .{}));
    try store.dir.setPermissions(io, .fromMode(0o755));
    try std.testing.expectError(error.NeedPrivateDirectory, open(io, tmp.dir, "private/evidence"));
    try store.dir.setPermissions(io, .fromMode(0o500));
    store.record(test_entry);
    try std.testing.expect(store.warned);
    var it = store.dir.iterate();
    try std.testing.expect(try it.next(io) == null);
    try store.dir.setPermissions(io, .fromMode(0o700));
    try store.write(test_entry);
}

test "Glimmer rejection files never overwrite or follow an existing name" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try open(io, tmp.dir, "evidence");
    defer store.close();
    var buf: [512]u8 = undefined;
    const zeros = "0" ** 32;
    const final = "reject-" ++ zeros ++ ".json";
    const partial = "." ++ zeros ++ ".part";
    try store.dir.writeFile(io, .{ .sub_path = final, .data = "keep" });
    try std.testing.expectError(error.PathAlreadyExists, store.publish(test_entry, &buf, @splat(0)));
    try std.testing.expectError(error.FileNotFound, store.dir.statFile(io, partial, .{}));
    try store.dir.symLink(io, final, partial, .{});
    try std.testing.expectError(error.PathAlreadyExists, store.publish(test_entry, &buf, @splat(0)));
    try std.testing.expectError(error.UnexpectedDirectoryEntry, store.available());
    try std.testing.expectEqual(.sym_link, (try store.dir.statFile(io, partial, .{ .follow_symlinks = false })).kind);
    const data = try store.dir.readFileAlloc(io, final, std.testing.allocator, .limited(4096));
    defer std.testing.allocator.free(data);
    try std.testing.expectEqualStrings("keep", data);
}

test "Glimmer rejection storage charges existing bytes and file count across restarts" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    {
        var store = try open(io, tmp.dir, "evidence");
        defer store.close();
        const file = try store.dir.createFile(io, "old", .{});
        defer file.close(io);
        try file.setLength(io, byte_limit - 1);
    }
    var store = try open(io, tmp.dir, "evidence");
    defer store.close();
    try std.testing.expectError(error.DirectoryFull, store.write(test_entry));
    try std.testing.expectEqual(1, try store.available());
    try store.dir.deleteFile(io, "old");
    for (1..file_limit) |_| try store.write(test_entry);
    try store.write(test_entry);
    try std.testing.expectError(error.DirectoryFull, store.write(test_entry));
    var it = store.dir.iterate();
    var count: usize = 0;
    while (try it.next(io)) |entry| {
        try std.testing.expect(std.mem.endsWith(u8, entry.name, ".json"));
        count += 1;
    }
    try std.testing.expectEqual(file_limit, count);
}
