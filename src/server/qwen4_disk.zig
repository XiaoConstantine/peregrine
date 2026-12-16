//! Optional, process-private backing for evicted Qwen4 checkpoints.
//! The worker owns the index, token IDs and handles. A file has no name
//! before we write prompt data and dies with its last handle.
const std = @import("std");
const Io = std.Io;
const metal = @import("../runtime/metal.zig");
const q = @import("../model/qwen4/model.zig");
const log = std.log.scoped(.peregrine_serve);

const Disk = @This();
gpa: std.mem.Allocator,
io: Io,
dir: Io.Dir,
limit: u64,
context: u32,
used: u64 = 0,
files: std.ArrayList(Entry) = .empty,
parked: std.ArrayList(Parked) = .empty,

// Keep the handle count bounded even with a large SSD and short prompts.
const max_files = 64;
const Entry = struct {
    ids: []u32,
    history: [2]u32,
    file: Io.File,
    bytes: u64,
    checksum: u64,
};
const Parked = struct {
    ids: []u32,
    state: q.State,
    rolling: q.Snapshot,

    fn deinit(self: *Parked, gpa: std.mem.Allocator) void {
        self.rolling.deinit(gpa);
        gpa.free(self.ids);
        self.state.deinit();
    }
};

/// A long prompt can exceed its share of the host cache. Its KV rows
/// already live in a reserved inference slot. Save just the rolling state
/// at the boundary, then keep that slot in RAM until it is needed again.
pub const Hold = struct {
    disk: *Disk,
    ids: []u32,
    rolling: q.Snapshot,

    pub fn cancel(self: *Hold) void {
        self.rolling.deinit(self.disk.gpa);
        self.disk.gpa.free(self.ids);
    }

    /// Consumes the sequence, after the final GPU submission retires.
    pub fn finish(self: *Hold, state: *q.State) void {
        const d = self.disk;
        state.rewind(@intCast(self.ids.len), &self.rolling);
        // Keep the boundary copy until the next admission succeeds. Its
        // prefill can change some layers before a disconnect is observed.
        d.parked.append(d.gpa, .{ .ids = self.ids, .state = state.*, .rolling = self.rolling }) catch {
            self.cancel();
            state.deinit();
        };
    }
};

pub const Restored = struct {
    state: q.State,
    // A file hit already has a backing copy. An idle hit lends its
    // original checkpoint to the request until admission commits.
    original: ?Hold = null,
};

pub fn deinit(self: *Disk) void {
    while (self.files.items.len != 0) self.remove(self.files.items.len - 1);
    self.files.deinit(self.gpa);
    for (self.parked.items) |*slot| slot.deinit(self.gpa);
    self.parked.deinit(self.gpa);
}

/// Include the boundary copy and prompt IDs in the working-set check.
/// Parked KV replaces live KV, never adds another sequence to the batch.
pub fn reserve(context: u32, streams: usize, limit: u64) u64 {
    const per_row = q.State.snapshot_per_token;
    const keys = @min(limit / per_row, @as(u64, max_files) * context);
    // One admission can stage a replacement key. Its extra rolling
    // copy fits in the second decode state, allocated only after prefill.
    return streams * q.State.snapshotBytes(0) + ((streams + 1) * context + keys) * 4;
}

/// Only park a checkpoint if it can extend this session's host prefix.
pub fn boundary(self: *const Disk, tokens: usize, ram_tail: usize) usize {
    if (ram_tail < q.snapshot_step) return 0;
    const fixed = q.State.snapshotBytes(0);
    const rows = (self.limit -| fixed) / q.State.snapshot_per_token;
    const pos = @min(tokens -| 1, rows) / q.snapshot_step * q.snapshot_step;
    return if (pos > ram_tail) pos else 0;
}

pub fn hold(self: *Disk, ids: []const u32, state: *const q.State) ?Hold {
    std.debug.assert(ids.len == state.pos);
    const copy = self.gpa.dupe(u32, ids) catch return null;
    const rolling = state.snapshotRolling(self.gpa) catch {
        self.gpa.free(copy);
        return null;
    };
    return .{ .disk = self, .ids = copy, .rolling = rolling };
}

fn remove(self: *Disk, i: usize) void {
    const old = self.files.orderedRemove(i);
    self.used -= old.bytes;
    self.gpa.free(old.ids);
    old.file.close(self.io);
}

fn create(self: *Disk) !Io.File {
    var random: [16]u8 = undefined;
    try self.io.randomSecure(&random);
    const name = ".peregrine-" ++ std.fmt.bytesToHex(random, .lower);
    const file = try self.dir.createFile(self.io, name, .{
        .read = true,
        .exclusive = true,
        .permissions = .fromMode(0o600),
    });
    errdefer file.close(self.io);
    try self.dir.deleteFile(self.io, name);
    // A second copy in the filesystem cache would cost over 20 GiB at 1M.
    if (@import("builtin").os.tag == .macos and std.c.fcntl(file.handle, std.c.F.NOCACHE, @as(c_int, 1)) < 0)
        return error.NoCacheUnavailable;
    return file;
}

fn Transfer(comptime writing: bool, comptime Progress: type) type {
    return struct {
        io: Io,
        file: Io.File,
        progress: Progress,
        at: usize = 0,
        hash: std.hash.Wyhash = .init(0),

        pub fn transfer(self: *@This(), bytes: []u8) !void {
            var rest = bytes;
            while (rest.len != 0) {
                const part = rest[0..@min(rest.len, 8 << 20)];
                if (writing) {
                    self.file.writePositionalAll(self.io, part, self.at) catch return error.CacheIO;
                } else {
                    const n = self.file.readPositionalAll(self.io, part, self.at) catch return error.CacheIO;
                    if (n != part.len) return error.CacheIO;
                }
                self.hash.update(part);
                const before = self.at;
                self.at += part.len;
                rest = rest[part.len..];
                if (Progress != void) try self.progress.afterCacheCopy(before, self.at);
            }
        }
    };
}

const Source = union(enum) { ram: *const q.Snapshot, slot: *const q.State };

fn publish(self: *Disk, entry: Entry, pin: ?Io.File.Handle) void {
    // The byte quota applies during I/O. The index limit can wait for
    // a successful write so a reset alone never costs a file slot.
    std.debug.assert(self.used <= self.limit - entry.bytes);
    if (self.files.items.len == max_files) {
        self.remove(@intFromBool(self.files.items[0].file.handle == pin));
    }
    self.files.appendAssumeCapacity(entry);
    self.used += entry.bytes;
}

/// This is the only write path. Never spill superseded snapshots or
/// rewrite a clean disk hit. pin protects an imminent restore on a full SSD.
fn evict(self: *Disk, ids: []const u32, source: Source, pin: ?Io.File.Handle, progress: anytype) !void {
    const bytes = q.State.snapshotBytes(@intCast(ids.len));
    if (bytes > self.limit) return;
    for (self.files.items) |e| {
        if (std.mem.eql(u32, ids, e.ids)) return;
        if (e.file.handle == pin and e.bytes > self.limit - bytes) return;
    }
    self.files.ensureUnusedCapacity(self.gpa, 1) catch return;
    const key = self.gpa.dupe(u32, ids) catch return;
    var published = false;
    defer if (!published) self.gpa.free(key);
    const file = self.create() catch |err| {
        log.warn("Qwen4 SSD cache unavailable ({s}), dropping eviction", .{@errorName(err)});
        return;
    };
    defer if (!published) file.close(self.io);
    while (self.used > self.limit - bytes) {
        self.remove(@intFromBool(self.files.items[0].file.handle == pin));
    }
    const start = Io.Timestamp.now(self.io, .awake);
    var stream: Transfer(true, @TypeOf(progress)) = .{ .io = self.io, .file = file, .progress = progress };
    const wrote = switch (source) {
        .ram => |s| stream.transfer(s.bytes),
        .slot => |s| s.transferSnapshot(s.pos, &stream),
    };
    wrote catch |err| {
        if (err != error.CacheIO) return err;
        log.warn("Qwen4 SSD write failed, dropping eviction", .{});
        return;
    };
    if (stream.at != bytes) return;
    self.publish(.{
        .ids = key,
        .history = switch (source) {
            .ram => |s| s.history,
            .slot => |s| s.ple.history,
        },
        .file = file,
        .bytes = bytes,
        .checksum = stream.hash.final(),
    }, pin);
    published = true;
    log.info("Qwen4 SSD eviction {d} tokens, {d} bytes, {d} ms", .{ ids.len, bytes, start.durationTo(.now(self.io, .awake)).toMilliseconds() });
}

pub fn evictRam(self: *Disk, ids: []const u32, snap: *const q.Snapshot, progress: anytype) !void {
    return self.evict(ids, .{ .ram = snap }, null, progress);
}

fn best(entries: anytype, ids: []const u32, min: usize) ?usize {
    var longest = min;
    var index: ?usize = null;
    for (entries, 0..) |entry, i| {
        if (entry.ids.len <= longest or entry.ids.len >= ids.len or !std.mem.startsWith(u32, ids, entry.ids)) continue;
        longest = entry.ids.len;
        index = i;
    }
    return index;
}

/// Idle slots include parked sequences. Startup reserved a full KV for
/// each slot, so unrelated work can use any remaining space directly.
pub fn acquire(self: *Disk, model: *const q.Model, device: *metal.Device, ids: []const u32, capacity: u32, ram: usize, idle: usize, progress: anytype) !?Restored {
    std.debug.assert(idle > 0 and self.parked.items.len <= idle);
    const hit = best(self.files.items, ids, ram);
    const disk_pos = if (hit) |i| self.files.items[i].ids.len else 0;
    const slot = best(self.parked.items, ids, @max(ram, disk_pos -| 1));
    if (slot != null or self.parked.items.len == idle) {
        const index = slot orelse 0;
        // Take a value copy. During I/O the worker can retire another
        // stream and append to parked, invalidating pointers to entries.
        var old = self.parked.items[index];
        if (slot != null and old.state.capacity >= capacity) {
            _ = self.parked.orderedRemove(index);
            return .{
                .state = old.state,
                .original = .{ .disk = self, .ids = old.ids, .rolling = old.rolling },
            };
        }
        // Leave the original in place if the requesting client cancels
        // the transfer. Release it before allocating its replacement.
        const pin = if (hit != null and slot == null) self.files.items[hit.?].file.handle else null;
        try self.evict(old.ids, .{ .slot = &old.state }, pin, progress);
        _ = self.parked.orderedRemove(index);
        old.deinit(self.gpa);
    }
    // Eviction may have moved the index. The token key is authoritative.
    const i = best(self.files.items, ids, ram) orelse return null;
    const e = self.files.orderedRemove(i);
    self.files.appendAssumeCapacity(e);
    const start = Io.Timestamp.now(self.io, .awake);
    var state = try model.initState(device, capacity);
    var loaded = false;
    defer if (!loaded) state.deinit();
    var stream: Transfer(false, @TypeOf(progress)) = .{ .io = self.io, .file = e.file, .progress = progress };
    const pos: u32 = @intCast(e.ids.len);
    state.transferSnapshot(pos, &stream) catch |err| {
        if (err != error.CacheIO) return err;
    };
    if (stream.at != e.bytes or stream.hash.final() != e.checksum) {
        log.warn("Qwen4 SSD snapshot incomplete or corrupt, dropping {d} tokens", .{pos});
        self.remove(self.files.items.len - 1);
        return null;
    }
    state.ple.history = e.history;
    state.pos = pos;
    loaded = true;
    log.info("Qwen4 SSD restore {d} tokens, {d} bytes, {d} ms", .{ pos, e.bytes, start.durationTo(.now(self.io, .awake)).toMilliseconds() });
    return .{ .state = state };
}

test "Qwen4 SSD bounds oversized checkpoints by the complete aligned payload" {
    const step = q.snapshot_step;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const full: u32 = 1 << 20;
    var d: Disk = .{ .dir = tmp.dir, .io = std.testing.io, .gpa = std.testing.allocator, .limit = q.State.snapshotBytes(full - step), .context = full };
    defer d.deinit();
    try std.testing.expect(d.limit > std.math.maxInt(u32));
    try std.testing.expectEqual(full - step, d.boundary(full, step));
    d.limit -= 1;
    try std.testing.expectEqual(full - 2 * step, d.boundary(full, step));
    try std.testing.expectEqual(0, d.boundary(full, step - 1));
    try std.testing.expectEqual(0, d.boundary(step * 2, step));
    try std.testing.expectEqual(step * 2, d.boundary(step * 2 + 1, step));
    d.limit = q.State.snapshotBytes(0) - 1;
    try std.testing.expectEqual(0, d.boundary(full, step));
}

test "Qwen4 SSD file limit preserves a pinned restore and evicts in LRU order" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const gpa = std.testing.allocator;
    var d: Disk = .{ .dir = tmp.dir, .io = std.testing.io, .gpa = gpa, .limit = 1 << 30, .context = 8192 };
    defer d.deinit();
    try d.files.ensureTotalCapacity(gpa, max_files);
    // Use real, unlinked handles but only model the index here. The
    // snapshot transfer tests cover the actual payload separately.
    for (0..max_files + 2) |i| {
        if (i == max_files + 1) {
            try std.testing.expectEqual(0, d.files.items[0].ids[0]);
            try std.testing.expectEqual(2, d.files.items[1].ids[0]);
        }
        const key = try gpa.dupe(u32, &.{@intCast(i)});
        errdefer gpa.free(key);
        const pin = if (i == max_files) d.files.items[0].file.handle else null;
        d.publish(.{ .ids = key, .history = .{ 0, 0 }, .file = try d.create(), .bytes = 1, .checksum = 0 }, pin);
    }
    try std.testing.expectEqual(max_files, d.used);
    try std.testing.expectEqual(max_files, d.files.items.len);
    for (d.files.items, 2..) |item, id| try std.testing.expectEqual(id, item.ids[0]);
}

test "Qwen4 SSD transfers are private, check short reads and propagate cancellation" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const io = std.testing.io;
    var d: Disk = .{ .dir = tmp.dir, .io = io, .gpa = std.testing.allocator, .limit = 1 << 30, .context = 8192 };
    defer d.deinit();
    const file = try d.create();
    defer file.close(io);
    var data: [32 * 1024]u8 = undefined;
    io.random(&data);
    var writer: Transfer(true, void) = .{ .io = io, .file = file, .progress = {} };
    try writer.transfer(&data);
    var it = tmp.dir.iterate();
    try std.testing.expect(try it.next(io) == null);
    var reader: Transfer(false, void) = .{ .io = io, .file = file, .progress = {} };
    var out: [data.len]u8 = undefined;
    try reader.transfer(out[0..4096]);
    try reader.transfer(out[4096..]);
    try std.testing.expectEqualSlices(u8, &data, &out);
    try std.testing.expectEqual(writer.hash.final(), reader.hash.final());
    try std.testing.expectError(error.CacheIO, reader.transfer(&out));
    const Stop = struct {
        pub fn afterCacheCopy(_: @This(), _: usize, _: usize) !void {
            return error.Disconnected;
        }
    };
    var interrupted: Transfer(false, Stop) = .{ .io = io, .file = file, .progress = .{} };
    try std.testing.expectError(error.Disconnected, interrupted.transfer(&out));
}
