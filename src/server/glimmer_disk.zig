//! Persistent Glimmer prompt checkpoints. A manifest commits the exact IDs
//! last. Its global chunks are shared by all descendants; only request
//! boundaries need the much larger rolling window and feature taps.
const std = @import("std");
const Io = std.Io;
const A = std.mem.Allocator;
const metal = @import("../runtime/metal.zig");
const time = @import("../runtime/time.zig");
const gl = @import("../model/glimmer/model.zig");
const state = @import("../model/glimmer/state.zig");
const c = @import("../model/glimmer/config.zig");
const Batch = @import("glimmer_batch.zig");
const Reject = @import("glimmer_reject.zig");
const log = std.log.scoped(.peregrine_serve);
const Disk = @This();
const Key = [16]u8;
const lanes = 4;
const max_entries = 64;
// Global stripes, up to three rolling windows, tail KV and logits.
const max_blocks = c.context / c.chunk + 3 * 8 + 2;
const stripe_bytes = state.per_token * c.chunk;
pub const staging_bytes = lanes * stripe_bytes;

io: Io,
a: A,
dir: Io.Dir,
model: *gl.Model,
batch: ?*Batch,
limit: u64,
identity: u64,
buffers: [lanes]metal.Buffer = undefined,
mutex: Io.Mutex = .init,
// Publish only completed changes. Dashboard reads never wait for an SSD
// transfer, and never see an uncommitted manifest or its temporary charge.
publication: Io.Mutex = .init,
published: Usage = .{ .bytes = 0, .entries = 0 },
entries: std.ArrayList(Entry) = .empty,
refs: std.AutoHashMapUnmanaged(Key, usize) = .empty,
used: u64 = 0,
warned_private: bool = false,
// A failed unlink can also come from a parallel writer cleaning up a temp.
cleanup_failed: std.atomic.Value(bool) = .init(false),

const Usage = struct { bytes: u64, entries: usize };

fn publishUsage(self: *Disk) void {
    self.publication.lockUncancelable(self.io);
    defer self.publication.unlock(self.io);
    self.published = .{ .bytes = self.used, .entries = self.entries.items.len };
}

pub fn usage(self: *Disk) Usage {
    self.publication.lockUncancelable(self.io);
    defer self.publication.unlock(self.io);
    return self.published;
}

pub const Stats = struct {
    client: ?std.posix.fd_t = null,
    ram_hit: bool = false,
    restored: usize = 0,
    read: u64 = 0,
    written: u64 = 0,
    restore_ns: u64 = 0,
    write_ns: u64 = 0,

    fn checkClient(self: *const Stats) error{Canceled}!void {
        if (self.client) |fd| if (!Batch.connected(fd)) return error.Canceled;
    }
};

// Hash the actual upload, not paths, timestamps or an optional HF revision.
// This includes tiled weights and the assistant, without rereading the SSD.
// Change the domain when prefill arithmetic or the serialized layout changes.
fn fingerprint(model: *gl.Model) u64 {
    var h = std.hash.Wyhash.init(0);
    var arch: [128]u8 = undefined;
    h.update("glimmer-prefix-v1");
    h.update(model.device.architecture(&arch));
    const k = &model.kernels;
    h.update(&.{ @intFromEnum(model.bits), @intFromEnum(k.decode), @intFromBool(k.native), @intFromBool(model.weights.tile_q8), @intFromBool(model.cache_retries), @intFromBool(model.draft != null), @intFromBool(k.global_tree != null), @intFromBool(k.compact != null), @intFromBool(k.fused_gate != null) });
    for (model.weights.owned.items) |b| h.update(b.slice(u8));
    return h.final();
}

fn key(first: []const u8, second: []const u8) Key {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(first);
    h.update(second);
    return h.finalResult()[0..16].*;
}

fn name(id: Key, comptime ext: *const [4]u8) [36]u8 {
    return std.fmt.bytesToHex(id, .lower) ++ ext.*;
}

const Block = struct {
    id: Key,
    start: usize,
    rows: usize,
    stripe: usize,
    window: gl.State.Window = .frozen,

    fn bytes(self: Block) usize {
        return if (self.rows == 0) c.vocab * 2 else self.rows * state.per_token;
    }
};

// Native little-endian. A terminal includes the final verifier input in
// count, never in checkpoint. A short tail may have no prefill tiles.
const Header = extern struct {
    identity: u64,
    count: u32,
    checkpoint: u32,
    best: u32,
    previous: u32 = 0,

    fn base(self: Header) usize {
        return self.checkpoint / c.chunk * c.chunk;
    }

    fn valid(self: Header, retries: bool) bool {
        if (self.checkpoint < c.chunk or self.count > c.context or self.checkpoint > self.count) return false;
        if (self.previous != 0 and (self.previous != 1 or !retries or self.base() < 2 * c.chunk)) return false;
        const tail = self.count - self.base();
        if (tail > c.chunk) return false;
        if (self.best == c.vocab) return self.count == self.checkpoint and (retries or tail <= c.chunk - c.proposals);
        return retries and self.best < c.vocab and tail > 0 and
            self.checkpoint == (if (tail <= 129) self.base() else self.count - 1);
    }
};

// The same image tag can identify different pixels after a restart.
// Reject unbound image markers too. A text checkpoint must work in any
// process, independent of the vision registry that happened to create it.
fn textOnly(ids: []const u32) bool {
    const image = @import("../model/glimmer/image.zig");
    for (ids) |id| {
        if (id >= c.vocab or id == image.start_id or id == image.patch_id or id == image.end_id) return false;
    }
    return true;
}

const Entry = struct {
    id: Key,
    header: Header,
    ids: []u32,
    blocks: []Block,
    stamp: i96 = 0,

    fn init(a: A, header: Header, ids: []u32, capture: bool) !Entry {
        if (ids.len != header.count or !textOnly(ids)) return error.InvalidIndex;
        const id = key(std.mem.asBytes(&header), std.mem.sliceAsBytes(ids));
        const edge = header.base();
        const n = edge / c.chunk;
        const rolling: usize = if (capture) 8 else 3;
        const tail = ids.len - edge;
        const windows = 1 + header.previous;
        const extra = (if (tail != 0) 1 + rolling else 0) + @as(usize, @intFromBool(header.best != c.vocab));
        const blocks = try a.alloc(Block, n + windows * rolling + extra);
        var parent = key(std.mem.asBytes(&header.identity), "global");
        for (blocks[0..n], 0..) |*b, i| {
            const start = i * c.chunk;
            parent = key(&parent, std.mem.sliceAsBytes(ids[start..][0..c.chunk]));
            b.* = .{ .id = parent, .start = start, .rows = c.chunk, .stripe = 0 };
        }
        for (0..windows) |age| {
            const anchor = blocks[n - 1 - age];
            for (blocks[n + age * rolling ..][0..rolling], 1..) |*b, i| {
                b.* = .{ .id = key(&anchor.id, &.{@intCast(i)}), .start = anchor.start, .rows = c.chunk, .stripe = i, .window = if (age == 0) .frozen else .previous };
            }
        }
        // The last input uses different reductions. Never address its KV
        // as an ordinary complete chunk, even when count is a multiple of 2K.
        for (blocks[n + windows * rolling ..], 0..) |*b, i| {
            b.* = .{ .id = key(&id, &.{@intCast(i)}), .start = edge, .rows = if (i > rolling) 0 else tail, .stripe = i, .window = .bank };
        }
        return .{ .id = id, .header = header, .ids = ids, .blocks = blocks };
    }

    fn deinit(self: Entry, a: A) void {
        a.free(self.ids);
        a.free(self.blocks);
    }

    fn indexBytes(self: Entry) usize {
        return @sizeOf(Header) + 4 * self.ids.len;
    }

    fn match(self: Entry, ids: []const u32, retries: bool) usize {
        if (self.header.best != c.vocab and std.mem.eql(u32, self.ids, ids)) return ids.len;
        const n = gl.State.matchPrefix(self.ids[0..self.header.checkpoint], ids, retries);
        if (n != 0 or self.header.previous == 0) return n;
        // Expose the latest full chunk as a tail of the preceding window.
        // The last row is never resumable, even with fine-grained tiles.
        return gl.State.matchPrefix(self.ids[0 .. self.header.base() - 1], ids, true);
    }
};

pub fn open(io: Io, model: *gl.Model, batch: ?*Batch, path: []const u8, limit: u64) !Disk {
    var parent = try Reject.walk(io, .cwd(), path, false);
    defer parent.close(io);
    var self: Disk = .{
        .io = io,
        .a = model.a,
        .model = model,
        .batch = batch,
        .dir = try Reject.openPrivate(io, parent, "glimmer-v1"),
        .limit = limit,
        .identity = fingerprint(model),
    };
    errdefer self.releaseIndex();
    var made: usize = 0;
    errdefer for (self.buffers[0..made]) |*b| b.destroy();
    for (&self.buffers) |*b| {
        b.* = try model.device.createSharedBuffer(stripe_bytes);
        made += 1;
    }
    try self.recover();
    log.info("Glimmer SSD: {d} checkpoints, {d}/{d} bytes. Private prompt data persists across restarts.", .{ self.entries.items.len, self.used, limit });
    return self;
}

fn releaseIndex(self: *Disk) void {
    for (self.entries.items) |e| e.deinit(self.a);
    self.entries.deinit(self.a);
    self.refs.deinit(self.a);
    self.dir.close(self.io);
}

pub fn close(self: *Disk) void {
    for (&self.buffers) |*b| b.destroy();
    self.releaseIndex();
}

fn readIndex(self: *Disk, id: Key) !Entry {
    const file = try self.dir.openFile(self.io, &name(id, ".idx"), .{ .follow_symlinks = false });
    defer file.close(self.io);
    try noCache(file);
    const stat = try file.stat(self.io);
    var h: Header = undefined;
    if (try file.readPositionalAll(self.io, std.mem.asBytes(&h), 0) != @sizeOf(Header) or
        h.identity != self.identity or !h.valid(self.model.cache_retries) or stat.size != @sizeOf(Header) + 4 * h.count) return error.InvalidIndex;
    const ids = try self.a.alloc(u32, h.count);
    errdefer self.a.free(ids);
    if (try file.readPositionalAll(self.io, std.mem.sliceAsBytes(ids), @sizeOf(Header)) != 4 * ids.len) return error.InvalidIndex;
    var e = try Entry.init(self.a, h, ids, self.model.draft != null);
    errdefer self.a.free(e.blocks);
    if (!std.mem.eql(u8, &e.id, &id)) return error.InvalidIndex;
    for (e.blocks) |b| {
        const s = try self.dir.statFile(self.io, &name(b.id, ".bin"), .{ .follow_symlinks = false });
        if (s.kind != .file or s.size != b.bytes() + 8) return error.InvalidIndex;
    }
    e.stamp = stat.mtime.nanoseconds;
    return e;
}

fn recover(self: *Disk) !void {
    defer self.publishUsage();
    // Snapshot the filenames before unlinking anything. A crash before
    // manifest rename can leave both complete and partial orphan blocks.
    var blobs: std.ArrayList(Key) = .empty;
    defer blobs.deinit(self.a);
    var indices: std.ArrayList(Key) = .empty;
    defer indices.deinit(self.a);
    var temps: std.ArrayList(Key) = .empty;
    defer temps.deinit(self.a);
    var it = self.dir.iterate();
    while (try it.next(self.io)) |item| {
        if (item.kind != .file or item.name.len != 36) continue;
        var id: Key = undefined;
        _ = std.fmt.hexToBytes(&id, item.name[0..32]) catch continue;
        const suffix = item.name[32..];
        if (std.mem.eql(u8, suffix, ".bin")) try blobs.append(self.a, id);
        if (std.mem.eql(u8, suffix, ".idx")) try indices.append(self.a, id);
        if (std.mem.eql(u8, suffix, ".tmp")) try temps.append(self.a, id);
    }
    for (temps.items) |id| try self.discardOrphan(&name(id, ".tmp"));
    try self.entries.ensureTotalCapacity(self.a, @max(max_entries, indices.items.len));
    for (indices.items) |id| {
        const e = self.readIndex(id) catch |err| switch (err) {
            error.InvalidIndex, error.FileNotFound => {
                try self.discardOrphan(&name(id, ".idx"));
                continue;
            },
            else => return err,
        };
        self.entries.appendAssumeCapacity(e);
        try self.retain(e);
    }
    for (blobs.items) |id| if (!self.refs.contains(id)) try self.discardOrphan(&name(id, ".bin"));
    std.mem.sort(Entry, self.entries.items, {}, struct {
        fn older(_: void, a: Entry, b: Entry) bool {
            return a.stamp < b.stamp;
        }
    }.older);
    self.trim(max_entries) catch |err| switch (err) {
        // Writes are paused. Bound the read index without releasing any
        // blocks still owned by a manifest we could not evict on disk.
        error.CacheCleanupFailed => while (self.entries.items.len > max_entries) self.entries.orderedRemove(0).deinit(self.a),
    };
}

fn discardOrphan(self: *Disk, path: []const u8) !void {
    if (!self.unlink(path)) {
        const stat = try self.dir.statFile(self.io, path, .{ .follow_symlinks = false });
        self.used += stat.size;
    }
}

fn trim(self: *Disk, keep: usize) !void {
    while (!self.cleanup_failed.load(.monotonic)) {
        if (self.entries.items.len <= keep and self.used <= self.limit) return;
        self.remove(0);
    }
    return error.CacheCleanupFailed;
}

fn retain(self: *Disk, e: Entry) !void {
    try self.refs.ensureUnusedCapacity(self.a, @intCast(e.blocks.len));
    for (e.blocks) |b| {
        const ref = self.refs.getOrPutAssumeCapacity(b.id);
        if (!ref.found_existing) {
            self.used += b.bytes() + 8;
            ref.value_ptr.* = 0;
        }
        ref.value_ptr.* += 1;
    }
    self.used += e.indexBytes();
}

fn unlink(self: *Disk, path: []const u8) bool {
    self.dir.deleteFile(self.io, path) catch |err| {
        if (err == error.FileNotFound) return true;
        if (!self.cleanup_failed.swap(true, .monotonic))
            log.warn("Glimmer SSD cleanup failed ({s}), pausing writes until restart", .{@errorName(err)});
        return false;
    };
    return true;
}

fn release(self: *Disk, e: Entry) void {
    self.used -= e.indexBytes();
    for (e.blocks) |b| {
        const n = self.refs.getPtr(b.id).?;
        n.* -= 1;
        if (n.* == 0) {
            _ = self.refs.remove(b.id);
            if (self.unlink(&name(b.id, ".bin"))) self.used -= b.bytes() + 8;
        }
    }
}

fn remove(self: *Disk, i: usize) void {
    const e = self.entries.orderedRemove(i);
    // A manifest that survived eviction still owns its blocks on disk.
    if (self.unlink(&name(e.id, ".idx"))) self.release(e);
    e.deinit(self.a);
}

fn touch(self: *Disk, i: usize) void {
    const e = self.entries.orderedRemove(i);
    self.entries.appendAssumeCapacity(e);
}

fn noCache(file: Io.File) !void {
    if (std.c.fcntl(file.handle, std.c.F.NOCACHE, @as(c_int, 1)) < 0) return error.NoCacheUnavailable;
}

fn publish(self: *Disk, id: Key, comptime ext: *const [4]u8, first: []const u8, second: []const u8) !void {
    try Reject.checkPrivate(self.dir);
    const tmp = name(id, ".tmp");
    const file = try self.dir.createFile(self.io, &tmp, .{ .exclusive = true, .permissions = .fromMode(0o600) });
    errdefer _ = self.unlink(&tmp);
    {
        defer file.close(self.io);
        if ((try file.stat(self.io)).permissions.toMode() & 0o7777 != 0o600) return error.NeedPrivateFile;
        try noCache(file);
        try file.writePositionalAll(self.io, first, 0);
        try file.writePositionalAll(self.io, second, first.len);
    }
    try self.dir.renamePreserve(&tmp, self.dir, &name(id, ext), self.io);
}

fn transfer(self: *Disk, id: Key, data: []u8, writing: bool) anyerror!void {
    const seed = std.hash.Wyhash.hash(0, &id);
    if (writing) {
        const sum = std.hash.Wyhash.hash(seed, data);
        return self.publish(id, ".bin", data, std.mem.asBytes(&sum));
    }
    const file = try self.dir.openFile(self.io, &name(id, ".bin"), .{ .follow_symlinks = false });
    defer file.close(self.io);
    try noCache(file);
    var sum: u64 = undefined;
    if ((try file.stat(self.io)).size != data.len + 8 or
        try file.readPositionalAll(self.io, data, 0) != data.len or
        try file.readPositionalAll(self.io, std.mem.asBytes(&sum), data.len) != 8 or
        sum != std.hash.Wyhash.hash(seed, data)) return error.CorruptChunk;
}

fn enter(self: *Disk) void {
    if (self.batch) |batch| batch.beginChunk();
}

fn leave(self: *Disk) void {
    if (self.batch) |batch| batch.leave();
}

fn copy(self: *Disk, s: *gl.State, group: []const Block, comptime writing: bool) !void {
    self.enter();
    defer self.leave();
    var ws = try self.model.begin();
    {
        errdefer ws.abort();
        for (group, 0..) |b, i| {
            if (b.rows != 0) try s.stage(&self.model.kernels, &ws, self.buffers[i], b.start, b.rows, b.stripe, b.window, writing);
        }
    }
    try self.model.wait(&ws);
}

// A single disk mutex bounds staging across all slots. No file operation,
// checksum or wait for that mutex runs under a GPU ticket. Only finished
// commands lend their private rows, and unrelated decoders can keep running.
fn move(self: *Disk, s: *gl.State, blocks: []const Block, comptime writing: bool, stats: *Stats) !void {
    const bytes = if (writing) &stats.written else &stats.read;
    var at: usize = 0;
    while (at < blocks.len) : (at += lanes) {
        // A full context can exceed 13 GiB. Drain each group of I/O
        // futures before checking for a disconnect or reusing its buffers.
        try stats.checkClient();
        const group = blocks[at..@min(at + lanes, blocks.len)];
        if (writing) try self.copy(s, group, true);
        var pending: [lanes]Io.Future(anyerror!void) = undefined;
        for (group, 0..) |b, i| {
            const data = if (b.rows == 0) std.mem.sliceAsBytes(s.terminalRow()) else self.buffers[i].slice(u8)[0..b.bytes()];
            pending[i] = self.io.async(transfer, .{ self, b.id, data, writing });
        }
        var failed: ?anyerror = null;
        for (group, 0..) |b, i| {
            pending[i].await(self.io) catch |err| {
                if (!writing and (err == error.CorruptChunk or err == error.FileNotFound)) self.dropBlock(b.id);
                failed = err;
                continue;
            };
            bytes.* += b.bytes() + 8;
        }
        if (failed) |err| {
            if (writing) return err;
            log.warn("Glimmer SSD read failed ({s}), recomputing prompt", .{@errorName(err)});
            return error.CacheIO;
        }
        if (!writing) try self.copy(s, group, false);
    }
    // Do not publish either a RAM import or an SSD manifest after cancellation.
    try stats.checkClient();
}

fn dropBlock(self: *Disk, id: Key) void {
    defer self.publishUsage();
    var i = self.entries.items.len;
    while (i != 0) {
        i -= 1;
        for (self.entries.items[i].blocks) |b| {
            if (!std.mem.eql(u8, &b.id, &id)) continue;
            self.remove(i);
            break;
        }
    }
}

fn warnPrivate(self: *Disk) void {
    if (self.warned_private) return;
    self.warned_private = true;
    log.warn("Skipping Glimmer SSD reads and writes until the server owns glimmer-v1 with mode 0700", .{});
}

pub fn restore(self: *Disk, s: *gl.State, ids: []const u32, peers: []const *const gl.State, stats: *Stats) !void {
    if (ids.len <= c.chunk or !textOnly(ids)) return;
    var longest = s.reusable(ids);
    stats.ram_hit = longest == ids.len;
    if (stats.ram_hit) return;
    const start = time.monotonicNowNs();
    defer stats.restore_ns += time.monotonicNowNs() - start;
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    try stats.checkClient();
    Reject.checkPrivate(self.dir) catch return self.warnPrivate();
    var found: ?usize = null;
    for (self.entries.items, 0..) |e, i| {
        if (e.ids.len <= longest or e.ids.len > s.limit) continue;
        const n = e.match(ids, s.retry != null);
        if (n > longest) {
            longest = n;
            found = i;
        }
    }
    const index = found orelse return;
    const e = self.entries.items[index];
    const edge = e.header.base();
    const undo = longest < edge;
    const count = if (longest > edge) e.ids.len else edge;
    const checkpoint = if (undo) edge - 1 else @min(count, e.header.checkpoint);
    {
        self.enter();
        defer self.leave();
        if (s.bestPeer(ids, true, peers)) |loan| if (loan.through >= longest) return;
        try s.beginImport(count);
    }
    // Only fetch the undo window for an edit that actually reaches it.
    // A newly admitted slot need not have room for the original spill.
    var blocks: [max_blocks]Block = undefined;
    var len: usize = 0;
    for (e.blocks) |b| {
        if (b.window == .previous and !undo) continue;
        if (b.window == .bank and longest <= edge) continue;
        blocks[len] = b;
        if (undo and b.window == .frozen and b.stripe != 0) blocks[len].window = .bank;
        len += 1;
    }
    self.move(s, blocks[0..len], false, stats) catch |err| switch (err) {
        error.CacheIO => return,
        else => return err,
    };
    {
        self.enter();
        defer self.leave();
        s.finishImport(e.ids[0..count], checkpoint, if (longest > edge and e.header.best != c.vocab) e.header.best else null);
        std.debug.assert(s.reusable(ids) == longest);
    }
    stats.restored = longest;
    self.touch(index);
    log.info("Glimmer SSD restore {d} tokens, {d} bytes, {d:.1} ms", .{ longest, stats.read, time.msFromNs(time.monotonicNowNs() - start) });
}

pub fn save(self: *Disk, s: *gl.State, stats: *Stats) void {
    if (s.checkpoint < c.chunk or (s.retry != null and s.retry.?.gap != 0) or !textOnly(s.prefix[0..s.resident()])) return;
    const start = time.monotonicNowNs();
    if (stats.ram_hit) {
        // Do not queue an exact retry behind another slot's SSD transfer.
        if (!self.mutex.tryLock()) return;
    } else self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    defer self.publishUsage();
    self.store(s, stats) catch |err| switch (err) {
        error.Canceled => return,
        error.NeedPrivateDirectory => self.warnPrivate(),
        error.CacheCleanupFailed => {}, // unlink already warned and paused writes.
        else => log.warn("Glimmer SSD write failed ({s}), keeping memory checkpoint", .{@errorName(err)}),
    };
    stats.write_ns += time.monotonicNowNs() - start;
    if (stats.written != 0) log.info("Glimmer SSD write {d} tokens, {d} bytes, {d:.1} ms", .{ s.resident(), stats.written, time.msFromNs(stats.write_ns) });
}

fn store(self: *Disk, s: *gl.State, stats: *Stats) !void {
    if (self.cleanup_failed.load(.monotonic)) return;
    try stats.checkClient();
    const terminal = if (s.retry) |r| r.terminal else null;
    const ids = s.prefix[0..s.resident()];
    const h = Header{
        .identity = self.identity,
        .count = @intCast(ids.len),
        .checkpoint = @intCast(s.checkpoint),
        .best = if (terminal) |t| t.best else c.vocab,
        .previous = @intFromBool(s.hasPreviousWindow()),
    };
    std.debug.assert(h.valid(s.retry != null));
    var upgrade: ?usize = null;
    for (self.entries.items, 0..) |e, i| {
        if (h.checkpoint != e.header.checkpoint or h.best != e.header.best or !std.mem.eql(u32, ids, e.ids)) continue;
        if (e.header.previous >= h.previous) return self.touch(i);
        upgrade = i;
    }
    try Reject.checkPrivate(self.dir);
    const owned = try self.a.dupe(u32, ids);
    errdefer self.a.free(owned);
    const e = try Entry.init(self.a, h, owned, s.features != null);
    errdefer self.a.free(e.blocks);
    var total = e.indexBytes();
    var added = e.indexBytes();
    var fresh: [max_blocks]Block = undefined;
    var n: usize = 0;
    for (e.blocks) |b| {
        total += b.bytes() + 8;
        if (!self.refs.contains(b.id)) {
            added += b.bytes() + 8;
            fresh[n] = b;
            n += 1;
        }
    }
    if (total > self.limit) return e.deinit(self.a);
    // A larger reservation can supply a missing undo window. Keep the old
    // manifest readable until the upgrade commits, even on a full disk.
    if (upgrade != null and self.used + added > self.limit) return e.deinit(self.a);
    try stats.checkClient();
    // Pin the entire chain before evicting a parent. An interrupted write
    // rolls back only its own references and never publishes a partial hit.
    try self.retain(e);
    errdefer self.release(e);
    if (upgrade == null) try self.trim(max_entries - 1);
    try self.move(s, fresh[0..n], true, stats);
    try self.publish(e.id, ".idx", std.mem.asBytes(&h), std.mem.sliceAsBytes(ids));
    stats.written += e.indexBytes();
    if (upgrade) |i| self.remove(i);
    self.entries.appendAssumeCapacity(e);
}

test "Glimmer SSD shares only identical prefill stripes and keeps the terminal row private" {
    const a = std.testing.allocator;
    const expect = std.testing.expectEqual;
    const n = 61440;
    const ids = try a.alloc(u32, n + c.chunk);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(i);
    var h = Header{ .identity = 1, .count = n, .checkpoint = n - 1, .best = 10, .previous = 1 };
    try std.testing.expect(h.valid(true) and !h.valid(false));
    const e = try Entry.init(a, h, try a.dupe(u32, ids[0..n]), true);
    defer e.deinit(a);
    try expect(n, e.match(ids[0..n], true));
    try expect(n - 32, e.match(ids, true));
    ids[57791] += 1;
    try expect(57760, e.match(ids[0..n], true));
    ids[57791] -= 1;
    h.count += c.chunk;
    h.checkpoint += c.chunk;
    const next = try Entry.init(a, h, try a.dupe(u32, ids), true);
    defer next.deinit(a);
    for (0..29) |i| try expect(e.blocks[i].id, next.blocks[i].id);
    for (0..8) |i| try expect(e.blocks[29 + i].id, next.blocks[38 + i].id);
    // Same last 2K IDs, but the terminal input took the verifier path.
    try std.testing.expect(!std.mem.eql(u8, &e.blocks[45].id, &next.blocks[29].id));
    ids[3000] += 1;
    const fork = try Entry.init(a, h, try a.dupe(u32, ids), true);
    defer fork.deinit(a);
    try expect(next.blocks[0].id, fork.blocks[0].id);
    for (next.blocks[1..], fork.blocks[1..]) |x, y| try std.testing.expect(!std.mem.eql(u8, &x.id, &y.id));
}

test "Glimmer SSD plans the full 1M context and shares unchanged stripes on a question edit" {
    // 256 generated tokens left room for 511 complete stripes and a
    // 1,792-token terminal tail. No spare stripe for an undo window.
    const a = std.testing.allocator;
    const n = c.context - 256;
    const ids = try a.alloc(u32, n);
    defer a.free(ids);
    @memset(ids, 42);
    var h = Header{ .identity = 7, .count = n, .checkpoint = n - 1, .best = 17 };
    try std.testing.expect(h.valid(true));
    const original = try Entry.init(a, h, try a.dupe(u32, ids), false);
    defer original.deinit(a);
    try std.testing.expectEqual(519, original.blocks.len);
    try std.testing.expectEqual(n, original.match(ids, true));
    var read: u64 = 0;
    for (original.blocks) |b| read += b.bytes() + 8;
    try std.testing.expectEqual(14_108_998_328, read);
    try std.testing.expectEqual(14_113_191_632, read + original.indexBytes());

    ids[n - 48] += 1;
    h.best += 1;
    try std.testing.expectEqual(1_048_256, original.match(ids, true));
    const edited = try Entry.init(a, h, try a.dupe(u32, ids), false);
    defer edited.deinit(a);
    var added: u64 = edited.indexBytes();
    for (original.blocks, edited.blocks, 0..) |old, new, i| {
        const shared = std.mem.eql(u8, &old.id, &new.id);
        try std.testing.expectEqual(i < 511 + 3, shared);
        if (!shared) added += new.bytes() + 8;
    }
    try std.testing.expectEqual(100_017_856, added);
}

test "Glimmer SSD recovers only complete manifests and prunes unreferenced chunks under quota" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.setPermissions(io, .fromMode(0o700));
    var model: gl.Model = undefined;
    model.draft = null;
    model.cache_retries = false;
    var d = Disk{ .io = io, .a = a, .dir = try tmp.dir.openDir(io, ".", .{ .iterate = true }), .identity = 7, .model = &model, .batch = null, .limit = 140 << 20 };
    defer d.releaseIndex();
    // Sparse stand-ins keep recovery tests independent of Metal and SSD speed.
    for ([_]u32{ c.chunk, 2 * c.chunk, 3 * c.chunk }) |n| {
        const ids = try a.alloc(u32, n);
        @memset(ids, 1);
        const h = Header{ .identity = 7, .count = n, .checkpoint = n, .best = c.vocab };
        const e = try Entry.init(a, h, ids, false);
        defer e.deinit(a);
        for (e.blocks) |b| {
            const f = try d.dir.createFile(io, &name(b.id, ".bin"), .{});
            defer f.close(io);
            try f.setLength(io, b.bytes() + 8);
        }
        try d.publish(e.id, ".idx", std.mem.asBytes(&h), std.mem.sliceAsBytes(ids));
        if (n == 3 * c.chunk) try d.dir.deleteFile(io, &name(e.blocks[2].id, ".bin"));
    }
    const orphan = name(@splat(1), ".tmp");
    try d.dir.writeFile(io, .{ .sub_path = &orphan, .data = "incomplete" });
    try d.recover();
    try std.testing.expectError(error.FileNotFound, d.dir.statFile(io, &orphan, .{}));
    try std.testing.expectEqual(1, d.entries.items.len);
    const kept = d.entries.items[0];
    d.mutex.lockUncancelable(io);
    const view = d.usage();
    d.mutex.unlock(io);
    try std.testing.expectEqual(d.used, view.bytes);
    try std.testing.expectEqual(1, view.entries);
    try std.testing.expect(kept.ids.len <= 2 * c.chunk and d.used <= d.limit);
    try std.testing.expectEqual(kept.blocks.len, d.refs.count());
    for (kept.blocks) |b| try std.testing.expectEqual(b.bytes() + 8, (try d.dir.statFile(io, &name(b.id, ".bin"), .{})).size);
    d.dropBlock(kept.blocks[0].id);
    try std.testing.expectEqual(0, d.usage().bytes);
    try std.testing.expectEqual(0, d.usage().entries);
    try std.testing.expectEqual(0, d.used);
    var it = d.dir.iterate();
    try std.testing.expect(try it.next(io) == null);
}

test "Glimmer SSD can restart with an undeletable block during and after quota recovery" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var model: gl.Model = undefined;
    model.draft = null;
    model.cache_retries = false;
    const h = Header{ .identity = 7, .count = c.chunk, .checkpoint = c.chunk, .best = c.vocab };
    const ids = [_]u32{1} ** c.chunk;
    const e = try Entry.init(a, h, try a.dupe(u32, &ids), false);
    defer e.deinit(a);
    const dir = try Reject.openPrivate(io, tmp.dir, "cache");
    defer dir.close(io);
    var blocks: u64 = 0;
    for (e.blocks) |b| {
        const f = try dir.createFile(io, &name(b.id, ".bin"), .{});
        defer f.close(io);
        try f.setLength(io, b.bytes() + 8);
        blocks += b.bytes() + 8;
    }
    try dir.writeFile(io, .{ .sub_path = &name(e.id, ".idx"), .data = std.mem.asBytes(&h) ++ std.mem.asBytes(&ids) });

    // Allow the manifest unlink but deny the block unlinks, even as root.
    var ops = io.vtable.*;
    ops.dirDeleteFile = struct {
        fn remove(ctx: ?*anyopaque, parent: Io.Dir, path: []const u8) Io.Dir.DeleteFileError!void {
            if (std.mem.endsWith(u8, path, ".bin")) return error.PermissionDenied;
            return std.testing.io.vtable.dirDeleteFile(ctx, parent, path);
        }
    }.remove;
    var denied = io;
    denied.vtable = &ops;
    // First boot trims to a lower quota. Second boot finds only orphans.
    // A further restart after fixing permissions reclaims the bytes.
    for ([_]Io{ denied, denied, io }, 0..) |runtime, i| {
        var d = Disk{ .io = runtime, .a = a, .dir = try dir.openDir(io, ".", .{ .iterate = true }), .identity = 7, .model = &model, .batch = null, .limit = 1 };
        defer d.releaseIndex();
        try d.recover();
        try std.testing.expectEqual(i != 2, d.cleanup_failed.load(.monotonic));
        try std.testing.expectEqual(if (i == 2) 0 else blocks, d.used);
        try std.testing.expectEqual(0, d.entries.items.len);
    }
}

test "Glimmer SSD stops eviction and keeps the charge if a block cannot be removed" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var d = Disk{ .io = io, .a = a, .dir = try Reject.openPrivate(io, tmp.dir, "cache"), .identity = 7, .model = undefined, .batch = null, .limit = 1 };
    defer d.releaseIndex();
    const ids = [_]u32{1} ** c.chunk;
    const h = Header{ .identity = 7, .count = c.chunk, .checkpoint = c.chunk, .best = c.vocab };
    const e = try Entry.init(a, h, try a.dupe(u32, &ids), false);
    try d.entries.append(a, e);
    try d.retain(e);
    // A directory cannot be unlinked as a file, even by a privileged test
    // runner. The other missing blocks should release their full charge.
    const stuck = e.blocks[0];
    try d.dir.createDir(io, &name(stuck.id, ".bin"), .fromMode(0o700));
    try std.testing.expectError(error.CacheCleanupFailed, d.trim(0));
    try std.testing.expectEqual(stuck.bytes() + 8, d.used);
    try std.testing.expect(d.cleanup_failed.load(.monotonic));
}

test "Glimmer SSD stops at a transfer boundary when the client disconnects" {
    const t = std.testing;
    var pair: [2]std.posix.fd_t = undefined;
    try t.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &pair));
    defer _ = std.c.close(pair[0]);
    var stats = Stats{ .client = pair[0] };
    try stats.checkClient();
    _ = std.c.close(pair[1]);

    const b = Block{ .id = @splat(1), .start = 0, .rows = c.chunk, .stripe = 0 };
    var disk: Disk = undefined;
    var s: gl.State = undefined;
    // No device or directory is available. A canceled transfer must
    // neither submit a command nor start an I/O future.
    try t.expectError(error.Canceled, disk.move(&s, &.{b}, false, &stats));
    try t.expectError(error.Canceled, disk.move(&s, &.{b}, true, &stats));
    try t.expectError(error.Canceled, disk.move(&s, &.{}, true, &stats));
    try t.expectEqual(0, stats.read + stats.written);
}

test "Glimmer SSD detects damage before exposing the buffer" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var d = Disk{ .io = io, .a = std.testing.allocator, .dir = tmp.dir, .identity = 0, .model = undefined, .batch = null, .limit = 1 << 30 };
    const id: Key = @splat(4);
    var data: [65536]u8 = undefined;
    io.random(&data);
    try tmp.dir.setPermissions(io, .fromMode(0o755));
    try std.testing.expectError(error.NeedPrivateDirectory, d.transfer(id, &data, true));
    try tmp.dir.setPermissions(io, .fromMode(0o700));
    try d.transfer(id, &data, true);
    var result: [data.len]u8 = undefined;
    try d.transfer(id, &result, false);
    try std.testing.expectEqualSlices(u8, &data, &result);
    const f = try tmp.dir.openFile(io, &name(id, ".bin"), .{ .mode = .read_write });
    defer f.close(io);
    try std.testing.expectEqual(0o600, (try f.stat(io)).permissions.toMode() & 0o777);
    try f.writePositionalAll(io, &.{data[917] ^ 1}, 917);
    try std.testing.expectError(error.CorruptChunk, d.transfer(id, &result, false));
    try f.setLength(io, result.len);
    try std.testing.expectError(error.CorruptChunk, d.transfer(id, &result, false));
}

test "Glimmer SSD refuses an image even when its tag is reused after restart" {
    const image = @import("../model/glimmer/image.zig");
    const a = std.testing.allocator;
    const n = 2600;
    var prompt = [_]u32{42} ** n;
    prompt[100] = image.start_id;
    @memset(prompt[101..613], image.patch_id);
    prompt[613] = image.end_id;
    var dim = image.Image{ .bytes = "", .kind = .png, .key = .{ .digest = .{11} ** 32, .grid = .{ .width = 896, .height = 448, .cols = 32, .rows = 16 } } };
    var first: image.Registry = .{};
    var second: image.Registry = .{};
    var indexes: [1]usize = undefined;
    var saved = prompt;
    var same_session = prompt;
    var after_restart = prompt;
    try first.bind(&saved, &.{dim}, &indexes);
    dim.key.digest = .{22} ** 32;
    try first.bind(&same_session, &.{dim}, &indexes);
    try second.bind(&after_restart, &.{dim}, &indexes);
    const h = Header{ .identity = 123, .count = n, .checkpoint = n - 1, .best = 10 };
    try std.testing.expect(h.valid(true));
    try std.testing.expect(!std.mem.eql(u32, &saved, &same_session));
    try std.testing.expectEqualSlices(u32, &saved, &after_restart);
    try std.testing.expect(!textOnly(&prompt));
    try std.testing.expectError(error.InvalidIndex, Entry.init(a, h, &saved, true));
    // Both operations must exit before touching even the disk mutex.
    var d: Disk = undefined;
    var s: gl.State = undefined;
    s.prefix = &saved;
    s.checkpoint = n - 1;
    s.retry = null;
    var stats: Stats = .{};
    d.save(&s, &stats);
    try d.restore(&s, &after_restart, &.{}, &stats);
    try std.testing.expectEqual(Stats{}, stats);
    @memset(&saved, 42);
    saved[43] = image.Registry.first_tag;
    try std.testing.expect(!textOnly(&saved));
    saved[43] = c.vocab - 1;
    try std.testing.expect(textOnly(&saved));
}

test "Glimmer reserves one SSD staging set across all streams including vision" {
    try std.testing.expectEqual(104 << 20, staging_bytes);
    const cap = c.default_context_tokens;
    for ([_]usize{ 1, c.max_streams }) |streams| {
        for ([_]bool{ false, true }) |vision| {
            var cfg = gl.Config{
                .capacity = cap,
                .cache_tokens = cap,
                .streams = streams,
                .kv_pool_tokens = cap,
                .vision = vision,
                .cache_retries = true,
            };
            const ram = gl.memory(29_597_008_896, 3_042_728_448, cfg);
            cfg.disk_staging_bytes = staging_bytes;
            const disk = gl.memory(29_597_008_896, 3_042_728_448, cfg);
            try std.testing.expectEqual(ram.total() + staging_bytes, disk.total());
            try std.testing.expectEqual(ram.states, disk.states);
            try std.testing.expectEqual(ram.weights, disk.weights);
        }
    }
}

test "Glimmer SSD restart rejects a manifest with process-local tags before accepting its blocks" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.setPermissions(io, .fromMode(0o700));
    var model: gl.Model = undefined;
    model.cache_retries = false;
    model.draft = null;
    var d = Disk{ .io = io, .a = a, .dir = try tmp.dir.openDir(io, ".", .{ .iterate = true }), .identity = 7, .model = &model, .batch = null, .limit = 1 << 30 };
    defer d.releaseIndex();
    const h = Header{ .identity = 7, .count = c.chunk, .checkpoint = c.chunk, .best = c.vocab };
    var ids = [_]u32{42} ** c.chunk;
    ids[c.chunk - 1] = @import("../model/glimmer/image.zig").Registry.first_tag;
    const bad = key(std.mem.asBytes(&h), std.mem.sliceAsBytes(&ids));
    try d.publish(bad, ".idx", std.mem.asBytes(&h), std.mem.sliceAsBytes(&ids));
    try std.testing.expectError(error.InvalidIndex, d.readIndex(bad));
    try d.recover();
    try std.testing.expectEqual(0, d.entries.items.len);
    try std.testing.expectError(error.FileNotFound, d.dir.statFile(io, &name(bad, ".idx"), .{}));
}
