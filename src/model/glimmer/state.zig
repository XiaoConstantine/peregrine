//! Per-session KV. Global keys/values append linearly. A sliding layer
//! needs just the last 2048 rows plus space for the next chunk. A third
//! window allows compaction without an overlapping GPU copy or a fence
//! after every token. Rejected proposals never overwrite a live row.
const std = @import("std");
const m = @import("../../runtime/metal.zig");
const c = @import("config.zig");
const gpu = @import("kernels.zig");
const B = m.Buffer;
const A = std.mem.Allocator;

const globals = c.layers / 4;
const planes = 2 * (c.layers - globals);
const slots = 2 * c.window + c.chunk;
const row_bytes = c.kv * 2;
pub const feature_width = c.taps.len * c.dim;
pub const feature_bytes = feature_width * 2;
pub const per_token = 2 * globals * row_bytes;
const snapshot_size = planes * c.window * row_bytes;

pub fn bytes(capacity: usize, cache: bool, capture: bool) usize {
    return capacity * per_token + planes * slots * row_bytes +
        (if (cache) @as(usize, snapshot_size) else 0) +
        (if (capture) @as(usize, feature_bytes) * (slots + @as(usize, @intFromBool(cache)) * c.window) else 0) +
        c.proposals * (c.vocab * 2 + 4);
}

/// A prepared block can be committed partially only for a decode-style
/// product. Matrices used for prompt prefill always commit in full.
pub const Position = struct {
    length: usize = 0,
    cursor: usize = 0,
    rotation: usize = 0,

    pub fn advanced(self: Position, n: usize, path: gpu.Path) Position {
        const length = self.length + n;
        return .{
            .length = length,
            .cursor = self.cursor + n,
            .rotation = if (path == .prefill and n > 1) @min(length, c.window) % c.window else (self.rotation + n) % c.window,
        };
    }

    pub fn compacted(self: Position) Position {
        if (self.cursor < 2 * c.window) return self;
        var out = self;
        out.cursor = c.window;
        return out;
    }
};

const slot_bytes = slots * row_bytes;

pub const State = struct {
    a: A,
    device: *m.Device,
    capacity: usize,
    pos: Position = .{},
    local: B,
    global: [globals * 2]B,
    features: ?B,
    logits: B,
    best: B,
    frozen: ?B,
    frozen_features: ?B,
    prefix: []u32,
    checkpoint: usize = 0,
    pending_path: ?struct { shift: usize, rows: usize } = null,
    limit: usize,
    owns: std.ArrayList(B),
    epoch: usize = 0,

    pub fn init(a: A, dev: *m.Device, capacity: usize, budget: usize, capture: bool) !State {
        if (capacity == 0 or capacity > c.context) return error.InvalidContext;
        const limit = @min(budget, capacity - 1) / c.chunk * c.chunk;
        var owns: std.ArrayList(B) = .empty;
        try owns.ensureTotalCapacity(a, 2 * globals + 6);
        errdefer {
            for (owns.items) |*b| b.destroy();
            owns.deinit(a);
        }
        const allocate = struct {
            fn add(list: *std.ArrayList(B), d: *m.Device, n: usize, shared: bool) !B {
                const buf = if (shared) try d.createSharedBuffer(n) else try d.createPrivateBuffer(n);
                list.appendAssumeCapacity(buf);
                return buf;
            }
        }.add;
        var global: [globals * 2]B = undefined;
        for (&global) |*b| b.* = try allocate(&owns, dev, capacity * row_bytes, false);
        const local = try allocate(&owns, dev, planes * slots * row_bytes, false);
        const features = if (capture) try allocate(&owns, dev, slots * feature_bytes, false) else null;
        const frozen = if (limit > 0) try allocate(&owns, dev, snapshot_size, false) else null;
        const frozen_features = if (capture and limit > 0) try allocate(&owns, dev, c.window * feature_bytes, false) else null;
        const logits = try allocate(&owns, dev, c.proposals * c.vocab * 2, true);
        const best = try allocate(&owns, dev, c.proposals * 4, true);
        return .{
            .a = a,
            .device = dev,
            .capacity = capacity,
            .global = global,
            .local = local,
            .features = features,
            .logits = logits,
            .best = best,
            .frozen = frozen,
            .frozen_features = frozen_features,
            .prefix = try a.alloc(u32, limit),
            .limit = limit,
            .owns = owns,
        };
    }

    pub fn deinit(self: *State) void {
        for (self.owns.items) |*buf| buf.destroy();
        self.owns.deinit(self.a);
        self.a.free(self.prefix);
        self.* = undefined;
    }

    pub fn kv(self: *const State, layer: usize) gpu.KV {
        if (!c.local(layer)) {
            const i = 2 * (layer / 4);
            return .{ .keys = self.global[i], .values = self.global[i + 1] };
        }
        const i = 2 * (layer - layer / 4);
        return .{ .keys = self.local, .values = self.local, .k = i * slot_bytes, .v = (i + 1) * slot_bytes };
    }

    pub fn prepare(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, n: usize) !Position {
        if (n == 0 or n > c.chunk or n > self.capacity - self.pos.length) return error.ContextExceeded;
        // An accepted alternate path is a contiguous run after the
        // main proposal. Move only its accepted rows. Copy forward in
        // steps no larger than the shift so a run may overlap itself.
        if (self.pending_path) |path| {
            const shift = path.shift;
            std.debug.assert(self.pos.length + shift <= self.capacity);
            var rest = path.rows;
            while (rest != 0) {
                const dst = self.pos.length - rest;
                const start = self.pos.cursor - rest;
                const take = @min(rest, shift);
                for (self.global) |g| try k.copy(ws, g, g, (dst + shift) * row_bytes, dst * row_bytes, take * row_bytes, 0, 0, 1);
                try k.copy(ws, self.local, self.local, (start + shift) * row_bytes, start * row_bytes, take * row_bytes, slot_bytes, slot_bytes, planes);
                const f = self.features.?;
                try k.copy(ws, f, f, (start + shift) * feature_bytes, start * feature_bytes, take * feature_bytes, 0, 0, 1);
                ws.barrier();
                rest -= take;
            }
            self.pending_path = null;
        }
        const pos = self.pos.compacted();
        if (pos.cursor != self.pos.cursor) {
            const start = self.pos.cursor - c.window;
            try k.copy(ws, self.local, self.local, start * row_bytes, 0, c.window * row_bytes, slots * row_bytes, slots * row_bytes, planes);
            if (self.features) |b| try k.copy(ws, b, b, start * feature_bytes, 0, c.window * feature_bytes, 0, 0, 1);
            ws.barrier();
        }
        return pos;
    }

    pub fn restorePoint(self: *const State, ids: []const u32) usize {
        const n = self.checkpoint;
        return if (n > 0 and n < ids.len and std.mem.eql(u32, ids[0..n], self.prefix[0..n])) n else 0;
    }

    /// The global prefix is immutable while its local snapshot is valid.
    /// Drop that snapshot before the first write of a different prompt.
    pub fn restore(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, ids: []const u32) !usize {
        self.pending_path = null;
        const n = self.restorePoint(ids);
        self.epoch +%= 1;
        if (n == 0) {
            self.checkpoint = 0;
            self.pos = .{};
        } else {
            try k.copy(ws, self.frozen.?, self.local, 0, 0, c.window * row_bytes, c.window * row_bytes, slots * row_bytes, planes);
            if (self.frozen_features) |b| try k.copy(ws, b, self.features.?, 0, 0, c.window * feature_bytes, 0, 0, 1);
            self.pos = .{ .cursor = c.window, .length = n };
            ws.barrier();
        }
        return n;
    }

    pub fn savePoint(self: *const State, n: usize) usize {
        return @min(n -| 1, self.limit) / c.chunk * c.chunk;
    }

    pub fn save(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, ids: []const u32, pos: Position) !void {
        std.debug.assert(pos.length > 0 and pos.length == self.savePoint(ids.len));
        const start = pos.cursor - c.window;
        try k.copy(ws, self.local, self.frozen.?, start * row_bytes, 0, c.window * row_bytes, slots * row_bytes, c.window * row_bytes, planes);
        if (self.frozen_features) |b| try k.copy(ws, self.features.?, b, start * feature_bytes, 0, c.window * feature_bytes, 0, 0, 1);
        @memcpy(self.prefix[0..pos.length], ids[0..pos.length]);
        self.checkpoint = pos.length;
    }

    pub fn row(self: *State, i: usize) []u16 {
        return self.logits.slice(u16)[i * c.vocab ..][0..c.vocab];
    }

    pub fn greedy(self: *State, i: usize) u32 {
        return self.best.slice(u32)[i];
    }
};

test "Glimmer compaction never aliases the live window, including speculative rejection" {
    var p: Position = .{};
    for ([_]usize{ 2048, 2048, 2048, 1387 }) |n| {
        p = p.compacted().advanced(n, .prefill);
    }
    try std.testing.expectEqual(0, p.rotation);
    for (0..10000) |i| {
        const n = i % 16 + 1;
        const ready = p.compacted();
        if (ready.cursor != p.cursor) try std.testing.expect(p.cursor - c.window >= ready.cursor);
        try std.testing.expect(ready.cursor + 16 <= slots);
        try std.testing.expect(ready.cursor >= c.window);
        const old = p;
        p = ready.advanced(n, .verify);
        try std.testing.expectEqual(old.length + n, p.length);
        try std.testing.expectEqual((old.rotation + n) % c.window, p.rotation);
    }
}

test "Glimmer long contexts grow by exactly thirteen KV pairs per token" {
    try std.testing.expectEqual(13 * 1024, per_token);
    try std.testing.expectEqual(13 * 1024 * 8192, bytes(16384, true, true) - bytes(8192, true, true));
    try std.testing.expectEqual(78 << 20, bytes(8192, true, false) - bytes(8192, false, false));
}
