//! Qwen4-35B-A3B greedy generation on mlx-lm's generate_step schedule (mlx-lm
//! qwen4_exp Model and the argmax sampler). `prefill` runs all prompt tokens
//! but the last as calls of up to 2048 rows that only fill the caches;
//! `step` feeds one token, and `decode` runs steps, each encoded while the
//! one before runs. Both run the embedding tiled to 4 hyper streams,
//! 40 layers of hyper mix, GDN or sparse attention, inject, hyper mix, MoE,
//! inject (PLE first on its layer); a step then adds the final mixer,
//! lm_head, and argmax of logits - logsumexp(logits). Each decode step
//! uses one command buffer. Ultra prefill submits four layers at a time.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const safetensors = @import("../safetensors.zig");
const inv = @import("inventory.zig");
const Sampler = @import("sampling.zig").Sampler;
const Selection = @import("sampling.zig").Selection;
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const hyper = @import("hyper.zig");
const gdn = @import("gdn.zig");
const attention = @import("attention.zig");
const moe = @import("moe.zig");
const ple = @import("ple.zig");
const lookup = @import("lookup.zig");
const gpu = @import("gpu.zig");
const Inputs = @import("prepared.zig").Inputs;

const head_threads = 1024;
/// generate_step's prefill_step_size.
const prefill_step = 2048;

/// Attention hyper-connection outputs after target layers 19,23,27,31,35.
/// A verification round writes provisional rows in order. Only its committed
/// prefix can be appended to the draft's context.
pub const Capture = struct {
    pipeline: metal.Pipeline,
    buffer: metal.Buffer,
    origin: u32,

    const row_bytes = inv.hidden * 5 * 2;

    fn features(self: Capture, from: u32, to: u32) []u8 {
        return self.buffer.slice(u8)[@as(usize, from -| self.origin) * row_bytes .. @as(usize, to -| self.origin) * row_bytes];
    }

    pub fn collect(self: Capture, ws: *metal.Workspace, i: usize, x: metal.Buffer, start: u32, count: u32) !void {
        return self.collectAt(ws, i, x, start, count, 0);
    }

    pub fn collectAt(self: Capture, ws: *metal.Workspace, i: usize, x: metal.Buffer, start: u32, count: u32, first: u32) !void {
        if (i < 20 or i > 36 or i % 4 != 0 or start + count <= self.origin) return;
        const skip = self.origin -| start;
        const r = start -| self.origin;
        const rows = count - skip;
        const width = inv.hidden * 5;
        if (@as(usize, r + rows) * width * 2 > self.buffer.length) return error.InvalidCaptureRange;
        const offset = try ws.u32buf(r * (width / 4) + @as(u32, @intCast((i - 20) / 4)) * (inv.hidden / 4));
        try ws.cmd.dispatchThreadgroups3D(self.pipeline, &.{
            .{ .index = 0, .buffer = x, .offset = (first + skip) * inv.hidden * 2 }, .{ .index = 1, .buffer = self.buffer }, .{ .index = 2, .buffer = offset },
        }, .{ .x = rows * 4 }, .{ .x = 128 });
    }
};

// Use the exact verifier's projections and expert grouping for independent
// decode streams too. Only the matrix rows are shared. Each stream keeps
// its own attention, recurrence, token selection and next-step history.
const BatchKernels = struct {
    prepared: Inputs,
    groups: moe.Groups,
    fork: metal.Pipeline,

    fn init(device: *metal.Device, lib: metal.Library) !BatchKernels {
        var queue = try device.createQueue();
        defer queue.destroy();
        var prepared = try Inputs.init(device, lib, &queue);
        errdefer prepared.deinit();
        var fork = try device.createPipeline(lib, "qwen4_fork_buffer");
        errdefer fork.destroy();
        return .{ .prepared = prepared, .groups = try moe.Groups.initBatch(device, lib), .fork = fork };
    }

    fn deinit(self: *BatchKernels) void {
        self.fork.destroy();
        self.groups.deinit();
        self.prepared.deinit();
    }
};

pub const Pipelines = struct {
    batch: ?BatchKernels = null,
    hyper: hyper.Pipelines,
    gdn: gdn.Pipelines,
    attention: attention.Pipelines,
    moe: moe.Pipelines,
    ple: ple.Pipelines,
    linear: linear.Pipelines,
    embed: metal.Pipeline,
    lse_tiles: metal.Pipeline,
    arg_tiles: metal.Pipeline,
    arg_merge: metal.Pipeline,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var h = try hyper.Pipelines.init(device, library);
        errdefer h.deinit();
        var g = try gdn.Pipelines.init(device, library);
        errdefer g.deinit();
        var a = try attention.Pipelines.init(device, library);
        errdefer a.deinit();
        var m = try moe.Pipelines.init(device, library);
        errdefer m.deinit();
        var pl = try ple.Pipelines.init(device, library);
        errdefer pl.deinit();
        var l = try linear.Pipelines.init(device, library);
        errdefer l.deinit();
        var embed = try device.createPipeline(library, "qwen4_embed_bf16");
        errdefer embed.destroy();
        var lse_tiles = try device.createPipeline(library, "qwen4_lse_tiles");
        errdefer lse_tiles.destroy();
        var arg_tiles = try device.createPipeline(library, "qwen4_arg_tiles");
        errdefer arg_tiles.destroy();
        var arg_merge = try device.createPipeline(library, "qwen4_arg_merge");
        errdefer arg_merge.destroy();
        // We reproduce MLX's 1024-thread row in 32 independent groups.
        // Where MLX takes a narrower row the FP32 reductions may differ.
        if (lse_tiles.maxThreads() != head_threads) return error.UnsupportedDevice;
        return .{
            .hyper = h,
            .gdn = g,
            .attention = a,
            .moe = m,
            .ple = pl,
            .linear = l,
            .embed = embed,
            .lse_tiles = lse_tiles,
            .arg_tiles = arg_tiles,
            .arg_merge = arg_merge,
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.hyper.deinit();
        if (self.batch) |*b| b.deinit();
        self.gdn.deinit();
        self.attention.deinit();
        self.moe.deinit();
        self.ple.deinit();
        self.linear.deinit();
        self.embed.destroy();
        self.lse_tiles.destroy();
        self.arg_tiles.destroy();
        self.arg_merge.destroy();
    }
};

const LayerState = union(enum) {
    linear: gdn.State,
    sparse: attention.Cache,
};

/// One sequence's decode state for up to `capacity` tokens. A failed step
/// or prefill can leave earlier layers updated. Discard the state on any
/// GPU error. After a cancelled prefill, the only safe reuse is to rewind
/// to a saved, complete block boundary once all submissions have succeeded.
pub const State = struct {
    /// Set only for speculative lookahead. This non-owning destination
    /// belongs to the proposal model, never to a prefix snapshot.
    capture: ?Capture = null,
    hyper: metal.Buffer, // BF16 [4, 2048]
    x: metal.Buffer,
    y: metal.Buffer,
    inject: metal.Buffer,
    logits: metal.Buffer,
    lse: metal.Buffer,
    next: metal.Buffer, // u32 token, plus the two preceding ids on the GPU path
    layers: [inv.num_layers]LayerState,
    ple: ple.State,
    pos: u32 = 0,
    capacity: u32,

    /// The next GPU lookup reads this word directly. Publish a host
    /// choice before the successor can be submitted.
    pub fn choose(self: *State, selection: Selection, greedy: u32) u32 {
        if (!selection.needsHost()) return greedy;
        const token = selection.pick(self.logits.slice(u16)[0..inv.vocab], greedy);
        self.next.slice(u32)[0] = token;
        return token;
    }

    // The lookup kernel expects the current token and two predecessors,
    // most recent first. PLE history itself is in chronological order.
    fn lookupInput(self: *const State, id: u32) [3]u32 {
        return .{ id, self.ple.history[1], self.ple.history[0] };
    }

    const sparse_layers = inv.num_layers / 4;

    // At 512k and 1M, rotating through the layers can repeatedly fault
    // 10 or 20 GiB of KV back in between chunks. A single chunk never
    // revisits a layer, so skip the residency request on short cache hits.
    fn prefillResidency(self: *const State, device: *metal.Device, rows: usize) ?metal.Residency {
        if (self.capacity < 512 * 1024 or rows <= prefill_step) return null;
        var buffers: [3 * sparse_layers]metal.Buffer = undefined;
        var n: usize = 0;
        for (&self.layers) |*layer| switch (layer.*) {
            .linear => {},
            .sparse => |c| {
                buffers[n..][0..3].* = .{ c.keys, c.values, c.blocks };
                n += 3;
            },
        };
        std.debug.assert(n == buffers.len);
        return device.requestResidency(buffers.len, &buffers);
    }

    const kv_per_token = sparse_layers * (2 * inv.num_kv_heads * inv.head_dim * 2);
    /// Exact marginal cost at a complete four-token block boundary.
    pub const snapshot_per_token = kv_per_token + sparse_layers * attention.index_row / 4;

    /// Bytes `init` allocates, including bounded indexer windows. The
    /// block table rounds the capacity up to a whole row of 128 BF16s.
    pub fn sizeFor(capacity: u64) u64 {
        const fixed = (inv.hc_dim + 2 * inv.hidden + inv.hc_count) * 2;
        const windows = 2 * attention.index_row * @min(capacity, attention.index_window);
        return fixed + rolling_bytes + capacity * kv_per_token +
            sparse_layers * (windows + attention.blockBytes(capacity));
    }

    // State replaced on each token: logits, LSE, token/history, PLE and GDN.
    const rolling_bytes = (inv.vocab + 1) * 2 + 3 * @sizeOf(u32) + ple.conv_state_bytes +
        inv.num_layers / 4 * 3 * (gdn.conv_state_bytes + gdn.recurrent_state_bytes);

    /// Allocates without admission; sequences take Model.initState.
    fn init(device: *metal.Device, capacity: u32) !State {
        return allocate(device, capacity, null, .separate);
    }

    const Recurrence = enum { separate, shared };

    // A queued step shares working activations and append-only KV.
    // Logits, convolution and token history always have their own buffers.
    fn allocate(device: *metal.Device, capacity: u32, share: ?*const State, recurrence: Recurrence) !State {
        var self: State = if (share) |s| s.* else undefined;
        // Allocate initializes fields individually. Never inherit a tap
        // through a rolling state or leave it unset on a fresh request.
        self.capture = null;
        var owned_buf: [8 + 4 * inv.num_layers]metal.Buffer = undefined;
        var owned: std.ArrayList(metal.Buffer) = .initBuffer(&owned_buf);
        errdefer for (owned.items) |*b| b.destroy();
        const shared = struct {
            fn f(list: *std.ArrayList(metal.Buffer), d: *metal.Device, bytes: usize) !metal.Buffer {
                // Metal zeroes new buffers: every state starts at zero.
                const b = try d.createSharedBuffer(bytes);
                list.appendAssumeCapacity(b);
                return b;
            }
        }.f;
        if (share == null) {
            self.capacity = capacity;
            self.pos = 0;
            self.hyper = try shared(&owned, device, inv.hc_dim * 2);
            self.x = try shared(&owned, device, inv.hidden * 2);
            self.y = try shared(&owned, device, inv.hidden * 2);
            self.inject = try shared(&owned, device, inv.hc_count * 2);
        }
        self.logits = try shared(&owned, device, inv.vocab * 2);
        self.lse = try shared(&owned, device, 2);
        self.next = try shared(&owned, device, 3 * @sizeOf(u32));
        self.ple = .{ .conv = try shared(&owned, device, ple.conv_state_bytes) };
        const kv_bytes = @as(usize, inv.num_kv_heads) * capacity * inv.head_dim * 2;
        const index_bytes = @min(capacity, attention.index_window) * attention.index_row;
        for (&self.layers, 0..) |*layer, i| {
            if (share != null and !inv.isLinear(i)) continue;
            layer.* = if (inv.isLinear(i)) .{ .linear = .{
                .conv = try shared(&owned, device, gdn.conv_state_bytes),
                .recurrent = if (recurrence == .shared) share.?.layers[i].linear.recurrent else try shared(&owned, device, gdn.recurrent_state_bytes),
            } } else .{ .sparse = .{
                .keys = try shared(&owned, device, kv_bytes),
                .values = try shared(&owned, device, kv_bytes),
                .index_keys = try shared(&owned, device, index_bytes),
                .index_values = try shared(&owned, device, index_bytes),
                .blocks = try shared(&owned, device, attention.blockBytes(capacity)),
                .capacity = capacity,
            } };
        }
        return self;
    }

    /// The bytes a snapshot at `pos` holds.
    pub fn snapshotBytes(pos: u32) usize {
        const linear_layers = inv.num_layers / 4 * 3;
        const block_rows = pos / 4 + pos % 4;
        return ple.conv_state_bytes + linear_layers * (gdn.conv_state_bytes + gdn.recurrent_state_bytes) +
            @as(usize, pos) * kv_per_token + block_rows * attention.index_row * sparse_layers;
    }

    /// A host copy of what carries over between calls at the current
    /// position: the PLE conv state and history, each GDN layer's conv and
    /// recurrent state, and each attention layer's first `pos` rows of keys,
    /// values and indexer keys. The rest of the state is rewritten by every
    /// call. Take it only between calls, after a successful one.
    pub fn snapshot(self: *const State, gpa: std.mem.Allocator) !Snapshot {
        return self.snapshotInterleaved(gpa, {});
    }

    /// As snapshot(), with a progress hook between buffers so a
    /// long host copy need not block unrelated streams on the same worker.
    pub fn snapshotInterleaved(self: *const State, gpa: std.mem.Allocator, progress: anytype) !Snapshot {
        const bytes = try gpa.alloc(u8, snapshotBytes(self.pos));
        errdefer gpa.free(bytes);
        try self.copyPersistent(bytes, .save, progress, null);
        return .{ .pos = self.pos, .history = self.ple.history, .bytes = bytes };
    }

    /// Consume the previous in-memory checkpoint of this same token prefix.
    /// Only the mutable state and the newly appended KV range need copying.
    pub fn extendSnapshot(self: *const State, gpa: std.mem.Allocator, previous: ?Snapshot, progress: anytype) !Snapshot {
        var snap = previous orelse Snapshot{ .pos = 0, .history = undefined, .bytes = try gpa.alloc(u8, snapshotBytes(0)) };
        errdefer snap.deinit(gpa);
        std.debug.assert(self.pos > snap.pos and self.pos % snapshot_step == 0);
        std.debug.assert(snap.bytes.len == snapshotBytes(0) and snap.pos % snapshot_step == 0);
        var rolling = self.*;
        rolling.pos = 0;
        try rolling.copyPersistent(snap.bytes, .save, progress, null);
        try snap.kv.ensureUnusedCapacity(gpa, 1);
        const added = try gpa.alloc(u8, @as(usize, self.pos - snap.pos) * snapshot_per_token);
        errdefer gpa.free(added);
        try self.copyPersistent(added, .save, progress, snap.pos);
        snap.kv.appendAssumeCapacity(added);
        snap.pos = self.pos;
        snap.history = self.ple.history;
        return snap;
    }

    /// Puts `snap` into this fresh state, which must not have run.
    pub fn restore(self: *State, snap: *const Snapshot) !void {
        return self.restoreInterleaved(snap, {});
    }

    /// As restore(), with the same copy progress hook as snapshotInterleaved().
    pub fn restoreInterleaved(self: *State, snap: *const Snapshot, progress: anytype) !void {
        if (self.pos != 0) return error.StateNotFresh;
        if (snap.pos > self.capacity) return error.ContextFull;
        if (!snap.validSize()) return error.InvalidSnapshot;
        self.pos = if (snap.kv.items.len == 0) snap.pos else 0;
        self.ple.history = snap.history;
        try self.copyPersistent(snap.bytes, .load, progress, null);
        for (snap.kv.items) |block| {
            const start = self.pos;
            self.pos += @intCast(block.len / snapshot_per_token);
            try self.copyPersistent(block, .load, progress, start);
        }
    }

    /// Keep the mutable part of a checkpoint while this sequence appends
    /// KV rows. At a complete block boundary all earlier keys are immutable.
    pub fn snapshotRolling(self: *const State, gpa: std.mem.Allocator) !Snapshot {
        var rolling = self.*;
        rolling.pos = 0;
        return rolling.snapshot(gpa);
    }

    /// Whether a sequence that has advanced to `end` can rewind to `pos`.
    pub fn canRewind(pos: usize, end: usize) bool {
        return pos <= end and (pos % 4 == 0 or end - pos + pos % 4 <= attention.index_window);
    }

    /// Only for a rolling snapshot of this same sequence, after the last
    /// decode command retires. If the checkpoint is inside a four-row
    /// block, its unpooled keys must still be in the indexer's window.
    pub fn rewind(self: *State, pos: u32, rolling: *const Snapshot) void {
        std.debug.assert(rolling.pos == 0 and canRewind(pos, self.pos));
        self.capture = null;
        self.pos = 0;
        self.restore(rolling) catch unreachable;
        self.pos = pos;
    }

    fn copyPersistent(self: *const State, bytes: []u8, dir: enum { save, load }, progress: anytype, kv_start: ?u32) !void {
        var copy = struct {
            host: []u8,
            direction: @TypeOf(dir),
            hook: @TypeOf(progress),
            at: usize = 0,

            pub fn transfer(c: *@This(), buffer: []u8) !void {
                var rest = buffer;
                while (rest.len != 0) {
                    const before = c.at;
                    // At 1M even a single KV head spans 512 MiB.
                    const n = @min(rest.len, 32 << 20);
                    const h = c.host[before..][0..n];
                    if (c.direction == .save) @memcpy(h, rest[0..n]) else @memcpy(rest[0..n], h);
                    c.at += n;
                    rest = rest[n..];
                    if (@TypeOf(c.hook) != void) try c.hook.afterCacheCopy(before, c.at);
                }
            }
        }{ .host = bytes, .direction = dir, .hook = progress };
        try self.transferRange(self.pos, kv_start, &copy);
        std.debug.assert(copy.at == bytes.len);
    }

    /// Walk the persistent bytes in one order for both host copies and
    /// file I/O. No backing buffer needs to be as large as the snapshot.
    pub fn transferSnapshot(self: *const State, pos: u32, stream: anytype) !void {
        return self.transferRange(pos, null, stream);
    }

    // A null start preserves the contiguous snapshot and SSD format. An
    // explicit offset selects only complete, append-only KV rows.
    fn transferRange(self: *const State, pos: u32, kv_start: ?u32, stream: anytype) !void {
        const start = kv_start orelse 0;
        std.debug.assert(start <= pos and pos <= self.capacity);
        if (kv_start == null) try stream.transfer(self.ple.conv.slice(u8)[0..ple.conv_state_bytes]);
        const row = inv.head_dim * 2;
        for (&self.layers) |*layer| switch (layer.*) {
            .linear => |s| {
                if (kv_start != null) continue;
                try stream.transfer(s.conv.slice(u8)[0..gdn.conv_state_bytes]);
                try stream.transfer(s.recurrent.slice(u8)[0..gdn.recurrent_state_bytes]);
            },
            // Keys and values are [kv_heads, capacity, head_dim].
            .sparse => |c| {
                if (pos == 0) continue;
                for ([_]metal.Buffer{ c.keys, c.values }) |b| for (0..inv.num_kv_heads) |h| {
                    try stream.transfer(b.slice(u8)[h * c.capacity * row ..][start * row .. pos * row]);
                };
                // Completed blocks never need their raw projections again.
                // At most three unpooled rows can carry into a later step.
                if (pos >= 4) try stream.transfer(c.blocks.slice(u8)[start / 4 * attention.index_row .. pos / 4 * attention.index_row]);
                if (pos % 4 != 0) {
                    const first = (pos - pos % 4) % attention.index_window;
                    try stream.transfer(c.index_keys.slice(u8)[first * attention.index_row ..][0 .. pos % 4 * attention.index_row]);
                }
            },
        };
    }

    fn destroyRolling(self: *State, recurrence: Recurrence) void {
        for ([_]*metal.Buffer{ &self.logits, &self.lse, &self.next, &self.ple.conv }) |b| b.destroy();
        for (&self.layers) |*layer| switch (layer.*) {
            .linear => |*s| {
                s.conv.destroy();
                if (recurrence == .separate) s.recurrent.destroy();
            },
            .sparse => {},
        };
    }

    pub fn deinit(self: *State) void {
        self.destroyRolling(.separate);
        for ([_]*metal.Buffer{ &self.hyper, &self.x, &self.y, &self.inject }) |b| b.destroy();
        for (&self.layers) |*layer| switch (layer.*) {
            .linear => {},
            .sparse => |*c| {
                c.keys.destroy();
                c.values.destroy();
                c.index_keys.destroy();
                c.index_values.destroy();
                c.blocks.destroy();
            },
        };
    }
};

/// An optional continuation of the final prefill chunk, tied to one
/// idle State. Its KV rows and complete blocks never move. Decode can
/// overwrite the rolling state, up to three unpooled keys and draft taps.
/// Never put this in the shared RAM cache or on disk.
pub const PrefillTail = struct {
    rolling: Snapshot,
    end: u32,
    extra: []u8,

    fn partial(end: u32) usize {
        return end % 4 * attention.index_row * State.sparse_layers;
    }

    pub fn maxBytes() usize {
        return State.snapshotBytes(0) + partial(3) + prefill_step * Capture.row_bytes;
    }

    pub fn save(gpa: std.mem.Allocator, state: *const State) !PrefillTail {
        const end = state.pos;
        const base = end - end % prefill_step;
        std.debug.assert(base != 0 and end > base);
        const taps = if (state.capture) |tap| tap.features(base, end) else &.{};
        const raw = partial(end);
        const extra = try gpa.alloc(u8, raw + taps.len);
        errdefer gpa.free(extra);
        // An empty KV interval copies just the incomplete block's keys.
        if (raw != 0) try state.copyPersistent(extra[0..raw], .save, {}, end);
        @memcpy(extra[raw..], taps);
        return .{ .end = end, .rolling = try state.snapshotRolling(gpa), .extra = extra };
    }

    pub fn deinit(self: *PrefillTail, gpa: std.mem.Allocator) void {
        self.rolling.deinit(gpa);
        gpa.free(self.extra);
    }

    pub fn restore(self: *const PrefillTail, state: *State) bool {
        const base = self.end - self.end % prefill_step;
        std.debug.assert(base == state.pos and self.end <= state.capacity);
        const raw = partial(self.end);
        if (state.capture) |tap| {
            const dest = tap.features(base, self.end);
            // A short, undrafted request cannot seed a later draft unless
            // its rows have already fallen outside the new draft window.
            if (self.extra.len - raw < dest.len) return false;
            @memcpy(dest, self.extra[self.extra.len - dest.len ..]);
        }
        state.pos = 0;
        state.restore(&self.rolling) catch unreachable;
        state.pos = self.end;
        if (raw != 0) state.copyPersistent(self.extra[0..raw], .load, {}, self.end) catch unreachable;
        return true;
    }
};

/// A state's position and the host copy State.snapshot took.
pub const Snapshot = struct {
    pos: u32,
    history: [2]u32,
    bytes: []u8,
    // Empty for standalone and disk snapshots. Growing RAM checkpoints
    // keep one rolling copy in bytes and one KV allocation per extension.
    kv: std.ArrayList([]u8) = .empty,

    fn validSize(self: *const Snapshot) bool {
        if (self.kv.items.len == 0) return self.bytes.len == State.snapshotBytes(self.pos);
        if (self.bytes.len != State.snapshotBytes(0)) return false;
        var left: usize = self.pos;
        for (self.kv.items) |block| {
            if (block.len == 0 or block.len % (snapshot_step * State.snapshot_per_token) != 0) return false;
            const rows = block.len / State.snapshot_per_token;
            if (rows > left) return false;
            left -= rows;
        }
        return left == 0;
    }

    pub fn deinit(self: *Snapshot, gpa: std.mem.Allocator) void {
        for (self.kv.items) |block| gpa.free(block);
        self.kv.deinit(gpa);
        gpa.free(self.bytes);
    }
};

/// Prefill calls start at multiples of this many tokens, so a state
/// snapshotted at one continues exactly as a cold prefill would.
pub const snapshot_step = prefill_step;

pub const max_batch = gpu.max_batch;
pub const max_prompts = 4;

pub const max_segments = 16;
pub const max_segment = 512;

/// A short prompt or continuation, including the last token reserved for decode.
pub const Prompt = struct {
    state: *State,
    ids: []const u32,
    /// Optional state/question boundary. Only the projections and attention
    /// split here. Convolutions and the causal recurrence run straight through.
    split: u32 = 0,
    /// When a short prefix is cached in two parts, both must keep the
    /// full prefix's reduction schedule. Does not apply to the question.
    prefix_rows: u32 = 0,

    fn first(self: Prompt) linear.Segment {
        const rows: u32 = if (self.split != 0) self.split else @intCast(self.ids.len - 1);
        return .{ .rows = rows, .original = if (self.prefix_rows != 0) self.prefix_rows else rows };
    }
};

pub const Score = struct {
    state: *State,
    id: u32,
    labels: []const u32,
    logits: []f64,
};

const Lane = struct {
    src: *State,
    dst: *State,
    first: ?u32 = null,
    rows: u32 = 0,
    updates: ?gdn.Updates = null,

    fn input(self: Lane, ws: *metal.Workspace) !metal.Buffer {
        const id = self.first orelse return self.src.next;
        return ws.valueBuf([3]u32, self.src.lookupInput(id));
    }
};

/// One sequence may occupy a different row of each submitted batch.
/// The owner waits for all submitted work before deinit, even on a stop.
pub const DecodeStream = struct {
    state: *State,
    other: State,
    first: ?u32,
    pending: u8 = 0,
    recurrence: State.Recurrence,
    updates: ?gdn.Updates = null,

    const min_deferred_streams = 8;
    const update_bytes = inv.num_layers * 3 / 4 * gdn.update_bytes;

    pub fn init(device: *metal.Device, state: *State, first: u32) !DecodeStream {
        return create(device, state, first, .separate);
    }

    /// Use only for a request whose state will be discarded after decode.
    /// Wide workers can share a matrix between queued commands and defer
    /// materializing up to three updates. The CPU can consume the previous
    /// token and logits. Never snapshot or resume this terminal state.
    pub fn initTerminal(device: *metal.Device, state: *State, first: u32, width: usize) !DecodeStream {
        return create(device, state, first, if (width >= min_deferred_streams) .shared else .separate);
    }

    fn create(device: *metal.Device, state: *State, first: u32, recurrence: State.Recurrence) !DecodeStream {
        if (first >= inv.vocab) return error.InvalidToken;
        if (state.pos >= state.capacity) return error.ContextFull;
        var other = try State.allocate(device, state.capacity, state, recurrence);
        errdefer other.destroyRolling(recurrence);
        return .{
            .state = state,
            .other = other,
            .updates = if (recurrence == .shared) .{ .buffer = try device.createPrivateBuffer(update_bytes) } else null,
            .first = first,
            .recurrence = recurrence,
        };
    }

    pub fn deinit(self: *DecodeStream) void {
        if (self.updates) |*u| u.buffer.destroy();
        self.other.destroyRolling(self.recurrence);
    }

    fn lane(self: *DecodeStream, width: usize) !Lane {
        var l: Lane = switch (self.pending) {
            0 => .{ .src = self.state, .dst = &self.other, .first = self.first },
            1 => .{ .src = &self.other, .dst = self.state },
            else => return error.TooManyPendingSteps,
        };
        // Updates follow the stream across reordering and compaction.
        // Finish a started cycle even if the batch shrinks to one.
        if (self.updates) |u| {
            if (width >= min_deferred_streams or u.phase != 0) l.updates = u;
        }
        return l;
    }

    /// Accept only after the corresponding command has completed.
    pub fn accept(self: *DecodeStream) u32 {
        std.debug.assert(self.pending > 0);
        self.pending -= 1;
        std.mem.swap(State, self.state, &self.other);
        const words = self.state.next.slice(u32);
        self.state.ple.history = .{ words[2], words[1] };
        return words[0];
    }
};

/// The model's resident weights, its mmap'd input embedding and PLE tables,
/// and its pipelines.
pub const Model = struct {
    weights: *const weights.Weights,
    embed: Embed,
    tables: [inv.ngram_heads]ple.Table,
    pipelines: Pipelines,
    resident: ?lookup.Tables = null,
    /// Fixed proposal engine allocations plus headroom for its own pools.
    speculative_bytes: u64 = 0,

    /// Keep the memory-mapped tables for the CPU staging path. Only
    /// reserve a GPU copy if it leaves room for the requested context,
    /// both rolling states, prefill temporaries and decode headroom.
    pub fn init(device: *metal.Device, library: metal.Library, w: *const weights.Weights, repo: *const safetensors.Repository, capacity: u32) !Model {
        var model: Model = .{
            .weights = w,
            .embed = try Embed.init(repo),
            .tables = try ple.tables(repo),
            .pipelines = try Pipelines.init(device, library),
        };
        errdefer model.pipelines.deinit();
        if (!model.pipelines.linear.family.m5Ultra()) return model;
        if (std.c.getenv("PEREGRINE_QWEN4_CPU_LOOKUP")) |v| {
            if (std.mem.eql(u8, std.mem.span(v), "1")) return model;
        }
        const needed = device.memory.current + lookup.bytes + batchBytes(capacity, 1);
        if (device.recommendedWorkingSet() < needed) return model;
        model.resident = lookup.Tables.init(device, library, .{ model.embed.weight, model.embed.scales, model.embed.biases }, &model.tables) catch |err| switch (err) {
            error.BufferCreateFailed => return model,
            else => return err,
        };
        model.pipelines.batch = BatchKernels.init(device, library) catch |err| blk: {
            std.log.warn("Qwen4 using ordinary batch kernels ({s})", .{@errorName(err)});
            break :blk null;
        };
        return model;
    }

    pub fn deinit(self: *Model) void {
        if (self.resident) |*r| r.deinit();
        self.pipelines.deinit();
    }

    /// A sequence's state for up to `capacity` tokens, admitted once before
    /// its caches are allocated: a decode command must keep the weights,
    /// the state and its scratch in the GPU's working set, or it fails with
    /// Insufficient Memory. Refuses with ContextTooLarge otherwise.
    pub fn initState(self: *const Model, device: *metal.Device, capacity: u32) !State {
        if (self.maxCapacity(device) < capacity) return error.ContextTooLarge;
        return State.init(device, capacity);
    }

    /// Additional streams also need to fit alongside every live cache,
    /// both versions of their rolling state and a prefill's temporary buffers.
    pub fn canCoexist(self: *const Model, device: *const metal.Device, capacity: u32) bool {
        if (self.resident == null or capacity > inv.max_context_tokens) return false;
        return device.memory.current + batchBytes(capacity, 1) <= device.recommendedWorkingSet();
    }

    /// Peak state for a full batch, in addition to the weights and any
    /// speculator. Reserve double-buffered rolling state even for wide
    /// workers, since any slot could hold a resumable disk checkpoint.
    /// The worker shares the prefill and decode scratch pools.
    pub fn batchBytes(capacity: u32, streams: usize) u64 {
        return (State.sizeFor(capacity) + State.rolling_bytes) * streams + 2 * decodePoolBytes(capacity, streams) + prefill_reserve;
    }

    pub fn decodePoolBytes(capacity: u32, streams: usize) u64 {
        // The two alternating decode pools each retain two groups of
        // layers. Per group allow 1.25 MiB per lane for projections, routed
        // experts and output, another 1.125 MiB for two-pass SDPA, and
        // one FP32 score per four tokens past the sparse threshold.
        const attention_bytes: u64 = if (capacity >= 1024) 1152 << 10 else 0;
        const score_bytes: u64 = if (capacity > attention.index_budget) capacity else 0;
        return @max(decode_reserve / 2, 2 * streams * ((1280 << 10) + attention_bytes + score_bytes));
    }

    /// Grow an isolated checkpoint across a capacity boundary. Retain
    /// its recurrent state and copy each KV head to the new stride.
    /// Completed blocks are immutable. The optional last 1..3 unpooled
    /// keys are in PrefillTail, not in the potentially wrapped ring.
    pub fn growIdle(self: *const Model, device: *metal.Device, queue: *metal.Queue, state: *State, capacity: u32, end: u32) !void {
        std.debug.assert(state.capture == null and state.pos > 0 and state.pos % prefill_step == 0);
        std.debug.assert(state.pos <= end and end <= state.capacity and capacity > state.capacity);
        const kernel = (self.pipelines.batch orelse return error.UnsupportedDevice).fork;
        var next = try self.initState(device, capacity);
        defer next.deinit();
        var cmd = try queue.beginConcurrentCommandBuffer();
        {
            errdefer cmd.abort();
            const row = inv.head_dim * 2;
            for (&state.layers, &next.layers) |*old, *fresh| {
                if (old.* != .sparse) continue;
                const a = old.sparse;
                const b = fresh.sparse;
                for ([_]metal.Buffer{ a.keys, a.values }, [_]metal.Buffer{ b.keys, b.values }) |src, dst| {
                    for (0..inv.num_kv_heads) |h| {
                        try cmd.dispatch1DWithBindings(kernel, &.{
                            .{ .buffer = src, .offset = h * a.capacity * row },
                            .{ .buffer = dst, .offset = h * b.capacity * row },
                        }, @as(usize, end) * row / 16);
                    }
                }
                try cmd.dispatch1D(kernel, &.{ a.blocks, b.blocks }, end / 4 * attention.index_row / 16);
            }
        }
        try cmd.commitAndWait();
        for (&state.layers, &next.layers) |*old, *fresh| {
            if (old.* == .sparse) std.mem.swap(@TypeOf(old.*), old, fresh);
        }
        std.mem.swap(u32, &state.capacity, &next.capacity);
    }

    /// The largest capacity initState admits on `device`.
    pub fn maxCapacity(self: *const Model, device: *const metal.Device) u64 {
        var resident: u64 = self.speculative_bytes;
        for (self.weights.owned.items) |b| resident += b.length;
        if (self.resident != null) resident += lookup.bytes + State.rolling_bytes + prefill_reserve;
        const space = device.recommendedWorkingSet() -| (resident + decode_reserve);
        // Window allocations saturate and the last block rounds up.
        // Use the same function as batch admission at all capacities.
        var lo: u32 = 0;
        var hi: u32 = inv.max_context_tokens;
        while (lo < hi) {
            const mid = lo + (hi - lo + 1) / 2;
            if (State.sizeFor(mid) <= space) lo = mid else hi = mid - 1;
        }
        return lo;
    }

    /// Feeds all of `ids` but the last as generate_step does: calls of up to
    /// 2048 tokens that only update the caches. Feed the last through `step`.
    /// Its scratch is freed on return, so the decode pool keeps only
    /// one-token buffers.
    pub fn prefill(self: *const Model, device: *metal.Device, queue: *metal.Queue, s: *State, ids: []const u32) !void {
        var pool: metal.ScratchPool = .{};
        defer pool.deinit();
        return self.prefillInterleaved(device, queue, &pool, s, ids, {});
    }

    /// Call progress.afterPrefillGroup(rows, submitted, total) on submission
    /// and progress.afterPrefillChunk() after the entire chunk completes.
    /// If either fails, drain committed groups before returning. Concurrent
    /// work needs its own state and scratch. Reduction order stays fixed.
    /// The caller may reuse the pool once all groups have retired on return.
    pub fn prefillInterleaved(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, s: *State, ids: []const u32, progress: anytype) !void {
        try self.checkPrefill(s, ids);
        if (ids.len <= 1) return;
        const residency = s.prefillResidency(device, ids.len - 1);
        defer if (residency) |r| r.end();
        var rest = ids;
        while (rest.len > 1) {
            const n: u32 = @intCast(@min(prefill_step, rest.len - 1));
            try self.prefillChunk(device, queue, pool, &.{.{ .state = s, .ids = rest[0 .. n + 1] }}, progress);
            if (@TypeOf(progress) != void) try progress.afterPrefillChunk();
            rest = rest[n..];
        }
    }

    /// After the first 2K chunk, attention is sparse. For 1025..2048
    /// rows every target projection has the same MLX reduction, including
    /// the two GDN gates. 1024 still uses a different split-K. Leave
    /// single-row remainders to normal prefill (decode reductions differ).
    pub fn canFinishChunk(self: *const Model, prefix: u32, full: u32) bool {
        return self.resident != null and self.pipelines.batch != null and prefix > 1024 and
            full <= prefill_step and full >= prefix + 2;
    }

    /// Only after checking the entire cold chunk from its aligned start.
    /// Consume its remaining rows with the original projection dimensions.
    pub fn finishChunk(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, state: *State, ids: []const u32, progress: anytype) !void {
        const prefix = state.pos % prefill_step;
        const full = prefix + @as(u32, @intCast(ids.len - 1));
        std.debug.assert(state.pos > prefill_step and self.canFinishChunk(prefix, full));
        try self.prefillChunk(device, queue, pool, &.{.{ .state = state, .ids = ids, .prefix_rows = full }}, progress);
        if (@TypeOf(progress) != void) try progress.afterPrefillChunk();
    }

    /// Checks every chunk `prefill(s, ids)` would run, its capacity, ids and
    /// routes, before the first one writes anything. A prefill split at
    /// multiples of 2048 tokens runs the same chunks, so checking the whole
    /// prompt first covers its parts.
    pub fn checkPrefill(self: *const Model, s: *const State, ids: []const u32) !void {
        var pos = s.pos;
        var rest = ids;
        while (rest.len > 1) {
            const n: u32 = @intCast(@min(prefill_step, rest.len - 1));
            if (pos + n > s.capacity) return error.ContextFull;
            for (rest[0..n]) |id| if (id >= inv.vocab) return error.InvalidToken;
            try self.checkRows(pos, n);
            pos += n;
            rest = rest[n..];
        }
    }

    /// Refuses a call of `rows` rows at `pos` that some layer cannot run as
    /// MLX does.
    fn checkRows(self: *const Model, pos: u32, rows: u32) !void {
        const p = self.pipelines;
        for (&self.weights.layers) |*layer| {
            if (layer.ple) |*pl| try ple.checkRows(p.ple, pl, rows);
            try hyper.checkRows(p.hyper, &layer.attn_hc, rows);
            try hyper.checkRows(p.hyper, &layer.mlp_hc, rows);
            switch (layer.mixer) {
                .linear => |*la| try gdn.checkRows(p.gdn, la, rows),
                .sparse => |*sa| try attention.checkRows(p.attention, sa, pos, rows),
            }
            try moe.checkRows(p.moe, &layer.moe, rows);
        }
    }

    // Wait for the last group first, then check all earlier groups. A
    // successful last command does not report failures in earlier ones.
    fn waitPrefill(pending: []metal.PendingCommandBuffer, submitted: *usize) !void {
        while (submitted.* != 0) {
            submitted.* -= 1;
            try pending[submitted.*].wait();
        }
    }

    /// Short prompts below the MLX gather-QMM threshold can share one
    /// launch without changing any per-prompt projection or expert reduction.
    pub fn canPack(self: *const Model, tokens: usize) bool {
        return self.resident != null and self.pipelines.batch != null and tokens >= 33 and tokens <= 128;
    }

    pub fn prefillTogether(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, prompts: []const Prompt, progress: anytype) !void {
        if (prompts.len < 2 or prompts.len > max_prompts) return error.InvalidBatch;
        for (prompts, 0..) |prompt, i| {
            const state = prompt.state;
            if (prompt.split != 0 or prompt.prefix_rows != 0 or !self.canPack(prompt.ids.len) or state.pos != 0) return error.InvalidBatch;
            if (prompt.ids[prompt.ids.len - 1] >= inv.vocab) return error.InvalidToken;
            for (prompts[0..i]) |other| {
                if (other.state == state) return error.DuplicateStream;
                if (state.capture) |tap| {
                    if (other.state.capture) |prev| if (prev.buffer.handle == tap.buffer.handle) return error.DuplicateStream;
                }
            }
            try self.checkPrefill(state, prompt.ids);
        }
        try self.prefillChunk(device, queue, pool, prompts, progress);
    }

    /// Total row budget for independent segments with the same reduction.
    /// Short segments use the compact QMV plan, longer ones sorted QMM.
    /// Below 17 rows MLX can select a different NAX vector kernel.
    pub fn segmentLimit(self: *const Model, rows: usize) usize {
        if (self.resident == null or self.pipelines.batch == null or rows < 17 or rows > max_segment) return 0;
        // The native router switches from two 1024-column reductions
        // to one 2048-column reduction at exactly 1024 rows.
        return if (rows < 128) 512 else 1023;
    }

    /// Each continuation starts at its own absolute position. Validate
    /// every state before committing any of the shared commands.
    pub fn prefillSegments(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, prompts: []const Prompt, progress: anytype) !void {
        if (prompts.len == 0 or prompts.len > max_segments) return error.InvalidBatch;
        var limit: usize = 0;
        var rows: usize = 0;
        for (prompts, 0..) |prompt, i| {
            if (prompt.ids.len < 18 or prompt.ids.len > 2 * max_segment + 1 or prompt.split >= prompt.ids.len - 1 or prompt.state.capture != null) return error.InvalidBatch;
            const part = prompt.first();
            if (i == 0) limit = self.segmentLimit(part.original);
            if (limit == 0 or part.rows < 17 or self.segmentLimit(part.original) != limit) return error.InvalidBatch;
            if (prompt.prefix_rows != 0) {
                // The dense, unfused attention route only. Either compute a
                // header on a fresh state or complete exactly that prefix.
                if (part.original > 256 or part.original > prompt.state.capacity or part.original <= part.rows) return error.InvalidBatch;
                if (prompt.state.pos == 0) {
                    if (prompt.split != 0 or part.original - part.rows < 17) return error.InvalidBatch;
                } else if (prompt.state.pos != part.original - part.rows or prompt.state.pos < 17) return error.InvalidBatch;
            }
            if (prompt.split != 0) {
                if (self.segmentLimit(prompt.ids.len - 1 - prompt.split) != limit or (prompt.state.pos != 0 and prompt.prefix_rows == 0)) return error.InvalidBatch;
                try self.checkPrefill(prompt.state, prompt.ids[0 .. prompt.split + 1]);
                var suffix = prompt.state.*;
                suffix.pos += prompt.split;
                try self.checkPrefill(&suffix, prompt.ids[prompt.split..]);
            } else try self.checkPrefill(prompt.state, prompt.ids);
            rows += prompt.ids.len - 1;
            if (rows > limit) return error.InvalidBatch;
            if (prompt.ids[prompt.ids.len - 1] >= inv.vocab) return error.InvalidToken;
            for (prompts[0..i]) |other| if (other.state == prompt.state) return error.DuplicateStream;
        }
        try self.prefillChunk(device, queue, pool, prompts, progress);
    }

    fn prefillChunk(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, prompts: []const Prompt, progress: anytype) !void {
        var lanes: [max_segments]Lane = undefined;
        var lengths: [2 * max_segments]linear.Segment = undefined;
        var parts: usize = 0;
        var rows: u32 = 0;
        for (prompts, 0..) |prompt, i| {
            const n: u32 = @intCast(prompt.ids.len - 1);
            lanes[i] = .{ .src = prompt.state, .dst = prompt.state, .rows = n };
            lengths[parts] = prompt.first();
            parts += 1;
            if (prompt.split != 0) {
                lengths[parts] = .whole(n - prompt.split);
                parts += 1;
            }
            rows += n;
        }
        const segments = if (parts > 1 or prompts[0].prefix_rows != 0) lengths[0..parts] else &.{};
        const bytes = rows * @sizeOf(ple.Staged);
        var staged = if (self.resident != null) try device.createPrivateBuffer(bytes) else try device.createSharedBuffer(bytes);
        defer staged.destroy();
        // These live across all layers, separately from reusable layer scratch.
        var rows_bufs: [4]metal.Buffer = undefined;
        for (&rows_bufs, [_]usize{ inv.hc_dim, inv.hidden, inv.hidden, inv.hc_count }, 0..) |*b, width, i| {
            errdefer for (rows_bufs[0..i]) |*done| done.destroy();
            b.* = try device.createPrivateBuffer(rows * width * 2);
        }
        defer for (&rows_bufs) |*b| b.destroy();
        const h, const x, const y, const inject = rows_bufs;
        // Submit each group of three GDN layers and one attention layer on
        // Ultra so the GPU can start while the CPU encodes the rest. Keep
        // one workspace for the chunk. All scalar bindings stay immutable,
        // and Metal tracks dependencies on the same queue's private buffers.
        const group: usize = if (self.pipelines.linear.family.m5Ultra()) 4 else inv.num_layers;
        var pending: [inv.num_layers / 4]metal.PendingCommandBuffer = undefined;
        var submitted: usize = 0;
        errdefer for (pending[0..submitted]) |*cmd| cmd.wait() catch {};
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(device, queue, pool);
        ws.reuse_scalars = true;
        ws.recycle_intermediates = true;
        {
            errdefer ws.abort();
            if (self.resident) |*tables| {
                var offset: u32 = 0;
                for (prompts, lanes[0..prompts.len]) |prompt, lane| {
                    const n = lane.rows;
                    try tables.encodePromptAt(&ws, prompt.state.ple.history, prompt.ids[0..n], h, staged, offset);
                    offset += n;
                }
            } else {
                const ids = prompts[0].ids[0..rows];
                var ple_state = prompts[0].state.ple;
                var embed_rows: [3]metal.Buffer = undefined;
                for (&embed_rows, [_]usize{ embed_row, embed_group_row, embed_group_row }) |*b, width| b.* = try ws.constant(rows * width);
                try self.embed.stage(ids, embed_rows);
                for (ids, staged.slice(ple.Staged)) |id, *st| st.* = try ple.gather(&self.tables, ple.nextRows(&ple_state, id));
                try encodeEmbed(&ws, self.pipelines, embed_rows, rows, h);
            }
            var first: usize = 0;
            while (true) : (first += group) {
                const end = first + group;
                try encodeLayers(&ws, self.pipelines, self.weights, lanes[0..prompts.len], .prefill, first, end, rows, staged, h, x, y, inject, segments);
                if (end == inv.num_layers) break;
                const next = try queue.beginConcurrentCommandBuffer();
                pending[submitted] = ws.cmd.commit();
                submitted += 1;
                ws.cmd = next;
                if (@TypeOf(progress) != void) progress.afterPrefillGroup(rows, submitted, inv.num_layers / group) catch |err| {
                    // Cancellation may return a borrowed checkpoint. A
                    // concurrent GPU error takes precedence over a reset.
                    try waitPrefill(&pending, &submitted);
                    return err;
                };
            }
        }
        // Keep the worker free to publish the last decode while the GPU
        // runs the final group. The caller owns the pool until all are done.
        pending[submitted] = ws.commitPooled();
        submitted += 1;
        const status = if (@TypeOf(progress) != void) progress.afterPrefillGroup(rows, submitted, submitted) else {};
        try waitPrefill(&pending, &submitted);
        if (@TypeOf(progress) != void) try status;
        for (prompts, lanes[0..prompts.len]) |prompt, lane| {
            const n = lane.rows;
            const state = prompt.state;
            state.ple.history = .{ if (n == 1) state.ple.history[1] else prompt.ids[n - 2], prompt.ids[n - 1] };
            state.pos += n;
        }
    }

    /// Feeds token `id` at the state's position and returns the greedy next
    /// token.
    pub fn step(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, s: *State, id: u32) !u32 {
        var e = try self.encodeStep(device, queue, pool, s);
        var pending = try self.submit(&e, s, id);
        try pending.wait();
        return s.next.slice(u32)[0];
    }

    /// Generate greedily from the last prompt token until context.token
    /// says to stop. With resident tables, queue the next GPU command
    /// before waiting for this token. Otherwise only encode it ahead.
    /// The latest completed logits are in s.logits during each callback
    /// and on return. Its backing buffer alternates between queued steps.
    pub fn decode(self: *const Model, device: *metal.Device, queue: *metal.Queue, pools: *[2]metal.ScratchPool, s: *State, first: u32, context: anytype) !void {
        return self.decodeBounded(device, queue, pools, s, first, std.math.maxInt(usize), context);
    }

    /// As decode, with a known token cap so the final callback needs no
    /// extra GPU submission. Stopping earlier is always supported.
    pub fn decodeBounded(self: *const Model, device: *metal.Device, queue: *metal.Queue, pools: *[2]metal.ScratchPool, s: *State, first: u32, limit: usize, context: anytype) !void {
        return self.decodeWithSelection(device, queue, pools, s, first, limit, .{}, context);
    }

    /// Host-selected steps can encode ahead, but only the CPU knows
    /// which token to bind at submission, even with resident tables.
    pub fn decodeWithSelection(self: *const Model, device: *metal.Device, queue: *metal.Queue, pools: *[2]metal.ScratchPool, s: *State, first: u32, limit: usize, selection: Selection, context: anytype) !void {
        if (limit == 0) return;
        if (s.pos >= s.capacity) return error.ContextFull;
        if (first >= inv.vocab) return error.InvalidToken;
        if (!selection.needsHost() and self.resident != null and limit > 1) {
            var stream = DecodeStream.init(device, s, first) catch |err| switch (err) {
                error.BufferCreateFailed => return self.decodeStaged(device, queue, pools, s, first, limit, .{}, context),
                else => return err,
            };
            defer stream.deinit();
            return self.decodeQueued(device, queue, pools, &stream, limit, context);
        }
        return self.decodeStaged(device, queue, pools, s, first, limit, selection, context);
    }

    // Benchmark consumers can observe Metal times for accepted commands.
    // Other consumers keep the regular wait, with no timestamp queries.
    fn waitDecode(pending: *metal.PendingCommandBuffer, context: anytype) !void {
        if (comptime std.meta.hasMethod(@TypeOf(context), "recordDecodeInterval")) {
            context.recordDecodeInterval(try pending.waitTimed());
        } else try pending.wait();
    }

    fn decodeQueued(self: *const Model, device: *metal.Device, queue: *metal.Queue, pools: *[2]metal.ScratchPool, stream: *DecodeStream, limit: usize, context: anytype) !void {
        var pending = try self.submitBatch(device, queue, &pools[0], &.{stream});
        var count: usize = 1;
        while (true) : (count += 1) {
            // Both commands use tracked buffers on the same queue. The
            // successor can read the token directly from the predecessor.
            var ahead: ?metal.PendingCommandBuffer = null;
            if (stream.other.pos < stream.other.capacity and count < limit) {
                ahead = self.submitBatch(device, queue, &pools[count % 2], &.{stream}) catch |err| {
                    pending.wait() catch {};
                    return err;
                };
            }
            errdefer if (ahead) |*cmd| cmd.wait() catch {};
            try waitDecode(&pending, context);
            if (!try context.token(stream.accept()) or count == limit) {
                if (ahead) |cmd| {
                    // The extra step may already be running. Drain it before
                    // releasing its state, without accepting its KV row.
                    var last = cmd;
                    ahead = null;
                    try last.wait();
                }
                return;
            }
            pending = ahead orelse return error.ContextFull;
        }
    }

    /// One token per independent stream. Streams can enter, leave or
    /// change row between commands. Up to two commands can be in flight,
    /// with separate scratch pools, on the same queue.
    pub fn submitBatch(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, streams: []const *DecodeStream) !metal.PendingCommandBuffer {
        var batch = try self.prepareBatch(device, queue, pool, streams);
        return batch.commit();
    }

    const EncodedBatch = struct {
        ws: metal.Workspace,
        streams: []const *DecodeStream,

        pub fn commit(self: *EncodedBatch) metal.PendingCommandBuffer {
            for (self.streams) |stream| {
                // accept() may have swapped the states since encoding. The
                // same Metal buffers now live at the opposite addresses.
                const lane = stream.lane(self.streams.len) catch unreachable;
                lane.dst.pos = lane.src.pos + 1;
                if (lane.updates != null) stream.updates.?.phase +%= 1;
                stream.first = null;
                stream.pending += 1;
            }
            return self.ws.commitPooled();
        }
    };

    /// Bind the predecessor's next buffer without reading its token. Keep
    /// the stream list and pool alive until commit or ws.abort. In between,
    /// callers may accept the preceding step and publish its sampled ID.
    pub fn prepareBatch(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, streams: []const *DecodeStream) !EncodedBatch {
        if (streams.len == 0 or streams.len > max_batch) return error.InvalidBatch;
        const tables = if (self.resident) |*t| t else return error.UnsupportedDevice;
        var lanes: [max_batch]Lane = undefined;
        var capacity: u32 = 0;
        for (streams, 0..) |stream, i| {
            for (streams[0..i]) |prev| if (stream.state == prev.state) return error.DuplicateStream;
            lanes[i] = try stream.lane(streams.len);
            if (lanes[i].src.pos >= lanes[i].src.capacity) return error.ContextFull;
            capacity = @max(capacity, lanes[i].src.capacity);
        }
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(device, queue, pool);
        errdefer ws.abort();
        ws.reuse_scalars = true;
        // Sparse, two-pass and single-pass attention place the logits at
        // different indices. Evict stale slots before they can put either
        // pool over the reservation made at server startup.
        ws.limitScratch(decodePoolBytes(capacity, streams.len));
        if (streams.len == 1) {
            const one = lanes[0];
            const staged = try tables.encode(&ws, try one.input(&ws), one.dst.next, one.src.hyper);
            try encodeBody(&ws, self.pipelines, self.weights, one, staged);
        } else {
            try self.encodeBatch(&ws, tables, lanes[0..streams.len]);
        }
        return .{ .ws = ws, .streams = streams };
    }

    fn encodeBatchHidden(self: *const Model, ws: *metal.Workspace, tables: *const lookup.Tables, lanes: []const Lane) !metal.Buffer {
        const count: u32 = @intCast(lanes.len);
        const p = self.pipelines;
        const staged = try ws.scratch(count * @sizeOf(ple.Staged));
        const h = try ws.scratch(count * inv.hc_dim * 2);
        const x = try ws.scratch(count * inv.hidden * 2);
        const y = try ws.scratch(count * inv.hidden * 2);
        const inject = try ws.scratch(count * inv.hc_count * 2);
        for (lanes, 0..) |lane, i| try tables.encodeRow(ws, try lane.input(ws), lane.dst.next, h, staged, i);
        ws.barrier();
        try encodeLayers(ws, p, self.weights, lanes, .batch, 0, inv.num_layers, count, staged, h, x, y, inject, &.{});
        ws.barrier();
        return x;
    }

    fn encodeBatch(self: *const Model, ws: *metal.Workspace, tables: *const lookup.Tables, lanes: []const Lane) !void {
        const count: u32 = @intCast(lanes.len);
        const p = self.pipelines;
        const x = try self.encodeBatchHidden(ws, tables, lanes);
        const logits = try ws.scratch(count * inv.vocab * 2);
        if (p.batch) |*batch| {
            const prep = &batch.prepared;
            const packed_x = try prep.prepareDense(ws, x, count, inv.hidden);
            ws.barrier();
            try prep.project(ws, self.weights.lm_head, packed_x, count, logits, true);
        } else try linear.encodeBatch(ws, p.linear, self.weights.lm_head, x, count, logits);
        ws.barrier();
        var heads: [max_batch]Head = undefined;
        for (lanes, 0..) |lane, i| heads[i] = .{ .logits = lane.dst.logits, .lse = lane.dst.lse, .next = lane.dst.next };
        try encodeHeads(ws, p, logits, heads[0..count]);
    }

    /// Copy only the persistent buffers, in one GPU submission. Each
    /// branch has its own KV, convolution and recurrence after the fork.
    /// Identical capacities give the same layout for all heads and windows.
    pub fn forkStates(self: *const Model, queue: *metal.Queue, src: *const State, branches: []State) !void {
        const kernels = self.pipelines.batch orelse return error.UnsupportedDevice;
        if (branches.len == 0 or branches.len > max_segments or src.capture != null) return error.InvalidBatch;
        var cmd = try queue.beginConcurrentCommandBuffer();
        {
            errdefer cmd.abort();
            for (branches) |*dst| {
                if (src == dst or src.capacity != dst.capacity or dst.capture != null) return error.InvalidBatch;
                try copyStateBuffer(&cmd, kernels.fork, src.ple.conv, dst.ple.conv);
                for (&src.layers, &dst.layers) |*from, *to| switch (from.*) {
                    .linear => |l| {
                        try copyStateBuffer(&cmd, kernels.fork, l.conv, to.linear.conv);
                        try copyStateBuffer(&cmd, kernels.fork, l.recurrent, to.linear.recurrent);
                    },
                    .sparse => |c| {
                        try copyStateBuffer(&cmd, kernels.fork, c.keys, to.sparse.keys);
                        try copyStateBuffer(&cmd, kernels.fork, c.values, to.sparse.values);
                        try copyStateBuffer(&cmd, kernels.fork, c.blocks, to.sparse.blocks);
                        try copyStateBuffer(&cmd, kernels.fork, c.index_keys, to.sparse.index_keys);
                    },
                };
            }
        }
        try cmd.commitAndWait();
        for (branches) |*dst| {
            dst.pos = src.pos;
            dst.ple.history = src.ple.history;
        }
    }

    fn copyStateBuffer(cmd: *metal.CommandBuffer, pipeline: metal.Pipeline, src: metal.Buffer, dst: metal.Buffer) !void {
        if (src.length != dst.length or src.length % 16 != 0 or src.handle == dst.handle) return error.InvalidBatch;
        try cmd.dispatch1D(pipeline, &.{ src, dst }, src.length / 16);
    }

    /// A terminal step. The states may only be rewound or discarded after
    /// this call. No vocabulary softmax, sampling, or next history is needed.
    pub fn score(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, requests: []const Score) !void {
        if (requests.len == 0 or requests.len > max_segments) return error.InvalidBatch;
        var capacity: u32 = 0;
        for (requests, 0..) |r, i| {
            if (r.state.pos >= r.state.capacity) return error.ContextFull;
            if (r.id >= inv.vocab) return error.InvalidToken;
            if (r.labels.len == 0 or r.labels.len != r.logits.len or r.labels.len > inv.vocab) return error.InvalidBatch;
            for (r.labels) |id| if (id >= inv.vocab) return error.InvalidToken;
            for (requests[0..i]) |prev| if (prev.state == r.state) return error.DuplicateStream;
            capacity = @max(capacity, r.state.capacity);
        }
        if (self.resident == null or self.pipelines.batch == null) {
            for (requests) |r| {
                _ = try self.step(device, queue, pool, r.state, r.id);
                const logits = r.state.logits.slice(u16);
                for (r.logits, r.labels) |*v, id| v.* = @as(f32, @bitCast(@as(u32, logits[id]) << 16));
            }
            return;
        }
        const tables = &self.resident.?;
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(device, queue, pool);
        ws.reuse_scalars = true;
        ws.limitScratch(decodePoolBytes(capacity, requests.len));
        {
            errdefer ws.abort();
            const x = if (requests.len == 1) single: {
                const r = requests[0];
                const state = r.state;
                const staged = try tables.encode(&ws, try ws.valueBuf([3]u32, state.lookupInput(r.id)), state.next, state.hyper);
                try encodeLayers(&ws, self.pipelines, self.weights, &.{.{ .src = state, .dst = state }}, .decode, 0, inv.num_layers, 1, staged, state.hyper, state.x, state.y, state.inject, &.{});
                ws.barrier();
                break :single state.x;
            } else batch: {
                var lanes: [max_segments]Lane = undefined;
                var ends: [max_segments]State = undefined;
                for (requests, 0..) |r, i| {
                    // Convolution kernels read the preceding history while
                    // writing the next one. Reuse one disposable destination
                    // across layers. The recurrent matrix updates in place.
                    ends[i] = r.state.*;
                    ends[i].ple.conv = try ws.scratch(ple.conv_state_bytes);
                    const conv = try ws.scratch(gdn.conv_state_bytes);
                    for (&ends[i].layers, 0..) |*layer, j| {
                        if (inv.isLinear(j)) layer.linear.conv = conv;
                    }
                    lanes[i] = .{ .src = r.state, .dst = &ends[i], .first = r.id };
                }
                break :batch try self.encodeBatchHidden(&ws, tables, lanes[0..requests.len]);
            };
            for (requests, 0..) |r, i| try linear.encodeLabels(&ws, self.pipelines.linear, self.weights.lm_head, x, i, r.labels, r.state.logits);
        }
        var pending = ws.commitPooled();
        try pending.wait();
        for (requests) |r| {
            r.state.pos += 1;
            for (r.logits, r.state.logits.slice(u16)[0..r.labels.len]) |*v, bits| v.* = @as(f32, @bitCast(@as(u32, bits) << 16));
        }
    }

    fn decodeStaged(self: *const Model, device: *metal.Device, queue: *metal.Queue, pools: *[2]metal.ScratchPool, s: *State, first: u32, limit: usize, selection: Selection, context: anytype) !void {
        var e = try self.encodeStep(device, queue, &pools[0], s);
        var pending = try self.submit(&e, s, first);
        var i: usize = 1;
        while (true) : (i += 1) {
            // Only surface a lookahead failure if the consumer wants that
            // step. The pending token still gets its draw and callback.
            var ahead = if (i < limit) self.encodeStep(device, queue, &pools[i % 2], s) else error.ContextFull;
            var more = false;
            defer if (!more) {
                if (ahead) |*a| a.ws.abort() else |_| {}
            };
            try waitDecode(&pending, context);
            const id = s.choose(selection.at(i - 1), s.next.slice(u32)[0]);
            more = try context.token(id) and i < limit;
            if (!more) return;
            if (ahead) |*a| {
                pending = try self.submit(a, s, id);
            } else |err| return err;
        }
    }

    /// The step at the state's position, encoded before its token is known.
    const Encoded = struct {
        ws: metal.Workspace,
        input: Input,

        const Input = union(enum) {
            tokens: metal.Buffer,
            rows: struct { embed: [3]metal.Buffer, ple: metal.Buffer },
        };
    };

    fn encodeStep(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, s: *State) !Encoded {
        if (s.pos >= s.capacity) return error.ContextFull;
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(device, queue, pool);
        // About 3,000 scalar bindings per step would otherwise each take a
        // shared buffer.
        ws.reuse_scalars = true;
        errdefer ws.abort();
        // The single-state path also uses resident tables. The token is
        // supplied at commit time so the CPU can still encode a step ahead.
        var input: Encoded.Input = undefined;
        const staged = if (self.resident) |*tables| gpu_rows: {
            const tokens = try ws.constant(@sizeOf([3]u32));
            input = .{ .tokens = tokens };
            break :gpu_rows try tables.encode(&ws, tokens, s.next, s.hyper);
        } else cpu_rows: {
            var rows: [3]metal.Buffer = undefined;
            for (&rows, [_]usize{ embed_row, embed_group_row, embed_group_row }) |*buf, len| buf.* = try ws.constant(len);
            const ple_rows = try ws.constant(@sizeOf(ple.Staged));
            input = .{ .rows = .{ .embed = rows, .ple = ple_rows } };
            try encodeEmbed(&ws, self.pipelines, rows, 1, s.hyper);
            break :cpu_rows ple_rows;
        };
        try encodeBody(&ws, self.pipelines, self.weights, .{ .src = s, .dst = s }, staged);
        return .{ .ws = ws, .input = input };
    }

    /// Bind the token or its CPU-staged rows, then commit. The position
    /// advances now, so the next step can be encoded while this one runs.
    fn submit(self: *const Model, e: *Encoded, s: *State, id: u32) !metal.PendingCommandBuffer {
        errdefer e.ws.abort();
        if (id >= inv.vocab) return error.InvalidToken;
        switch (e.input) {
            .tokens => |buf| {
                buf.slice(u32)[0..3].* = s.lookupInput(id);
                s.ple.history = .{ s.ple.history[1], id };
            },
            .rows => |rows| {
                try self.embed.stage(&.{id}, rows.embed);
                rows.ple.slice(ple.Staged)[0] = try ple.gather(&self.tables, ple.nextRows(&s.ple, id));
            },
        }
        s.pos += 1;
        return e.ws.commitPooled();
    }
};

fn encodeBody(ws: *metal.Workspace, p: Pipelines, w: *const weights.Weights, lane: Lane, staged: metal.Buffer) !void {
    const s = lane.src;
    const dst = lane.dst;
    try encodeLayers(ws, p, w, &.{lane}, .decode, 0, inv.num_layers, 1, staged, s.hyper, s.x, s.y, s.inject, &.{});
    ws.barrier();
    try linear.encode(ws, p.linear, w.lm_head, s.x, dst.logits);
    ws.barrier();
    try encodeHead(ws, p, dst.logits, dst.lse, dst.next);
}

/// The rows `Embed.stage` copied into `staged`, tiled over the 4 hyper
/// streams of `h`.
fn encodeEmbed(ws: *metal.Workspace, p: Pipelines, staged: [3]metal.Buffer, rows: u32, h: metal.Buffer) !void {
    try ws.cmd.dispatch1D(p.embed, &.{ staged[0], staged[1], staged[2], h, try ws.u32buf(rows) }, rows * inv.hidden / 2);
    ws.barrier();
}

/// A q4 row of the input embedding: 2048 packed nibbles, and its 32 BF16
/// scales or biases.
const embed_row = inv.hidden / 2;
const embed_group_row = inv.hidden / 64 * 2;

/// The mapped input embedding. CPU lookup needs just one row per token,
/// keeping the entire table off GPUs whose working set the weights fill.
pub const Embed = struct {
    weight: []const u8,
    scales: []const u8,
    biases: []const u8,

    /// The checkpoint's table. Call after inventory.validate.
    pub fn init(repo: *const safetensors.Repository) !Embed {
        const get = struct {
            fn f(r: *const safetensors.Repository, name: []const u8, len: usize) ![]const u8 {
                const bytes = try r.mappedBytes(r.get(name) orelse return error.MissingTensor);
                if (bytes.len != len) return error.InvalidTable;
                return bytes;
            }
        }.f;
        return .{
            .weight = try get(repo, "model.embed_tokens.weight", inv.vocab * embed_row),
            .scales = try get(repo, "model.embed_tokens.scales", inv.vocab * embed_group_row),
            .biases = try get(repo, "model.embed_tokens.biases", inv.vocab * embed_group_row),
        };
    }

    /// Copies the rows of `ids`, which must be below the vocabulary size,
    /// into `out` (weight, scales, biases), one after another.
    fn stage(self: Embed, ids: []const u32, out: [3]metal.Buffer) !void {
        for ([_][]const u8{ self.weight, self.scales, self.biases }, out, [_]usize{ embed_row, embed_group_row, embed_group_row }) |table, b, width| {
            const dst = b.slice(u8);
            if (dst.len < ids.len * width) return error.InputBufferTooSmall;
            for (ids, 0..) |id, i| @memcpy(dst[i * width ..][0..width], table[id * width ..][0..width]);
        }
    }
};

/// Room a sequence leaves beyond the weights and its state: decode scratch
/// (about 2 MB), Metal's own footprint, and headroom. Conservative, not a
/// physical limit: on air64_v27 (20.04 GB working set) a decode command
/// failed with 19.99 GB tracked and ran at 19.91 GB.
const decode_reserve = 256 << 20;
/// A full native prefill chunk currently needs about 225 MiB of scratch.
const prefill_reserve = 512 << 20;

/// Keep a residual in (y, inject) until the next block reads the hyper
/// state. Only PLE needs it applied separately, before the next mixer.
fn encodeLayers(ws: *metal.Workspace, p: Pipelines, w: *const weights.Weights, lanes: []const Lane, comptime mode: enum { prefill, decode, batch }, first: usize, end: usize, rows: u32, staged: metal.Buffer, h: metal.Buffer, x: metal.Buffer, y: metal.Buffer, inject: metal.Buffer, lengths: []const linear.Segment) !void {
    const s = lanes[0].src;
    const dst = lanes[0].dst;
    // Packing pays for itself sooner at the vocabulary head than in the
    // smaller projections. Group experts once there are four rows.
    const batch: ?*const BatchKernels = if (mode == .batch and p.batch != null) &p.batch.? else null;
    const prep = if (batch != null and rows >= 3) &batch.?.prepared else null;
    const groups = if (batch != null and rows >= 4) &batch.?.groups else null;
    const mix: hyper.Mode = if (mode == .batch) .{ .batch = prep } else if (lengths.len != 0) .{ .packed_rows = lengths } else .sequence;
    var spans: [max_segments]u32 = undefined;
    if (lengths.len != 0) for (lanes, 0..) |lane, i| {
        spans[i] = lane.rows;
    };
    const residual: hyper.Residual = .{ .y = y, .inject = inject };
    const last = inv.num_layers - 1;
    comptime std.debug.assert(inv.ple_layer < 4 and inv.num_layers % 4 == 0 and !inv.isLinear(last));
    var group_mark: ?usize = null;
    for (w.layers[first..end], s.layers[first..end], first..) |*layer, *ls, i| {
        if (layer.ple) |*pl| {
            if (i != 0) {
                try hyper.encodeInject(ws, p.hyper, rows, h, y, inject);
                ws.barrier();
            }
            if (mode == .batch) {
                var streams: [max_batch]ple.Stream = undefined;
                for (lanes, 0..) |l, j| streams[j] = .{ .src = l.src.ple.conv, .dst = l.dst.ple.conv };
                try ple.encodeBatch(ws, p.ple, pl, streams[0..rows], staged, rows, h);
            } else if (lengths.len != 0) {
                var streams: [max_segments]ple.Stream = undefined;
                for (lanes, 0..) |l, j| streams[j] = .{ .src = l.src.ple.conv, .dst = null };
                try ple.encodeSegments(ws, p.ple, pl, streams[0..lanes.len], staged, rows, h, spans[0..lanes.len], lengths);
            } else try ple.encodeInto(ws, p.ple, pl, &s.ple, if (dst == s) null else dst.ple.conv, staged, rows, h);
            ws.finishStage();
        }
        const previous = if (i == 0 or layer.ple != null) null else residual;
        try hyper.encode(ws, p.hyper, &layer.attn_hc, rows, h, x, inject, previous, mix);
        ws.finishStage();
        if (mode != .batch) {
            if (lanes.len == 1) {
                if (s.capture) |tap| try tap.collect(ws, i, x, s.pos, rows);
            } else {
                // A packed prefill shares projections. Keep each draft's
                // feature history local, starting at its own first row.
                var offset: u32 = 0;
                for (lanes) |l| {
                    if (l.src.capture) |tap| try tap.collectAt(ws, i, x, l.src.pos, l.rows, offset);
                    offset += l.rows;
                }
            }
        }
        if (mode == .prefill and lengths.len != 0 and !inv.isLinear(i)) {
            // Shared projections, but never share a cache, RoPE offset
            // or attention reduction between unrelated prompts.
            var streams: [2 * max_segments]attention.Stream = undefined;
            var index: usize = 0;
            var consumed: u32 = 0;
            for (lengths, 0..) |part, j| {
                const lane = lanes[index];
                streams[j] = .{ .cache = lane.src.layers[i].sparse, .pos = lane.src.pos + consumed };
                consumed += part.rows;
                if (consumed == lane.rows) {
                    consumed = 0;
                    index += 1;
                }
            }
            try attention.encodeSegments(ws, p.attention, &layer.mixer.sparse, streams[0..lengths.len], lengths, rows, x, if (i == last) null else y);
            if (i == last) return;
        } else if (mode == .prefill and i == last) {
            // The next step consumes only the caches. The last attention
            // output and final MoE feed no further prefill layers.
            return attention.encodeCacheRows(ws, p.attention, &layer.mixer.sparse, ls.sparse, s.pos, rows, x);
        } else switch (layer.mixer) {
            .linear => |*la| if (mode == .batch or (mode == .decode and lanes[0].updates != null)) {
                var streams: [max_batch]gdn.Stream = undefined;
                for (lanes, 0..) |l, j| streams[j] = .{
                    .src = l.src.layers[i].linear,
                    .dst = l.dst.layers[i].linear,
                    .updates = l.updates,
                    .layer = i - i / 4,
                };
                try gdn.encodeBatch(ws, p.gdn, la, streams[0..rows], x, y, prep);
            } else if (lengths.len != 0) {
                var states: [max_segments]gdn.State = undefined;
                for (lanes, 0..) |l, j| states[j] = l.src.layers[i].linear;
                try gdn.encodeSegments(ws, p.gdn, la, states[0..lanes.len], spans[0..lanes.len], lengths, rows, x, y);
            } else try gdn.encodeInto(ws, p.gdn, la, ls.linear, if (dst == s) null else dst.layers[i].linear, rows, x, y),
            .sparse => |*sa| if (mode == .batch) {
                var streams: [max_batch]attention.Stream = undefined;
                for (lanes, 0..) |l, j| streams[j] = .{ .cache = l.src.layers[i].sparse, .pos = l.src.pos };
                try attention.encodeBatch(ws, p.attention, sa, streams[0..rows], x, y, prep);
            } else try attention.encodeRows(ws, p.attention, sa, ls.sparse, s.pos, rows, x, y),
        }
        ws.finishStage();
        try hyper.encode(ws, p.hyper, &layer.mlp_hc, rows, h, x, inject, residual, mix);
        ws.finishStage();
        if (mode == .batch) {
            try moe.encodeVerify(ws, p.moe, &layer.moe, x, rows, y, groups, prep);
        } else {
            const kernels: ?moe.PreparedExperts = if (mode == .prefill and p.batch != null)
                .{ .groups = &p.batch.?.groups, .prepared = &p.batch.?.prepared }
            else
                null;
            try moe.encodeSegments(ws, p.moe, &layer.moe, x, rows, y, lengths, kernels);
        }
        ws.finishStage();

        // Decode retains the first group's PLE scratch and reuses the next
        // group's buffers every three GDN layers and one attention layer.
        // The final mixer has dedicated slots that persist across steps.
        if (mode != .prefill and !inv.isLinear(i) and i != last) {
            if (group_mark) |mark| ws.resetReusableScratchTo(mark) else group_mark = ws.scratchMark();
        }
    }
    if (mode != .prefill) try hyper.encode(ws, p.hyper, &w.final_mixer, rows, h, x, null, residual, mix);
}

/// next = argmax(logits - logsumexp(logits)) over `vocab` BF16 logits.
fn encodeHead(ws: *metal.Workspace, p: Pipelines, logits: metal.Buffer, lse: metal.Buffer, next: metal.Buffer) !void {
    return encodeHeads(ws, p, null, &.{.{ .logits = logits, .lse = lse, .next = next }});
}

const Head = struct { logits: metal.Buffer, lse: metal.Buffer, next: metal.Buffer };

/// With packed projections, save each stream's logits in parallel with the
/// first reduction. All rows use the same two barriers as a single token.
fn encodeHeads(ws: *metal.Workspace, p: Pipelines, packed_logits: ?metal.Buffer, heads: []const Head) !void {
    const tiles = 512;
    var partial: [max_batch]metal.Buffer = undefined;
    var best: [max_batch]metal.Buffer = undefined;
    const count = try ws.u32buf(inv.vocab);
    const groups = try ws.u32buf(tiles);
    for (heads, 0..) |h, i| {
        partial[i] = try ws.scratch(head_threads / 32 * 2 * @sizeOf(f32));
        best[i] = try ws.scratch(tiles * 2 * @sizeOf(u32));
        if (packed_logits) |logits| {
            try attention.copyRows(ws, p.attention, logits, h.logits, inv.vocab, 1, @intCast(i * inv.vocab), 0, 0, 0);
            try gpu.dispatchRow(ws, p.lse_tiles, i, &.{ logits, partial[i], count }, &.{ inv.vocab * 2, 0, 0 }, head_threads, 32);
        } else try ws.cmd.dispatch1DWithThreadgroup(p.lse_tiles, &.{ h.logits, partial[i], count }, head_threads, 32);
    }
    ws.barrier();
    for (heads, 0..) |h, i| try ws.cmd.dispatch1DWithThreadgroup(p.arg_tiles, &.{ h.logits, partial[i], best[i], count, h.lse }, tiles * 32, 32);
    ws.barrier();
    for (heads, 0..) |h, i| try ws.cmd.dispatch1DWithThreadgroup(p.arg_merge, &.{ best[i], h.next, groups }, 32, 32);
}

test "the greedy head picks as mlx-lm's sampler does" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    // A device whose head pipelines cannot run 1024 threads has no MLX
    // result to compare against.
    var p = Pipelines.init(&device, library) catch |err| switch (err) {
        error.UnsupportedDevice => return error.SkipZigTest,
        else => return err,
    };
    defer p.deinit();
    var logits = try device.createSharedBuffer(inv.vocab * 2);
    defer logits.destroy();
    var lse = try device.createSharedBuffer(2);
    defer lse.destroy();
    var next = try device.createSharedBuffer(4);
    defer next.destroy();
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();

    // Each case sets every logit to `fill`, then two ids; mlx 0.32.5 gives
    // the expected BF16 logsumexp and pick.
    const Case = struct { fill: u16, a: u32, va: u16, b: u32, vb: u16, lse: u16, id: u32 };
    const cases = [_]Case{
        // 1 - lse and 1.0078125 - lse round to the same BF16: the smaller id
        // wins, where raw argmax would pick 248319.
        .{ .fill = 0, .a = 15, .va = 0x3f80, .b = inv.vocab - 1, .vb = 0x3f81, .lse = 0x4147, .id = 15 },
        // All logits far below zero: a summation that reads unwritten
        // threadgroup slots returns -inf and id 0.
        .{ .fill = 0xc300, .a = 17, .va = 0xc2f0, .b = 18, .vb = 0xc300, .lse = 0xc2e7, .id = 17 },
        // Larger tile, smaller id: tile order must not break a tie.
        .{ .fill = 0, .a = 16383, .va = 0x3f80, .b = 16384, .vb = 0x3f81, .lse = 0x4147, .id = 16383 },
        // +inf - +inf is NaN, and NaN beats every number.
        .{ .fill = 0, .a = 17, .va = 0x7f80, .b = 18, .vb = 0, .lse = 0x7f80, .id = 17 },
    };
    for (cases) |c| {
        const v = logits.slice(u16)[0..inv.vocab];
        @memset(v, c.fill);
        v[c.a] = c.va;
        v[c.b] = c.vb;
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeHead(&ws, p, logits, lse, next);
        try ws.commitAndWait();
        try std.testing.expectEqual(c.lse, lse.slice(u16)[0]);
        try std.testing.expectEqual(c.id, next.slice(u32)[0]);
    }
}

// Exercise odd and even stops, a failing consumer, and continuation after
// all three. In particular, the step after EOS must ignore the older id.
// Compare the entire persistent prefix with a sequence advanced serially.
fn checkDecodeStops(gpa: std.mem.Allocator, model: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, pools: *[2]metal.ScratchPool, pos: u32, sampler: ?*Sampler) !void {
    const Sink = struct {
        expected: []const u32,
        fail: bool,
        n: usize = 0,

        pub fn token(self: *@This(), t: u32) !bool {
            try std.testing.expectEqual(self.expected[self.n], t);
            self.n += 1;
            if (self.fail and self.n == self.expected.len) return error.ConsumerClosed;
            return self.n < self.expected.len;
        }
    };
    const capacity = pos + 7;
    var serial = try model.initState(device, capacity);
    defer serial.deinit();
    try std.testing.expect(serial.capture == null);
    var queued = try model.initState(device, capacity);
    defer queued.deinit();
    if (pos != 0) {
        const prompt = try gpa.alloc(u32, pos + 1);
        defer gpa.free(prompt);
        var rng = @import("test_inputs.zig").Stream{ .s = 42 };
        for (prompt) |*id| id.* = @intCast(rng.next() % 32000);
        try model.prefill(device, queue, &serial, prompt);
        var snap = try serial.snapshot(gpa);
        defer snap.deinit(gpa);
        try queued.restore(&snap);
    }
    var reference = if (sampler) |s| try Sampler.init(gpa, std.testing.io, s.options, inv.vocab, &.{}) else null;
    defer if (reference) |*r| r.deinit(gpa);
    const inputs = [_]u32{ inv.vocab - 1, ple.eos, 0, 1 };
    for (inputs, [_]usize{ 1, 2, 3, 1 }, 0..) |first, count, i| {
        var expected: [3]u32 = undefined;
        var id = first;
        for (expected[0..count]) |*t| {
            id = try model.step(device, queue, pool, &serial, id);
            if (reference) |*r| id = r.next(serial.logits.slice(u16));
            t.* = id;
        }
        var sink: Sink = .{ .expected = expected[0..count], .fail = i == 2 };
        const result = model.decodeWithSelection(device, queue, pools, &queued, first, count + 1, .{ .sampler = sampler }, &sink);
        if (sink.fail) try std.testing.expectError(error.ConsumerClosed, result) else try result;
        try std.testing.expectEqual(count, sink.n);
        try std.testing.expectEqual(id, queued.next.slice(u32)[0]);
        try std.testing.expectEqual(serial.pos, queued.pos);
        try std.testing.expectEqual(serial.ple.history, queued.ple.history);
        try std.testing.expectEqualSlices(u8, serial.logits.slice(u8), queued.logits.slice(u8));
        try std.testing.expectEqual(serial.lse.slice(u16)[0], queued.lse.slice(u16)[0]);
        var a = try serial.snapshot(gpa);
        defer a.deinit(gpa);
        var b = try queued.snapshot(gpa);
        defer b.deinit(gpa);
        try std.testing.expectEqualSlices(u8, a.bytes, b.bytes);
    }
    var empty: Sink = .{ .expected = &.{}, .fail = false };
    try std.testing.expectError(error.ContextFull, model.decode(device, queue, pools, &queued, 0, &empty));
}

// Mix positions on both sides of the two-pass and sparse transitions.
// Exercise unequal split-K routes, a partial attention block, and EOS on
// both sides of a prompt boundary. Compare the complete persistent state
// before decode can overwrite a misplaced cache row.
fn checkShortPrefill(gpa: std.mem.Allocator, model: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool) !void {
    if (!model.canPack(33)) return;
    try std.testing.expect(!model.canPack(32));
    try std.testing.expect(!model.canPack(129));
    var isolated = model.*;
    isolated.resident = null;
    try std.testing.expect(!isolated.canPack(64));
    var inputs: [max_prompts][128]u32 = undefined;
    var states: [max_prompts]State = undefined;
    var prompts: [max_prompts]Prompt = undefined;
    var initialized: usize = 0;
    defer for (states[0..initialized]) |*state| state.deinit();
    for ([_]u32{ 32, 64, 65, 127 }, 0..) |rows, i| {
        const ids = inputs[i][0 .. rows + 1];
        for (ids, 0..) |*id, j| id.* = @intCast((i * 4099 + 317 * j + 42) % 32000);
        ids[if (i % 2 == 0) rows - 1 else 0] = ple.eos;
        states[i] = try model.initState(device, rows + 2);
        initialized += 1;
        prompts[i] = .{ .state = &states[i], .ids = ids };
    }
    try std.testing.expectError(error.DuplicateStream, model.prefillTogether(device, queue, pool, &.{ prompts[0], prompts[0] }, {}));
    const last = &inputs[3][100];
    const saved = last.*;
    last.* = inv.vocab;
    try std.testing.expectError(error.InvalidToken, model.prefillTogether(device, queue, pool, &prompts, {}));
    for (&states) |*state| try std.testing.expectEqual(@as(u32, 0), state.pos);
    last.* = saved;
    try model.prefillTogether(device, queue, pool, &prompts, {});
    for (prompts) |prompt| {
        var ref = try isolated.initState(device, prompt.state.capacity);
        defer ref.deinit();
        try isolated.prefill(device, queue, &ref, prompt.ids);
        var want = try ref.snapshot(gpa);
        defer want.deinit(gpa);
        var got = try prompt.state.snapshot(gpa);
        defer got.deinit(gpa);
        try std.testing.expectEqual(want.pos, got.pos);
        try std.testing.expectEqual(want.history, got.history);
        try std.testing.expectEqualSlices(u8, want.bytes, got.bytes);
    }
    std.debug.print("Qwen4 packed prefill: four persistent states match isolated prompts\n", .{});
}

/// A causal header must match the entire state, even across the expert
/// QMV/QMM boundary, uneven softmax groups and the minimum tail length.
fn checkDecisionHeaders(gpa: std.mem.Allocator, model: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool) !void {
    if (model.segmentLimit(17) == 0) return;
    var serial = model.*;
    serial.resident = null;
    const cases = [_][2]u32{ .{ 34, 17 }, .{ 63, 31 }, .{ 64, 31 }, .{ 65, 31 }, .{ 106, 31 }, .{ 127, 32 }, .{ 128, 56 }, .{ 129, 56 }, .{ 131, 56 }, .{ 159, 56 }, .{ 161, 56 }, .{ 238, 221 } };
    var ids: [256]u32 = undefined;
    for (cases) |c| {
        const n, const cut = c;
        for (&ids, 0..) |*id, i| id.* = @intCast((n * 8191 + i * 317) % 32000);
        ids[cut - 2] = ple.eos;
        var header = try model.initState(device, 256);
        defer header.deinit();
        var branches = [_]State{try model.initState(device, 256)};
        const branch = &branches[0];
        defer branch.deinit();
        var ref = try serial.initState(device, 256);
        defer ref.deinit();
        try std.testing.expectError(error.InvalidBatch, model.prefillSegments(device, queue, pool, &.{.{ .state = &header, .ids = ids[0 .. cut + 1], .prefix_rows = cut - 1 }}, {}));
        try model.prefillSegments(device, queue, pool, &.{.{ .state = &header, .ids = ids[0 .. cut + 1], .prefix_rows = n }}, {});
        try model.forkStates(queue, &header, &branches);
        try std.testing.expectError(error.InvalidBatch, model.prefillSegments(device, queue, pool, &.{.{ .state = branch, .ids = ids[cut .. n + 1], .prefix_rows = n + 1 }}, {}));
        try model.prefillSegments(device, queue, pool, &.{.{ .state = branch, .ids = ids[cut .. n + 1], .prefix_rows = n }}, {});
        try serial.prefill(device, queue, &ref, ids[0 .. n + 1]);
        var want = try ref.snapshot(gpa);
        defer want.deinit(gpa);
        var got = try branch.snapshot(gpa);
        defer got.deinit(gpa);
        try std.testing.expectEqual(want.pos, got.pos);
        try std.testing.expectEqual(want.history, got.history);
        try std.testing.expectEqualSlices(u8, want.bytes, got.bytes);
    }
    std.debug.print("System One: {d} forked headers match full prefix states byte for byte\n", .{cases.len});
}

/// Compare raw scores with an independent full-vocabulary step. A shared
/// offset to every label would be invisible after normalizing probabilities.
fn checkScores(model: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool) !void {
    if (model.segmentLimit(17) == 0) return;
    var isolated = model.*;
    isolated.resident = null;
    var steps: metal.ScratchPool = .{};
    defer steps.deinit();
    var digest = std.crypto.hash.sha2.Sha256.init(.{});
    const Case = struct { prefix: u32, suffix: u32, fork: bool = false };
    const cases = [_][]const Case{
        &.{.{ .prefix = 17, .suffix = 31 }},
        &.{ .{ .prefix = 31, .suffix = 17 }, .{ .prefix = 32, .suffix = 65 }, .{ .prefix = 65, .suffix = 32 }, .{ .prefix = 64, .suffix = 127 } },
        &.{ .{ .prefix = 128, .suffix = 129 }, .{ .prefix = 257, .suffix = 128 } },
        &.{ .{ .prefix = 256, .suffix = 256 }, .{ .prefix = 256, .suffix = 255 } },
        &.{ .{ .prefix = 131, .suffix = 79 }, .{ .prefix = 128, .suffix = 38 }, .{ .prefix = 150, .suffix = 64 } },
        &.{ .{ .prefix = 127, .suffix = 31, .fork = true }, .{ .prefix = 127, .suffix = 64, .fork = true }, .{ .prefix = 127, .suffix = 73, .fork = true } },
    };
    for (cases) |batch| {
        var states: [4]State = undefined;
        var inputs: [4][513]u32 = undefined;
        var labels: [4][64]u32 = undefined;
        var values: [4][64]f64 = undefined;
        var scores: [4]Score = undefined;
        var prompts: [4]Prompt = undefined;
        var n: usize = 0;
        defer for (states[0..n]) |*s| s.deinit();
        const fork = batch[0].fork;
        const joined = !fork and model.segmentLimit(batch[0].prefix) == model.segmentLimit(batch[0].suffix);
        for (batch, 0..) |c, i| {
            const len = c.prefix + c.suffix + 1;
            states[i] = try model.initState(device, if (fork) 256 else len + 1);
            n += 1;
            const ids = inputs[i][0..len];
            for (ids, 0..) |*id, j| id.* = @intCast((i * 4099 + 317 * j + 42) % 32000);
            ids[c.prefix - 1] = ple.eos;
            if (fork and i > 0) @memcpy(ids[0..c.prefix], inputs[0][0..c.prefix]);
            for (&labels[i], 0..) |*id, j| id.* = @intCast((i * 4603 + j * 2909) % inv.vocab);
            labels[i][1] = inv.vocab - 1;
            labels[i][2] = labels[i][0];
            prompts[i] = .{ .state = &states[i], .ids = if (joined) ids else ids[0 .. c.prefix + 1], .split = if (joined) c.prefix else 0 };
            scores[i] = .{ .state = &states[i], .id = ids[len - 1], .labels = &labels[i], .logits = &values[i] };
        }
        try std.testing.expectError(error.DuplicateStream, model.score(device, queue, &steps, &.{ scores[0], scores[0] }));
        if (batch[0].prefix == 256) {
            // Adding the last spare row must split this batch. The model
            // rejects it before changing either state.
            const saved_ids = prompts[1].ids;
            inputs[1][512] = 17;
            prompts[1].ids = &inputs[1];
            try std.testing.expectError(error.InvalidBatch, model.prefillSegments(device, queue, pool, prompts[0..n], {}));
            try std.testing.expectEqual(0, states[0].pos);
            prompts[1].ids = saved_ids;
        }
        const saved = labels[n - 1][3];
        labels[n - 1][3] = inv.vocab;
        try std.testing.expectError(error.InvalidToken, model.score(device, queue, &steps, scores[0..n]));
        labels[n - 1][3] = saved;
        if (fork) {
            try model.prefill(device, queue, &states[0], prompts[0].ids);
            try model.forkStates(queue, &states[0], states[1..n]);
        } else try model.prefillSegments(device, queue, pool, prompts[0..n], {});
        if (!joined) {
            for (batch, 0..) |c, i| prompts[i].ids = inputs[i][c.prefix..][0 .. c.suffix + 1];
            try model.prefillSegments(device, queue, pool, prompts[0..n], {});
        }
        try model.score(device, queue, &steps, scores[0..n]);
        for (batch, 0..) |c, i| {
            var ref = try isolated.initState(device, states[i].capacity);
            defer ref.deinit();
            const ids = inputs[i][0 .. c.prefix + c.suffix + 1];
            try isolated.prefill(device, queue, &ref, ids[0 .. c.prefix + 1]);
            try isolated.prefill(device, queue, &ref, ids[c.prefix..]);
            _ = try isolated.step(device, queue, &steps, &ref, ids[ids.len - 1]);
            try std.testing.expectEqual(ref.pos, states[i].pos);
            for (labels[i], values[i]) |id, value| {
                const bits = ref.logits.slice(u16)[id];
                digest.update(std.mem.asBytes(&bits));
                const expected: f32 = @bitCast(@as(u32, bits) << 16);
                try std.testing.expectEqual(@as(u64, @bitCast(@as(f64, expected))), @as(u64, @bitCast(value)));
            }
        }
    }
    std.debug.print("System One: all 960 label logits match independent full-vocabulary steps {s}\n", .{std.fmt.bytesToHex(digest.finalResult(), .lower)});
}

// Change rows, remove and readmit streams, and keep two commands in flight.
fn checkDecodeBatches(gpa: std.mem.Allocator, model: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, pools: *[2]metal.ScratchPool) !void {
    if (model.resident == null) return;
    const Case = struct {
        state: State,
        stream: DecodeStream,
        serial: State,
        token: u32,

        fn deinit(c: *@This()) void {
            c.stream.deinit();
            c.state.deinit();
            c.serial.deinit();
        }
    };
    // Borrow the same model for an independent reference, staging both
    // prompt and decode rows on the CPU. Only the owner deinitializes it.
    var cpu = model.*;
    cpu.resident = null;
    const positions = [_]u32{ 0, 1, 1022, 2047, 2048, 2050, 5, 17 };
    const cases = try gpa.alloc(Case, positions.len);
    defer gpa.free(cases);
    var initialized: usize = 0;
    defer for (cases[0..initialized]) |*c| c.deinit();
    for (cases, positions, 0..) |*c, pos, i| {
        const prompt = try gpa.alloc(u32, pos + 1);
        defer gpa.free(prompt);
        for (prompt, 0..) |*t, j| t.* = @intCast((i * 4099 + j * 13 + 1) % inv.vocab);
        // Exercise an EOS inside a chunk and just before a chunk boundary.
        if (pos == 5 or pos == 2050) prompt[pos - 3] = ple.eos;
        c.state = try model.initState(device, pos + 16);
        errdefer c.state.deinit();
        // Reuse one pool across prompt lengths as the server does.
        // The CPU reference still starts with cold scratch every time.
        try model.prefillInterleaved(device, queue, &pools[0], &c.state, prompt, {});
        c.serial = try cpu.initState(device, pos + 16);
        errdefer c.serial.deinit();
        try cpu.prefill(device, queue, &c.serial, prompt);
        try std.testing.expectEqual(c.serial.ple.history, c.state.ple.history);
        c.token = prompt[pos];
        // A wide worker can mix disposable streams with resumable ones.
        // Verify the allocation saving as well as the final state below.
        const before = device.memory.current;
        const terminal = i % 2 == 1;
        c.stream = if (terminal) try DecodeStream.initTerminal(device, &c.state, c.token, max_batch) else try DecodeStream.init(device, &c.state, c.token);
        errdefer c.stream.deinit();
        const saved: usize = if (terminal) (inv.num_layers * 3 / 4) * gdn.recurrent_state_bytes - DecodeStream.update_bytes else 0;
        try std.testing.expectEqual(State.rolling_bytes - saved, device.memory.current - before);
        initialized += 1;
    }
    try std.testing.expect(pools[0].retainedBytes() > 0);
    pools[0].deinit();
    try std.testing.expectEqual(@as(usize, 0), pools[0].retainedBytes());
    try std.testing.expectError(error.DuplicateStream, model.submitBatch(device, queue, &pools[0], &.{ &cases[0].stream, &cases[0].stream }));
    const rounds = [_][]const usize{
        &.{ 0, 3 },             &.{ 2, 0, 1, 3 }, &.{ 3, 2, 6, 4, 5, 0, 7, 1 },
        &.{ 0, 3, 4, 2, 5 },    &.{ 6, 3, 1 },    &.{ 5, 1, 2, 3, 4, 7, 0 },
        &.{ 0, 2, 4, 5, 6, 7 }, &.{5},            &.{ 5, 0 },
        // The eight-stream round started one deferred cycle on lanes
        // 1, 3, 5 and 7. Lanes 1 and 7 have three updates each and
        // finish on this smaller batch, after reordering and compaction.
        &.{ 7, 1 },
    };
    var pending: ?metal.PendingCommandBuffer = null;
    defer if (pending) |*cmd| cmd.wait() catch {};
    for (0..rounds.len + 1) |r| {
        var prev = pending;
        pending = null;
        errdefer if (prev) |*cmd| cmd.wait() catch {};
        if (r < rounds.len) {
            const order = rounds[r];
            if (r == rounds.len - 1) {
                for (order) |j| try std.testing.expectEqual(@as(u2, 3), cases[j].stream.updates.?.phase);
            }
            var batch: [max_batch]*DecodeStream = undefined;
            for (order, 0..) |j, k| batch[k] = &cases[j].stream;
            // Abandon a successor with both fresh and pending streams.
            // Retrying must still use the first IDs and update phase zero.
            if (order.len == 8) {
                var aborted = try model.prepareBatch(device, queue, &pools[r % 2], batch[0..order.len]);
                aborted.ws.abort();
            }
            pending = try model.submitBatch(device, queue, &pools[r % 2], batch[0..order.len]);
        }
        if (prev) |cmd| {
            var done = cmd;
            prev = null;
            try done.wait();
            for (rounds[r - 1]) |j| {
                const c = &cases[j];
                const token = c.stream.accept();
                c.token = try cpu.step(device, queue, pool, &c.serial, c.token);
                try std.testing.expectEqual(c.serial.pos, c.state.pos);
                try std.testing.expectEqual(c.token, token);
                try std.testing.expectEqual(c.serial.ple.history, c.state.ple.history);
                try std.testing.expectEqualSlices(u8, c.serial.logits.slice(u8), c.state.logits.slice(u8));
            }
        }
    }
    for (cases) |*c| {
        try std.testing.expectEqual(@as(u8, 0), c.stream.pending);
        if (c.stream.updates) |updates| try std.testing.expectEqual(@as(u2, 0), updates.phase);
        var a = try c.serial.snapshot(gpa);
        defer a.deinit(gpa);
        var b = try c.state.snapshot(gpa);
        defer b.deinit(gpa);
        try std.testing.expectEqualSlices(u8, a.bytes, b.bytes);

        // Every row was accepted and all deferred updates were written.
        // Verify that the materialized state also supports a direct step.
        // Compare both sides of an EOS against the CPU gather path.
        for ([_]u32{ ple.eos, c.token }) |id| {
            const want = try cpu.step(device, queue, pool, &c.serial, id);
            try std.testing.expectEqual(want, try model.step(device, queue, pool, &c.state, id));
            try std.testing.expectEqual(c.serial.ple.history, c.state.ple.history);
            try std.testing.expectEqualSlices(u8, c.serial.logits.slice(u8), c.state.logits.slice(u8));
        }
    }
    std.debug.print("Qwen4 mixed batches: 1..8 streams, logits and persistent state verified\n", .{});
}

// Anchor mixed batches directly to MLX in addition to comparing with
// isolated steps. The digest includes one last logit row after the IDs.
fn checkGoldenBatches(gpa: std.mem.Allocator, model: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, root: std.json.ObjectMap) !void {
    const Case = struct {
        state: State,
        stream: DecodeStream,
        expected: []const std.json.Value,
        digest: []const u8,
        sha: std.crypto.hash.sha2.Sha256,
    };
    const cases = try gpa.alloc(Case, max_batch);
    defer gpa.free(cases);
    var it = root.iterator();
    while (true) {
        var n: usize = 0;
        defer for (cases[0..n]) |*c| {
            c.stream.deinit();
            c.state.deinit();
        };
        while (n < cases.len) {
            const cursor = it;
            const entry = it.next() orelse break;
            if (entry.key_ptr.*[0] == '_') continue;
            const obj = entry.value_ptr.object;
            const prompt = obj.get("prompt_ids").?.array.items;
            const ids = try gpa.alloc(u32, prompt.len);
            defer gpa.free(ids);
            for (ids, prompt) |*id, tok| id.* = @intCast(tok.integer);
            const c = &cases[n];
            c.expected = obj.get("greedy").?.array.items;
            c.digest = obj.get("logits_sha256").?.string;
            c.sha = .init(.{});
            const capacity: u32 = @intCast(ids.len + c.expected.len);
            if (n != 0 and !model.canCoexist(device, capacity)) {
                it = cursor;
                break;
            }
            c.state = try model.initState(device, capacity);
            errdefer c.state.deinit();
            try model.prefill(device, queue, &c.state, ids);
            c.stream = try DecodeStream.initTerminal(device, &c.state, ids[ids.len - 1], @min(max_batch, root.count() -| 1));
            n += 1;
        }
        if (n == 0) break;
        var step: usize = 0;
        while (true) : (step += 1) {
            var batch: [max_batch]*DecodeStream = undefined;
            var count: usize = 0;
            for (cases[0..n]) |*c| {
                if (step > c.expected.len) continue;
                batch[count] = &c.stream;
                count += 1;
            }
            if (count == 0) break;
            var cmd = try model.submitBatch(device, queue, pool, batch[0..count]);
            try cmd.wait();
            for (cases[0..n]) |*c| {
                if (step > c.expected.len) continue;
                const token = c.stream.accept();
                if (step < c.expected.len) try std.testing.expectEqual(c.expected[step].integer, token);
                c.sha.update(c.state.logits.slice(u8)[0 .. inv.vocab * 2]);
            }
        }
        for (cases[0..n]) |*c| try std.testing.expectEqualStrings(c.digest, &std.fmt.bytesToHex(c.sha.finalResult(), .lower));
        std.debug.print("Qwen4 batch of {d}: all IDs and logits match MLX\n", .{n});
        // A partial batch may also mean the next case needed more memory.
        // After releasing these streams, resume at the saved iterator.
    }
}

// Needs the real checkpoint: PEREGRINE_QWEN4_DIR names it and
// PEREGRINE_QWEN4_PARITY a JSON object of cases {prompt_ids, greedy,
// logits_sha256} and its schedule pin. Under generate_step's schedule (the
// release golden, qwen4_golden.py) the prompt goes through `prefill`, then
// its last token through `step`. Under the T=1 pin (qwen4_t1_golden.py)
// every prompt token goes through `step`. The logits digest covers the BF16
// logits of every step in order, so it catches rounding changes the ids
// hide; a case without one fails.
test "qwen4 greedy decode matches mlx-lm token for token" {
    const dir = std.mem.span(std.c.getenv("PEREGRINE_QWEN4_DIR") orelse return error.SkipZigTest);
    const parity_path = std.mem.span(std.c.getenv("PEREGRINE_QWEN4_PARITY") orelse return error.SkipZigTest);
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var repo = try safetensors.Repository.open(gpa, io, dir);
    defer repo.deinit();
    try inv.validate(&repo);
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var w = try weights.Weights.upload(gpa, &device, &queue, &repo);
    defer w.deinit(gpa);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, parity_path, gpa, .limited(32 << 20));
    defer gpa.free(bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    var largest: usize = 0;
    for (root.keys(), root.values()) |key, value| {
        if (key[0] == '_') continue;
        const size = value.object.get("prompt_ids").?.array.items.len + value.object.get("greedy").?.array.items.len;
        largest = @max(largest, size);
    }
    try std.testing.expect(largest <= inv.max_context_tokens);
    var model = try Model.init(&device, library, &w, &repo, @intCast(largest));
    defer model.deinit();
    std.debug.print("Qwen4 decode lookup: {s}\n", .{if (model.resident != null) "GPU" else "CPU"});
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    // Pools are 1.7 MB each; prefill keeps two more on the stack.
    const pools = try gpa.create([2]metal.ScratchPool);
    pools.* = .{ .{}, .{} };
    defer {
        for (pools) |*pl| pl.deinit();
        gpa.destroy(pools);
    }

    const before_stops = device.memory.current;
    try checkDecodeStops(gpa, &model, &device, &queue, &pool, pools, 0, null);
    var sampler = try Sampler.init(gpa, io, .{ .seed = 42, .temperature = 2, .top_k = 20, .frequency_penalty = 0.5 }, inv.vocab, &.{});
    defer sampler.deinit(gpa);
    try checkDecodeStops(gpa, &model, &device, &queue, &pool, pools, 0, &sampler);
    if (model.resident != null) {
        // Stop and continue around the two-pass, sparse and rank/sort
        // transitions, including an in-flight successor on the other route.
        for ([_]u32{ 1023, 2049, 8194 }) |pos|
            try checkDecodeStops(gpa, &model, &device, &queue, &pool, pools, pos, null);
        std.debug.print("Qwen4 stop and resume: persistent state verified at 1023, 2049, 8194\n", .{});
    }
    // The three pools may have grown, but no spare rolling state may leak.
    try std.testing.expect(device.memory.current < before_stops + State.rolling_bytes);

    try checkDecodeBatches(gpa, &model, &device, &queue, &pool, pools);
    try checkShortPrefill(gpa, &model, &device, &queue, &pools[0]);
    try checkDecisionHeaders(gpa, &model, &device, &queue, &pools[0]);
    try checkScores(&model, &device, &queue, &pools[0]);
    pools[0].deinit();
    const schedule = root.get("_pins").?.object.get("schedule").?.string;
    const batched = std.mem.startsWith(u8, schedule, "generate_step(prefill_step_size=2048,");
    try std.testing.expect(batched or std.mem.startsWith(u8, schedule, "every token alone (T=1)"));
    var failed = false;
    var cases: usize = 0;
    var it = root.iterator();
    while (it.next()) |case| {
        if (case.key_ptr.*[0] == '_') continue;
        cases += 1;
        const prompt = case.value_ptr.object.get("prompt_ids").?.array.items;
        const expected = case.value_ptr.object.get("greedy").?.array.items;
        const digest = (case.value_ptr.object.get("logits_sha256") orelse return error.MissingLogitsDigest).string;
        try std.testing.expect(prompt.len > 0 and expected.len > 0);
        const ids = try gpa.alloc(u32, prompt.len);
        defer gpa.free(ids);
        for (ids, prompt) |*id, t| id.* = @intCast(t.integer);
        // Exercise spare capacity except where the golden fills the context.
        const used = prompt.len + expected.len;
        var s = try model.initState(&device, @intCast(@min(model.maxCapacity(&device), used + 4096)));
        defer s.deinit();
        var sha: std.crypto.hash.sha2.Sha256 = .init(.{});
        var next: u32 = undefined;
        const b = (ids.len - 1) / snapshot_step * snapshot_step;
        var snap: ?Snapshot = null;
        defer if (snap) |*saved| saved.deinit(gpa);
        if (batched) {
            if (b != 0) {
                try model.prefill(&device, &queue, &s, ids[0 .. b + 1]);
                // A 1M checkpoint exceeds 20 GiB. Exercise the idle-slot
                // path for long cases without allocating duplicate KV.
                snap = if (b > 64 * 1024) try s.snapshotRolling(gpa) else try s.snapshot(gpa);
            }
            try model.prefill(&device, &queue, &s, ids[b..]);
        }
        for (ids[if (batched) ids.len - 1 else 0 .. ids.len - 1]) |t| {
            next = try model.step(&device, &queue, &pool, &s, t);
            sha.update(s.logits.slice(u8)[0 .. inv.vocab * 2]);
        }
        // The server's pipelined decode, from the prompt's last token; the
        // last step's logits count too.
        var check: struct {
            name: []const u8,
            expected: []const std.json.Value,
            state: *const State,
            sha: *std.crypto.hash.sha2.Sha256,
            n: usize = 0,
            ids_match: bool = true,
            pub fn token(c: *@This(), t: u32) !bool {
                c.sha.update(c.state.logits.slice(u8)[0 .. inv.vocab * 2]);
                if (c.n == c.expected.len) return false;
                if (t != c.expected[c.n].integer) {
                    std.debug.print("{s}: step {d} gives {d}, mlx-lm {d}\n", .{ c.name, c.n, t, c.expected[c.n].integer });
                    c.ids_match = false;
                    return false;
                }
                c.n += 1;
                return true;
            }
        } = .{ .name = case.key_ptr.*, .expected = expected, .state = &s, .sha = &sha };
        try model.decode(&device, &queue, pools, &s, ids[ids.len - 1], &check);
        try std.testing.expectEqual(@as(u32, @intCast(ids.len + check.n)), s.pos);
        const ids_match = check.ids_match;
        const hex = std.fmt.bytesToHex(sha.finalResult(), .lower);
        const logits_match = ids_match and std.mem.eql(u8, &hex, digest);
        if (ids_match and !logits_match) std.debug.print("{s}: ids match, logits digest {s} differs from mlx-lm's\n", .{ case.key_ptr.*, &hex });
        if (logits_match) std.debug.print("{s}: {d} tokens and all logits match\n", .{ case.key_ptr.*, expected.len });
        failed = failed or !logits_match;

        // Resume at the last 2048 boundary. For full host snapshots
        // restore into a fresh state with different head strides.
        if (snap == null or !logits_match) continue;
        var fresh: ?State = null;
        defer if (fresh) |*state| state.deinit();
        const r = if (snap.?.pos == 0) blk: {
            s.rewind(@intCast(b), &snap.?);
            break :blk &s;
        } else blk: {
            fresh = try model.initState(&device, @intCast(@min(model.maxCapacity(&device), used + 7)));
            try fresh.?.restore(&snap.?);
            break :blk &fresh.?;
        };
        try model.prefill(&device, &queue, r, ids[b..]);
        var rsha: std.crypto.hash.sha2.Sha256 = .init(.{});
        next = try model.step(&device, &queue, &pool, r, ids[ids.len - 1]);
        rsha.update(r.logits.slice(u8)[0 .. inv.vocab * 2]);
        for (expected) |_| {
            next = try model.step(&device, &queue, &pool, r, next);
            rsha.update(r.logits.slice(u8)[0 .. inv.vocab * 2]);
        }
        const rhex = std.fmt.bytesToHex(rsha.finalResult(), .lower);
        const resumed_match = std.mem.eql(u8, &rhex, digest);
        std.debug.print("{s}: resumed at {d}: logits {s}\n", .{ case.key_ptr.*, b, if (resumed_match) "match" else "differ" });
        failed = failed or !resumed_match;
    }
    try std.testing.expect(cases > 0);
    if (failed) return error.TestUnexpectedResult;
    if (batched and cases > 1 and model.resident != null)
        try checkGoldenBatches(gpa, &model, &device, &queue, &pool, root);

    // At the largest admitted capacity a sequence prefills one row (a route
    // every GPU class takes) and decodes, with
    // fresh decode pools and with the warm ones; one token more is refused
    // before any cache is allocated. Only where that capacity stays small.
    const max = model.maxCapacity(&device);
    const before_refusal = device.memory.current;
    try std.testing.expectError(error.ContextTooLarge, model.initState(&device, @intCast(max + 1)));
    try std.testing.expectEqual(before_refusal, device.memory.current);
    if (max <= 1 << 17) {
        const fresh = try gpa.create([2]metal.ScratchPool);
        fresh.* = .{ .{}, .{} };
        defer {
            for (fresh) |*pl| pl.deinit();
            gpa.destroy(fresh);
        }
        for ([_]*[2]metal.ScratchPool{ fresh, pools }) |decode_pools| {
            var s = try model.initState(&device, @intCast(max));
            defer s.deinit();
            try model.prefill(&device, &queue, &s, &.{ 248319, 0 });
            var three: struct {
                n: u32 = 0,
                pub fn token(c: *@This(), _: u32) !bool {
                    c.n += 1;
                    return c.n < 3;
                }
            } = .{};
            try model.decode(&device, &queue, decode_pools, &s, 1, &three);
        }
    }

    // 2051 tokens prefill 2048 rows, then 2 rows over 2050 keys. Where the
    // sparse kernel cannot launch, that second chunk is refused, and so is
    // the whole request, before the first chunk moves the PLE history or the
    // position. Only where the first chunk's routes are ported.
    model.checkRows(0, prefill_step) catch return;
    model.pipelines.attention.sparse_ok = false;
    const long = try gpa.alloc(u32, attention.index_budget + 3);
    defer gpa.free(long);
    @memset(long, 1);
    var s = try State.init(&device, attention.index_budget + 3);
    defer s.deinit();
    const before = s.ple.history;
    try std.testing.expectError(error.AttentionRouteNotPorted, model.prefill(&device, &queue, &s, long));
    try std.testing.expectEqual(before, s.ple.history);
    try std.testing.expectEqual(@as(u32, 0), s.pos);
}

test "a rolling rewind keeps every unpooled key at the snapshot boundary" {
    for (0..4) |tail| {
        const boundary = 2 * attention.index_window;
        const base = boundary + tail;
        try std.testing.expect(!State.canRewind(base, base - 1));
        try std.testing.expect(State.canRewind(base, base));
        try std.testing.expect(State.canRewind(base, boundary + attention.index_window));
        try std.testing.expectEqual(tail == 0, State.canRewind(base, boundary + attention.index_window + 1));
    }
}

test "State.sizeFor counts what State.init allocates" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    for ([_]u32{ 1, 300, attention.index_window + 3 }) |capacity| {
        const before = device.memory.current;
        var s = try State.init(&device, capacity);
        defer s.deinit();
        try std.testing.expectEqual(State.sizeFor(capacity), device.memory.current - before);
    }
    try std.testing.expectEqual(21_120, State.snapshot_per_token);
    const n = inv.max_context_tokens;
    try std.testing.expectEqual(State.snapshot_per_token * n, State.snapshotBytes(n) - State.snapshotBytes(0));
    try std.testing.expectEqual(State.snapshot_per_token * snapshot_step, State.sizeFor(n) - State.sizeFor(n - snapshot_step));
}
