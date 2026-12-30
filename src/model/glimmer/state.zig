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
// A complete terminal chunk fits behind the 16-row speculative
// overhang. One more protected row can precede a full undo window.
const extra_slots = c.proposals + 1;

pub fn retryBytes(capture: bool) usize {
    return extra_slots * (planes * row_bytes + @as(usize, if (capture) feature_bytes else 0)) + c.vocab * 2;
}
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

// The ordinary path retains its existing 64-row restore schedule.
// Retry mode resumes at complete 32-key and 32-query attention tiles.
// Nine remaining rows keep fused attention. The projections still use
// the original logical width, even for fragments below one matrix tile.
const TailPlan = struct {
    stride: usize = 64,
    keep: usize = 129,

    const fine = TailPlan{ .stride = 32, .keep = 9 };

    fn aligned(self: TailPlan, n: usize) usize {
        return n / self.stride * self.stride;
    }

    fn compatible(self: TailPlan, saved: usize, need: usize) usize {
        // Above 128 rows the only remaining split threshold is the
        // narrow KV projection, with four partitions through row 1024.
        if (saved <= 128 or need <= 128 or (saved <= 1024) != (need <= 1024)) return 0;
        return self.aligned(@min(saved, need - self.keep));
    }
};

const Retry = struct {
    const Terminal = struct { pos: Position, best: u32 };
    terminal: ?Terminal = null,
    // The current tail occupies bank[0..tail], including its last
    // verifier row. Use the rest to hold the *suffix* of the previous
    // window at fixed offsets, bank[1+i]. A hit must restore at least
    // the same number of rows from the next chunk as are missing here.
    previous_gap: ?usize = null,
    // Unused global KV can hold the missing prefix. A speculative
    // write may evict it even on rejection.
    spill_at: ?usize = null,
    // After such an undo, frozen may itself hold only a suffix. Never
    // use this window at an earlier position or export it to a peer.
    gap: usize = 0,

    fn undoGap(self: Retry) ?usize {
        return if (self.spill_at != null) 0 else self.previous_gap;
    }

    fn writingThrough(self: *Retry, end: usize) void {
        const start = self.spill_at orelse return;
        if (end > start) self.spill_at = null;
    }

    fn fit(edge: usize, length: usize, missing: usize) ?usize {
        if (length <= edge or length - edge > c.chunk) return null;
        if (edge == c.chunk) return 0; // No window before position zero.
        const skip = @max(missing, length - edge - 1);
        return if (skip <= TailPlan.fine.compatible(c.chunk, c.chunk)) skip else null;
    }
};

pub const State = struct {
    pub const retry_stride = TailPlan.fine.stride;

    a: A,
    device: *m.Device,
    capacity: usize,
    pos: Position = .{},
    local: B,
    global: [globals * 2]B,
    sparse: ?m.SparseGroup = null,
    // Dashboard snapshots never read a live Metal group.
    mapped: std.atomic.Value(usize) = .init(0),
    // Physical coverage until the next reclaim. The server keeps the
    // full prompt and output grant on the slot. Benchmarks use capacity.
    reserved: usize = 0,
    features: ?B,
    logits: B,
    best: B,
    frozen: ?B,
    frozen_features: ?B,
    decision: bool = false,
    prefix: []u32,
    checkpoint: usize = 0,
    retry: ?Retry = null,
    pending_path: ?struct { shift: usize, rows: usize } = null,
    limit: usize,
    owns: std.ArrayList(B),
    epoch: usize = 0,
    // The two BF16 matrices read by the next layer must survive a
    // competing decode that can overwrite every shared scratch slot.
    activations: ?struct { x: B, norm: B } = null,

    pub fn activationBytes(capacity: usize) usize {
        const rows: usize = @min(c.chunk, capacity);
        return rows * c.dim * 2 * @sizeOf(u16);
    }

    pub fn keepActivations(self: *State) !void {
        std.debug.assert(self.activations == null);
        try self.owns.ensureUnusedCapacity(self.a, 2);
        const size = activationBytes(self.capacity) / 2;
        var x = try self.device.createPrivateBuffer(size);
        errdefer x.destroy();
        const norm = try self.device.createPrivateBuffer(size);
        self.owns.appendAssumeCapacity(x);
        self.owns.appendAssumeCapacity(norm);
        self.activations = .{ .x = x, .norm = norm };
    }

    pub fn init(a: A, dev: *m.Device, capacity: usize, budget: usize, capture: bool, long_copy: bool, cache_retries: bool, mapping_queue: ?*m.Queue) !State {
        return allocateState(a, dev, capacity, budget, capture, long_copy, if (cache_retries) .retry else .normal, mapping_queue);
    }

    // A decision never decodes. Below the size of a sliding state
    // with a frozen window, keep all local rows in place. It costs
    // less, needs no KV copies and can rewind through any full chunk.
    pub const decision_rows = 1024;
    pub const flat_limit = slots + c.window;

    pub fn decisionBytes(capacity: usize) usize {
        const readback = c.proposals * (c.vocab * 2 + 4);
        const kv_bytes = capacity * (per_token + planes * row_bytes);
        return activationBytes(capacity) + if (capacity <= flat_limit)
            kv_bytes + readback
        else
            bytes(capacity, true, false) + retryBytes(false);
    }

    const Layout = enum { normal, retry, decision };

    fn planeRows(layout: Layout, capacity: usize) usize {
        return switch (layout) {
            .normal => slots,
            .retry => slots + extra_slots,
            .decision => capacity,
        };
    }

    pub fn initDecision(a: A, dev: *m.Device, capacity: usize) !State {
        // For documents larger than four chunks use the regular
        // bounded sliding window and its exact fine-tail restoration.
        var s = if (capacity <= flat_limit)
            try allocateState(a, dev, capacity, 0, false, false, .decision, null)
        else
            try init(a, dev, capacity, capacity - 1, false, false, true, null);
        errdefer s.deinit();
        try s.keepActivations();
        return s;
    }

    fn allocateState(a: A, dev: *m.Device, capacity: usize, budget: usize, capture: bool, long_copy: bool, layout: Layout, mapping_queue: ?*m.Queue) !State {
        if (capacity == 0 or capacity > c.context) return error.InvalidContext;
        const max_tokens = @min(budget, capacity - 1);
        const retain = layout == .retry and max_tokens >= c.chunk;
        const limit = if (retain) max_tokens else max_tokens / c.chunk * c.chunk;
        const pitch = planeRows(if (layout == .retry and !retain) .normal else layout, capacity);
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
        var sparse: ?m.SparseGroup = if (mapping_queue) |q|
            try m.SparseGroup.init(dev, q, &global, c.stripes(capacity), c.chunk * row_bytes)
        else
            null;
        errdefer if (sparse) |*g| g.deinit();
        if (sparse == null) {
            for (&global) |*b| b.* = try allocate(&owns, dev, capacity * row_bytes, false);
        }
        const local = try allocate(&owns, dev, planes * pitch * row_bytes, false);
        const features = if (capture) try allocate(&owns, dev, pitch * feature_bytes, false) else null;
        const frozen = if (limit > 0) try allocate(&owns, dev, snapshot_size, false) else null;
        const frozen_features = if (capture and limit > 0) try allocate(&owns, dev, c.window * feature_bytes, false) else null;
        const width: usize = if (long_copy) c.wide_rows else c.proposals;
        const logits = try allocate(&owns, dev, (width + @as(usize, @intFromBool(retain))) * c.vocab * 2, true);
        const best = try allocate(&owns, dev, width * 4, true);
        return .{
            .a = a,
            .device = dev,
            .capacity = capacity,
            .global = global,
            .sparse = sparse,
            .reserved = if (sparse != null) c.stripes(capacity) else 0,
            .local = local,
            .features = features,
            .logits = logits,
            .best = best,
            .frozen = frozen,
            .frozen_features = frozen_features,
            .decision = layout == .decision,
            .prefix = try a.alloc(u32, if (layout == .decision) capacity else limit),
            .limit = limit,
            .retry = if (retain) .{} else null,
            .owns = owns,
        };
    }

    pub fn deinit(self: *State) void {
        if (self.sparse) |*g| g.deinit();
        for (self.owns.items) |*buf| buf.destroy();
        self.owns.deinit(self.a);
        self.a.free(self.prefix);
        self.* = undefined;
    }

    fn slotBytes(self: *const State) usize {
        return planeRows(if (self.retry != null) .retry else if (self.decision) .decision else .normal, self.capacity) * row_bytes;
    }

    pub fn invalidate(self: *State) void {
        self.checkpoint = 0;
        if (self.retry) |*r| r.* = .{};
    }

    pub fn resident(self: *const State) usize {
        if (self.retry) |r| if (r.terminal) |t| return t.pos.length;
        return self.checkpoint;
    }

    fn retainStripes(self: *State, stripes: usize) void {
        // A trim can remove the spill without touching the checkpoint.
        // The bank's suffix is private and survives the trim.
        if (self.retry) |*r| r.spill_at = null;
        if (c.stripes(self.checkpoint) > stripes) {
            // The owner may be undoing a tail after reserving one fewer
            // stripe. Dropping just that partial tail keeps the *same*
            // frozen window and its previous suffix backed in full.
            const edge = self.checkpoint / c.chunk * c.chunk;
            if (edge == 0 or c.stripes(edge) > stripes or self.retry == null or self.retry.?.gap != 0) return self.invalidate();
            self.checkpoint = edge;
        }
        if (c.stripes(self.resident()) > stripes) self.retry.?.terminal = null;
    }

    pub fn kv(self: *const State, layer: usize) gpu.KV {
        if (!c.local(layer)) {
            const i = 2 * (layer / 4);
            return .{ .keys = self.global[i], .values = self.global[i + 1] };
        }
        const i = 2 * (layer - layer / 4);
        return .{ .keys = self.local, .values = self.local, .k = i * self.slotBytes(), .v = (i + 1) * self.slotBytes() };
    }

    /// Never move a frozen window to an earlier boundary when unmapping
    /// global rows. Called only on an idle slot,
    /// or when acquiring it, while the compute queue is quiescent.
    pub fn trim(self: *State, stripes: usize) !void {
        const g = if (self.sparse) |*group| group else return error.InvalidSparseLayout;
        if (stripes >= g.count) return;
        try g.resize(stripes);
        self.mapped.store(g.count, .monotonic);
        self.retainStripes(stripes);
        self.pending_path = null;
    }

    fn mapThrough(self: *State, length: usize) !void {
        if (self.sparse) |*g| {
            const end = c.stripes(length);
            if (end > self.reserved) return error.KvReservationExceeded;
            if (end > g.count or g.poisoned) {
                try g.resize(end);
                self.mapped.store(g.count, .monotonic);
            }
        }
    }

    pub fn prepare(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, n: usize) !Position {
        if (n == 0 or n > c.chunk or n > self.capacity - self.pos.length) return error.ContextExceeded;
        if (self.decision) {
            std.debug.assert(self.pos.cursor == self.pos.length and self.sparse == null);
            return self.pos;
        }
        try self.mapThrough(self.pos.length + n);
        if (self.retry) |*r| r.writingThrough(self.pos.length + n);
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
                try k.copy(ws, self.local, self.local, (start + shift) * row_bytes, start * row_bytes, take * row_bytes, self.slotBytes(), self.slotBytes(), planes);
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
            try k.copy(ws, self.local, self.local, start * row_bytes, 0, c.window * row_bytes, self.slotBytes(), self.slotBytes(), planes);
            if (self.features) |b| try k.copy(ws, b, b, start * feature_bytes, 0, c.window * feature_bytes, 0, 0, 1);
            ws.barrier();
        }
        return pos;
    }

    // A normal prefill never writes after 2*window. A verification can
    // start at 2*window-1, then write every proposal (including rejected
    // paths) before the next compaction. The remaining local slots can
    // hold a partial prefill without extra GPU allocations.
    const bank = 2 * c.window + c.proposals;

    // Leave the frozen checkpoint at the same address. The final few
    // slots before compaction can still serve a normal 16-row block.
    pub fn copyRoom(pos: Position) usize {
        return @min(c.wide_rows, bank - pos.compacted().cursor);
    }
    const bank_rows = slots - bank;
    fn tailPlan(self: *const State) TailPlan {
        return if (self.retry != null) TailPlan.fine else .{};
    }

    comptime {
        std.debug.assert(c.chunk == c.window and bank_rows >= c.chunk - TailPlan.fine.stride and bank_rows > c.chunk / 2);
    }

    fn copyTail(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, from: usize, to: usize, n: usize) !void {
        std.debug.assert(n > 0 and n <= c.window);
        std.debug.assert((from >= bank and to + n <= 2 * c.window) or
            (to >= bank and from + n <= 2 * c.window));
        std.debug.assert((@max(from, to) + n) * row_bytes <= self.slotBytes());
        try k.copy(ws, self.local, self.local, from * row_bytes, to * row_bytes, n * row_bytes, self.slotBytes(), self.slotBytes(), planes);
        if (self.features) |b| try k.copy(ws, b, b, from * feature_bytes, to * feature_bytes, n * feature_bytes, 0, 0, 1);
    }

    // Each global buffer holds three local planes and, with DFlash2,
    // one contiguous slice of the taps.
    const local_planes = @divExact(planes, 2 * globals);
    const tap_bytes = @divExact(feature_bytes, 2 * globals);

    fn spillRows(self: *const State, rows: usize) usize {
        const ratio: usize = if (self.features != null) local_planes + @divExact(tap_bytes, row_bytes) else local_planes;
        return rows * ratio;
    }

    // A previous-window undo can use spare stripes at the end of a
    // prompt. Request those only if available after paying for peers.
    // The save path still bounds every write by the actual grant.
    pub fn prefillStripes(self: *const State, length: usize) usize {
        var n = c.stripes(length);
        const retry = self.retry orelse return n;
        if (retry.spill_at != null) n = @max(n, self.sparse.?.count);
        const edge = self.savePoint(length);
        if (edge <= c.window or length - edge > c.chunk) return n;
        const rows = Retry.fit(edge, length, 0) orelse c.window;
        if (rows == 0) return n;
        return @max(n, c.stripes(length + self.spillRows(rows)) + 1);
    }

    fn spillRange(self: *const State, length: usize, rows: usize) ?struct { start: usize, end: usize } {
        if (rows == 0 or self.retry.?.gap != 0) return null;
        const size = self.spillRows(rows);
        var end = self.capacity;
        if (self.sparse != null) {
            // Stay inside this request's reservation. Leave a chunk for
            // decoding without backing the entire output budget up front.
            const stripes = @min(self.reserved, c.stripes(length + size) + 1);
            end = @min(end, stripes * c.chunk);
        }
        if (end < length + size) return null;
        return .{ .start = end - size, .end = end };
    }

    fn saveSpill(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, length: usize, rows: usize) !void {
        const range = self.spillRange(length, rows) orelse return;
        self.mapThrough(range.end) catch |err| switch (err) {
            // The mapping transaction leaves the old prefix intact on
            // allocation failure. An optional cache miss is sufficient.
            error.HeapCreateFailed => return,
            else => return err,
        };
        try self.copySpill(k, ws, range.start, rows, true);
        self.retry.?.spill_at = range.start;
    }

    fn copySpill(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, start: usize, rows: usize, comptime save_rows: bool) !void {
        const size = rows * row_bytes;
        const offset = start * row_bytes;
        const taps = rows * tap_bytes;
        for (self.global, 0..) |g, i| {
            const local_offset = i * local_planes * self.slotBytes();
            const tap_offset = offset + local_planes * size;
            if (save_rows) {
                try k.copy(ws, self.local, g, local_offset, offset, size, self.slotBytes(), size, local_planes);
                if (self.features) |f| try k.copy(ws, f, g, i * taps, tap_offset, taps, 0, 0, 1);
            } else {
                try k.copy(ws, g, self.local, offset, local_offset, size, size, self.slotBytes(), local_planes);
                if (self.features) |f| try k.copy(ws, g, f, tap_offset, i * taps, taps, 0, 0, 1);
            }
        }
    }

    /// Preserve prefill rows only. The final prompt ID and generated
    /// IDs use the verifier, whose reductions differ from cold prefill.
    /// For a prompt shorter than a complete chunk, the
    /// sliding window starts at position zero without a frozen prefix.
    pub fn saveTail(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, ids: []const u32, pos: Position) !void {
        if (self.decision) {
            self.keepDecision(ids[0..pos.length]);
            return;
        }
        const rows = pos.length % c.chunk;
        if (rows <= 128 or pos.length > self.limit) return;
        const base = pos.length - rows;
        std.debug.assert(pos.length + 1 == ids.len and base == self.checkpoint);
        std.debug.assert(pos.cursor == @min(c.window, base) + rows);
        const stored = if (self.retry != null) rows else @min(rows, bank_rows);
        ws.barrier();
        try self.copyTail(k, ws, pos.cursor - rows, bank, stored);
        @memcpy(self.prefix[base..][0..stored], ids[base..][0..stored]);
        self.checkpoint = base + stored;
    }

    fn restorePoint(self: *const State, ids: []const u32) usize {
        if (self.checkpoint == 0) return 0;
        return matchPrefix(self.prefix[0..self.checkpoint], ids, self.retry != null);
    }

    /// Both tiers must leave exactly the same rows for the cold schedule.
    pub fn matchPrefix(prefix: []const u32, ids: []const u32, retries: bool) usize {
        if (prefix.len == 0) return 0;
        const plan: TailPlan = if (retries) TailPlan.fine else .{};
        const r = prefix.len % c.chunk;
        const base = prefix.len - r;
        if (base >= ids.len or !std.mem.eql(u32, ids[0..base], prefix[0..base])) return 0;
        if (r == 0) return base;
        const extra = plan.compatible(r, @min(ids.len - 1 - base, c.chunk));
        const n = std.mem.findDiff(u32, ids[base..][0..extra], prefix[base..][0..extra]) orelse extra;
        return base + plan.aligned(n);
    }

    fn matchesTerminal(self: *const State, ids: []const u32) bool {
        const retry = self.retry orelse return false;
        const t = retry.terminal orelse return false;
        return ids.len == t.pos.length and std.mem.eql(u32, ids, self.prefix[0..ids.len]);
    }

    /// Only an exact input can reuse a terminal row. No accepted
    /// decode tokens or sampler choices belong to a prompt checkpoint.
    pub fn reusable(self: *const State, ids: []const u32) usize {
        const r = self.retry orelse return self.restorePoint(ids);
        if (self.matchesTerminal(ids)) return ids.len;
        const n = self.restorePoint(ids);
        // The next attention and the assistant start no further back
        // than cursor - window. Guard the same gap on every re-restore.
        if (n != 0) return if (n % c.chunk >= r.gap) n else 0;
        // A cut or edit reached into the latest complete chunk.
        const skip = r.undoGap() orelse return 0;
        std.debug.assert(self.checkpoint >= c.chunk and r.gap == 0);
        const base = self.checkpoint / c.chunk * c.chunk - c.chunk;
        if (ids.len <= base or !std.mem.eql(u32, ids[0..base], self.prefix[0..base])) return 0;
        const end = base + TailPlan.fine.compatible(c.chunk, @min(ids.len - 1 - base, c.chunk));
        const common = std.mem.findDiff(u32, ids[base..end], self.prefix[base..end]) orelse end - base;
        const extra = TailPlan.fine.aligned(common);
        return if (extra >= skip) base + extra else 0;
    }

    /// Peers are inspected only while holding the GPU turn. While a slot
    /// decodes, the saved global rows, frozen window and tail bank never
    /// change. Its sampler, active cursor, features after the checkpoint
    /// and any speculative siblings are private.
    pub const Loan = struct {
        source: *const State,
        through: usize,
        skip: usize,
        first_tile: bool,
        terminal: bool = false,

        fn edge(self: Loan) usize {
            // The final prompt token is one verifier row. Even at an
            // exact boundary its window belongs to the preceding chunk.
            return (self.through - @as(usize, @intFromBool(self.terminal))) / c.chunk * c.chunk;
        }

        // @min(base, c.window) infers u12. Widen before multiplying
        // by either row size, including on a release build.
        fn destination(self: Loan) struct { rows: usize, kv: usize, taps: usize } {
            const rows: usize = if (self.edge() != 0) c.window else 0;
            return .{ .rows = rows, .kv = rows * row_bytes, .taps = rows * feature_bytes };
        }
    };

    fn transferable(self: *const State, ids: []const u32) usize {
        if (self.retry) |r| if (r.gap != 0) return 0;
        const n = self.restorePoint(ids);
        // A fork inside the first complete chunk can start from its
        // frozen rows. For a later fork we would also need the preceding
        // window, which a one-checkpoint slot does not retain.
        if (n != 0 or self.checkpoint / c.chunk != 1) return n;
        const limit = self.tailPlan().compatible(c.chunk, @min(ids.len - 1, c.chunk));
        const common = std.mem.findDiff(u32, ids[0..limit], self.prefix[0..limit]) orelse limit;
        return self.tailPlan().aligned(common);
    }

    /// A hint for the scheduler, never permission to reuse KV. After
    /// the producer finishes, bestPeer still checks the actual checkpoint.
    pub const PendingPrefix = struct {
        prefix: []const u32,
        // A tail must keep its cold matrix shape. Only wait for one of
        // the same length. A complete chunk can precede any continuation.
        prompt_len: ?usize,

        pub fn helps(self: PendingPrefix, ids: []const u32, have: usize, limit: usize) bool {
            const n = self.prefix.len;
            if (n <= have or n > limit or n >= ids.len) return false;
            if (self.prompt_len) |len| if (len != ids.len) return false;
            return std.mem.eql(u32, self.prefix, ids[0..n]);
        }
    };

    /// Call only on a partially completed prefill, with pos still at
    /// the beginning of the pending rows. Never expose live KV or taps.
    pub fn pendingPrefix(self: *const State, ids: []const u32) ?PendingPrefix {
        const edge = self.pos.length / c.chunk * c.chunk;
        const end = @min(edge + c.chunk, ids.len - 1);
        if (end > self.limit) return null;
        if (end == edge + c.chunk) return .{ .prefix = ids[0..end], .prompt_len = null };
        if (self.retry) |r| if (r.gap != 0) return null;
        const rows = end - edge;
        const n = edge + self.tailPlan().compatible(@min(rows, bank_rows), rows);
        if (n <= self.pos.length) return null;
        return .{ .prefix = ids[0..n], .prompt_len = ids.len };
    }

    pub fn bestPeer(self: *const State, ids: []const u32, first: bool, peers: []const *const State) ?Loan {
        if (peers.len == 0 or self.limit == 0 or ids.len <= 1) return null;
        const skip = if (first) self.reusable(ids) else self.pos.length;
        var best = skip;
        var found: ?Loan = null;
        for (peers) |other| {
            if (other == self or other.resident() <= best) continue;
            // An active peer can lend its immutable, pre-sampling logit
            // row with the full prompt. The recipient must have its own
            // protected bank. Never export a window with an undo gap.
            if (self.retry != null and ids.len <= self.limit and
                other.matchesTerminal(ids) and other.retry.?.gap == 0)
            {
                return .{ .source = other, .through = ids.len, .skip = skip, .first_tile = false, .terminal = true };
            }
            if (other.checkpoint <= best) continue;
            const n = other.transferable(ids);
            if (n <= best or n > self.limit) continue;
            // Never splice across an unverified prefix. This is either
            // the recipient's own proven restore or rows it just computed.
            best = n;
            found = .{ .source = other, .through = n, .skip = skip, .first_tile = n < c.chunk and other.checkpoint >= c.chunk };
        }
        return found;
    }

    pub fn importPrefix(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, ids: []const u32, loan: Loan) !void {
        const src = loan.source;
        const n = loan.through;
        const base = loan.edge();
        const dest = loan.destination();
        const prior = dest.rows;
        const extra = n - base;
        std.debug.assert(src != self and (if (loan.terminal) n == ids.len else n < ids.len) and n <= self.limit and n > loan.skip);
        std.debug.assert(std.mem.eql(u32, ids[0..n], src.prefix[0..n]));
        // Map before the first write. Never alias another slot's backing
        // pages or reserve anything beyond this request's admission.
        try self.mapThrough(n);
        const off = loan.skip * row_bytes;
        for (src.global, self.global) |from, to|
            try k.copy(ws, from, to, off, off, (n - loan.skip) * row_bytes, 0, 0, 1);
        if (prior != 0) {
            // Keep our own complete checkpoint as well as the live copy.
            const plane = c.window * row_bytes;
            try k.copy(ws, src.frozen.?, self.local, 0, 0, plane, plane, self.slotBytes(), planes);
            try k.copy(ws, src.frozen.?, self.frozen.?, 0, 0, plane, plane, plane, planes);
            if (self.features) |v| {
                try k.copy(ws, src.frozen_features.?, v, 0, 0, dest.taps, 0, 0, 1);
                try k.copy(ws, src.frozen_features.?, self.frozen_features.?, 0, 0, dest.taps, 0, 0, 1);
            }
            @memcpy(self.prefix[0..base], ids[0..base]);
        }
        if (extra != 0) {
            const from = if (loan.first_tile) src.frozen.? else src.local;
            const offset: usize = if (loan.first_tile) 0 else bank;
            const plane: usize = if (loan.first_tile) c.window * row_bytes else src.slotBytes();
            try k.copy(ws, from, self.local, offset * row_bytes, dest.kv, extra * row_bytes, plane, self.slotBytes(), planes);
            if (self.features) |v| {
                const taps = if (loan.first_tile) src.frozen_features.? else src.features.?;
                try k.copy(ws, taps, v, offset * feature_bytes, dest.taps, extra * feature_bytes, 0, 0, 1);
            }
        }
        self.pending_path = null;
        self.epoch +%= 1;
        self.invalidate();
        if (loan.terminal) {
            // Retain a second copy for later retries. Separate from the
            // live rows, which decode can compact or replace immediately.
            const terminal = src.retry.?.terminal.?;
            std.debug.assert(extra > 0 and extra <= c.chunk and terminal.pos.cursor == prior + extra);
            try k.copy(ws, src.local, self.local, bank * row_bytes, bank * row_bytes, extra * row_bytes, src.slotBytes(), self.slotBytes(), planes);
            if (self.features) |v| try k.copy(ws, src.features.?, v, bank * feature_bytes, bank * feature_bytes, extra * feature_bytes, 0, 0, 1);
            @memcpy(self.prefix[base..n], ids[base..n]);
            @memcpy(self.row(0), src.terminalRow());
            @memcpy(self.terminalRow(), self.row(0));
            self.best.slice(u32)[0] = terminal.best;
            self.pos = terminal.pos;
            self.checkpoint = src.checkpoint;
            self.retry.?.terminal = terminal;
        } else {
            self.checkpoint = base;
            self.pos = .{ .length = n, .cursor = prior + extra, .rotation = @min(n, c.window) % c.window };
        }
    }

    fn freeze(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, start: usize, gap: usize) !void {
        const count = c.window - gap;
        try k.copy(ws, self.local, self.frozen.?, (start + gap) * row_bytes, gap * row_bytes, count * row_bytes, self.slotBytes(), c.window * row_bytes, planes);
        if (self.frozen_features) |b| try k.copy(ws, self.features.?, b, (start + gap) * feature_bytes, gap * feature_bytes, count * feature_bytes, 0, 0, 1);
    }

    fn thaw(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, dst: usize, gap: usize, count: usize) !void {
        try k.copy(ws, self.frozen.?, self.local, gap * row_bytes, dst * row_bytes, count * row_bytes, c.window * row_bytes, self.slotBytes(), planes);
        if (self.frozen_features) |b| try k.copy(ws, b, self.features.?, gap * feature_bytes, dst * feature_bytes, count * feature_bytes, 0, 0, 1);
    }

    pub fn terminalRow(self: *const State) []u16 {
        // best has exactly one element per writable verifier row, even
        // for long copy rounds. The extra logit row has no live writer.
        return self.logits.slice(u16)[self.best.length / @sizeOf(u32) * c.vocab ..][0..c.vocab];
    }

    pub fn saveTerminal(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, ids: []const u32, pos: Position) !void {
        std.debug.assert(self.retry != null and ids.len == pos.length and ids.len <= self.limit);
        const base = self.savePoint(ids.len);
        std.debug.assert(self.checkpoint == base or self.checkpoint == ids.len - 1);
        // Short tails did not pass through saveTail. Preserve those
        // along with the final verifier input, never its prediction.
        const missing = ids.len - self.checkpoint;
        ws.barrier();
        try self.copyTail(k, ws, pos.cursor - missing, bank + self.checkpoint - base, missing);
        @memcpy(self.prefix[self.checkpoint..ids.len], ids[self.checkpoint..]);
    }

    pub fn publishTerminal(self: *State, pos: Position) void {
        // Called only after GPU completion, before the first target draw.
        @memcpy(self.terminalRow(), self.row(0));
        self.retry.?.terminal = .{ .pos = pos, .best = self.greedy(0) };
    }

    // Only nonterminal rows belong in this prefix. The last input
    // takes a different matrix reduction, even for a one-token reply.
    pub fn keepDecision(self: *State, rows: []const u32) void {
        std.debug.assert(self.decision and rows.len < self.capacity);
        @memcpy(self.prefix[0..rows.len], rows);
        self.checkpoint = rows.len;
    }

    pub fn decisionReuse(self: *const State, rows: []const u32) usize {
        std.debug.assert(self.decision and rows.len < self.capacity);
        return commonDecisionRows(self.prefix[0..self.checkpoint], rows);
    }

    pub fn commonDecisionRows(saved: []const u32, rows: []const u32) usize {
        const n = @min(saved.len, rows.len);
        const common = std.mem.findDiff(u32, saved[0..n], rows[0..n]) orelse n;
        // Complete chunks have identical shape. Apply the split-K and
        // minimum tail checks to the FIRST differing chunk, even for
        // a cut that goes several chunks back. Never reuse the marker.
        const base = common / c.chunk * c.chunk;
        const compatible = TailPlan.fine.compatible(@min(c.chunk, saved.len - base), @min(c.chunk, rows.len - base));
        return base + @min(compatible, TailPlan.fine.aligned(common - base));
    }

    /// Transfer the original nonterminal rows, including the tail used
    /// to select the compatible split. Do not round down and lose the
    /// cold shape. The caller publishes only after the GPU has finished.
    pub fn copyDecision(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, old: *const State) !void {
        std.debug.assert(self.decision and old.decision and self.capacity > old.capacity);
        const span = old.checkpoint * row_bytes;
        try k.copy(ws, old.local, self.local, 0, 0, span, old.slotBytes(), self.slotBytes(), planes);
        for (old.global, self.global) |src, dst| try k.copy(ws, src, dst, 0, 0, span, 0, 0, 1);
        self.keepDecision(old.prefix[0..old.checkpoint]);
    }

    /// Fork the immutable prefix into an adjacent range. All destinations
    /// must be disjoint from each other and the original prefix. The caller
    /// fences once after copying every branch.
    pub fn forkDecision(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, start: usize, n: usize) !void {
        std.debug.assert(self.decision and n != 0 and start >= n and start + n <= self.capacity);
        try k.copy(ws, self.local, self.local, 0, start * row_bytes, n * row_bytes, self.slotBytes(), self.slotBytes(), planes);
        for (self.global) |g| try k.copy(ws, g, g, 0, start * row_bytes, n * row_bytes, 0, 0, 1);
    }

    /// A disk transfer owns a busy slot, but not the queue between copies.
    /// Hide the old checkpoint from peers before overwriting even one plane.
    pub fn beginImport(self: *State, n: usize) !void {
        std.debug.assert(n <= self.limit);
        try self.mapThrough(n);
        self.invalidate();
        self.pending_path = null;
    }

    /// Like a peer loan, import only the complete frozen window and the
    /// protected tail. Never borrow a spill address from another reservation.
    /// restore() thaws these rows and resets the assistant epoch as usual.
    pub fn finishImport(self: *State, ids: []const u32, checkpoint: usize, best: ?u32) void {
        @memcpy(self.prefix[0..ids.len], ids);
        self.checkpoint = checkpoint;
        if (best) |id| {
            const base = checkpoint / c.chunk * c.chunk;
            var pos: Position = .{ .length = base, .cursor = c.window };
            if (ids.len > base + 1) pos = pos.advanced(ids.len - base - 1, .prefill);
            self.retry.?.terminal = .{ .pos = pos.advanced(1, .verify), .best = id };
        }
    }

    pub fn hasPreviousWindow(self: *const State) bool {
        const r = self.retry orelse return false;
        return self.checkpoint >= 2 * c.chunk and r.undoGap() == 0;
    }

    /// Gather the split undo window in *frozen* order. Its on-disk stripes
    /// can then be shared with a checkpoint one chunk earlier. Never read a
    /// missing suffix or persist a reservation-relative spill address.
    fn stagePrevious(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, buf: B, stripe: usize) !void {
        std.debug.assert(self.hasPreviousWindow());
        const r = self.retry.?;
        const gap = r.previous_gap orelse c.window;
        const spill = (r.spill_at orelse 0) * row_bytes;
        const size = gap * row_bytes;
        if (stripe <= local_planes) {
            const first = (stripe - 1) * self.global.len;
            const pitch = c.window * row_bytes;
            if (gap != 0) for (0..self.global.len) |i| {
                const plane = first + i;
                try k.copy(ws, self.global[plane / local_planes], buf, spill + plane % local_planes * size, i * pitch, size, 0, 0, 1);
            };
            if (gap < c.window) try k.copy(ws, self.local, buf, first * self.slotBytes() + (bank + 1 + gap) * row_bytes, size, pitch - size, self.slotBytes(), pitch, self.global.len);
            return;
        }
        // copySpill splits the first gap feature rows evenly across all
        // global buffers. Intersect each piece with the requested stripe.
        const start = (stripe - local_planes - 1) * per_token * c.window;
        const end = start + per_token * c.window;
        const piece = gap * tap_bytes;
        for (self.global, 0..) |g, i| {
            const lo = @max(start, i * piece);
            const hi = @min(end, (i + 1) * piece);
            if (lo < hi) try k.copy(ws, g, buf, spill + local_planes * size + lo - i * piece, lo - start, hi - lo, 0, 0, 1);
        }
        const lo = @max(start, gap * feature_bytes);
        if (lo < end) try k.copy(ws, self.features.?, buf, (bank + 1) * feature_bytes + lo, lo - start, end - lo, 0, 0, 1);
    }

    pub const Window = enum { frozen, bank, previous };

    /// Each stripe fits one 26 MiB shared buffer. Stripe 0 is global K/V,
    /// 1..3 are the 78 local planes and 4..8 partition the contiguous taps.
    /// Frozen storage has no overhang; the bank shares the live plane pitch.
    pub fn stage(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, buf: B, start: usize, rows: usize, stripe: usize, window: Window, comptime save_rows: bool) !void {
        const span = rows * row_bytes;
        if (stripe == 0) {
            for (self.global, 0..) |g, i| {
                if (save_rows) {
                    try k.copy(ws, g, buf, start * row_bytes, i * span, span, 0, 0, 1);
                } else {
                    try k.copy(ws, buf, g, i * span, start * row_bytes, span, 0, 0, 1);
                }
            }
            return;
        }
        if (save_rows and window == .previous) return self.stagePrevious(k, ws, buf, stripe);
        const tail = window == .bank;
        const taps = stripe > local_planes;
        const src = if (taps) (if (tail) self.features.? else self.frozen_features.?) else (if (tail) self.local else self.frozen.?);
        const pitch = if (tail) self.slotBytes() else c.window * row_bytes;
        const from: usize = if (tail) bank else 0;
        const offset = if (taps)
            from * feature_bytes + (stripe - local_planes - 1) * rows * per_token
        else
            from * row_bytes + (stripe - 1) * self.global.len * pitch;
        const size = if (taps) rows * per_token else span;
        const count: usize = if (taps) 1 else self.global.len;
        if (save_rows) {
            try k.copy(ws, src, buf, offset, 0, size, pitch, size, count);
        } else {
            try k.copy(ws, buf, src, 0, offset, size, size, pitch, count);
        }
    }

    pub fn restore(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, ids: []const u32) !usize {
        self.pending_path = null;
        if (self.decision) {
            const n = self.decisionReuse(ids[0 .. ids.len - 1]);
            // All layers still have [0,n) at its original address. From
            // this point a cancellation must not expose overwritten KV.
            self.invalidate();
            self.pos = .{ .length = n, .cursor = n, .rotation = @min(n, c.window) % c.window };
            return n;
        }
        const n = self.reusable(ids);
        const exact = n != 0 and n == ids.len;
        self.epoch +%= 1;
        // If n is itself a boundary, a terminal row belongs to the
        // preceding chunk. An ordinary prefill hit starts the next one.
        const base = (n - @as(usize, @intFromBool(exact))) / c.chunk * c.chunk;
        const extra = n - base;
        const prior: usize = @min(base, c.window);
        const undo = n > 0 and base < self.checkpoint / c.chunk * c.chunk;
        const retry: Retry = self.retry orelse .{};
        const gap = if (undo) retry.undoGap().? else if (n > 0) retry.gap else 0;
        std.debug.assert(gap <= extra and gap <= prior);
        if (undo) {
            // Join the spill and bank before replacing frozen. Its
            // leading rows still hold the continuation of this window.
            std.debug.assert(!exact);
            const skip = retry.previous_gap orelse c.window;
            if (retry.spill_at) |start| try self.copySpill(k, ws, start, skip, false);
            if (prior > skip) try self.copyTail(k, ws, bank + 1 + skip, skip, prior - skip);
            if (extra != 0) try self.thaw(k, ws, prior, 0, extra);
            if (prior != 0) {
                ws.barrier();
                try self.freeze(k, ws, 0, gap);
            }
        } else {
            if (prior != 0) try self.thaw(k, ws, gap, gap, prior - gap);
            if (extra != 0) try self.copyTail(k, ws, bank, prior, extra);
        }
        if (exact) {
            const t = self.retry.?.terminal.?;
            std.debug.assert(t.pos.cursor == prior + extra);
            self.pos = t.pos;
            @memcpy(self.row(0), self.terminalRow());
            self.best.slice(u32)[0] = t.best;
        } else {
            self.invalidate();
            if (self.retry) |*r| {
                r.gap = gap;
                // The bank survives an extension inside the current
                // chunk. Account for tail writes before allowing undo.
                if (!undo and base != 0) {
                    if (retry.previous_gap) |missing| r.previous_gap = Retry.fit(base, ids.len, missing);
                    if (r.previous_gap == retry.previous_gap) r.spill_at = retry.spill_at;
                }
            }
            self.checkpoint = base;
            self.pos = .{ .cursor = prior + extra, .length = n, .rotation = @min(n, c.window) % c.window };
        }
        if (n != 0) ws.barrier();
        return n;
    }

    pub fn savePoint(self: *const State, n: usize) usize {
        return @min(n -| 1, self.limit) / c.chunk * c.chunk;
    }

    pub fn save(self: *State, k: *const gpu.Kernels, ws: *m.Workspace, ids: []const u32, pos: Position) !void {
        std.debug.assert(pos.length > 0 and pos.length % c.chunk == 0 and pos.length <= self.savePoint(ids.len));
        const start = pos.cursor - c.window;
        try self.freeze(k, ws, start, 0);
        if (self.retry) |*r| {
            r.previous_gap = Retry.fit(pos.length, ids.len, r.gap);
            r.spill_at = null;
            if (pos.length > c.window and ids.len - pos.length <= c.chunk) {
                std.debug.assert(start == c.window);
                const skip = r.previous_gap orelse c.window;
                if (skip < c.window) try self.copyTail(k, ws, skip, bank + 1 + skip, c.window - skip);
                try self.saveSpill(k, ws, ids.len, skip);
            }
            r.gap = 0;
        }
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

test "Glimmer tail checkpoint resolves exact common prefix, rerender and width changes" {
    const expect = std.testing.expectEqual;
    var previous = [_]u32{31} ** 8192;
    var now = previous;
    var s: State = undefined;
    s.prefix = &previous;
    s.retry = null;
    s.checkpoint = 0;
    try expect(0, s.restorePoint(&now));
    try expect(0, s.restorePoint(&.{}));
    const base = 2 * c.chunk;
    s.checkpoint = base;
    try expect(0, s.restorePoint(now[0..base]));
    try expect(base, s.restorePoint(&now));
    s.checkpoint = base + 1635;
    try expect(base + 1600, s.restorePoint(&now));
    try expect(base + 1472, s.restorePoint(now[0 .. base + 1636]));
    now[base + 440] = 15;
    try expect(base + 384, s.restorePoint(&now));
    now[base + 7] = 76;
    try expect(base, s.restorePoint(&now));
    now[base - 1] = 44;
    try expect(0, s.restorePoint(&now));
    now = previous;
    try expect(base, s.restorePoint(now[0 .. base + 1025]));
    s.checkpoint = base + 880;
    try expect(base, s.restorePoint(&now));
    try expect(base + 832, s.restorePoint(now[0 .. base + 1025]));
    s.checkpoint = 1905;
    try expect(1856, s.restorePoint(&now));
    try expect(0, s.restorePoint(now[0..130]));
    s.checkpoint = base + State.bank_rows;
    try expect(base + 1856, s.restorePoint(&now));
    s.checkpoint = base + 832;
    try expect(base, s.restorePoint(now[0 .. base + 193]));
    try expect(base + 64, s.restorePoint(now[0 .. base + 194]));
    s.checkpoint = 0;
    try expect(0, s.restorePoint(&now));
}

test "Glimmer tail checkpoint never aliases a live row or a speculative sibling" {
    for (0..State.bank) |cursor| {
        const pos = Position{ .cursor = cursor, .length = cursor };
        const n = State.copyRoom(pos);
        try std.testing.expect(n >= c.proposals and n <= c.wide_rows);
        try std.testing.expect(pos.compacted().cursor + n <= State.bank);
    }
    for ([_]TailPlan{ .{}, TailPlan.fine }) |plan| for (0..c.chunk) |tail| {
        const stored: usize = @min(tail, State.bank_rows);
        try std.testing.expect(State.bank + stored <= slots);
        try std.testing.expect(c.window + stored <= State.bank);
        try std.testing.expectEqual(tail / plan.stride, stored / plan.stride);
        try std.testing.expectEqual(tail > 1024, stored > 1024);
        for (0..c.chunk + 1) |want| {
            const n = plan.compatible(stored, want);
            if (n == 0) continue;
            try std.testing.expect(n <= tail and n % plan.stride == 0);
            try std.testing.expect(want >= n + plan.keep and tail > 128);
            try std.testing.expectEqual(tail > 1024, want > 1024);
            try std.testing.expect(c.window + n + (want - n) <= State.bank);
        }
    };
}

test "a cache cap one token short keeps the finer tile without terminal reuse" {
    var ids = [_]u32{4} ** 2398;
    var old = ids;
    var s: State = undefined;
    s.prefix = &old;
    s.limit = ids.len - 1;
    s.checkpoint = s.limit;
    s.retry = .{};
    // 349 stored prefill rows after the boundary. The next tile would
    // run past the last valid 32-row boundary with nine rows remaining.
    try std.testing.expectEqual(2048 + 320, s.reusable(&ids));
    ids[2048 + 319] += 1;
    try std.testing.expectEqual(2048 + 288, s.reusable(&ids));
    s.retry = null;
    try std.testing.expectEqual(2048 + 192, s.reusable(&ids));
}

test "a nine-row suffix retains a complete attention grid and refuses a different KV split" {
    var ids = [_]u32{31} ** (2 * c.chunk);
    var previous = ids;
    var s: State = undefined;
    s.prefix = &previous;
    s.retry = .{};
    const eq = std.testing.expectEqual;
    for ([_]usize{ 0, c.chunk }) |edge| {
        s.checkpoint = edge + 169;
        try eq(edge + 160, s.reusable(ids[0 .. edge + 170]));
        try eq(edge + 128, s.reusable(ids[0 .. edge + 169]));
        ids[edge + 159] += 1;
        try eq(edge + 128, s.reusable(ids[0 .. edge + 170]));
        ids[edge + 159] -= 1;
        try eq(edge, s.reusable(ids[0 .. edge + 1026]));
        try eq(edge, s.reusable(ids[0 .. edge + 129]));
        s.retry = null;
        try eq(edge, s.reusable(ids[0 .. edge + 170]));
        s.retry = .{};
    }
}

test "Glimmer checkpoint reuse on two agent sessions with unchanged prompt prefixes" {
    // Observed lengths only. The previous prompt is a prefix of the
    // next one in this test. The tokens in both sessions are synthetic.
    const sessions = [_][]const usize{
        &.{
            6657,   7381,   8959,   13334,  17884,  22228, 26398, 27284, 31421,
            35198,  36587,  40068,  42475,  43329,  44297, 47709, 51145, 57154,
            58321,  58482,  61869,  62065,  65481,  67153, 69076, 72734, 73714,
            75986,  77014,  77774,  79473,  79857,  80339, 80765, 81223, 83502,
            83986,  85483,  86955,  87626,  88793,  89730, 90149, 91747, 92354,
            92927,  94154,  96038,  96603,  97217,  97746, 98403, 98854, 99770,
            100102, 100504, 100853, 101019, 101212,
        },
        &.{
            6654,  7438,  11879, 15411, 16477, 20121, 20660, 24646, 25823,
            27909, 32153, 36463, 36973, 40431, 45464, 48908, 54934, 55139,
            55946, 57266, 57540, 59558, 60400, 63981, 66837, 69298, 70287,
            71417, 73967, 75345, 76484, 76718, 77571, 77809, 78077, 78341,
            78685, 78945, 79195, 79470, 80082, 81554, 82517, 83184, 83808,
            84265, 84752, 86367, 88012, 88144, 88615, 88911, 89830, 90010,
            90648, 93819, 94267, 94896, 95103, 95764, 95923, 96074,
        },
    };
    const ids = try std.testing.allocator.alloc(u32, 114688);
    defer std.testing.allocator.free(ids);
    @memset(ids, 333);
    var s: State = undefined;
    s.limit = ids.len;
    s.prefix = ids;
    s.retry = null;
    var full_chunks: usize = 0;
    var computed: usize = 0;
    var fine_computed: usize = 0;
    var fine_hits: usize = 0;
    var improved: usize = 0;
    for (sessions) |lengths| {
        for (lengths[0 .. lengths.len - 1], lengths[1..]) |previous, next| {
            const base = s.savePoint(previous);
            const tail = previous - 1 - base;
            s.checkpoint = base + if (tail > 128) @min(State.bank_rows, tail) else 0;
            const got = s.restorePoint(ids[0..next]);
            try std.testing.expect(got >= base and got < previous);
            full_chunks += next - base;
            computed += next - got;
            improved += @intFromBool(got > base);

            // This run never reuses a full retry. Only vary the partial
            // checkpoint, retaining the previous split-K restrictions.
            s.retry = .{};
            s.checkpoint = base + if (tail > 128) tail else 0;
            const fine = s.reusable(ids[0..next]);
            try std.testing.expect(fine >= got and fine < previous);
            fine_computed += next - fine;
            fine_hits += @intFromBool(fine > got);
            s.retry = null;
        }
    }
    try std.testing.expectEqual(312591, full_chunks);
    try std.testing.expectEqual(208911, computed);
    try std.testing.expectEqual(206703, fine_computed);
    try std.testing.expectEqual(39, fine_hits);
    try std.testing.expectEqual(77, improved);
}

test "Glimmer imported tail starts after the complete local window in both buffers" {
    for ([_]usize{ 128, 2048, 3904, 8000, 278336 }) |n| {
        const loan = State.Loan{ .source = undefined, .through = n, .first_tile = n < 2048, .skip = 0 };
        const dest = loan.destination();
        const full = n >= 2048;
        try std.testing.expectEqual(@as(usize, if (full) 1048576 else 0), dest.kv);
        try std.testing.expectEqual(@as(usize, if (full) 136314880 else 0), dest.taps);
        try std.testing.expectEqual(dest.rows * row_bytes, dest.kv);
        try std.testing.expectEqual(dest.rows * feature_bytes, dest.taps);
    }
}

test "Glimmer cross-slot reuse stops at proven prompt rows and compatible NAX tiles" {
    const expect = std.testing.expectEqual;
    var source_ids = [_]u32{17} ** 8192;
    var ids = source_ids;
    var src: State = undefined;
    src.retry = null;
    src.prefix = &source_ids;
    src.checkpoint = c.chunk;
    // Neither live cursor nor accepted speculative rows can extend the match.
    src.pos = .{ .length = 7_999 };
    var dst: State = undefined;
    dst.retry = null;
    dst.limit = 8192;
    dst.checkpoint = 0;
    const peers = [_]*const State{ &src, &dst };
    const loan = dst.bestPeer(&ids, true, &peers).?;
    try expect(c.chunk, loan.through);
    try expect(0, loan.skip);
    try std.testing.expect(!loan.first_tile);
    ids[961] = 1;
    const tile = dst.bestPeer(&ids, true, &peers).?;
    try expect(960, tile.through);
    try std.testing.expect(tile.first_tile);
    try expect(null, dst.bestPeer(ids[0..1025], true, &peers));
    try expect(896, dst.bestPeer(ids[0..1026], true, &peers).?.through);
    try expect(null, dst.bestPeer(&.{}, true, &peers));
    try expect(null, dst.bestPeer(ids[0..1], true, &peers));
    ids[39] = 0;
    try expect(null, dst.bestPeer(&ids, true, &peers));
    ids = source_ids;
    src.checkpoint = 6144 + 512;
    const tail = dst.bestPeer(ids[0..6657], true, &peers).?;
    try expect(6464, tail.through);
    try std.testing.expect(!tail.first_tile);
    try expect(6144, dst.bestPeer(&ids, true, &peers).?.through);
    ids[3333] = 1;
    try expect(null, dst.bestPeer(&ids, true, &peers));
    ids = source_ids;
    dst.pos = .{ .length = 4096 };
    try expect(4096, dst.bestPeer(&ids, false, &peers).?.skip);
    dst.pos.length = 6144;
    try expect(null, dst.bestPeer(&ids, false, &peers));
    dst.limit = 2048;
    try expect(null, dst.bestPeer(&ids, true, &peers));
    dst.limit = 0;
    try expect(null, dst.bestPeer(&ids, true, &peers));
}

test "Glimmer shared prefill extends a private hit once, from the longest compatible peer" {
    var ids = [_]u32{75} ** 8193;
    var owner: State = undefined;
    owner.limit = 8192;
    owner.prefix = &ids;
    owner.retry = null;
    owner.checkpoint = 2048;
    var farther: State = undefined;
    farther.retry = null;
    farther.prefix = &ids;
    farther.checkpoint = 6144;
    var near: State = undefined;
    near.retry = null;
    near.prefix = &ids;
    near.checkpoint = 4096;
    const peers = [_]*const State{ &owner, &near, &farther };
    const loan = owner.bestPeer(&ids, true, &peers).?;
    try std.testing.expect(loan.source == &farther);
    try std.testing.expectEqual(2048, loan.skip);
    try std.testing.expectEqual(6144, loan.through);
    owner.checkpoint = 6144;
    try std.testing.expectEqual(null, owner.bestPeer(&ids, true, &peers));
}

test "Glimmer peer retries copy only complete prompts with a protected terminal row" {
    const expect = std.testing.expectEqual;
    var prefix = [_]u32{71} ** 8193;
    var request = prefix;
    var owner: State = undefined;
    owner.prefix = &prefix;
    var other: State = undefined;
    other.limit = request.len;
    other.checkpoint = 0;
    const peers = [_]*const State{&owner};

    for ([_]usize{ 2, 129, 130, 1025, 2048, 2049, 6144, 6146, 6657, 8192, 8193 }) |n| {
        const base = (n - 1) / c.chunk * c.chunk;
        owner.checkpoint = if (n - base > 129) n - 1 else base;
        owner.retry = .{ .terminal = .{ .pos = .{ .length = n }, .best = 33 } };
        other.retry = .{};
        const ids = request[0..n];
        const loan = other.bestPeer(ids, true, &peers).?;
        try std.testing.expect(loan.terminal and !loan.first_tile);
        try expect(n, loan.through);
        try expect(base, loan.edge());
        try expect(@min(base, c.window), loan.destination().rows);
        other.pos = .{ .length = n - 1 };
        try expect(n - 1, other.bestPeer(ids, false, &peers).?.skip);
        request[n - 1] += 1;
        if (other.bestPeer(ids, true, &peers)) |partial| {
            try std.testing.expect(!partial.terminal and partial.through < n);
        }
        request[n - 1] -= 1;
        owner.retry.?.gap = 1;
        try expect(null, other.bestPeer(ids, true, &peers));
        owner.retry.?.gap = 0;
        other.retry = null;
        if (other.bestPeer(ids, true, &peers)) |partial| try std.testing.expect(!partial.terminal);
        other.retry = .{};
        owner.retry.?.terminal = null;
        if (other.bestPeer(ids, true, &peers)) |partial| try std.testing.expect(!partial.terminal);
    }
}

test "Glimmer terminal rows require identical IDs, live global KV and a separate verifier slot" {
    const expect = std.testing.expectEqual;
    var prefix = [_]u32{58} ** 10241;
    var now = prefix;
    var s: State = undefined;
    s.prefix = &prefix;
    s.limit = prefix.len;
    s.retry = .{};
    try expect((State.bank + 1 + c.chunk) * row_bytes, s.slotBytes());
    for ([_]usize{ 2, 128, 129, 130, 1024, 2048, 2049, 3600, 4096, 4100, 8192, 8193 }) |n| {
        const base = s.savePoint(n);
        s.checkpoint = if (n - base > 129) n - 1 else base;
        s.retry = .{ .terminal = .{ .pos = .{ .length = n }, .best = 901 } };
        try expect(n, s.resident());
        try expect(n, s.reusable(now[0..n]));
        try expect(s.restorePoint(now[0 .. n + 1]), s.reusable(now[0 .. n + 1]));
        try std.testing.expect(s.transferable(now[0..n]) < n);
        now[n - 1] += 1;
        try std.testing.expect(s.reusable(now[0..n]) < n);
        now[n - 1] -= 1;
    }
    try expect(8193, s.resident());
    s.retainStripes(4);
    try expect(8192, s.resident());
    try expect(8192, s.reusable(now[0..8193]));
    s.retainStripes(3);
    try expect(0, s.resident());
    try expect(0, s.reusable(&now));
}

test "Glimmer imported terminal uses the cold verifier cursor and forgets the old reservation" {
    const ids = [_]u32{58} ** 6144;
    var prefix: [ids.len]u32 = undefined;
    var s: State = undefined;
    s.prefix = &prefix;
    s.limit = prefix.len;
    s.sparse = null;
    for ([_]usize{ 1, 2, 3, 128, 129, 130, 2047, 2048 }) |tail| {
        s.retry = .{ .previous_gap = 42, .spill_at = 8000 };
        const n = 4096 + tail;
        try s.beginImport(n);
        try std.testing.expectEqual(0, s.resident());
        s.finishImport(ids[0..n], if (tail <= 129) 4096 else n - 1, 123);
        try std.testing.expectEqual(n, s.reusable(ids[0..n]));
        try std.testing.expect(!s.hasPreviousWindow());
        const terminal = s.retry.?.terminal.?;
        try std.testing.expectEqual(123, terminal.best);
        try std.testing.expectEqual(2048 + tail, terminal.pos.cursor);
        try std.testing.expectEqual(@as(usize, if (tail == 2) 2 else 1), terminal.pos.rotation);
    }
}

test "Glimmer undo of a terminal token uses the previous window and only compatible complete tiles" {
    const expect = std.testing.expectEqual;
    var prefix = [_]u32{58} ** 8256;
    var now = prefix;
    var s: State = undefined;
    s.prefix = &prefix;
    s.limit = prefix.len;
    for ([_]usize{ c.chunk, 4 * c.chunk }) |edge| {
        const base = edge - c.chunk;
        s.checkpoint = edge;
        s.retry = .{ .previous_gap = 0, .terminal = .{ .pos = .{ .length = edge + 1 }, .best = 51 } };
        try expect(edge + 1, s.reusable(now[0 .. edge + 1]));
        try expect(edge, s.reusable(now[0 .. edge + 2]));
        try expect(base + 2016, s.reusable(now[0..edge]));
        try expect(base, s.reusable(now[0 .. base + 1025]));
        try expect(0, s.reusable(now[0..base]));
        now[base + 645] += 1;
        try expect(base + 640, s.reusable(now[0 .. edge + 1]));
        now[base + 645] -= 1;
        now[1] += 1;
        try expect(0, s.reusable(&now));
        now[1] -= 1;
        s.invalidate();
        try expect(0, s.reusable(now[0..edge]));
    }
}

test "Glimmer partial undo fits behind the new tail and covers every row in the live window" {
    const expect = std.testing.expectEqual;
    const edge = 4 * c.chunk;
    const base = edge - c.chunk;
    var prefix = [_]u32{17} ** (edge + c.chunk);
    var now = prefix;
    var s: State = undefined;
    s.prefix = &prefix;
    s.limit = prefix.len;
    const last = TailPlan.fine.compatible(c.chunk, c.chunk - 1);
    for (1..c.chunk + 1) |tail| {
        const retained = Retry.fit(edge, edge + tail, 0);
        s.retry = .{ .previous_gap = retained };
        s.checkpoint = if (tail > 129) edge + tail - 1 else edge;
        if (tail - 1 <= last) {
            const skip = retained.?;
            try expect(tail - 1, skip);
            try std.testing.expect(State.bank + tail <= State.bank + 1 + skip);
            try expect(s.slotBytes(), (State.bank + 1 + skip + c.window - skip) * row_bytes);
            try expect(base + last, s.reusable(now[0..edge]));
            if (skip != 0) {
                now[base + skip - 1] += 1;
                try expect(0, s.reusable(now[0..edge]));
                now[base + skip - 1] -= 1;
            }
        } else {
            try expect(null, retained);
            try expect(0, s.reusable(now[0..edge]));
        }
        try expect(@as(?usize, 0), Retry.fit(c.chunk, c.chunk + tail, 0));
    }
    try expect(null, Retry.fit(edge, edge + c.chunk + 1, 0));
    try expect(@as(?usize, 600), Retry.fit(edge, edge + 17, 600));
    try expect(@as(?usize, 700), Retry.fit(edge, edge + 701, 600));
}

test "Glimmer undo loses only the spilled prefix on a speculative write past its boundary" {
    const expect = std.testing.expectEqual;
    var prefix = [_]u32{17} ** 9000;
    var now = prefix;
    now[6591] += 1;
    var s: State = undefined;
    s.prefix = &prefix;
    s.checkpoint = 8999;
    s.retry = .{ .previous_gap = 807 };
    s.capacity = 9000 + 8 * 807;
    s.sparse = null;
    s.features = @as(B, undefined);
    try expect(9000, s.spillRange(9000, 807).?.start);
    try expect(null, s.spillRange(9001, 807));
    s.features = null;
    const start = s.spillRange(9000, 807).?.start;
    try expect(s.capacity - 3 * 807, start);
    s.retry.?.spill_at = start;
    s.retry.?.writingThrough(start);
    try expect(6560, s.reusable(&now));
    s.retry.?.writingThrough(start + 1);
    try expect(0, s.reusable(&now));
    try expect(8160, s.reusable(prefix[0..8192]));
    s.retry.?.gap = 1;
    try expect(null, s.spillRange(9000, 807));
}

test "Glimmer undo bounds pooled spills and forgets unmapped rows before a retry" {
    const expect = std.testing.expectEqual;
    var prefix = [_]u32{28} ** 8192;
    var edit = prefix;
    edit[4543] += 1;
    var s: State = undefined;
    s.capacity = c.default_context_tokens;
    s.prefix = &prefix;
    s.checkpoint = prefix.len - 1;
    s.retry = .{ .terminal = .{ .pos = .{ .length = prefix.len }, .best = 3 } };
    s.features = @as(B, undefined);
    s.sparse = @as(m.SparseGroup, undefined);
    s.reserved = 11;
    try expect(null, s.spillRange(prefix.len, c.window));
    s.reserved = 12;
    try expect(prefix.len, s.spillRange(prefix.len, c.window).?.start);
    s.reserved = 20;
    const range = s.spillRange(prefix.len, c.window).?;
    try expect(13 * c.chunk, range.end);
    s.limit = s.capacity;
    try expect(c.stripes(range.end), s.prefillStripes(prefix.len));
    try expect(1, s.prefillStripes(c.chunk));
    try expect(3, s.prefillStripes(2 * c.chunk + 1));
    try expect(5 * c.chunk, range.start);
    s.retry.?.spill_at = range.start;
    try expect(4512, s.reusable(&edit));
    s.retainStripes(12);
    try expect(0, s.reusable(&edit));
    try expect(8192, s.reusable(&prefix));
}

test "Glimmer undo keeps the current frozen window on a partial trim and refuses incomplete peer loans" {
    const expect = std.testing.expectEqual;
    var prefix = [_]u32{17} ** 9300;
    var now = prefix;
    var s: State = undefined;
    s.prefix = &prefix;
    s.limit = prefix.len;
    s.checkpoint = 8999;
    s.retry = .{ .previous_gap = 807, .terminal = .{ .pos = .{ .length = 9000 }, .best = 79 } };
    s.retainStripes(4);
    try expect(8192, s.resident());
    try expect(null, s.retry.?.terminal);
    try expect(8160, s.reusable(now[0..8192]));
    try expect(7808, s.reusable(now[0..7830]));
    s.retainStripes(3);
    try expect(0, s.resident());
    try expect(null, s.retry.?.previous_gap);

    // Simulate the state after the shortened input completed. Its
    // earliest reusable tile must cover the lost 807 rows on every use.
    s.checkpoint = 8191;
    s.retry = .{ .gap = 807, .terminal = .{ .pos = .{ .length = 8192 }, .best = 43 } };
    try expect(8192, s.reusable(now[0..8192]));
    try expect(8160, s.reusable(now[0..8193]));
    try expect(0, s.transferable(now[0..8193]));
    try expect(0, s.reusable(now[0..6800]));
    now[6144 + 832] += 1;
    try expect(6144 + 832, s.reusable(now[0..8192]));
    now[6144 + 831] += 1;
    try expect(0, s.reusable(now[0..8192]));
    s.retainStripes(3);
    try expect(0, s.resident());
}

test "short Glimmer decisions reuse only cold-compatible prefill rows and invalidate before overwrite" {
    const T = std.testing;
    var prefix: [State.decision_rows]u32 = undefined;
    var s: State = undefined;
    s.capacity = prefix.len;
    s.decision = true;
    s.prefix = &prefix;
    s.checkpoint = 0;
    s.retry = null;
    s.limit = 0;
    var input = [_]u32{20} ** State.decision_rows;
    s.keepDecision(input[0..213]);
    try T.expectEqual(192, s.decisionReuse(input[0..213]));
    try T.expectEqual(0, s.decisionReuse(input[0..128]));
    try T.expectEqual(96, s.decisionReuse(input[0..136]));
    try T.expectEqual(128, s.decisionReuse(input[0..137]));
    input[162] = 44;
    try T.expectEqual(160, s.decisionReuse(input[0..512]));
    var k: gpu.Kernels = undefined;
    var ws: m.Workspace = undefined;
    // Compact restore must not issue any command, including a KV copy.
    try T.expectEqual(160, try s.restore(&k, &ws, input[0..214]));
    try T.expectEqual(Position{ .cursor = 160, .length = 160, .rotation = 160 }, s.pos);
    try T.expectEqual(0, s.checkpoint);
    try T.expectEqual(0, s.decisionReuse(input[0..213]));
    try s.saveTail(&k, &ws, input[0..214], .{ .length = 213, .cursor = 213 });
    try T.expectEqual(213, s.checkpoint);
    input[12] = 5; // Rendered date changed.
    try T.expectEqual(0, s.decisionReuse(input[0..213]));
    s.keepDecision(input[0..128]);
    try T.expectEqual(0, s.decisionReuse(input[0..512]));
    s.keepDecision(input[0 .. input.len - 1]);
    for (1..input.len) |n| {
        const restored = s.decisionReuse(input[0..n]);
        try T.expectEqual(TailPlan.fine.compatible(input.len - 1, n), restored);
        if (restored != 0) {
            try T.expectEqual(0, restored % 32);
            try T.expect(n - restored >= 9);
        }
    }
}

test "compact decision KV offsets and activation storage fit the reserved private state" {
    const T = std.testing;
    const n = State.decision_rows;
    var s: State = undefined;
    s.decision = true;
    s.retry = null;
    s.capacity = n;
    s.local.length = n * planes * row_bytes;
    try T.expectEqual(n * row_bytes, s.slotBytes());
    try T.expectEqual(s.local.length, s.kv(c.layers - 2).v + n * row_bytes);
    const activations = State.activationBytes(n);
    const compact = n * per_token + s.local.length + c.proposals * (c.vocab * 2 + 4) + activations;
    try T.expect(compact <= bytes(n, true, false) + retryBytes(false) + activations);
    try T.expect(compact < 85 << 20);
    s.decision = false;
    for ([_]usize{ slots, slots + extra_slots }) |pitch| {
        s.retry = if (pitch == slots) null else .{};
        try T.expectEqual(pitch * row_bytes, s.slotBytes());
    }
}

test "Glimmer decisions use the original cold chunk and K partitions on a long edit" {
    const T = std.testing;
    var saved = [_]u32{7} ** State.flat_limit;
    var ids = saved;
    // Push a mismatch back through more than one full chunk, or
    // change the logical width of just the final partial chunk.
    for ([_]usize{ 0, c.chunk, 2 * c.chunk, 3 * c.chunk }) |base| {
        for ([_]usize{ 1, 128, 129, 136, 137, 512, 1024, 1025, 2032, 2048 }) |before| {
            for ([_]usize{ 1, 128, 129, 136, 137, 512, 1024, 1025, 2032, 2048 }) |after| {
                const exact = before == c.chunk and after == c.chunk;
                const fine = if (exact) c.chunk else TailPlan.fine.compatible(before, after);
                try T.expectEqual(base + fine, State.commonDecisionRows(saved[0 .. base + before], ids[0 .. base + after]));
            }
        }
        ids[base + 1167] = 1;
        try T.expectEqual(base + 1152, State.commonDecisionRows(&saved, &ids));
        ids[base + 1167] = 7;
    }
    var s: State = undefined;
    s.decision = true;
    s.prefix = &saved;
    s.capacity = State.flat_limit;
    s.checkpoint = 6699;
    s.retry = null;
    s.sparse = null;
    var k: gpu.Kernels = undefined;
    var ws: m.Workspace = undefined;
    ids[6659] = 6;
    const n = try s.restore(&k, &ws, ids[0..6721]);
    try T.expectEqual(6656, n);
    try T.expectEqual(0, s.checkpoint);
    try T.expectEqual(Position{ .length = n, .cursor = n, .rotation = 0 }, try s.prepare(&k, &ws, 64));
    try T.expectError(error.ContextExceeded, s.prepare(&k, &ws, State.flat_limit - n + 1));
    const extent = State.flat_limit * row_bytes;
    try T.expectEqual(planes * extent, s.kv(c.layers - 2).v + extent);
    try T.expectEqual(State.flat_limit * per_token + planes * extent + c.proposals * (c.vocab * 2 + 4) +
        State.activationBytes(State.flat_limit), State.decisionBytes(State.flat_limit));
    try T.expectEqual(bytes(State.flat_limit + 1, true, false) + retryBytes(false) +
        State.activationBytes(State.flat_limit + 1), State.decisionBytes(State.flat_limit + 1));
}
