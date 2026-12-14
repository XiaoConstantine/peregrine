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
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const hyper = @import("hyper.zig");
const gdn = @import("gdn.zig");
const attention = @import("attention.zig");
const moe = @import("moe.zig");
const ple = @import("ple.zig");

const head_threads = 1024;
/// generate_step's prefill_step_size.
const prefill_step = 2048;

pub const Pipelines = struct {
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
    linear: struct { conv: metal.Buffer, recurrent: metal.Buffer },
    sparse: attention.Cache,
};

/// One sequence's decode state for up to `capacity` tokens. After a failed
/// step or prefill it is inconsistent: drop it, and never retry on it or
/// keep it as a prefix. (A prefill refuses unported routes before it
/// changes anything, but a failure while encoding or running a layer can
/// leave earlier layers updated.)
pub const State = struct {
    hyper: metal.Buffer, // BF16 [4, 2048]
    x: metal.Buffer,
    y: metal.Buffer,
    inject: metal.Buffer,
    logits: metal.Buffer,
    lse: metal.Buffer,
    next: metal.Buffer, // u32, the step's greedy token
    layers: [inv.num_layers]LayerState,
    ple: ple.State,
    pos: u32 = 0,
    capacity: u32,

    /// Bytes each token of capacity takes: keys and values of the 10
    /// attention layers, and their indexer raw and block keys.
    const per_token = inv.num_layers / 4 * (2 * inv.num_kv_heads * inv.head_dim * 2 + 2 * attention.index_dim * 2);

    /// Bytes `init` allocates for `capacity` tokens.
    fn sizeFor(capacity: u64) u64 {
        const fixed = (inv.hc_dim + 2 * inv.hidden + inv.hc_count + inv.vocab + 1) * 2 + 4 + ple.conv_state_bytes;
        const linear_layers = inv.num_layers / 4 * 3;
        return fixed + linear_layers * (gdn.conv_state_bytes + gdn.recurrent_state_bytes) + capacity * per_token;
    }

    /// Allocates without admission; sequences take Model.initState.
    fn init(device: *metal.Device, capacity: u32) !State {
        var self: State = undefined;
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
        self.capacity = capacity;
        self.pos = 0;
        self.hyper = try shared(&owned, device, inv.hc_dim * 2);
        self.x = try shared(&owned, device, inv.hidden * 2);
        self.y = try shared(&owned, device, inv.hidden * 2);
        self.inject = try shared(&owned, device, inv.hc_count * 2);
        self.logits = try shared(&owned, device, inv.vocab * 2);
        self.lse = try shared(&owned, device, 2);
        self.next = try shared(&owned, device, 4);
        self.ple = .{ .conv = try shared(&owned, device, ple.conv_state_bytes) };
        const kv_bytes = @as(usize, inv.num_kv_heads) * capacity * inv.head_dim * 2;
        const index_bytes = @as(usize, capacity) * attention.index_dim * 2;
        for (&self.layers, 0..) |*layer, i| {
            layer.* = if (inv.isLinear(i)) .{ .linear = .{
                .conv = try shared(&owned, device, gdn.conv_state_bytes),
                .recurrent = try shared(&owned, device, gdn.recurrent_state_bytes),
            } } else .{ .sparse = .{
                .keys = try shared(&owned, device, kv_bytes),
                .values = try shared(&owned, device, kv_bytes),
                .index_keys = try shared(&owned, device, index_bytes),
                .index_values = try shared(&owned, device, index_bytes),
                .capacity = capacity,
            } };
        }
        return self;
    }

    /// The bytes a snapshot at `pos` holds.
    pub fn snapshotBytes(pos: u32) usize {
        const linear_layers = inv.num_layers / 4 * 3;
        return ple.conv_state_bytes + linear_layers * (gdn.conv_state_bytes + gdn.recurrent_state_bytes) + @as(usize, pos) * per_token;
    }

    /// A host copy of what carries over between calls at the current
    /// position: the PLE conv state and history, each GDN layer's conv and
    /// recurrent state, and each attention layer's first `pos` rows of keys,
    /// values and indexer keys. The rest of the state is rewritten by every
    /// call. Take it only between calls, after a successful one.
    pub fn snapshot(self: *const State, gpa: std.mem.Allocator) !Snapshot {
        const bytes = try gpa.alloc(u8, snapshotBytes(self.pos));
        var w: usize = 0;
        self.copyPersistent(bytes, &w, .save);
        std.debug.assert(w == bytes.len);
        return .{ .pos = self.pos, .history = self.ple.history, .bytes = bytes };
    }

    /// Puts `snap` into this fresh state, which must not have run.
    pub fn restore(self: *State, snap: *const Snapshot) !void {
        if (self.pos != 0) return error.StateNotFresh;
        if (snap.pos > self.capacity) return error.ContextFull;
        self.pos = snap.pos;
        self.ple.history = snap.history;
        var r: usize = 0;
        self.copyPersistent(snap.bytes, &r, .load);
        std.debug.assert(r == snap.bytes.len);
    }

    fn copyPersistent(self: *const State, bytes: []u8, at: *usize, dir: enum { save, load }) void {
        const move = struct {
            fn f(host: []u8, i: *usize, gpu: []u8, d: @TypeOf(dir)) void {
                const h = host[i.*..][0..gpu.len];
                if (d == .save) @memcpy(h, gpu) else @memcpy(gpu, h);
                i.* += gpu.len;
            }
        }.f;
        move(bytes, at, self.ple.conv.slice(u8)[0..ple.conv_state_bytes], dir);
        const row = inv.head_dim * 2;
        for (&self.layers) |*layer| switch (layer.*) {
            .linear => |s| {
                move(bytes, at, s.conv.slice(u8)[0..gdn.conv_state_bytes], dir);
                move(bytes, at, s.recurrent.slice(u8)[0..gdn.recurrent_state_bytes], dir);
            },
            // Keys and values are [kv_heads, capacity, head_dim].
            .sparse => |c| {
                for ([_]metal.Buffer{ c.keys, c.values }) |b| for (0..inv.num_kv_heads) |h| {
                    move(bytes, at, b.slice(u8)[h * c.capacity * row ..][0 .. self.pos * row], dir);
                };
                for ([_]metal.Buffer{ c.index_keys, c.index_values }) |b| move(bytes, at, b.slice(u8)[0 .. self.pos * attention.index_dim * 2], dir);
            },
        };
    }

    pub fn deinit(self: *State) void {
        for ([_]*metal.Buffer{ &self.hyper, &self.x, &self.y, &self.inject, &self.logits, &self.lse, &self.next, &self.ple.conv }) |b| b.destroy();
        for (&self.layers) |*layer| switch (layer.*) {
            .linear => |*s| {
                s.conv.destroy();
                s.recurrent.destroy();
            },
            .sparse => |*c| {
                c.keys.destroy();
                c.values.destroy();
                c.index_keys.destroy();
                c.index_values.destroy();
            },
        };
    }
};

/// A state's position and the host copy State.snapshot took.
pub const Snapshot = struct {
    pos: u32,
    history: [2]u32,
    bytes: []u8,

    pub fn deinit(self: *Snapshot, gpa: std.mem.Allocator) void {
        gpa.free(self.bytes);
    }
};

/// Prefill calls start at multiples of this many tokens, so a state
/// snapshotted at one continues exactly as a cold prefill would.
pub const snapshot_step = prefill_step;

/// The model's resident weights, its mmap'd input embedding and PLE tables,
/// and its pipelines.
pub const Model = struct {
    weights: *const weights.Weights,
    embed: Embed,
    tables: [inv.ngram_heads]ple.Table,
    pipelines: Pipelines,

    /// A sequence's state for up to `capacity` tokens, admitted once before
    /// its caches are allocated: a decode command must keep the weights,
    /// the state and its scratch in the GPU's working set, or it fails with
    /// Insufficient Memory. Refuses with ContextTooLarge otherwise.
    pub fn initState(self: *const Model, device: *metal.Device, capacity: u32) !State {
        if (self.maxCapacity(device) < capacity) return error.ContextTooLarge;
        return State.init(device, capacity);
    }

    /// The largest capacity initState admits on `device`.
    pub fn maxCapacity(self: *const Model, device: *const metal.Device) u64 {
        var resident: u64 = 0;
        for (self.weights.owned.items) |b| resident += b.length;
        const used = resident + State.sizeFor(0) + decode_reserve;
        return (device.recommendedWorkingSet() -| used) / State.per_token;
    }

    /// Feeds all of `ids` but the last as generate_step does: calls of up to
    /// 2048 tokens that only update the caches. Feed the last through `step`.
    /// Its scratch is freed on return, so the decode pool keeps only
    /// one-token buffers.
    pub fn prefill(self: *const Model, device: *metal.Device, queue: *metal.Queue, s: *State, ids: []const u32) !void {
        try self.checkPrefill(s, ids);
        if (ids.len <= 1) return;
        var pool: metal.ScratchPool = .{};
        defer pool.deinit();
        var rest = ids;
        while (rest.len > 1) {
            const n: u32 = @intCast(@min(prefill_step, rest.len - 1));
            try self.prefillChunk(device, queue, &pool, s, rest[0..n]);
            rest = rest[n..];
        }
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

    fn prefillChunk(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, s: *State, ids: []const u32) !void {
        const rows: u32 = @intCast(ids.len);
        var staged = try device.createSharedBuffer(rows * @sizeOf(ple.Staged));
        defer staged.destroy();
        var embed_rows: [3]metal.Buffer = undefined;
        for (&embed_rows, [_]usize{ embed_row, embed_group_row, embed_group_row }, 0..) |*b, width, i| {
            errdefer for (embed_rows[0..i]) |*done| done.destroy();
            b.* = try device.createSharedBuffer(rows * width);
        }
        defer for (&embed_rows) |*b| b.destroy();
        try self.embed.stage(ids, embed_rows);
        for (ids, staged.slice(ple.Staged)[0..rows]) |id, *st| st.* = try ple.gather(&self.tables, ple.nextRows(&s.ple, id));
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
        var pending: [inv.num_layers / 4 - 1]metal.PendingCommandBuffer = undefined;
        var submitted: usize = 0;
        errdefer for (pending[0..submitted]) |*cmd| cmd.wait() catch {};
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(device, queue, pool);
        ws.reuse_scalars = true;
        ws.recycle_intermediates = true;
        {
            errdefer ws.abort();
            try encodeEmbed(&ws, self.pipelines, embed_rows, rows, h);
            var first: usize = 0;
            while (true) : (first += group) {
                const end = first + group;
                try encodeLayers(&ws, self.pipelines, self.weights, s, .prefill, first, end, rows, staged, h, x, y, inject);
                if (end == inv.num_layers) break;
                const next = try queue.beginConcurrentCommandBuffer();
                pending[submitted] = ws.cmd.commit();
                submitted += 1;
                ws.cmd = next;
            }
        }
        try ws.commitAndWait();
        // A successful last command does not report earlier failures.
        while (submitted != 0) {
            submitted -= 1;
            try pending[submitted].wait();
        }
        s.pos += rows;
    }

    /// Feeds token `id` at the state's position and returns the greedy next
    /// token.
    pub fn step(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, s: *State, id: u32) !u32 {
        var e = try self.encodeStep(device, queue, pool, s);
        var pending = try self.submit(&e, s, id);
        try pending.wait();
        return s.next.slice(u32)[0];
    }

    /// Greedy decoding after `first`, the last token fed: passes each next
    /// token to `context.token`, which returns whether to go on. While one
    /// step runs, the next is encoded into the other pool, and only its
    /// token's embedding and PLE rows wait for the result; the GPU would
    /// otherwise idle for the whole encode between tokens. The tokens and
    /// logits are step's.
    pub fn decode(self: *const Model, device: *metal.Device, queue: *metal.Queue, pools: *[2]metal.ScratchPool, s: *State, first: u32, context: anytype) !void {
        var e = try self.encodeStep(device, queue, &pools[0], s);
        var pending = try self.submit(&e, s, first);
        var i: usize = 1;
        while (true) : (i ^= 1) {
            var ahead: ?Encoded = null;
            if (s.pos < s.capacity) ahead = self.encodeStep(device, queue, &pools[i], s) catch |err| {
                pending.wait() catch {};
                return err;
            };
            errdefer if (ahead) |*a| a.ws.abort();
            try pending.wait();
            if (!try context.token(s.next.slice(u32)[0])) {
                if (ahead) |*a| a.ws.abort();
                return;
            }
            var a = ahead orelse return error.ContextFull;
            ahead = null;
            pending = try self.submit(&a, s, s.next.slice(u32)[0]);
        }
    }

    /// The step at the state's position, encoded before its token is known.
    const Encoded = struct { ws: metal.Workspace, rows: [3]metal.Buffer, staged: metal.Buffer };

    fn encodeStep(self: *const Model, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, s: *State) !Encoded {
        if (s.pos >= s.capacity) return error.ContextFull;
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(device, queue, pool);
        // About 3,000 scalar bindings per step would otherwise each take a
        // shared buffer.
        ws.reuse_scalars = true;
        errdefer ws.abort();
        const rows: [3]metal.Buffer = .{ try ws.valueBuf([embed_row]u8, undefined), try ws.valueBuf([embed_group_row]u8, undefined), try ws.valueBuf([embed_group_row]u8, undefined) };
        const staged = try ws.valueBuf(ple.Staged, undefined);
        try encode(&ws, self.pipelines, self.weights, s, rows, staged);
        return .{ .ws = ws, .rows = rows, .staged = staged };
    }

    /// Writes token `id`'s rows into `e` and commits it. The position
    /// advances now, so the next step can be encoded while this one runs.
    fn submit(self: *const Model, e: *Encoded, s: *State, id: u32) !metal.PendingCommandBuffer {
        errdefer e.ws.abort();
        if (id >= inv.vocab) return error.InvalidToken;
        try self.embed.stage(&.{id}, e.rows);
        e.staged.slice(ple.Staged)[0] = try ple.gather(&self.tables, ple.nextRows(&s.ple, id));
        s.pos += 1;
        return e.ws.commitPooled();
    }
};

/// One token's step; `rows` and `staged` take its embedding and PLE rows
/// before commit.
fn encode(ws: *metal.Workspace, p: Pipelines, w: *const weights.Weights, s: *State, rows: [3]metal.Buffer, staged_buf: metal.Buffer) !void {
    try encodeEmbed(ws, p, rows, 1, s.hyper);
    try encodeLayers(ws, p, w, s, .decode, 0, inv.num_layers, 1, staged_buf, s.hyper, s.x, s.y, s.inject);
    ws.barrier();
    try linear.encode(ws, p.linear, w.lm_head, s.x, s.logits);
    ws.barrier();
    try encodeHead(ws, p, s.logits, s.lse, s.next);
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

/// The input embedding, served from the mapping like the PLE tables: each
/// token reads one row, so the 284 MB table stays off the GPU, whose working
/// set the weights nearly fill on a 20 GB GPU.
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

/// Keep a residual in (y, inject) until the next block reads the hyper
/// state. Only PLE needs it applied separately, before the next mixer.
fn encodeLayers(ws: *metal.Workspace, p: Pipelines, w: *const weights.Weights, s: *State, comptime mode: enum { prefill, decode }, first: usize, end: usize, rows: u32, staged: metal.Buffer, h: metal.Buffer, x: metal.Buffer, y: metal.Buffer, inject: metal.Buffer) !void {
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
            try ple.encodeRows(ws, p.ple, pl, &s.ple, staged, rows, h);
            ws.finishStage();
        }
        const previous = if (i == 0 or layer.ple != null) null else residual;
        try hyper.encodeMix(ws, p.hyper, &layer.attn_hc, rows, h, x, inject, previous);
        ws.finishStage();
        if (mode == .prefill and i == last) {
            // The next step consumes only the caches. The last attention
            // output and final MoE feed no further prefill layers.
            return attention.encodeCacheRows(ws, p.attention, &layer.mixer.sparse, ls.sparse, s.pos, rows, x);
        }
        switch (layer.mixer) {
            .linear => |*la| try gdn.encodeRows(ws, p.gdn, la, ls.linear.conv, ls.linear.recurrent, rows, x, y),
            .sparse => |*sa| try attention.encodeRows(ws, p.attention, sa, ls.sparse, s.pos, rows, x, y),
        }
        ws.finishStage();
        try hyper.encodeMix(ws, p.hyper, &layer.mlp_hc, rows, h, x, inject, residual);
        ws.finishStage();
        try moe.encodeRows(ws, p.moe, &layer.moe, x, rows, y);
        ws.finishStage();

        // Decode retains the first group's PLE scratch and reuses the next
        // group's buffers every three GDN layers and one attention layer.
        // The final mixer has dedicated slots that persist across steps.
        if (mode == .decode and !inv.isLinear(i) and i != last) {
            if (group_mark) |mark| ws.resetReusableScratchTo(mark) else group_mark = ws.scratchMark();
        }
    }
    if (mode == .decode) try hyper.encodeMix(ws, p.hyper, &w.final_mixer, rows, h, x, null, residual);
}

/// next = argmax(logits - logsumexp(logits)) over `vocab` BF16 logits.
fn encodeHead(ws: *metal.Workspace, p: Pipelines, logits: metal.Buffer, lse: metal.Buffer, next: metal.Buffer) !void {
    const tiles = 512;
    const partial = try ws.scratch(head_threads / 32 * 2 * @sizeOf(f32));
    const best = try ws.scratch(tiles * 2 * @sizeOf(u32));
    const count = try ws.u32buf(inv.vocab);
    try ws.cmd.dispatch1DWithThreadgroup(p.lse_tiles, &.{ logits, partial, count }, head_threads, 32);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.arg_tiles, &.{ logits, partial, best, count, lse }, tiles * 32, 32);
    ws.barrier();
    try ws.cmd.dispatch1DWithThreadgroup(p.arg_merge, &.{ best, next, try ws.u32buf(tiles) }, 32, 32);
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
    var model: Model = .{ .weights = &w, .embed = try Embed.init(&repo), .tables = try ple.tables(&repo), .pipelines = try Pipelines.init(&device, library) };
    defer model.pipelines.deinit();
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    // Pools are 1.7 MB each; prefill keeps two more on the stack.
    const pools = try gpa.create([2]metal.ScratchPool);
    pools.* = .{ .{}, .{} };
    defer {
        for (pools) |*pl| pl.deinit();
        gpa.destroy(pools);
    }

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, parity_path, gpa, .limited(16 << 20));
    defer gpa.free(bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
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
        // 4096 spare tokens: decode must fit the reserved caches, not just
        // the ones used.
        var s = try model.initState(&device, @intCast(prompt.len + expected.len + 4096));
        defer s.deinit();
        var sha: std.crypto.hash.sha2.Sha256 = .init(.{});
        var next: u32 = undefined;
        if (batched) try model.prefill(&device, &queue, &s, ids);
        for (ids[if (batched) ids.len - 1 else 0 .. ids.len - 1]) |t| {
            next = try model.step(&device, &queue, &pool, &s, t);
            sha.update(s.logits.slice(u8)[0 .. inv.vocab * 2]);
        }
        // The server's pipelined decode, from the prompt's last token; the
        // last step's logits count too.
        var check: struct {
            name: []const u8,
            expected: []const std.json.Value,
            logits: metal.Buffer,
            sha: *std.crypto.hash.sha2.Sha256,
            n: usize = 0,
            ids_match: bool = true,
            pub fn token(c: *@This(), t: u32) !bool {
                c.sha.update(c.logits.slice(u8)[0 .. inv.vocab * 2]);
                if (c.n == c.expected.len) return false;
                if (t != c.expected[c.n].integer) {
                    std.debug.print("{s}: step {d} gives {d}, mlx-lm {d}\n", .{ c.name, c.n, t, c.expected[c.n].integer });
                    c.ids_match = false;
                    return false;
                }
                c.n += 1;
                return true;
            }
        } = .{ .name = case.key_ptr.*, .expected = expected, .logits = s.logits, .sha = &sha };
        try model.decode(&device, &queue, pools, &s, ids[ids.len - 1], &check);
        const ids_match = check.ids_match;
        const hex = std.fmt.bytesToHex(sha.finalResult(), .lower);
        const logits_match = ids_match and std.mem.eql(u8, &hex, digest);
        if (ids_match and !logits_match) std.debug.print("{s}: ids match, logits digest {s} differs from mlx-lm's\n", .{ case.key_ptr.*, &hex });
        if (logits_match) std.debug.print("{s}: {d} tokens and all logits match\n", .{ case.key_ptr.*, expected.len });
        failed = failed or !logits_match;

        // Resumed from a snapshot at the prefill's last 2048-token boundary,
        // in a fresh state of another capacity, the request gives the same
        // logits as the cold run.
        const b = (ids.len - 1) / snapshot_step * snapshot_step;
        if (!batched or b == 0 or !logits_match) continue;
        var snap = blk: {
            var a = try model.initState(&device, @intCast(ids.len + expected.len + 4096));
            defer a.deinit();
            try model.prefill(&device, &queue, &a, ids[0 .. b + 1]);
            break :blk try a.snapshot(gpa);
        };
        defer snap.deinit(gpa);
        var r = try model.initState(&device, @intCast(ids.len + expected.len + 7));
        defer r.deinit();
        try r.restore(&snap);
        try model.prefill(&device, &queue, &r, ids[b..]);
        var rsha: std.crypto.hash.sha2.Sha256 = .init(.{});
        next = try model.step(&device, &queue, &pool, &r, ids[ids.len - 1]);
        rsha.update(r.logits.slice(u8)[0 .. inv.vocab * 2]);
        for (expected) |_| {
            next = try model.step(&device, &queue, &pool, &r, next);
            rsha.update(r.logits.slice(u8)[0 .. inv.vocab * 2]);
        }
        const rhex = std.fmt.bytesToHex(rsha.finalResult(), .lower);
        const resumed_match = std.mem.eql(u8, &rhex, digest);
        std.debug.print("{s}: resumed at {d}: logits {s}\n", .{ case.key_ptr.*, b, if (resumed_match) "match" else "differ" });
        failed = failed or !resumed_match;
    }
    try std.testing.expect(cases > 0);
    if (failed) return error.TestUnexpectedResult;

    // At the largest admitted capacity a sequence prefills one row (a route
    // every GPU class takes) and decodes, with
    // fresh decode pools and with the warm ones; one token more is refused
    // before any cache is allocated. Only where that capacity stays small.
    const max = model.maxCapacity(&device);
    if (max <= 1 << 17) {
        const before_refusal = device.memory.current;
        try std.testing.expectError(error.ContextTooLarge, model.initState(&device, @intCast(max + 1)));
        try std.testing.expectEqual(before_refusal, device.memory.current);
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

test "State.sizeFor counts what State.init allocates" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    for ([_]u32{ 1, 300 }) |capacity| {
        const before = device.memory.current;
        var s = try State.init(&device, capacity);
        defer s.deinit();
        try std.testing.expectEqual(State.sizeFor(capacity), device.memory.current - before);
    }
    try std.testing.expectEqual(@as(u64, 25_600), State.per_token);
}
