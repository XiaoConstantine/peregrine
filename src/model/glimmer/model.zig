//! Native text inference for Muse Glimmer 1.5. Prompt prefill leaves
//! the last token for the one-row path, just like generate_step in mlx-lm.
//! The same forward pass serves scalar decode and speculative verification.
const std = @import("std");
const m = @import("../../runtime/metal.zig");
const c = @import("config.zig");
const weights = @import("weights.zig");
const image = @import("image.zig");
const gpu = @import("kernels.zig");
const states = @import("state.zig");
const st = @import("../safetensors.zig");
const clock = @import("../../runtime/time.zig");
pub const sampling = @import("../qwen4/sampling.zig");
pub const State = states.State;
pub const Position = states.Position;
const B = m.Buffer;
const A = std.mem.Allocator;
const W = m.Workspace;
const S = []const u8;

pub const Config = struct {
    decode: c.Decode = .auto,
    capacity: usize,
    cache_tokens: usize,
    disk_staging_bytes: usize = 0,
    streams: usize = 1,
    kv_pool_tokens: ?usize = null,
    tile_q8: bool = false,
    compact_tiles: bool = false,
    fused_gate: bool = false,
    wide_verifier: bool = false,
    global_tree: bool = false,
    long_copy: bool = false,
    cache_retries: bool = false,
    vision: bool = false,
    draft_dir: ?S = null,

    fn canYield(self: Config) bool {
        // Image warm-ups also yield in a single-slot server so that the
        // next ordinary request never has to wait for an entire chunk.
        return (self.vision or (self.tile_q8 and self.streams > 1)) and self.capacity > 256;
    }
};

pub const Prefill = struct {
    // Never send private image tags to the embedding table or the sampler.
    cache_ids: ?[]const u32 = null,
    images: []const image.Span = &.{},
    reused: usize = 0,
    shared: usize = 0,
    saved: usize = 0,
    // Never advance the token cursor or publish the partial chunk.
    // This continuation belongs to the calling request, not the slot.
    layer: usize = 0,
    background: bool = false,
    yields: usize = 0,
    gpu_ns: u64 = 0,
    elapsed_ns: u64 = 0,
};

pub const Limits = struct {
    weights: usize,
    states: usize,
    scratch: usize,
    pub fn total(self: Limits) usize {
        return self.weights + self.states + self.scratch;
    }

    fn fits(self: Limits, recommended_bytes: u64) bool {
        // Metal reports zero when no working-set recommendation is available.
        return recommended_bytes == 0 or self.total() <= recommended_bytes;
    }
};

pub fn memory(target: usize, draft: usize, cfg: Config) Limits {
    // Local windows, hidden taps, sampler outputs and draft KV are always
    // private. Only physical capacity for global K/V can be pooled.
    const global = cfg.kv_pool_tokens orelse (cfg.capacity * cfg.streams);
    const retries = cfg.cache_retries and @min(cfg.cache_tokens, cfg.capacity -| 1) >= c.chunk;
    const each = states.bytes(0, cfg.cache_tokens >= c.chunk, draft != 0) +
        (if (retries) states.retryBytes(draft != 0) else 0) +
        (if (cfg.canYield()) State.activationBytes(cfg.capacity) else 0) +
        @as(usize, if (draft != 0) c.draft_bytes else 0) +
        @as(usize, if (cfg.long_copy) (c.wide_rows - c.proposals) * (c.vocab * 2 + 12) else 0);
    return .{
        .weights = target + draft + @as(usize, if (cfg.vision) image.weight_bytes else 0),
        .states = cfg.streams * each + global * states.per_token,
        .scratch = (800 << 20) + @as(usize, if (draft != 0) 512 << 20 else 0) +
            (if (cfg.vision) image.scratchBytes(cfg.streams) else 0) + cfg.disk_staging_bytes,
    };
}

fn visionBudget(physical: u64, recommended: u64) u64 {
    const available = physical -| (20 << 30);
    return if (recommended == 0) available else @min(available, recommended);
}

pub const WeightBytes = struct { target: usize, draft: usize };

const Checkpoint = struct {
    io: std.Io,
    repo: *const st.Repository,
    assistant: ?st.Repository = null,

    fn inspect(self: *Checkpoint, a: A, bits: c.Bits, cfg: Config) !WeightBytes {
        const target = try weights.inspect(self.repo, bits, weights.Target);
        const draft = if (cfg.draft_dir) |path| blk: {
            try c.verifyDraft(a, self.io, path);
            self.assistant = try st.Repository.openSingle(a, self.io, path);
            break :blk (try weights.inspect(&self.assistant.?, .q8, weights.Draft)).bytes;
        } else 0;
        return .{ .target = target.bytes, .draft = draft };
    }

    fn load(self: *Checkpoint, model: *Model) !void {
        try model.weights.load(self.repo, model.bits, &model.target);
        if (self.assistant) |*d| {
            model.draft = @as(weights.Draft, undefined);
            try model.weights.load(d, .q8, &model.draft.?);
        }
    }
};

// Only glimmer-bench defines this type. The server has no probe field,
// runtime test, extra fence or additional command buffer.
const Probe = if (@hasDecl(@import("root"), "GlimmerProbe")) @import("root").GlimmerProbe else void;

pub const Model = struct {
    probe: if (Probe == void) void else ?*Probe = if (Probe == void) {} else null,

    a: A,
    device: m.Device,
    queue: m.Queue,
    lib: m.Library,
    bits: c.Bits,
    weights: weights.Store,
    target: weights.Target,
    draft: ?weights.Draft,
    kernels: gpu.Kernels,
    pool: *m.ScratchPool,
    limits: Limits,
    image_stage: ?B,
    working_set: u64,
    long_copy: bool = false,
    cache_retries: bool = false,
    gpu_ns: u64 = 0,

    pub const Phase = enum {
        setup,
        qkv,
        qk,
        global,
        sliding,
        gate,
        output,
        residual,
        mlp,
        residual_taps,
        head,
        select,
        draft_extend,
        draft_attention,
        draft_mlp,
        draft_head,
        draft_select,
    };

    pub inline fn endPhase(self: *Model, ws: *W, part: Phase) !void {
        if (comptime Probe != void) {
            if (self.probe) |p| self.gpu_ns += try p.split(ws, part);
        }
    }

    /// Keep the device address stable for buffers and memory accounting.
    pub fn open(a: A, io: std.Io, repo: *const st.Repository, bits: c.Bits, cfg: Config) !*Model {
        var source = Checkpoint{ .io = io, .repo = repo };
        defer if (source.assistant) |*d| d.deinit();
        return openWith(a, bits, cfg, &source);
    }

    /// The benchmark can generate deterministic Q8 buffers in place.
    /// Share validation, memory limits, pipeline ownership and teardown.
    pub fn openWith(a: A, bits: c.Bits, cfg: Config, source: anytype) !*Model {
        if (cfg.capacity == 0 or cfg.capacity > c.context) return error.InvalidContext;
        if (cfg.streams == 0 or cfg.streams > c.max_streams) return error.InvalidBatchSize;
        if (cfg.kv_pool_tokens) |pool| {
            if (bits != .q8 or !c.validPool(pool, cfg.capacity, cfg.streams)) return error.InvalidGlimmerPool;
        }
        const sizes = try source.inspect(a, bits, cfg);
        const has_draft = sizes.draft != 0;
        if (has_draft != (cfg.draft_dir != null)) return error.InvalidDraft;
        const self = try a.create(Model);
        errdefer a.destroy(self);
        self.a = a;
        self.bits = bits;
        self.gpu_ns = 0;
        if (comptime Probe != void) self.probe = null;
        self.long_copy = cfg.long_copy;
        self.cache_retries = cfg.cache_retries;
        self.limits = memory(sizes.target, sizes.draft, cfg);
        self.device = try m.Device.create();
        errdefer self.device.destroy();
        if (cfg.kv_pool_tokens != null and !m.SparseGroup.supported(&self.device)) {
            std.log.err("--glimmer-kv-pool-tokens needs Metal placement sparse buffers on macOS 26.4 or newer. Omit the flag for dense KV.", .{});
            return error.PlacementSparseUnavailable;
        }
        const metal_room = self.device.recommendedWorkingSet();
        const room = if (cfg.vision) blk: {
            if (bits != .q8) return error.RequiresGlimmer8Bit;
            const ram = try std.process.totalSystemMemory();
            const budget = visionBudget(ram, metal_room);
            if (budget == 0 or !self.limits.fits(budget)) {
                std.log.err("Glimmer vision needs {d:.2} GiB including image weights, features and scratch. Available after reserving 20 GiB is {d:.2} GiB. Reduce context, batch or omit --glimmer-vision.", .{
                    @as(f64, @floatFromInt(self.limits.total())) / (1 << 30), @as(f64, @floatFromInt(budget)) / (1 << 30),
                });
                return error.InsufficientMemory;
            }
            break :blk budget;
        } else metal_room;
        self.working_set = room;
        if (!self.limits.fits(room)) {
            std.log.err("Glimmer needs {d:.2} GiB for weights, KV and scratch with --max-context {d} and --glimmer-max-batch {d}. Metal recommends {d:.2} GiB. Reduce --max-context or --glimmer-max-batch, use --no-dflash or choose the 4-bit model.", .{
                @as(f64, @floatFromInt(self.limits.total())) / (1 << 30), cfg.capacity, cfg.streams, @as(f64, @floatFromInt(room)) / (1 << 30),
            });
            return error.InsufficientMemory;
        }
        self.queue = try self.device.createQueue();
        errdefer self.queue.destroy();
        self.lib = try self.device.loadDefaultLibrary();
        errdefer self.lib.destroy();
        self.kernels = try gpu.Kernels.init(a, &self.device, self.lib, bits, has_draft, cfg.decode);
        errdefer self.kernels.deinit();
        self.pool = try a.create(m.ScratchPool);
        errdefer a.destroy(self.pool);
        self.pool.* = .{};
        if (cfg.cache_retries and (bits != .q8 or !self.kernels.native)) return error.RequiresM5Glimmer8Bit;
        if (cfg.global_tree) try self.kernels.enableGlobalTree(&self.device, self.lib);
        if (cfg.wide_verifier or cfg.long_copy) {
            if (bits != .q8 or self.kernels.decode != .nax or !has_draft) return error.RequiresGlimmer8BitNaxDraft;
            try self.kernels.enableWide(&self.device, self.lib);
        }
        if (cfg.tile_q8) {
            if (bits != .q8 or self.kernels.decode != .nax) return error.RequiresGlimmer8BitNax;
            try self.kernels.enableTiles(&self.device, self.lib);
        }
        if (cfg.compact_tiles) try self.kernels.enableCompact(&self.device, self.lib);
        if (cfg.fused_gate) try self.kernels.enableFusedGate(&self.device, self.lib);
        self.image_stage = if (cfg.vision) try self.device.createSharedBuffer(image.stage_bytes) else null;
        errdefer if (self.image_stage) |*b| b.destroy();
        self.weights = .{ .a = a, .device = &self.device, .tile_q8 = cfg.tile_q8 };
        errdefer self.weights.deinit();
        self.draft = null;
        try source.load(self);
        return self;
    }

    pub fn close(self: *Model) void {
        if (self.image_stage) |*b| b.destroy();
        self.pool.deinit();
        self.a.destroy(self.pool);
        self.weights.deinit();
        self.kernels.deinit();
        self.lib.destroy();
        self.queue.destroy();
        self.device.destroy();
        self.a.destroy(self);
    }

    pub fn state(self: *Model, cfg: Config) !State {
        var s = try State.init(self.a, &self.device, cfg.capacity, cfg.cache_tokens, self.draft != null, self.long_copy, self.cache_retries, if (cfg.kv_pool_tokens != null) &self.queue else null);
        errdefer s.deinit();
        if (cfg.canYield()) try s.keepActivations();
        return s;
    }

    pub fn begin(self: *Model) !W {
        var ws = try W.beginConcurrentWithScratchPool(&self.device, &self.queue, self.pool);
        ws.grow_intermediates = true;
        ws.reuse_scalars = true;
        return ws;
    }

    pub fn wait(self: *Model, ws: *W) !void {
        var pending = ws.commitPooled();
        self.gpu_ns += try pending.waitProfile() orelse 0;
    }

    /// Encode the checkpoint restore before the first prompt product. A partial
    /// checkpoint must resume on the same schedule as a cold prefill.
    /// Skip the vocabulary projection until the final input token.
    pub fn prefill(self: *Model, s: *State, ids: []const u32) !Prefill {
        var result: Prefill = .{};
        var first = true;
        while (!try self.prefillChunk(s, ids, first, &result)) first = false;
        return result;
    }

    /// Release the queue between prompt chunks. The caller retains the
    /// same stream, including the unfinished KV, across these submissions.
    /// The time charged to the prompt excludes other streams' GPU work.
    pub fn prefillChunk(self: *Model, s: *State, ids: []const u32, first: bool, result: *Prefill) !bool {
        return self.prefillWithPeers(s, ids, first, result, &.{});
    }

    /// The caller owns the model queue until the command finishes.
    /// Returning after a transfer gives the producer its next chunk.
    pub fn prefillWithPeers(self: *Model, s: *State, ids: []const u32, first: bool, result: *Prefill, peers: []const *const State) !bool {
        return self.prefillTurn(s, ids, first, result, peers, false);
    }

    /// With a live decoder, yield between groups of layers without
    /// splitting a single projection or changing its reduction shape.
    pub fn prefillTurn(self: *Model, s: *State, ids: []const u32, first: bool, result: *Prefill, peers: []const *const State, competing: bool) !bool {
        const keys = result.cache_ids orelse ids;
        if (first) {
            if (keys.len != ids.len or (result.images.len != 0 and (result.cache_ids == null or self.image_stage == null))) return error.ImageTokenMismatch;
            std.debug.assert(result.layer == 0);
            if (ids.len == 0 or ids.len > s.capacity) return error.ContextExceeded;
            for (ids) |id| if (id >= c.vocab) return error.InvalidToken;
        }
        const start = clock.monotonicNowNs();
        const gpu_start = self.gpu_ns;
        errdefer s.invalidate();
        var ws = try self.begin();
        var submitted = false;
        errdefer if (!submitted) ws.abort();
        const share = peers.len != 0 and self.bits == .q8 and self.kernels.native;
        // Only borrow at a completed boundary. Partway through a
        // forward, our first layers already own the next KV rows.
        if (share and result.layer == 0) {
            if (s.bestPeer(keys, first, peers)) |loan| {
                try s.importPrefix(&self.kernels, &ws, keys, loan);
                submitted = true;
                try self.wait(&ws);
                result.shared += loan.through - loan.skip;
                result.reused += if (first) loan.through else loan.through - loan.skip;
                result.saved = s.resident();
                result.gpu_ns += self.gpu_ns - gpu_start;
                result.elapsed_ns += clock.monotonicNowNs() - start;
                return loan.terminal;
            }
        }
        if (first) {
            result.reused = try s.restore(&self.kernels, &ws, keys);
            if (result.reused == ids.len) {
                submitted = true;
                try self.wait(&ws);
                result.saved = ids.len;
                result.gpu_ns += self.gpu_ns - gpu_start;
                result.elapsed_ns += clock.monotonicNowNs() - start;
                return true;
            }
        }
        const from = s.pos.length;
        const last = from == ids.len - 1;
        const rows = if (last) 1 else @min(c.chunk - from % c.chunk, ids.len - 1 - from);
        const pos = try s.prepare(&self.kernels, &ws, rows);
        const path: gpu.Path = if (last) .verify else .prefill;
        const span = if (result.background and s.activations != null)
            LayerSpan.background(result.layer, rows)
        else
            LayerSpan.prompt(result.layer, rows, competing and s.activations != null, s.decision);
        const piece = Piece{ .s = s, .pos = pos, .ids = try tokens(&ws, ids[from..][0..rows]), .rows = rows, .images = result.images };
        try self.forwardPieces(&ws, &.{piece}, path, null, span);
        if (span.end < c.layers) {
            submitted = true;
            try self.wait(&ws);
            // Preserve a compaction. Repeating it would copy the new
            // rows of the earlier layers over the old window on resume.
            s.pos = pos;
            result.layer = span.end;
            result.yields += 1;
            result.gpu_ns += self.gpu_ns - gpu_start;
            result.elapsed_ns += clock.monotonicNowNs() - start;
            return false;
        }
        result.layer = 0;
        const after = pos.advanced(rows, path);
        const offer = share and after.length % c.chunk == 0 and after.length <= s.savePoint(ids.len);
        const retain = last and s.retry != null and ids.len > 1 and ids.len <= s.limit;
        if (retain) {
            try s.saveTerminal(&self.kernels, &ws, keys, after);
        } else if (!last and (after.length == s.savePoint(ids.len) or offer)) {
            ws.barrier();
            try s.save(&self.kernels, &ws, keys, after);
            result.saved = after.length;
        } else if (!last and after.length + 1 == ids.len and self.bits == .q8 and self.kernels.native) {
            try s.saveTail(&self.kernels, &ws, keys, after);
            if (s.checkpoint > from / c.chunk * c.chunk) result.saved = s.checkpoint;
        }
        submitted = true;
        try self.wait(&ws);
        s.pos = after;
        if (retain) {
            s.publishTerminal(after);
            result.saved = ids.len;
        }
        result.gpu_ns += self.gpu_ns - gpu_start;
        result.elapsed_ns += clock.monotonicNowNs() - start;
        return last;
    }

    pub fn step(self: *Model, s: *State, id: u32) !void {
        if (id >= c.vocab) return error.InvalidToken;
        const pos = try self.verify(s, &.{id});
        s.pos = pos.advanced(1, .verify);
    }

    /// Verification is a transaction. The caller advances through the
    /// longest accepted prefix only, and leaves the excess rows invisible.
    pub fn verifyWidth(self: *const Model, pos: usize, wanted: usize) usize {
        if (self.kernels.decode == .nax) return gpu.matrixWidth(pos, wanted);
        return gpu.verifyWidth(pos, wanted);
    }

    pub fn verify(self: *Model, s: *State, ids: []const u32) !Position {
        if (ids.len == 0 or ids.len > self.verifyWidth(s.pos.length, c.proposals)) return error.InvalidBlock;
        for (ids) |id| if (id >= c.vocab) return error.InvalidToken;
        var ws = try self.begin();
        const pos = blk: {
            errdefer ws.abort();
            const p = try s.prepare(&self.kernels, &ws, ids.len);
            try self.forward(&ws, s, p, try tokens(&ws, ids), ids.len, .verify);
            break :blk p;
        };
        try self.wait(&ws);
        return pos;
    }

    pub fn tokens(ws: *W, ids: []const u32) !B {
        var buf = try ws.constant(ids.len * @sizeOf(u32));
        @memcpy(buf.slice(u32), ids);
        return buf;
    }

    pub fn embed(self: *const Model, ws: *W, ids: B, x: B, rows: usize) !void {
        return self.embedAt(ws, ids, x, 0, rows);
    }

    pub fn embedAt(self: *const Model, ws: *W, ids: B, x: B, start: usize, rows: usize) !void {
        const e = self.target.embed;
        try ws.cmd.dispatch1DWithBindings(self.kernels.get(.embed), &.{
            .{ .buffer = e.weight }, .{ .buffer = e.scales },                       .{ .buffer = e.biases },
            .{ .buffer = ids },      .{ .buffer = x, .offset = start * c.dim * 2 }, .{ .buffer = try ws.u32buf(@intFromEnum(e.bits)) },
        }, rows * c.dim);
    }

    const LayerSpan = struct {
        start: usize = 0,
        end: usize = c.layers,

        // Short decisions often occupy an entire 52-layer forward on
        // one ticket. With decoders waiting, yield near halfway, after
        // seven complete groups of four layers. Single matrix tiles and
        // the verifier are already short and keep their original ticket.
        fn prompt(layer: usize, rows: usize, competing: bool, decision: bool) LayerSpan {
            var span = next(layer, rows, competing);
            if (decision and competing and rows > 64) span.end = @min(span.end, layer + 28);
            return span;
        }

        // A background operation can be canceled by a new request, even
        // when admitted idle. Bound its GPU turns to ~2,048 token-layers.
        // Only the submission boundaries change. Persist the exact same
        // residual and normalized BF16 values in this slot across yields.
        fn background(layer: usize, rows: usize) LayerSpan {
            std.debug.assert(layer < c.layers and rows > 0 and rows <= c.chunk);
            const count = @max(1, c.chunk / rows);
            return .{ .start = layer, .end = @min(layer + count, c.layers) };
        }

        // A full chunk near 1M can keep a single command busy for seconds.
        // Count logical attention pairs independently for packed questions.
        fn longPrefill(pieces: []const Piece) bool {
            var work: usize = 0;
            for (pieces) |part| work += part.rows * part.pos.length;
            return work >= c.chunk * c.default_context_tokens;
        }

        fn splitBefore(self: LayerSpan, layer: usize) bool {
            return layer != self.start and layer % 4 == 0;
        }

        fn next(layer: usize, rows: usize, competing: bool) LayerSpan {
            std.debug.assert(layer < c.layers and layer % 4 == 0 and rows != 0);
            if (!competing or rows < 256) return .{ .start = layer };
            // Four layers include one global attention pass. Aim for
            // about 8,192 token-layers, with fewer fences on short tails.
            const count = 4 * (c.chunk / rows);
            return .{ .start = layer, .end = @min(layer + count, c.layers) };
        }
    };

    pub const Piece = struct {
        s: *State,
        pos: Position,
        ids: B,
        rows: usize,
        depth: ?B = null,
        images: []const image.Span = &.{},
        // A physical fork must never shift RoPE or causal coordinates.
        kv_start: usize = 0,

        fn cache(self: Piece, layer: usize) gpu.KV {
            return self.s.kv(layer).skip(self.kv_start, c.kv);
        }
    };
    const Segment = struct {
        piece: Piece,
        start: usize,
        absolute: B,
        full: gpu.Attention = undefined,
        local: gpu.Attention = undefined,
    };

    /// Build the common prefix in the first branch if it is cold.
    /// Every suffix keeps its own attention keys, logical position and
    /// final verifier row. Never pad with real token IDs.
    pub const DecisionBlock = struct {
        // Fixed storage for at most one verifier tile. The full IDs
        // live here because the request overwrites its one suffix buffer.
        ids: [State.flat_limit]u32 = undefined,
        starts: [c.proposals + 1]usize = @splat(0),
        count: usize = 0,
        // The first branch consumes the checkpoint. Subsequent
        // branches may instead use KV produced by the first branch.
        origin: usize = 0,
        shared: usize = 0,
        terminal: bool = false,

        pub fn append(b: *DecisionBlock, s: *const State, ids: []const u32) bool {
            if (ids.len <= 129 or b.count == c.proposals or ids.len > s.capacity - b.starts[b.count]) return false;
            const rows = ids[0 .. ids.len - 1];
            const hit = s.decisionReuse(rows);
            var n = hit;
            if (b.count != 0) {
                // The first branch may extend a warm header with a much
                // longer document. Siblings consume the whole matching
                // tile of that branch, including rows written this turn.
                const first = b.prompt(0);
                n = State.commonDecisionRows(first[0 .. first.len - 1], rows);
                if (n == 0 or n < b.origin or hit > n) return false;
            }
            // Each branch needs one cold-compatible final prefill
            // chunk followed by one verifier row. Never span a chunk
            // boundary or mix the narrow KV projection's two K splits.
            const logical = rows.len - n / c.chunk * c.chunk;
            if (logical <= 128 or logical > c.chunk or rows.len - n < 9) return false;
            if (b.count > 0) {
                if (b.count > 1 and n != b.shared) return false;
                const narrow = logical <= State.decision_rows;
                if (narrow != (b.coldRows() <= State.decision_rows)) return false;
                const cap: usize = if (narrow) State.decision_rows else c.chunk;
                if (b.physicalRows() + (rows.len - n) > cap) return false;
                // A serial second question might share more of the
                // first question than it shares with the warm state.
                const prior = b.prompt(b.count - 1);
                if (State.commonDecisionRows(prior[0 .. prior.len - 1], rows) > n) return false;
            }
            const start = b.starts[b.count];
            @memcpy(b.ids[start..][0..ids.len], ids);
            if (b.count == 0) b.origin = n;
            b.count += 1;
            b.starts[b.count] = start + ids.len;
            b.shared = n;
            return true;
        }

        pub fn prompt(b: *const DecisionBlock, i: usize) []const u32 {
            return b.ids[b.starts[i]..b.starts[i + 1]];
        }

        fn consumed(b: *const DecisionBlock, i: usize) usize {
            if (b.terminal) return b.prompt(i).len - 1;
            return if (i == 0) b.origin else b.shared;
        }

        fn pending(b: *const DecisionBlock, i: usize) []const u32 {
            const ids = b.prompt(i);
            return ids[b.consumed(i)..if (b.terminal) ids.len else ids.len - 1];
        }

        fn coldRows(b: *const DecisionBlock) usize {
            return b.prompt(0).len - 1 - b.origin / c.chunk * c.chunk;
        }

        fn physicalRows(b: *const DecisionBlock) usize {
            return if (b.terminal) b.count else b.starts[b.count] - b.count - b.origin - (b.count - 1) * b.shared;
        }
    };

    /// One pass for all remaining prompt rows, followed on a new ticket
    /// by a batched verifier for the message markers. Activation buffers
    /// belong to the private state across yields, never to the workspace.
    pub fn decisionTurn(self: *Model, s: *State, b: *DecisionBlock, first: bool, result: *Prefill, competing: bool) !bool {
        if (!s.decision or self.bits != .q8 or self.kernels.decode != .nax or b.count < 2) return error.InvalidBlock;
        const start = clock.monotonicNowNs();
        const gpu_start = self.gpu_ns;
        errdefer s.invalidate();
        var ws = try self.begin();
        var submitted = false;
        errdefer if (!submitted) ws.abort();
        if (first) {
            std.debug.assert(!b.terminal and result.layer == 0);
            for (b.ids[0..b.starts[b.count]]) |id| if (id >= c.vocab) return error.InvalidToken;
            s.invalidate();
            // An extended prefix is copied per layer after QK. Copy
            // here only when every shared row was ready at entry.
            if (b.origin > 0 and b.shared == b.origin and b.count > 1) {
                for (b.starts[1..b.count]) |base| try s.forkDecision(&self.kernels, &ws, base, b.origin);
                ws.barrier();
            }
            result.reused = b.origin;
            result.shared = b.shared;
        }
        var pieces: [c.proposals]Piece = undefined;
        for (pieces[0..b.count], 0..) |*piece, i| {
            const n = b.consumed(i);
            const active = b.pending(i);
            std.debug.assert(b.terminal or active.len >= 9);
            piece.* = .{
                .s = s,
                .kv_start = b.starts[i],
                .pos = .{ .length = n, .cursor = n, .rotation = @min(n, c.window) % c.window },
                .ids = try tokens(&ws, active),
                .rows = active.len,
            };
        }
        const span = LayerSpan.prompt(result.layer, b.physicalRows(), competing and !b.terminal, true);
        try self.forwardPieces(&ws, pieces[0..b.count], if (b.terminal) .verify else .prefill, null, span);
        submitted = true;
        try self.wait(&ws);
        result.elapsed_ns += clock.monotonicNowNs() - start;
        result.gpu_ns += self.gpu_ns - gpu_start;
        if (span.end < c.layers) {
            result.layer = span.end;
            result.yields += 1;
            return false;
        }
        result.layer = 0;
        if (!b.terminal) {
            b.terminal = true;
            return false;
        }
        // Only the first range is rooted at zero. Publishing a later
        // range here would mix its IDs with the first question's KV.
        const ids = b.prompt(0);
        s.keepDecision(ids[0 .. ids.len - 1]);
        s.pos = pieces[0].pos.advanced(1, .verify);
        return true;
    }

    /// Consume the workspace even on error. Start the GPU on proposals
    /// and the first four layers while encoding the remaining target.
    /// The commands share one queue and tracked buffers. Keep the same
    /// workspace so no CPU-written constant can be recycled mid-round.
    pub fn verifyBatch(self: *Model, ws: *W, pieces: []const Piece) !void {
        var head: ?m.PendingCommandBuffer = null;
        self.forwardPieces(ws, pieces, .verify, &head, .{}) catch |err| {
            ws.abort();
            if (head) |*p| p.wait() catch {};
            return err;
        };
        const result = self.wait(ws);
        if (head) |*p| self.gpu_ns += try p.waitProfile() orelse 0;
        try result;
    }

    pub fn forward(self: *Model, ws: *W, s: *State, pos: Position, ids: B, rows: usize, path: gpu.Path) !void {
        return self.forwardPieces(ws, &.{.{ .s = s, .pos = pos, .ids = ids, .rows = rows }}, path, null, .{});
    }

    /// Projection weights dominate decode. Stream the weights once for
    /// several independent sequences without ever mixing their KV or
    /// making the reduction of a row depend on its neighbors.
    fn forwardPieces(self: *Model, ws: *W, pieces: []const Piece, path: gpu.Path, head: ?*?m.PendingCommandBuffer, span: LayerSpan) !void {
        const decisions = pieces.len > 1 and pieces[0].s.decision;
        std.debug.assert(pieces.len >= 1 and pieces.len <= (if (decisions) @as(usize, c.proposals) else c.max_streams));
        std.debug.assert(pieces.len == 1 or path == .verify or decisions);
        const k = &self.kernels;
        const vector = path == .verify or pieces[0].rows <= 2;
        var segments: [c.proposals]Segment = undefined;
        const streams = segments[0..pieces.len];
        var rows: usize = 0;
        var blocks: usize = 0;
        for (pieces, streams) |piece, *seg| {
            const pos = piece.pos;
            seg.* = .{ .piece = piece, .start = rows, .absolute = try gpu.val(ws, pos.length) };
            if (vector) {
                seg.full = try gpu.Attention.init(k, ws, path, rows, piece.rows, blocks, pos.length, null, piece.depth);
                seg.local = try gpu.Attention.init(k, ws, path, rows, piece.rows, blocks, @min(pos.length, c.window - 1), pos.rotation, piece.depth);
                blocks += piece.rows * @max(seg.full.vectorBlocks(), seg.local.vectorBlocks());
            }
            rows += piece.rows;
        }
        const wide = path == .verify and rows > c.proposals;
        if (wide and (k.wide == null or rows > c.wide_rows or (streams.len == 1 and !self.long_copy))) return error.InvalidBlock;
        const pitch = if (wide) c.wide_rows else rows;
        const partial = span.start != 0 or span.end != c.layers;
        std.debug.assert(!partial or (path == .prefill and (streams.len == 1 or decisions) and head == null));
        // Use the same scratch slot order for every prefill. Switching
        // order when a decoder joins can grow two full MLP temporaries.
        const saved = if (path == .prefill) pieces[0].s.activations else null;
        if (partial and saved == null) return error.InvalidBlock;
        const x = if (saved) |b| b.x else try ws.scratch(rows * c.dim * 2);
        const norm = if (saved) |b| b.norm else try ws.scratch(pitch * c.dim * 2);
        const branch = try ws.scratch(rows * c.dim * 2);
        const qg = try ws.scratch(rows * 2 * c.q * 2);
        const kv = try ws.scratch(rows * 2 * c.kv * 2);
        const q = try ws.scratch(pitch * c.q * 2);
        const attn = try ws.scratch(rows * c.q * 2);
        // Restored prompts can leave as few as 9 physical rows. Every
        // projection and the fused MLP must use the cold chunk's shape
        // for pipeline selection and K partitions. Allocate actual rows.
        // The first cold chunk and every other member of a packed
        // group have the same split class. The group is bounded so
        // increasing the physical row count never changes that class.
        const cold = pieces[0].pos.length % c.chunk + pieces[0].rows;
        const logical = if (path == .prefill) @max(cold, rows) else rows;
        if (decisions and path == .prefill) {
            std.debug.assert(logical > 128 and logical <= c.chunk);
            std.debug.assert((logical <= State.decision_rows) == (cold <= State.decision_rows));
        }
        const gu = if (k.fusedMlp(path, logical)) null else try ws.scratch(rows * 2 * c.mlp * 2);
        const act = try ws.scratch(pitch * c.mlp * 2);
        const partials = try ws.scratch(@max(16, c.q * blocks * 2));
        const stats = try ws.scratch(@max(16, c.nq * blocks * 8));
        if (span.start == 0) {
            for (streams) |seg| try self.embedAt(ws, seg.piece.ids, x, seg.start, seg.piece.rows);
            ws.barrier();
            try k.norm(ws, x, self.target.norm, x, 0, rows);
            ws.barrier();
            // Glimmer replaces *normalized* token embeddings. Prefill
            // waits for this command buffer before reusing the staging row.
            if (pieces[0].images.len != 0) {
                std.debug.assert(pieces.len == 1);
                const stage = self.image_stage.?;
                var copied = false;
                for (pieces[0].images) |im| {
                    const part = im.overlap(pieces[0].pos.length, rows) orelse continue;
                    @memcpy(stage.slice(u8)[part.offset..][0..part.bytes.len], part.bytes);
                    try k.copy(ws, stage, x, part.offset, part.offset, part.bytes.len, 0, 0, 1);
                    copied = true;
                }
                if (copied) ws.barrier();
            }
            try k.norm(ws, x, self.target.layers[0].pre, norm, if (wide) 3 else 1, rows);
            ws.barrier();
        }
        const mark = ws.scratchMark();
        const yes = try ws.u32buf(1);
        const no = try ws.u32buf(0);
        // The last prompt chunk's final token takes the verification path.
        // All other prompt rows need only the last layer's KV. No later
        // projection or assistant tap consumes its residual.
        comptime {
            std.debug.assert(!c.local(c.layers - 1));
            std.debug.assert(std.mem.indexOfScalar(u32, &c.taps, c.layers - 1) == null);
        }
        const kv_only = try ws.u32buf(2);
        const mapped = try ws.u32buf(3);
        const next_layout = if (wide) mapped else no;
        const logit_layout = if (wide) try ws.u32buf(4) else yes;
        const mlp_layout = if (gu == null) try ws.u32buf(2) else next_layout;
        const split_prefill = path == .prefill and LayerSpan.longPrefill(pieces);
        try self.endPhase(ws, .setup);
        for (self.target.layers[span.start..span.end], span.start..) |*l, i| {
            if ((head != null and i == 4) or (split_prefill and span.splitBefore(i))) {
                const tail = try self.queue.beginConcurrentCommandBuffer();
                var pending = ws.cmd.commit();
                ws.cmd = tail;
                if (head) |first| {
                    first.* = pending;
                } else {
                    // Keep the same ticket, constants and scratch. Only the
                    // command ends here, without an extra scheduler yield.
                    self.gpu_ns += try pending.waitProfile() orelse 0;
                }
            }
            const local = c.local(i);
            const last = i + 1 == c.layers;
            const finish = last and path == .prefill;
            if (!finish) try k.linearShaped(ws, l.qg, norm, 0, rows, qg, path, logical);
            try k.linearShaped(ws, l.kv, norm, 0, rows, kv, path, logical);
            try self.endPhase(ws, .qkv);
            ws.barrier();
            for (streams) |*seg| {
                const pos = seg.piece.pos;
                const write = seg.piece.cache(i).skip(if (local) pos.cursor else pos.length, c.kv);
                const off = seg.start * 2;
                const mode = if (finish) kv_only else if (!local) no else if (seg.piece.depth != null) mapped else yes;
                try gpu.dispatch(ws, k.get(.qk), &.{ qg, kv, q, write.keys, write.values, seg.absolute, mode, seg.piece.depth orelse no }, &.{
                    off * (2 * c.q), off * (2 * c.kv), off * c.q, write.k, write.v,
                }, .{ seg.piece.rows * (if (finish) @as(usize, c.nk) else c.nq + c.nk), 1, 1 }, .{ 32, 1, 1 });
            }
            if (decisions and path == .prefill and pieces.len > 1 and pieces[1].pos.length > pieces[0].pos.length) {
                // The K/V rows are causal. Copy only the complete
                // common prefix after this layer writes it and before
                // any branch attends to it, including the final KV-only
                // layer that the verifier consumes on its next ticket.
                ws.barrier();
                const from = pieces[0].cache(i);
                for (pieces[1..]) |piece| {
                    const to = piece.cache(i);
                    const bytes = piece.pos.length * c.kv * 2;
                    try k.copy(ws, from.keys, to.keys, from.k, to.k, bytes, 0, 0, 1);
                    try k.copy(ws, from.values, to.values, from.v, to.v, bytes, 0, 0, 1);
                }
            }
            try self.endPhase(ws, .qk);
            if (finish) return;
            ws.barrier();
            var attention: gpu.AttentionBatch = .{};
            var gated = false;
            for (streams) |*seg| {
                const pos = seg.piece.pos;
                const previous = if (local) @min(pos.length, c.window - 1) else pos.length;
                const read = seg.piece.cache(i).skip(if (local) pos.cursor - previous else 0, c.kv);
                if (vector) {
                    const plan = if (local) &seg.local else &seg.full;
                    if (streams.len > 1 and self.bits == .q8) {
                        try attention.issue(plan, k, ws, q, read, attn, partials, stats);
                    } else if (path == .verify and streams.len == 1 and try plan.tryGated(k, ws, q, read, qg, attn, wide)) {
                        gated = true;
                    } else try plan.encode(k, ws, q, read, attn, partials, stats);
                } else {
                    try k.multiAttentionAt(ws, q, read, attn, seg.start, seg.piece.rows, previous, if (local) .sliding else .full, null);
                }
            }
            if (!gated) {
                try attention.finish(k, ws, attn);
                try self.endPhase(ws, if (local) .sliding else .global);
                ws.barrier();
                // The attention barrier above makes q available as a
                // disjoint destination for the permuted gated activations.
                if (wide) {
                    try ws.cmd.dispatch1D(k.wide.?.gate, &.{ attn, qg, q }, rows * c.q);
                } else {
                    try ws.cmd.dispatch1D(k.get(.gate), &.{ attn, qg }, rows * c.q);
                }
            }
            ws.barrier();
            try self.endPhase(ws, if (!gated) .gate else if (local) .sliding else .global);
            try k.linearShaped(ws, l.out, if (wide) q else attn, 0, rows, branch, path, logical);
            try self.endPhase(ws, .output);
            ws.barrier();
            try ws.cmd.dispatch1DWithThreadgroup(k.get(.residual), &.{ x, branch, l.post, l.pre_ff, norm, mlp_layout }, rows * 1024, 1024);
            ws.barrier();
            try self.endPhase(ws, .residual);
            try k.mlpShaped(ws, l.mlp, norm, branch, gu, act, rows, path, logical);
            try self.endPhase(ws, .mlp);
            ws.barrier();
            const next = if (last) self.target.norm else self.target.layers[i + 1].pre;
            try ws.cmd.dispatch1DWithThreadgroup(k.get(.residual), &.{ x, branch, l.post_ff, next, norm, if (last) logit_layout else next_layout }, rows * 1024, 1024);
            ws.barrier();
            if (std.mem.indexOfScalar(u32, &c.taps, @intCast(i))) |j| {
                for (streams) |*seg| if (seg.piece.s.features) |f| {
                    const off = seg.piece.pos.cursor * states.feature_bytes + j * c.dim * 2;
                    try ws.cmd.dispatch1DWithBindings(k.get(.tap), &.{
                        .{ .buffer = x, .offset = seg.start * c.dim * 2 },    .{ .buffer = f, .offset = off },
                        .{ .buffer = try gpu.val(ws, states.feature_width) },
                    }, seg.piece.rows * c.dim / 4);
                    // The next projection consumes norm. The barrier after
                    // it completes the tap before x can be overwritten.
                };
            }
            try self.endPhase(ws, .residual_taps);
            ws.resetReusableScratchTo(mark);
        }
        if (path == .verify) {
            const s = pieces[0].s;
            // Independent slots normally have 16 readback rows. Larger
            // batches publish from scratch. A single wide verification
            // writes directly into its own expanded readback buffers.
            const scatter = wide and streams.len > 1;
            const logits = if (scatter) try ws.scratch(rows * c.vocab * 2) else s.logits;
            const best = if (scatter) try ws.scratch(rows * 4) else s.best;
            try k.linear(ws, self.target.head, norm, rows, logits, .verify);
            ws.barrier();
            try ws.cmd.dispatch1D(k.get(.logits), &.{logits}, rows * c.vocab);
            // Decision rows already occupy independent consecutive
            // positions in one readback. They never use an argmax or
            // publish to chat slots (which would overwrite row zero).
            if (s.decision) return;
            try self.endPhase(ws, .head);
            try k.select(ws, logits, best, rows);
            try self.endPhase(ws, .select);
            if (streams.len > 1) {
                ws.barrier();
                const first: usize = if (wide) 0 else 1;
                for (streams[first..]) |*seg| {
                    const out = seg.piece.s;
                    try ws.cmd.dispatch1D(k.get(.publish), &.{ logits, best, out.logits, out.best, try gpu.val(ws, seg.start), try gpu.val(ws, seg.piece.rows) }, seg.piece.rows * (c.vocab / 8));
                }
            }
        }
    }
};

test "Glimmer reserves each independent stream's full KV, frozen window and assistant state" {
    for ([_]usize{ 2048, 65536, 131072, c.default_context_tokens, c.context }) |capacity| {
        for ([_]usize{ 0, 3042728448 }) |draft| {
            const cfg = Config{ .capacity = capacity, .cache_tokens = capacity };
            const base = memory(29597008896, draft, cfg);
            const each = states.bytes(capacity, true, draft != 0) + @as(usize, if (draft == 0) 0 else c.draft_bytes);
            for (1..c.max_streams + 1) |n| {
                var multi = cfg;
                multi.streams = n;
                const full = memory(29597008896, draft, multi);
                try std.testing.expectEqual(n * each, full.states);
                try std.testing.expectEqual(base.total() + (n - 1) * each, full.total());
            }
        }
    }
}

test "Glimmer checks the 272K reservation before loading weights" {
    const target = 29_597_008_896;
    const draft = 3_042_728_448;
    const cfg = Config{ .capacity = c.default_context_tokens, .cache_tokens = c.default_context_tokens };
    const old = Config{ .capacity = 128 * 1024, .cache_tokens = 128 * 1024 };
    const full = memory(target, draft, cfg);
    const plain = memory(target, 0, cfg);
    const previous = memory(target, draft, old);
    try std.testing.expectEqual(13 * 1024 * (278_528 - 131_072), full.total() - previous.total());
    try std.testing.expect(full.fits(full.total()));
    try std.testing.expect(!full.fits(full.total() - 1));
    // A 35 GiB working set can fall back to target only. At 32 GiB
    // even the target needs a shorter context or a smaller checkpoint.
    try std.testing.expect(previous.fits(35 << 30));
    try std.testing.expect(!full.fits(35 << 30));
    try std.testing.expect(plain.fits(35 << 30));
    try std.testing.expect(!plain.fits(32 << 30));
    try std.testing.expect(memory(target, 0, old).fits(32 << 30));
    try std.testing.expect(memory(15_670_313_984, draft, cfg).fits(24 << 30));
}

test "Glimmer physical pool counts all private state and enough whole stripes for a full stream" {
    const expect = std.testing.expect;
    for ([_]usize{ 1, 2047, 2048, 2049, 65536, 278528, c.context }) |capacity| {
        const padded = c.stripes(capacity) * c.chunk;
        for (1..c.max_streams + 1) |streams| {
            try expect(!c.validPool(padded - 1, capacity, streams));
            try expect(!c.validPool(padded * streams + c.chunk, capacity, streams));
            try expect(c.validPool(padded, capacity, streams));
            for ([_]usize{ 0, 3042728448 }) |draft| {
                var cfg = Config{ .capacity = capacity, .streams = streams, .cache_tokens = capacity };
                const dense = memory(29597008896, draft, cfg);
                cfg.kv_pool_tokens = padded;
                const pooled = memory(29597008896, draft, cfg);
                try std.testing.expectEqual(dense.total() - capacity * streams * states.per_token + padded * states.per_token, pooled.total());
                try expect(!pooled.fits(pooled.total() - 1));
                try expect(pooled.fits(pooled.total()));
            }
        }
    }
}

test "Glimmer pooled serving reserves all eight private decode and prefill working sets" {
    const target = 29_597_008_896;
    const draft = 3_042_728_448;
    const cap = 272 * 1024;
    var cfg = Config{
        .capacity = cap,
        .cache_tokens = cap,
        .streams = 8,
        .kv_pool_tokens = cap,
        .tile_q8 = true,
        .wide_verifier = true,
        .global_tree = true,
        .long_copy = true,
        .cache_retries = true,
    };
    const pooled = memory(target, draft, cfg);
    // 26 planes of 512 bytes per token. Only those planes can be pooled.
    // All eight slots retain private taps, logits and yield buffers.
    // A wide depth buffer adds 16 more u32 entries to each stream.
    const extra_depths = 8 * 16 * @sizeOf(u32);
    try std.testing.expectEqual(46_269_185_024 + extra_depths, pooled.total());
    try std.testing.expect(!pooled.fits(pooled.total() - 1));
    cfg.kv_pool_tokens = null;
    const dense = memory(target, draft, cfg);
    try std.testing.expectEqual(pooled.total() + 7 * cap * 26 * 512, dense.total());
    try std.testing.expect(!dense.fits(pooled.total()));
}

test "layer yields never split the 52-layer prefill early or repeat a layer" {
    const expect = std.testing.expect;
    for (1..c.chunk + 1) |rows| {
        var layer: usize = 0;
        var yields: usize = 0;
        while (layer < c.layers) {
            const step = Model.LayerSpan.next(layer, rows, true);
            try expect(step.start == layer and step.end > layer);
            try expect(step.end <= c.layers and step.end % 4 == 0);
            // A departing decoder removes every remaining pause.
            const rest = Model.LayerSpan.next(layer, rows, false);
            try expect(rest.start == layer and rest.end == c.layers);
            if (step.end != c.layers) yields += 1;
            layer = step.end;
        }
        if (rows < 256) try expect(yields == 0);
        if (rows == 512) try expect(yields == 3);
        if (rows == c.chunk) try expect(yields == 12);
    }
}

test "long Glimmer prefill splits only at internal four-layer boundaries" {
    const expect = std.testing.expect;
    const Span = Model.LayerSpan;
    const solo = Span{};
    var piece = Model.Piece{ .s = undefined, .pos = .{ .length = c.default_context_tokens - c.chunk }, .rows = c.chunk, .ids = undefined };
    try expect(!Span.longPrefill(&.{piece}));
    piece.pos.length = c.default_context_tokens;
    try expect(Span.longPrefill(&.{piece}));
    piece.pos.length = c.context - c.chunk;
    piece.rows = 128;
    try expect(!Span.longPrefill(&.{piece}));
    piece.rows = 1791;
    try expect(Span.longPrefill(&.{piece}));
    // A packed forward can have different logical prefix lengths.
    piece.rows = c.chunk / 2;
    piece.pos.length = c.default_context_tokens - 1;
    var other = piece;
    other.pos.length += 2;
    try expect(!Span.longPrefill(&.{ piece, piece }));
    try expect(Span.longPrefill(&.{ piece, other }));
    for (0..c.layers) |i| {
        try expect(solo.splitBefore(i) == (i != 0 and i % 4 == 0));
        const span = Span.next(i / 4 * 4, c.chunk, true);
        try expect(!span.splitBefore(i));
        try expect(!Span.background(i, c.chunk).splitBefore(i));
    }
}

test "a background turn always makes progress and never exceeds one layer of a full chunk" {
    for (1..c.chunk + 1) |rows| {
        var layer: usize = 0;
        while (layer < c.layers) {
            const step = Model.LayerSpan.background(layer, rows);
            try std.testing.expectEqual(layer, step.start);
            try std.testing.expect(step.end > layer and step.end <= c.layers);
            try std.testing.expect((step.end - layer) * rows <= c.chunk);
            layer = step.end;
        }
        try std.testing.expectEqual(c.layers, layer);
    }
}

test "only multi-stream tiled prefill reserves two private BF16 activation matrices" {
    for ([_]usize{ 128, 256, 257, 513, 2048, 278528 }) |capacity| {
        for (1..c.max_streams + 1) |streams| {
            var cfg = Config{ .capacity = capacity, .cache_tokens = 0, .streams = streams };
            const baseline = memory(123, 456, cfg).total();
            cfg.tile_q8 = true;
            const required = memory(123, 456, cfg);
            const extra = if (streams == 1 or capacity <= 256) 0 else streams * @min(capacity, 2048) * 6656 * 4;
            try std.testing.expectEqual(baseline + extra, required.total());
            try std.testing.expect(!required.fits(required.total() - 1));
            try std.testing.expect(required.fits(required.total()));
        }
    }
    try std.testing.expectEqual(52 << 20, State.activationBytes(c.context));
}

test "Glimmer wide verification adds readback, IDs and branch depths per slot" {
    var cfg = Config{ .capacity = 16384, .cache_tokens = 0, .streams = 4 };
    const ordinary = memory(100, 200, cfg);
    cfg.long_copy = true;
    const longer = memory(100, 200, cfg);
    try std.testing.expectEqual(cfg.streams * 16 * (c.vocab * 2 + 12), longer.total() - ordinary.total());
}

test "Glimmer retry storage is bounded and independent of context and verifier width" {
    for ([_]usize{ 0, 4 << 30 }) |draft| {
        var cfg = Config{ .capacity = 272 * 1024, .cache_tokens = 272 * 1024, .streams = 8, .long_copy = draft != 0 };
        const ordinary = memory(123, draft, cfg).total();
        cfg.cache_retries = true;
        const extra = memory(123, draft, cfg).total() - ordinary;
        try std.testing.expectEqual(8 * states.retryBytes(draft != 0), extra);
        try std.testing.expect(extra < 8 * (3 << 20));
        cfg.cache_tokens = 1;
        const disabled = memory(123, draft, cfg).total();
        cfg.cache_retries = false;
        try std.testing.expectEqual(disabled, memory(123, draft, cfg).total());
    }
}

test "packed decisions keep the same logical tokens and causal ranges at both stages" {
    const T = std.testing;
    var prefix = [_]u32{1} ** State.decision_rows;
    var s: State = undefined;
    s.capacity = prefix.len;
    s.decision = true;
    s.prefix = &prefix;
    s.checkpoint = 213;
    s.retry = null;
    var b: Model.DecisionBlock = .{};
    var input = [_]u32{1} ** 640;
    // Reuse the same scratch, as Input.prompt does. The middle
    // question leaves exactly nine rows, the last fills the pool.
    for ([_]usize{ 214, 170, 640 }, 0..) |len, i| {
        input[162] = @intCast(i + 2);
        input[len - 1] = @intCast(i + 80);
        try T.expect(b.append(&s, input[0..len]));
        input[len - 1] = 1;
    }
    @memset(&input, 99);
    try T.expectEqual(160, b.shared);
    try T.expectEqual(3, b.count);
    try T.expectEqual(State.decision_rows, b.starts[b.count]);
    try T.expectEqual(9, b.pending(1).len);
    try T.expect(!b.append(&s, input[0..170]));
    for ([_]bool{ false, true }) |terminal| {
        b.terminal = terminal;
        var total: usize = 0;
        for (0..b.count) |i| {
            const already = b.consumed(i);
            const active = b.pending(i);
            const piece: Model.Piece = .{ .s = &s, .kv_start = b.starts[i], .pos = .{ .length = already }, .rows = active.len, .ids = undefined };
            if (terminal) {
                try T.expectEqual(1, active.len);
                try T.expectEqual(80 + i, active[0]);
            } else {
                try T.expectEqual(160, already);
                try T.expectEqual(2 + i, active[2]);
            }
            try T.expectEqual(b.starts[i + 1], piece.kv_start + already + active.len + @intFromBool(!terminal));
            for (0..c.layers) |layer| {
                const origin = s.kv(layer);
                const branch = piece.cache(layer);
                try T.expectEqual(origin.k + b.starts[i] * c.kv * 2, branch.k);
                try T.expectEqual(origin.v + b.starts[i] * c.kv * 2, branch.v);
            }
            total += active.len;
        }
        try T.expectEqual(total, b.physicalRows());
    }
}

test "decision packing extends a warm prefix but declines conflicting hits" {
    const T = std.testing;
    var prefix = [_]u32{1} ** State.decision_rows;
    var s: State = undefined;
    s.capacity = prefix.len;
    s.decision = true;
    s.prefix = &prefix;
    s.checkpoint = 0;
    var b: Model.DecisionBlock = .{};
    var input = [_]u32{1} ** 230;
    input[162] = 2;
    try T.expect(b.append(&s, &input));
    input[0] = 42;
    try T.expect(!b.append(&s, &input));
    input[0] = 1;
    b = .{};
    s.checkpoint = 213;
    try T.expect(!b.append(&s, input[0..129]));
    try T.expect(b.append(&s, &input));
    input[210] = 3; // share as much as a serial second question
    try T.expect(b.append(&s, &input));
    try T.expectEqual(160, b.origin);
    try T.expectEqual(192, b.shared);
    try T.expectEqual(69 + 37, b.physicalRows());
    try T.expectEqual(2, b.prompt(1)[162]);
    // A deeper hit with the original state would require a different fork.
    b = .{};
    input[210] = 1;
    try T.expect(b.append(&s, &input));
    input[210] = 3;
    input[162] = 1; // shares 192 rows with the saved state instead
    try T.expect(!b.append(&s, &input));
    input[32] = 5;
    try T.expect(!b.append(&s, &input));
    try T.expectEqual(1, b.count);
    try T.expectEqual(230, b.starts[1]);
    try T.expectEqual(1, b.prompt(0)[210]);
}

test "short decisions yield to live decoders without splitting reductions or delaying lone requests" {
    const span = Model.LayerSpan;
    const T = std.testing;
    for (1..State.decision_rows + 1) |rows| {
        try T.expectEqualDeep(span.next(0, rows, true), span.prompt(0, rows, true, false));
        try T.expectEqual(c.layers, span.prompt(0, rows, false, true).end);
        var layer: usize = 0;
        while (layer < c.layers) {
            const part = span.prompt(layer, rows, true, true);
            const rest = span.prompt(layer, rows, false, true);
            try T.expectEqual(layer, part.start);
            try T.expect(part.end > layer and part.end % 4 == 0);
            if (rows <= 64) try T.expectEqual(c.layers, part.end) else try T.expect(part.end - layer <= 28);
            try T.expectEqual(layer, rest.start);
            try T.expectEqual(c.layers, rest.end);
            layer = part.end;
        }
        try T.expectEqual(c.layers, layer);
    }
}

test "Glimmer packs sixteen independent 214-token decisions into a single verifier" {
    const T = std.testing;
    var saved = [_]u32{1} ** 4096;
    var s: State = undefined;
    s.decision = true;
    s.prefix = &saved;
    s.capacity = saved.len;
    s.checkpoint = 213;
    var b: Model.DecisionBlock = .{};
    var ids = [_]u32{1} ** 214;
    for (0..16) |i| {
        ids[168] = @intCast(i + 2);
        try T.expect(b.append(&s, &ids));
    }
    try T.expect(!b.append(&s, &ids));
    try T.expectEqual(160, b.shared);
    try T.expectEqual(848, b.physicalRows());
    try T.expectEqual(3424, b.starts[16]);
    try T.expectEqual(213, b.coldRows());
    for (0..16) |i| {
        try T.expectEqual(i + 2, b.pending(i)[8]);
        try T.expectEqual(53, b.pending(i).len);
    }
    b.terminal = true;
    try T.expectEqual(16, b.physicalRows());
    try T.expectEqual(1, b.pending(15).len);
}

test "Glimmer packs only one cold split class across a document boundary" {
    const T = std.testing;
    var saved = [_]u32{1} ** State.flat_limit;
    var s: State = undefined;
    s.decision = true;
    s.prefix = &saved;
    s.capacity = saved.len;
    s.checkpoint = 1024;
    var ids = [_]u32{1} ** State.flat_limit;
    var b: Model.DecisionBlock = .{};
    ids[164] = 2;
    try T.expect(b.append(&s, ids[0..1025]));
    ids[164] = 3;
    try T.expect(!b.append(&s, ids[0..1026])); // two K partitions, not four
    try T.expect(!b.append(&s, ids[0..500])); // would cross physical row 1024
    try T.expect(!b.append(&s, ids[0..2365])); // would span a chunk
    b = .{};
    s.checkpoint = saved.len - 1;
    try T.expect(b.append(&s, ids[0..1100]));
    ids[164] = 4;
    try T.expect(b.append(&s, ids[0..1200]));
    ids[164] = 5;
    try T.expect(!b.append(&s, ids[0..1100]));
    try T.expectEqual(1978, b.physicalRows());
    b = .{};
    ids[164] = 1;
    s.checkpoint = 2389;
    ids[2350] = 2;
    try T.expect(b.append(&s, ids[0..2390]));
    ids[2350] = 3;
    try T.expect(b.append(&s, ids[0..2390]));
    try T.expectEqual(2336, b.shared);
    try T.expectEqual(341, b.coldRows());
    try T.expectEqual(106, b.physicalRows());
    try T.expectEqual(2390, b.starts[1]);
    ids[2350] = 1;
    b = .{};
    try T.expect(!b.append(&s, ids[0 .. c.chunk + 1])); // marker only
}

test "cold Glimmer decision forks publish shared KV exactly once and before every marker" {
    const T = std.testing;
    var prefix = [_]u32{0} ** State.decision_rows;
    var s: State = undefined;
    s.prefix = &prefix;
    s.capacity = prefix.len;
    s.checkpoint = 0;
    s.decision = true;
    s.retry = null;
    var b: Model.DecisionBlock = .{};
    var ids = [_]u32{1} ** 214;
    for (0..3) |i| {
        ids[178] = @intCast(i + 7);
        try T.expect(b.append(&s, &ids));
    }
    try T.expectEqual(0, b.origin);
    try T.expectEqual(160, b.shared);
    try T.expectEqual(319, b.physicalRows());
    try T.expectEqual(213, b.pending(0).len);
    try T.expectEqual(53, b.pending(1).len);
    try T.expectEqual(53, b.pending(2).len);
    // Model each layer's exact write, fork and read order with the
    // original tokens as independent labels for the stored keys.
    var kv = [_]u32{0} ** State.decision_rows;
    for (0..b.count) |i| {
        const p = b.starts[i] + b.consumed(i);
        @memcpy(kv[p..][0..b.pending(i).len], b.pending(i));
    }
    for (1..b.count) |i| {
        @memcpy(kv[b.starts[i]..][0..b.shared], kv[0..b.shared]);
    }
    b.terminal = true;
    for (0..b.count) |i| {
        kv[b.starts[i] + b.consumed(i)] = b.pending(i)[0];
        try T.expectEqualSlices(u32, b.prompt(i), kv[b.starts[i]..b.starts[i + 1]]);
    }
    try T.expectEqual(3, b.physicalRows());
}

test "a fresh document extends the header once for the whole decision group" {
    var saved = [_]u32{1} ** 4096;
    var s: State = undefined;
    s.prefix = &saved;
    s.capacity = saved.len;
    s.checkpoint = 1800;
    s.decision = true;
    var b: Model.DecisionBlock = .{};
    var ids = [_]u32{1} ** 1144;
    ids[165] = 9;
    for (0..3) |i| {
        ids[1109] = @intCast(2 + i);
        try std.testing.expect(b.append(&s, &ids));
    }
    try std.testing.expectEqual(160, b.origin);
    try std.testing.expectEqual(1088, b.shared);
    try std.testing.expectEqual(983 + 2 * 55, b.physicalRows());
    var keys = [_]u32{0} ** 4096;
    @memcpy(keys[0..b.origin], saved[0..b.origin]);
    for (0..b.count) |i| {
        const start = b.starts[i] + b.consumed(i);
        @memcpy(keys[start..][0..b.pending(i).len], b.pending(i));
    }
    for (1..b.count) |i|
        @memcpy(keys[b.starts[i]..][0..b.shared], keys[0..b.shared]);
    for (0..b.count) |i| {
        try std.testing.expectEqualSlices(u32, b.prompt(i)[0..1143], keys[b.starts[i]..][0..1143]);
        try std.testing.expectEqual(0, keys[b.starts[i] + 1143]);
    }
}

test "Glimmer vision charges weights, live projections, encoder and staging once" {
    const cfg = Config{ .capacity = 272 * 1024, .cache_tokens = 272 * 1024, .streams = 8, .kv_pool_tokens = 589824 };
    const plain = memory(29_597_008_896, 4_300_000_000, cfg);
    var enabled = cfg;
    enabled.vision = true;
    const with_images = memory(29_597_008_896, 4_300_000_000, enabled);
    try std.testing.expectEqual(plain.weights + image.weight_bytes, with_images.weights);
    try std.testing.expectEqual(plain.states + cfg.streams * State.activationBytes(cfg.capacity), with_images.states);
    enabled.tile_q8 = true;
    const tiled = memory(29_597_008_896, 4_300_000_000, enabled);
    try std.testing.expectEqual(tiled.states, with_images.states);
    const rows = 4 * 4096 + 8 * 8192 + c.chunk;
    try std.testing.expectEqual(plain.scratch + (3 << 30) + rows * c.dim * 2, with_images.scratch);
    try std.testing.expect(with_images.fits(visionBudget(96 << 30, 80 << 30)));
    try std.testing.expect(!with_images.fits(visionBudget(48 << 30, 0)));
    try std.testing.expectEqual(64 << 30, visionBudget(96 << 30, 64 << 30));
    try std.testing.expectEqual(76 << 30, visionBudget(96 << 30, 0));
    try std.testing.expectEqual(0, visionBudget(16 << 30, 0));
}
