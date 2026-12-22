//! DFlash2 draft for the 4-bit Qwen4 target. The draft may approximate
//! logits. Every returned proposal must be checked by the real model.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const safetensors = @import("../safetensors.zig");
const gpu = @import("gpu.zig");
const inv = @import("inventory.zig");
const linear = @import("linear.zig");
const q = @import("model.zig");
const Buffer = metal.Buffer;
const Workspace = metal.Workspace;
const Pipe = metal.Pipeline;
pub const window = 2048;
pub const features = 10240;
pub const steps = 7;
const attention_parts = 16;
pub const short_vocab = 98304;

pub const Choice = extern struct { odds: f32, token: u32 };
pub const Block = struct {
    valid: bool = true,
    path: [steps]Choice,
    gpu_ns: u64,
};

/// All mutable per-stream DFlash2 resources. Projections and the selector
/// weights are shared. Inactive KV rows are masked by origin.
pub const Context = struct {
    kv: [5]Buffer,
    taps: Buffer,
    result: Buffer,
    position: Buffer,
    origin: u32 = 0,
    columns: u32 = short_vocab,

    const kv_bytes = (window + 8) * 512 * 2;
    const tap_bytes = window * features * 2;
    const result_bytes = steps * @sizeOf(Choice);
    const position_bytes = 3 * @sizeOf(u32);
    pub const bytes = 5 * kv_bytes + tap_bytes + result_bytes + position_bytes;

    pub fn init(device: *metal.Device) !Context {
        var taps = try device.createSharedBuffer(tap_bytes);
        errdefer taps.destroy();
        var result = try device.createSharedBuffer(result_bytes);
        errdefer result.destroy();
        var position = try device.createPrivateBuffer(position_bytes);
        errdefer position.destroy();
        var kv: [5]Buffer = undefined;
        for (&kv, 0..) |*buf, i| {
            errdefer for (kv[0..i]) |*prior| prior.destroy();
            buf.* = try device.createPrivateBuffer(kv_bytes);
        }
        return .{ .taps = taps, .result = result, .position = position, .kv = kv };
    }

    pub fn deinit(self: *Context) void {
        for (&self.kv) |*buf| buf.destroy();
        self.position.destroy();
        self.result.destroy();
        self.taps.destroy();
    }

    fn check(self: *const Context, token: u32, pos: u32, amount: u32) !void {
        if (token >= inv.vocab or amount == 0 or amount > window or pos < amount or pos - amount < self.origin or self.columns < 512 or self.columns > inv.vocab or self.columns % 32 != 0) return error.InvalidDraftParameters;
    }

    pub fn read(self: *const Context, gpu_ns: u64) Block {
        var path = self.result.slice(Choice)[0..steps].*;
        var valid = true;
        for (&path) |*c| {
            if (c.token >= inv.vocab) {
                c.token = 0;
                valid = false;
            }
            if (!std.math.isFinite(c.odds)) valid = false;
        }
        return .{ .valid = valid, .path = path, .gpu_ns = gpu_ns };
    }
};

pub const Request = struct {
    context: *const Context,
    pos: u32,
    seed: union(enum) {
        current: struct { token: u32, amount: u32 },
        verified: struct { next: Buffer, row: usize, proposals: []const u32 },
    },

    fn amount(self: Request) u32 {
        return switch (self.seed) {
            .current => |v| v.amount,
            .verified => 8,
        };
    }

    fn position(self: Request, draft: *const Draft, ws: *Workspace) !Buffer {
        switch (self.seed) {
            .current => |v| {
                try self.context.check(v.token, self.pos, v.amount);
                return ws.valueBuf([3]u32, .{ v.token, self.pos, self.pos - v.amount });
            },
            .verified => |v| {
                if (v.proposals.len >= 8) return error.InvalidDraftParameters;
                var inputs: [9]u32 = @splat(0);
                inputs[0] = self.pos;
                inputs[1] = @intCast(1 + v.proposals.len);
                @memcpy(inputs[2..][0..v.proposals.len], v.proposals);
                const now = self.context.position;
                try gpu.dispatchAt(ws, draft.p.advance, &.{ v.next, try ws.valueBuf([9]u32, inputs), now }, &.{ v.row * @sizeOf(u32), 0, 0 }, 1, 1, 1);
                return now;
            },
        }
    }
};

const Kernels = struct {
    mm: Pipe,
    pack: Pipe,
    int4: Pipe,
    int8: Pipe,
    norm: Pipe,
    pre: Pipe,
    post: Pipe,
    silu: Pipe,
    keys: Pipe,
    query: Pipe,
    attn: Pipe,
    merge: Pipe,
    embed: Pipe,
    gather: Pipe,
    first: Pipe,
    other: Pipe,
    select: Pipe,
    tap: Pipe,
    advance: Pipe,
    input: Pipe,

    fn init(device: *metal.Device, lib: metal.Library) !Kernels {
        var p: Kernels = undefined;
        const fields = std.meta.fields(Kernels);
        inline for (fields, 0..) |f, i| {
            errdefer inline for (fields[0..i]) |done| @field(p, done.name).destroy();
            @field(p, f.name) = try device.createPipeline(lib, "df_" ++ f.name);
        }
        return p;
    }
    fn deinit(self: *Kernels) void {
        inline for (std.meta.fields(Kernels)) |f| @field(self, f.name).destroy();
    }
};

// Only the initial context can require a large unquantized projection.
// Keep their BF16 weights for prefill. The other projections can release
// the staging buffers once the packed matrices are on the GPU.
const Projection = struct {
    data: Buffer,
    raw: ?Buffer,
    bits: u32,
    k: u32,
    n: u32,
    context: bool,
    fn deinit(self: *Projection) void {
        if (self.raw) |*b| b.destroy();
        self.data.destroy();
    }
};
const Matrix = *const Projection;
const Filter = struct { base: Buffer, kernel: Matrix, norm: Buffer };
const Layer = struct {
    attn: Filter,
    mlp: Filter,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    q_norm: Buffer,
    k_norm: Buffer,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    kv: Buffer,
};

const Loader = struct {
    device: *metal.Device,
    repo: *const safetensors.Repository,
    draft: *Draft,
    layer: ?usize = null,
    fn tensor(self: Loader, suffix: []const u8, shape: []const u64) !Buffer {
        var buf: [160]u8 = undefined;
        const key = if (self.layer) |i| try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ i, suffix }) else suffix;
        const info = self.repo.get(key) orelse return error.MissingDraftTensor;
        var size: usize = 2;
        for (shape) |d| size *= d;
        if (info.dtype != .bf16 or !std.mem.eql(u64, info.shape, shape) or try self.repo.tensorByteLen(info) != size) return error.InvalidDraftTensor;
        var dst = try self.device.createSharedBuffer(size);
        errdefer dst.destroy();
        try self.repo.readInto(info, dst.slice(u8)[0..size]);
        return dst;
    }
    fn read(self: Loader, suffix: []const u8, shape: []const u64) !Buffer {
        return self.draft.keep(try self.tensor(suffix, shape));
    }
    fn matrix(self: Loader, suffix: []const u8, n: u32, k: u32, context: bool) !Matrix {
        const i = self.draft.converted_n;
        if (i == self.draft.converted.len) return error.DraftBufferLimit;
        var raw = try self.tensor(suffix, &.{ n, k });
        errdefer raw.destroy();
        // MLP weights are 4-bit. The attention, convolution and selector
        // projections are 8-bit. Every group of 64 has a BF16 scale/bias.
        const bits: u32 = if (n == 6144 or k == 6144) 4 else 8;
        const size = n * k / 8 * bits + n * k / 16;
        const dst = &self.draft.converted[i];
        dst.* = .{ .raw = raw, .data = try self.device.createPrivateBuffer(size), .bits = bits, .n = n, .k = k, .context = context };
        self.draft.converted_n += 1;
        return dst;
    }
    fn filter(self: Loader, comptime name: []const u8, norm: []const u8) !Filter {
        return .{
            .base = try self.read(name ++ "_conv.base_kernel", &.{ 2, 2, 2048 }),
            .kernel = try self.matrix(name ++ "_conv.kernel_projection.weight", 512, 2048, false),
            .norm = try self.read(norm, &.{2048}),
        };
    }
};

/// Initialize in place. Layer matrices refer to entries in converted and
/// remain valid only while this object stays at its original address.
pub const Draft = struct {
    p: Kernels,
    layers: [5]Layer,
    fc: Matrix,
    context_norm: Buffer,
    final_norm: Buffer,
    pred: Buffer,
    succ: Buffer,
    projection: Matrix,
    target: *const q.Model,
    origin: u32 = 0,
    taps: Buffer,
    result: Buffer,
    position: Buffer,
    converted: [47]Projection = undefined,
    converted_n: usize = 0,
    owned: [49]Buffer,
    count: usize,
    columns: u32,
    pool: *metal.ScratchPool,

    pub fn init(self: *Draft, model: *const q.Model, device: *metal.Device, lib: metal.Library, pool: *metal.ScratchPool, repo: *const safetensors.Repository) !void {
        if (model.resident == null or !model.pipelines.linear.family.m5Ultra()) return error.DraftNeedsGpuLookup;
        if (repo.shard_maps.len != 1 or repo.tensorCount() != 81) return error.IncompatibleDFlash2;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(repo.shard_maps[0], &digest, .{});
        if (!std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1")) return error.IncompatibleDFlash2;
        self.p = try Kernels.init(device, lib);
        self.count = 0;
        self.converted_n = 0;
        errdefer self.deinit();
        self.columns = short_vocab;
        self.origin = 0;
        self.target = model;
        self.pool = pool;
        var loader = Loader{ .device = device, .repo = repo, .draft = self };
        self.fc = try loader.matrix("fc.weight", 2048, features, true);
        self.context_norm = try loader.read("hidden_norm.weight", &.{2048});
        self.final_norm = try loader.read("norm.weight", &.{2048});
        self.pred = try loader.read("candidate_selector.predecessor_codebook", &.{ inv.vocab, 256 });
        self.succ = try loader.read("candidate_selector.successor_codebook", &.{ inv.vocab, 256 });
        self.projection = try loader.matrix("candidate_selector.hidden_projection.weight", 256, 2048, false);
        for (&self.layers, 0..) |*l, i| {
            loader.layer = i;
            l.* = .{
                .attn = try loader.filter("attention", "input_layernorm.weight"),
                .mlp = try loader.filter("mlp", "post_attention_layernorm.weight"),
                .q = try loader.matrix("self_attn.q_proj.weight", 2048, 2048, false),
                .k = try loader.matrix("self_attn.k_proj.weight", 256, 2048, true),
                .v = try loader.matrix("self_attn.v_proj.weight", 256, 2048, true),
                .o = try loader.matrix("self_attn.o_proj.weight", 2048, 2048, false),
                .q_norm = try loader.read("self_attn.q_norm.weight", &.{128}),
                .k_norm = try loader.read("self_attn.k_norm.weight", &.{128}),
                .gate = try loader.matrix("mlp.gate_proj.weight", 6144, 2048, false),
                .up = try loader.matrix("mlp.up_proj.weight", 6144, 2048, false),
                .down = try loader.matrix("mlp.down_proj.weight", 2048, 6144, false),
                .kv = try self.keep(try device.createPrivateBuffer(Context.kv_bytes)),
            };
        }
        self.taps = try self.keep(try device.createSharedBuffer(Context.tap_bytes));
        self.result = try self.keep(try device.createSharedBuffer(Context.result_bytes));
        self.position = try self.keep(try device.createPrivateBuffer(Context.position_bytes));
    }
    fn keep(self: *Draft, buffer: Buffer) !Buffer {
        if (self.count == self.owned.len) {
            var b = buffer;
            b.destroy();
            return error.DraftBufferLimit;
        }
        self.owned[self.count] = buffer;
        self.count += 1;
        return buffer;
    }
    pub fn deinit(self: *Draft) void {
        for (self.converted[0..self.converted_n]) |*matrix| matrix.deinit();
        for (self.owned[0..self.count]) |*b| b.destroy();
        self.p.deinit();
    }
    pub fn lookup(self: *const Draft) Pipe {
        return self.p.input;
    }
    pub fn prepare(self: *Draft, device: *metal.Device, queue: *metal.Queue) !void {
        var ws = try Workspace.beginConcurrentWithScratchPool(device, queue, self.pool);
        ws.reuse_scalars = true;
        {
            errdefer ws.abort();
            for (self.converted[0..self.converted_n]) |matrix| {
                const size = matrix.k * matrix.n;
                try launch(&ws, self.p.pack, &.{ matrix.raw.?, matrix.data, try ws.u32buf(size), try ws.u32buf(matrix.bits) }, size / 2, 32);
            }
        }
        try ws.commitAndWait();
        for (self.converted[0..self.converted_n]) |*matrix| {
            if (matrix.context) continue;
            matrix.raw.?.destroy();
            matrix.raw = null;
        }
    }
    // A draft contributes eight rows at a time. Project a whole group
    // in adjacent 16-row quantized tiles without padding individual streams.
    fn tiles(self: *const Draft, ws: *Workspace, x: Buffer, w: Matrix, m: u32) !Buffer {
        const n = w.n;
        const k = w.k;
        const b = w.data;
        const off = k * n / 8 * w.bits;
        const y = try ws.scratch(m * n * 2);
        var at: u32 = 0;
        while (at < m) : (at += 16) {
            try ws.cmd.dispatchThreadgroups3D(if (w.bits == 8) self.p.int8 else self.p.int4, &.{
                .{ .index = 0, .buffer = b },                       .{ .index = 1, .buffer = b, .offset = off },                .{ .index = 2, .buffer = b, .offset = off + k * n / 32 },
                .{ .index = 3, .buffer = x, .offset = at * k * 2 }, .{ .index = 4, .buffer = y, .offset = at * n * 2 },         .{ .index = 5, .buffer = try ws.u32buf(k) },
                .{ .index = 6, .buffer = try ws.u32buf(n) },        .{ .index = 7, .buffer = try ws.u32buf(@min(m - at, 16)) },
            }, .{ .x = n / 32 }, .{ .x = 32, .y = 8 });
        }
        return y;
    }
    // Select the projection by the original context length. A group of
    // short inputs keeps its quantized path even when it spans tiles.
    fn projectContext(self: *const Draft, ws: *Workspace, x: Buffer, w: Matrix, m: u32, quantized: bool) !Buffer {
        if (quantized) return self.tiles(ws, x, w, m);
        const n = w.n;
        const k = w.k;
        const dims = try ws.valueBuf([4]u32, .{ m, n, k, 0 });
        const y = try ws.scratch(m * n * 2);
        try ws.cmd.dispatchThreadgroups3D(self.p.mm, &.{
            .{ .index = 0, .buffer = x }, .{ .index = 1, .buffer = w.raw orelse return error.InvalidDraftParameters },
            .{ .index = 2, .buffer = y }, .{ .index = 3, .buffer = dims },
        }, .{ .x = n / 32, .y = (m + 15) / 16 }, .{ .x = 32 });
        return y;
    }
    fn launch(ws: *Workspace, p: Pipe, buffers: []const Buffer, count: u32, threads: u32) !void {
        try ws.cmd.dispatch1DWithThreadgroup(p, buffers, count, threads);
    }
    fn norm(self: *const Draft, ws: *Workspace, input: Buffer, w: Buffer, m: u32) !Buffer {
        const out = try ws.scratch(m * 2048 * 2);
        try launch(ws, self.p.norm, &.{ input, w, out }, m * 512, 512);
        return out;
    }
    const Pre = struct { x: Buffer, dynamic: Buffer };
    const Input = struct { stream: *const Context, now: Buffer, amount: u32 };
    const hidden_bytes = 8 * 2048 * 2;

    fn pre(self: *const Draft, ws: *Workspace, xn: Buffer, f: Filter, n: u32) !Pre {
        const dyn = try self.tiles(ws, xn, f.kernel, 8 * n);
        ws.barrier();
        const x = try ws.scratch(n * hidden_bytes);
        // Each block starts at the anchor with a zero filter history.
        try launch(ws, self.p.pre, &.{ xn, f.base, dyn, x }, n * 4096, 128);
        ws.barrier();
        return .{ .x = x, .dynamic = dyn };
    }

    fn post(self: *const Draft, ws: *Workspace, n: u32, value: Buffer, base: Buffer, dynamic: Buffer, h: Buffer, norm_w: Buffer, hidden: Buffer, last: bool) !void {
        const skip = try ws.u32buf(if (last) 512 else 0);
        try launch(ws, self.p.post, &.{ value, base, dynamic, h, norm_w, hidden, skip }, n * 4096, 512);
        ws.barrier();
    }

    // Project the packed target features across all clients. Keep their
    // KV rings private and let each GPU anchor bound its own valid rows.
    fn extend(self: *const Draft, ws: *Workspace, inputs: []const Input, ctx: Buffer, rows: u32) !void {
        var kv: [5][2]Buffer = undefined;
        for (&self.layers, &kv) |*l, *dst| {
            dst[0] = try self.projectContext(ws, ctx, l.k, rows, inputs[0].amount <= 16);
            dst[1] = try self.projectContext(ws, ctx, l.v, rows, inputs[0].amount <= 16);
        }
        ws.barrier();
        var at: u32 = 0;
        for (inputs) |input| {
            for (&self.layers, &kv, input.stream.kv) |*l, pair, cache| {
                try gpu.dispatchRow(ws, self.p.keys, at, &.{ pair[0], pair[1], l.k_norm, cache, input.now, try ws.u32buf(0) }, &.{ 256 * 2, 256 * 2, 0, 0, 0, 0 }, input.amount * 2 * 32, 32);
            }
            at += input.amount;
        }
    }

    fn block(self: *const Draft, ws: *Workspace, l: *const Layer, inputs: []const Input, index: usize, h: Buffer, hidden: Buffer, next_norm: ?Buffer) !void {
        const n: u32 = @intCast(inputs.len);
        const rows = 8 * n;
        const a = try self.pre(ws, hidden, l.attn, n);
        const k = try self.tiles(ws, a.x, l.k, rows);
        const v = try self.tiles(ws, a.x, l.v, rows);
        const queries = try self.tiles(ws, a.x, l.q, rows);
        ws.barrier();
        for (inputs, 0..) |input, i| {
            const stride = 8 * 256 * 2;
            try gpu.dispatchRow(ws, self.p.keys, i, &.{ k, v, l.k_norm, input.stream.kv[index], input.now, try ws.u32buf(1) }, &.{ stride, stride, 0, 0, 0, 0 }, 8 * 2 * 32, 32);
            try gpu.dispatchRow(ws, self.p.query, i, &.{ queries, l.q_norm, input.now }, &.{ hidden_bytes, 0, 0 }, 128 * 32, 32);
        }
        ws.barrier();
        const parts = try ws.u32buf(attention_parts);
        const partial_bytes = 128 * attention_parts * 128 * 4;
        const stat_bytes = 128 * attention_parts * 8;
        const partial = try ws.scratch(n * partial_bytes);
        const stats = try ws.scratch(n * stat_bytes);
        for (inputs, 0..) |input, i| {
            const origin = try ws.u32buf(input.stream.origin);
            try gpu.dispatchRow(ws, self.p.attn, i, &.{ queries, input.stream.kv[index], partial, stats, input.now, parts, origin }, &.{ hidden_bytes, 0, partial_bytes, stat_bytes, 0, 0, 0 }, 128 * attention_parts * 32, 32);
        }
        ws.barrier();
        const attn = try ws.scratch(n * hidden_bytes);
        try launch(ws, self.p.merge, &.{ partial, stats, attn, parts }, n * 128 * 32, 32);
        ws.barrier();
        const value = try self.tiles(ws, attn, l.o, rows);
        ws.barrier();
        try self.post(ws, n, value, l.attn.base, a.dynamic, h, l.mlp.norm, hidden, false);
        const z = try self.pre(ws, hidden, l.mlp, n);
        const gate = try self.tiles(ws, z.x, l.gate, rows);
        const up = try self.tiles(ws, z.x, l.up, rows);
        const intermediate = try ws.scratch(rows * 6144 * 2);
        ws.barrier();
        try launch(ws, self.p.silu, &.{ gate, up, intermediate }, rows * 6144, 128);
        ws.barrier();
        const down = try self.tiles(ws, intermediate, l.down, rows);
        ws.barrier();
        try self.post(ws, n, down, l.mlp.base, z.dynamic, h, next_norm orelse self.final_norm, hidden, next_norm == null);
    }

    fn encode(self: *const Draft, ws: *Workspace, stream: *const Context, now: Buffer, amount: u32) !void {
        return self.encodeSet(ws, &.{.{ .stream = stream, .now = now, .amount = amount }});
    }

    // Clients must share a vocabulary width and context projection mode.
    const blocks = 8;

    fn groupLength(requests: []const Request) usize {
        const first = requests[0];
        var rows = first.amount();
        const quantized = rows <= 16;
        // A single long prompt reads its own taps. Bound the extra
        // gathering buffer for a group to 1,024 rows (20 MiB).
        for (requests[1..], 1..) |next, i| {
            if (i == blocks or next.context.columns != first.context.columns or
                (next.amount() <= 16) != quantized or rows +| next.amount() > 1024) return i;
            rows += next.amount();
        }
        return requests.len;
    }

    fn encodeSet(self: *const Draft, ws: *Workspace, inputs: []const Input) !void {
        const n: u32 = @intCast(inputs.len);
        const columns = inputs[0].stream.columns;
        const e = self.target.resident.?.buffers;
        const h = try ws.scratch(n * hidden_bytes);
        const hidden = try ws.scratch(n * hidden_bytes);
        const ctx_mark = ws.scratchMark();
        var amount: u32 = 0;
        for (inputs) |input| amount += input.amount;
        const taps = if (n == 1) inputs[0].stream.taps else try ws.scratch(amount * features * 2);
        var at: u32 = 0;
        for (inputs, 0..) |input, i| {
            try gpu.dispatchRow(ws, self.p.embed, i, &.{ e[0], e[1], e[2], h, input.now }, &.{ 0, 0, 0, hidden_bytes, 0 }, 8 * 1024, 128);
            if (n > 1) try gpu.dispatchRow(ws, self.p.gather, at, &.{ input.stream.taps, taps }, &.{ 0, features * 2 }, input.amount * features / 8, 128);
            at += input.amount;
        }
        if (n > 1) ws.barrier();
        const raw = try self.projectContext(ws, taps, self.fc, amount, inputs[0].amount <= 16);
        ws.barrier();
        const ctx = try self.norm(ws, raw, self.context_norm, amount);
        try launch(ws, self.p.norm, &.{ h, self.layers[0].attn.norm, hidden }, n * 8 * 512, 512);
        ws.barrier();
        try self.extend(ws, inputs, ctx, amount);
        // Keep the large attention and vocabulary buffers at fixed slots
        // as the group shrinks or grows. Only h and hidden stay live.
        if (ws.grow_intermediates) {
            ws.barrier();
            ws.resetReusableScratchTo(ctx_mark);
        }
        const mark = ws.scratchMark();
        for (&self.layers, 0..) |*l, i| {
            const next_norm = if (i + 1 < self.layers.len) self.layers[i + 1].attn.norm else null;
            try self.block(ws, l, inputs, i, h, hidden, next_norm);
            ws.resetReusableScratchTo(mark);
        }
        // The final fused normalization drops the anchor in each block.
        const rows = n * steps;
        const proj = try self.tiles(ws, hidden, self.projection, rows);
        var head = self.target.weights.lm_head;
        head.out_dim = columns;
        var scores = try ws.scratch(rows * columns * 2);
        try linear.encodeRows(ws, self.target.pipelines.linear, head, hidden, rows, scores);
        ws.barrier();
        var size = columns;
        while (size > 16) {
            const groups = (size + 255) / 256;
            const dest = try ws.scratch(rows * groups * 16 * 8);
            try gpu.dispatchRows(ws, if (size == columns) self.p.first else self.p.other, &.{ scores, dest, try ws.u32buf(size) }, groups * 32, 32, rows);
            ws.barrier();
            size = groups * 16;
            scores = dest;
        }
        for (inputs, 0..) |input, i| try gpu.dispatchRow(ws, self.p.select, i, &.{ scores, proj, self.pred, self.succ, input.stream.result, input.now }, &.{ steps * 16 * 8, steps * 256 * 2, 0, 0, 0, 0 }, 512, 512);
    }

    /// Non-owning view of the single-stream buffers.
    pub fn context(self: *const Draft) Context {
        var kv: [5]Buffer = undefined;
        for (&self.layers, &kv) |l, *buf| buf.* = l.kv;
        return .{ .kv = kv, .taps = self.taps, .result = self.result, .position = self.position, .origin = self.origin, .columns = self.columns };
    }

    /// Submit independent proposals together, reusing the workspace
    /// between groups. Only per-stream outputs and KV persist.
    pub fn proposeBatch(self: *const Draft, device: *metal.Device, queue: *metal.Queue, requests: []const Request) !void {
        if (requests.len == 0) return;
        var ws = try Workspace.beginConcurrentWithScratchPool(device, queue, self.pool);
        ws.reuse_scalars = true;
        ws.grow_intermediates = true;
        {
            errdefer ws.abort();
            var at: usize = 0;
            while (at < requests.len) {
                const count = groupLength(requests[at..]);
                if (at != 0) {
                    ws.barrier();
                    ws.resetReusableScratchTo(0);
                }
                var inputs: [blocks]Input = undefined;
                var advance = false;
                for (requests[at..][0..count], 0..) |r, i| {
                    inputs[i] = .{ .stream = r.context, .now = try r.position(self, &ws), .amount = r.amount() };
                    advance = advance or r.seed == .verified;
                }
                if (advance) ws.barrier();
                try self.encodeSet(&ws, inputs[0..count]);
                at += count;
            }
        }
        try ws.commitAndWait();
    }

    /// The first call reads the prompt. Subsequent calls append exactly
    /// the features of the anchor and accepted proposals of the prior round.
    pub fn propose(self: *const Draft, device: *metal.Device, queue: *metal.Queue, token: u32, pos: u32, amount: u32) !Block {
        const stream = self.context();
        try stream.check(token, pos, amount);
        var ws = try Workspace.beginConcurrentWithScratchPool(device, queue, self.pool);
        ws.reuse_scalars = true;
        {
            errdefer ws.abort();
            try self.encode(&ws, &stream, try ws.valueBuf([3]u32, .{ token, pos, pos - amount }), amount);
        }
        var cmd = ws.commitPooled();
        const interval = try cmd.waitTimed();
        return self.output(interval);
    }
    fn output(self: *const Draft, interval: ?metal.PendingCommandBuffer.Interval) !Block {
        return self.context().read(if (interval) |i| i.duration_ns else 0);
    }
};

/// One in-flight proposal. This command follows the target on the same
/// tracked Metal queue and uses a disjoint scratch pool. The CPU can stream
/// this round's results while the GPU works on the next block.
pub const Lookahead = struct {
    draft: *const Draft,
    pending: ?metal.PendingCommandBuffer = null,

    /// The verifier still owns the target draw. Encode against a private
    /// parameter buffer during its last layers, then fill it before commit.
    /// As in the greedy path, only the accepted rows of this tile enter KV.
    pub const Prepared = struct {
        ws: Workspace,
        params: Buffer,

        pub fn abort(self: *Prepared) void {
            self.ws.abort();
        }

        pub fn submit(self: *Prepared, next: *Lookahead, anchor: u32, pos: u32, consumed: u32) void {
            std.debug.assert(next.pending == null and consumed > 0 and consumed <= 8);
            self.params.slice([3]u32)[0] = .{ anchor, pos, pos - consumed };
            next.pending = self.ws.commitPooled();
        }
    };

    pub fn prepare(self: *Lookahead, device: *metal.Device, queue: *metal.Queue) !Prepared {
        std.debug.assert(self.pending == null);
        var ws = try Workspace.beginConcurrentWithScratchPool(device, queue, self.draft.pool);
        errdefer ws.abort();
        ws.reuse_scalars = true;
        const now = try ws.valueBuf([3]u32, @splat(0));
        try self.draft.encode(&ws, &self.draft.context(), now, 8);
        return .{ .ws = ws, .params = now };
    }

    pub fn submit(self: *Lookahead, device: *metal.Device, queue: *metal.Queue, next: Buffer, pos: u32, proposals: []const u32) !void {
        std.debug.assert(self.pending == null and proposals.len < 8);
        var ws = try Workspace.beginConcurrentWithScratchPool(device, queue, self.draft.pool);
        ws.reuse_scalars = true;
        {
            errdefer ws.abort();
            const request: Request = .{ .context = &self.draft.context(), .pos = pos, .seed = .{ .verified = .{ .next = next, .row = 0, .proposals = proposals } } };
            const now = try request.position(self.draft, &ws);
            ws.barrier();
            try self.draft.encode(&ws, &self.draft.context(), now, 8);
        }
        self.pending = ws.commitPooled();
    }
    pub fn receive(self: *Lookahead) !Block {
        defer self.pending = null;
        return self.draft.output(try self.pending.?.waitTimed());
    }
    pub fn drain(self: *Lookahead) void {
        if (self.pending) |*cmd| cmd.wait() catch {};
        self.pending = null;
    }
};

test "draft tiles preserve projection mode, vocabulary and workspace bounds" {
    var short: Context = undefined;
    short.columns = short_vocab;
    var full: Context = undefined;
    full.columns = inv.vocab;
    var jobs = [_]Request{.{ .context = &short, .pos = 2048, .seed = .{ .current = .{ .token = 7, .amount = 16 } } }} ** 9;
    try std.testing.expectEqual(8, Draft.groupLength(&jobs));
    jobs[1].seed.current.amount = 17;
    try std.testing.expectEqual(1, Draft.groupLength(&jobs));
    jobs[2].seed.current.amount = 1007;
    try std.testing.expectEqual(2, Draft.groupLength(jobs[1..]));
    jobs[2].seed.current.amount += 1;
    try std.testing.expectEqual(1, Draft.groupLength(jobs[1..]));
    jobs[2].seed.current.amount = window;
    try std.testing.expectEqual(1, Draft.groupLength(jobs[2..]));
    jobs[6].context = &full;
    try std.testing.expectEqual(3, Draft.groupLength(jobs[3..]));
}

test "packed draft filters reset at every anchor and compact only final rows" {
    const inputs = @import("test_inputs.zig");
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    if (!gpu.Family.of(&device).m5Ultra()) return error.SkipZigTest;
    var queue = try device.createQueue();
    defer queue.destroy();
    var lib = try device.loadDefaultLibrary();
    defer lib.destroy();
    var pre = try device.createPipeline(lib, "df_pre");
    defer pre.destroy();
    var post = try device.createPipeline(lib, "df_post");
    defer post.destroy();
    var buffers: inputs.Buffers = .{ .device = &device };
    defer buffers.deinit();
    var rng: inputs.Stream = .{ .s = 137 };
    const n = 3;
    const stride = Draft.hidden_bytes;
    const filter = 8 * 512 * 2;
    const x = try buffers.bf16(&rng, n * stride / 2, 121, 6, null);
    const dyn = try buffers.bf16(&rng, n * filter / 2, 120, 7, null);
    const base = try buffers.bf16(&rng, 8192, 122, 5, null);
    const w = try buffers.bf16(&rng, 2048, 125, 3, null);
    const ref = try buffers.alloc(n * stride);
    const result = try buffers.alloc(n * stride);
    const a = try buffers.alloc(n * stride);
    const b = try buffers.alloc(n * stride);
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    for ([_]u32{ 0, 512 }) |skip| {
        const out_bytes = stride - skip * 8;
        @memset(ref.slice(u16), 0x7fc0);
        @memset(result.slice(u16), 0x7fc0);
        var ws = try Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        {
            errdefer ws.abort();
            for (0..n) |i| try gpu.dispatchRow(&ws, pre, i, &.{ x, base, dyn, a }, &.{ stride, 0, filter, stride }, 4096, 128);
            try Draft.launch(&ws, pre, &.{ x, base, dyn, b }, n * 4096, 128);
            ws.barrier();
            const offset = try ws.u32buf(skip);
            for (0..n) |i| try gpu.dispatchRow(&ws, post, i, &.{ x, base, dyn, a, w, ref, offset }, &.{ stride, 0, filter, stride, 0, out_bytes, 0 }, 4096, 512);
            try Draft.launch(&ws, post, &.{ x, base, dyn, b, w, result, offset }, n * 4096, 512);
        }
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u16, a.slice(u16), b.slice(u16));
        try std.testing.expectEqualSlices(u16, ref.slice(u16), result.slice(u16));
        try std.testing.expect(std.mem.allEqual(u16, result.slice(u16)[n * out_bytes / 2 ..], 0x7fc0));
    }
}
