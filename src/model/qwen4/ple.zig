//! Qwen4 PLE (mlx-lm qwen4_exp PLELayer and NGramEmbedding; kernels in
//! qwen4_ple.metal), for one token or as one mlx-lm call over several. The token and the two before
//! it hash to one row of each of 16 n-gram tables: heads 0-7 by the bigram,
//! 8-15 by the trigram. The optional resident tables serve both prefill and
//! decode. The CPU fallback gathers the same rows from the mapped checkpoint
//! into the same packed layout.

const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const safetensors = @import("../safetensors.zig");
const weights = @import("weights.zig");
const linear = @import("linear.zig");
const inv = @import("inventory.zig");
const gpu = @import("gpu.zig");
const inputs = @import("test_inputs.zig");

const hidden = inv.hidden;
const width = inv.hc_dim;
const heads = inv.ngram_heads;
const eps: f32 = 1e-6;
/// config `eos_token_id[0]`: history before the first token, and what
/// tokens older than an EOS read as.
pub const eos: u32 = 248044;
/// The conv keeps the last 9 normed inputs (3 taps back, dilation 3).
pub const conv_state_bytes = 9 * width * 2;
/// A q4 row of 128: 16 words, 2 BF16 scales, 2 BF16 biases.
const row_bytes = 72;
pub const Staged = [heads * row_bytes]u8;

/// One n-gram table, [rows, 128] q4 group 64.
pub const Table = struct { weight: []const u8, scales: []const u8, biases: []const u8 };

/// Per-sequence PLE state.
pub const State = struct {
    conv: metal.Buffer, // BF16 [9, 8192], zeros at the start
    history: [2]u32 = .{ eos, eos }, // the two tokens before the next one
};

const gamma: u64 = 0x9E3779B97F4A7C15;

fn splitmix(v: u64) u64 {
    var z = v +% gamma;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// _ngram_multipliers(vocab_size, 3, seed 1234 + 10007 * 0): odd, small
/// enough that token * multiplier fits in int64.
pub const multipliers = blk: {
    const half: u64 = ((1 << 63) - 1) / inv.vocab / 2;
    var m: [3]u64 = undefined;
    for (&m, 0..) |*x, i| x.* = 2 * (splitmix(1234 +% gamma *% (i + 1)) % half) + 1;
    break :blk m;
};

/// The table rows token `id` reads, after the state's history; advances it.
/// A caller that aborts the step must restore the history or drop the
/// sequence.
pub fn nextRows(state: *State, id: u32) [heads]u64 {
    // Tokens older than an EOS read as EOS.
    const t1 = state.history[1];
    const t2 = if (t1 == eos) eos else state.history[0];
    state.history = .{ t1, id };
    var mixed = @as(u64, id) * multipliers[0];
    var rows: [heads]u64 = undefined;
    for ([_]u32{ t1, t2 }, 0..) |t, s| {
        mixed ^= @as(u64, t) * multipliers[s + 1];
        for (0..heads / 2) |j| {
            const h = s * heads / 2 + j;
            rows[h] = mixed % inv.ngram_table_rows[h];
        }
    }
    return rows;
}

pub fn gather(from: *const [heads]Table, rows: [heads]u64) !Staged {
    var staged: Staged = undefined;
    for (from, rows, 0..) |t, r, h| {
        const out = staged[h * row_bytes ..][0..row_bytes];
        if ((r + 1) * 64 > t.weight.len or (r + 1) * 4 > t.scales.len or (r + 1) * 4 > t.biases.len) return error.InvalidTable;
        @memcpy(out[0..64], t.weight[r * 64 ..][0..64]);
        @memcpy(out[64..68], t.scales[r * 4 ..][0..4]);
        @memcpy(out[68..72], t.biases[r * 4 ..][0..4]);
    }
    return staged;
}

/// The checkpoint's tables, served from the mapping. Call after
/// inventory.validate.
pub fn tables(repo: *const safetensors.Repository) ![heads]Table {
    var out: [heads]Table = undefined;
    var name: [128]u8 = undefined;
    for (&out, 0..) |*t, h| {
        const p = "model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}.";
        const rows = inv.ngram_table_rows[h];
        t.* = .{
            .weight = try repo.mappedBytes(repo.get(try std.fmt.bufPrint(&name, p ++ "weight", .{ inv.ple_layer, h })) orelse return error.MissingTensor),
            .scales = try repo.mappedBytes(repo.get(try std.fmt.bufPrint(&name, p ++ "scales", .{ inv.ple_layer, h })) orelse return error.MissingTensor),
            .biases = try repo.mappedBytes(repo.get(try std.fmt.bufPrint(&name, p ++ "biases", .{ inv.ple_layer, h })) orelse return error.MissingTensor),
        };
        if (t.weight.len != rows * 64 or t.scales.len != rows * 4 or t.biases.len != rows * 4) return error.InvalidTable;
    }
    return out;
}

pub const Pipelines = struct {
    embed: metal.Pipeline,
    norm: metal.Pipeline,
    gate: metal.Pipeline,
    conv: metal.Pipeline,
    conv_next: metal.Pipeline,
    linear: linear.Pipelines,

    pub fn init(device: *metal.Device, library: metal.Library) !Pipelines {
        var embed = try device.createPipeline(library, "qwen4_ple_embed_bf16");
        errdefer embed.destroy();
        var norm = try device.createPipelineWithBoolConstants(library, "qwen4_hc_norm_bf16", &.{.{ .index = 4, .value = false }});
        errdefer norm.destroy();
        var gate = try device.createPipeline(library, "qwen4_ple_gate_bf16");
        errdefer gate.destroy();
        var conv = try device.createPipelineWithBoolConstants(library, "qwen4_ple_conv_bf16", &.{.{ .index = 5, .value = false }});
        errdefer conv.destroy();
        var conv_next = try device.createPipelineWithBoolConstants(library, "qwen4_ple_conv_bf16", &.{.{ .index = 5, .value = true }});
        errdefer conv_next.destroy();
        return .{ .embed = embed, .norm = norm, .gate = gate, .conv = conv, .conv_next = conv_next, .linear = try linear.Pipelines.init(device, library) };
    }

    pub fn deinit(self: *Pipelines) void {
        self.embed.destroy();
        self.norm.destroy();
        self.gate.destroy();
        self.conv.destroy();
        self.conv_next.destroy();
        self.linear.deinit();
    }
};

/// Per-stream RMSNorm over the 4 streams of each of `rows` rows of `x`, then
/// * weight.
fn rmsNorm(ws: *metal.Workspace, p: Pipelines, x: metal.Buffer, w: metal.Buffer, out: metal.Buffer, rows: u32) !void {
    try ws.cmd.dispatch1DWithThreadgroup(p.norm, &.{ x, w, out, try ws.f32buf(eps) }, rows * 4 * 512, 512);
}

/// hyper += PLE(hyper) for the token whose table rows are `staged`; updates
/// the conv state.
pub fn encode(ws: *metal.Workspace, p: Pipelines, ple: *const weights.Ple, state: *const State, staged: *const Staged, hyper: metal.Buffer) !void {
    return encodeRows(ws, p, ple, state, try ws.valueBuf(Staged, staged.*), 1, hyper);
}

/// Refuses, as encodeRows does, `rows` rows whose routes are not ported.
pub fn checkRows(p: Pipelines, ple: *const weights.Ple, rows: u32) !void {
    try linear.checkRows(p.linear, ple.key_proj, rows);
    try linear.checkRows(p.linear, ple.value_proj, rows);
}

/// hyper[r] += PLE(hyper[r]) for `rows` tokens as one mlx-lm call; `staged`
/// holds their table rows, token after token. Updates the conv state.
pub fn encodeRows(ws: *metal.Workspace, p: Pipelines, ple: *const weights.Ple, state: *const State, staged: metal.Buffer, rows: u32, hyper: metal.Buffer) !void {
    return encodeInto(ws, p, ple, state, null, staged, rows, hyper);
}

pub fn encodeInto(ws: *metal.Workspace, p: Pipelines, ple: *const weights.Ple, state: *const State, next: ?metal.Buffer, staged: metal.Buffer, rows: u32, hyper: metal.Buffer) !void {
    return encodeBatch(ws, p, ple, &.{.{ .src = state.conv, .dst = next }}, staged, rows, hyper);
}

pub const Stream = struct { src: metal.Buffer, dst: ?metal.Buffer, accepted: u32 = 0 };

/// A prefill spans time within one stream. A batch of decode steps has
/// independent convolution states and one row per stream.
pub fn encodeBatch(ws: *metal.Workspace, p: Pipelines, ple: *const weights.Ple, streams: []const Stream, staged: metal.Buffer, rows: u32, hyper: metal.Buffer) !void {
    return encodeSegments(ws, p, ple, streams, staged, rows, hyper, &.{}, &.{});
}

pub fn encodeSegments(ws: *metal.Workspace, p: Pipelines, ple: *const weights.Ple, streams: []const Stream, staged: metal.Buffer, rows: u32, hyper: metal.Buffer, lengths: []const u32, splits: []const linear.Segment) !void {
    const batch = streams.len > 1 and lengths.len == 0;
    if (lengths.len != 0 and lengths.len != streams.len) return error.InvalidPle;
    if (streams.len == 0 or (batch and streams.len != rows)) return error.InvalidPle;
    if (ple.key_proj.out_dim != width or ple.key_proj.in_dim != hidden or ple.value_proj.out_dim != hidden or ple.value_proj.in_dim != hidden or rows == 0)
        return error.InvalidPle;
    if (hyper.length < rows * width * 2 or staged.length < rows * @sizeOf(Staged)) return error.InputBufferTooSmall;

    const emb = try ws.scratch(rows * hidden * 2);
    const key = try ws.scratch(rows * width * 2);
    const value = try ws.scratch(rows * hidden * 2);
    const nkey = try ws.scratch(rows * width * 2);
    const query = try ws.scratch(rows * width * 2);

    try ws.cmd.dispatch1D(p.embed, &.{ staged, emb, try ws.u32buf(rows * heads * 64) }, rows * heads * 64);
    try rmsNorm(ws, p, hyper, ple.norm_query, query, rows);
    ws.barrier();
    // The verifier has one history but must use decode projections for every row.
    if (batch or (rows > 1 and streams[0].dst != null)) {
        try linear.encodeBatch(ws, p.linear, ple.key_proj, emb, rows, key);
        try linear.encodeBatch(ws, p.linear, ple.value_proj, emb, rows, value);
    } else {
        try linear.encodeSegments(ws, p.linear, ple.key_proj, emb, rows, key, splits);
        try linear.encodeSegments(ws, p.linear, ple.value_proj, emb, rows, value, splits);
    }
    ws.barrier();
    try rmsNorm(ws, p, key, ple.norm_key, nkey, rows);
    ws.barrier();
    // The gate reads only the normalized key. After the gate has run,
    // the query buffer is also available through the convolution.
    const gated = key;
    try ws.cmd.dispatch1DWithThreadgroup(p.gate, &.{ nkey, query, value, gated }, rows * 4 * 512, 512);
    ws.barrier();
    const normed = query;
    try rmsNorm(ws, p, gated, ple.norm_conv, normed, rows);
    ws.barrier();
    var start: u32 = 0;
    for (streams, 0..) |stream, i| {
        if (stream.src.length < conv_state_bytes) return error.InputBufferTooSmall;
        const n = if (batch) 1 else if (lengths.len == 0) rows else lengths[i];
        const args = [_]metal.Buffer{ normed, stream.src, ple.conv_weight, gated, hyper, try ws.u32buf(n) };
        if (stream.dst) |dst| {
            if (dst.length < conv_state_bytes) return error.OutputBufferTooSmall;
            if (!batch and rows > 1) {
                // Every proposal has its own nine-row window followed by its
                // provisional rows. The old and new orders may differ.
                const out = start * width * 2 + i * conv_state_bytes;
                const prior = stream.accepted * width * 2;
                if (rows > gpu.max_batch or n == 0 or n > rows -| start or stream.src.length < conv_state_bytes + prior or dst.length < out + conv_state_bytes + n * width * 2) return error.InvalidPle;
                const offset = start * width * 2;
                // With one input the kernel writes a shifted window.
                // The only possible accepted length is one, so store
                // that window at the corresponding journal offset.
                const dest = if (n == 1) out + width * 2 else out;
                try gpu.dispatchAt(ws, p.conv_next, &(args ++ [_]metal.Buffer{dst}), &.{ offset, prior, 0, offset, offset, 0, dest }, width * 32, 128, 1);
                start += n;
            } else try gpu.dispatchRow(ws, p.conv_next, i, &(args ++ [_]metal.Buffer{dst}), &.{ width * 2, 0, 0, width * 2, width * 2, 0, 0 }, width * 32, 128);
        } else {
            std.debug.assert(!batch);
            try gpu.dispatchRow(ws, p.conv, start, &args, &.{ width * 2, 0, 0, width * 2, width * 2, 0 }, width * 32, 128);
            start += n;
        }
    }
}

test "the PLE gate sums its dot product as MLX does" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var p = try Pipelines.init(&device, library);
    defer p.deinit();

    // The draw order matches testdata/ple_gate_golden.py. In each stream,
    // element 2047 - i of the key is -key[i] and of the query query[i] for
    // the first `mirrored` i, so those products cancel exactly and the dot
    // is the rest plus the rounding the BF16 summation order leaves.
    const trials = 64;
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x47415445 };
    const key = try bufs.alloc(width * 2);
    const query = try bufs.alloc(width * 2);
    const value = try bufs.alloc(hidden * 2);
    @memset(value.slice(u16)[0..hidden], 0x3f80);
    const gated = try bufs.alloc(width * 2);
    const golden = @embedFile("testdata/ple-gate-mlx.bin");
    try std.testing.expectEqual(trials * 4 * 2, golden.len);
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    for (0..trials) |t| {
        rng.bf16(key.slice(u16)[0..width], 125, 4, null);
        rng.bf16(query.slice(u16)[0..width], 125, 4, null);
        const mirrored: usize = if (t % 2 == 0) 1024 else 896;
        for (0..4) |s| {
            const k = key.slice(u16)[s * hidden ..][0..hidden];
            const q = query.slice(u16)[s * hidden ..][0..hidden];
            for (0..mirrored) |i| {
                k[hidden - 1 - i] = k[i] ^ 0x8000;
                q[hidden - 1 - i] = q[i];
            }
        }
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try ws.cmd.dispatch1DWithThreadgroup(p.gate, &.{ key, query, value, gated }, 4 * 512, 512);
        try ws.commitAndWait();
        // value is 1, so stream s holds sigmoid(gate_s) throughout.
        for (0..4) |s| try std.testing.expectEqual(std.mem.readInt(u16, golden[(t * 4 + s) * 2 ..][0..2], .little), gated.slice(u16)[s * hidden]);
    }
}

test "PLE decode matches mlx-lm bit for bit over three tokens" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var p = try Pipelines.init(&device, library);
    defer p.deinit();

    // The draw order matches testdata/ple_golden.py.
    const steps = 3;
    const table_rows = 64; // the test tables; row r of a real table is r % 64
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x504C45 };
    const xs = try bufs.bf16(&rng, steps * width, 125, 4, null);
    var tt: TestTables = undefined;
    const ple = try drawLayer(&bufs, &rng, &tt);
    const test_tables = &tt.tables;
    var state: State = .{ .conv = try bufs.bf16(&rng, 9 * width, 125, 4, null), .history = .{ 1000, eos - 1 } };
    // The first token's conv taps 0-2 in channels 0 and 1 read 2^30, -2^30
    // and 1 in two orders, with weights 1: f32 sums keep the 1 only in some
    // orders, so MLX's (its GEMM's MMA) counts.
    for ([_][3]u16{ .{ 0x4e80, 0xce80, 0x3f80 }, .{ 0x4e80, 0x3f80, 0xce80 } }, 0..) |taps, c| {
        for (taps, 0..) |v, k| {
            state.conv.slice(u16)[3 * k * width + c] = v;
            ple.conv_weight.slice(u16)[c * 4 + k] = 0x3f80;
        }
    }
    const hyper = try bufs.alloc(width * 2);

    // Per token: its 16 table rows (u32), then the hyper state after the
    // PLE (BF16 [8192]); then the conv state (BF16 [9, 8192]).
    const golden = @embedFile("testdata/ple-mlx.bin");
    const step_bytes = heads * 4 + width * 2;
    try std.testing.expectEqual(steps * step_bytes + conv_state_bytes, golden.len);

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    // The largest token, EOS, then one whose trigram reads past the EOS.
    for ([_]u32{ inv.vocab - 1, eos, 5 }, 0..) |id, t| {
        const g = golden[t * step_bytes ..][0..step_bytes];
        var rows = nextRows(&state, id);
        for (rows, 0..) |r, h| try std.testing.expectEqual(std.mem.readInt(u32, g[h * 4 ..][0..4], .little), r);
        for (&rows) |*r| r.* %= table_rows;
        const staged = try gather(test_tables, rows);
        @memcpy(hyper.slice(u16)[0..width], xs.slice(u16)[t * width ..][0..width]);
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encode(&ws, p, &ple, &state, &staged, hyper);
        try ws.commitAndWait();
        try std.testing.expectEqualSlices(u8, g[heads * 4 ..], std.mem.sliceAsBytes(hyper.slice(u16)[0..width]));
    }
    try std.testing.expectEqualSlices(u8, golden[steps * step_bytes ..], std.mem.sliceAsBytes(state.conv.slice(u16)[0 .. 9 * width]));
}

test "PLE over several tokens matches mlx-lm bit for bit" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    // Native digests from MLX 0.32.5 on applegpu_g17d and air64_v27.
    const f = gpu.Family.of(&device);
    if (!f.m5Ultra() and (f.gen != 2 or f.class != '7')) return error.SkipZigTest;
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var p = try Pipelines.init(&device, library);
    defer p.deinit();
    var pool: metal.ScratchPool = .{};
    defer pool.deinit();

    // The draw order, tokens and digests match testdata/ple_rows_golden.py.
    const cases = if (f.m5Ultra()) [_]struct { u32, bool, *const [64]u8 }{
        .{ 2, false, "a098a864959b07ec4dea30f2fbf6f3eadfd99785c32272a28280a8929b132e87" },
        .{ 7, false, "ef8f0d0ec17d8616b7bfcacf7042d04ec4917ec57ba87bc8de6ec66cba931f50" },
        .{ 8, false, "917f40e0753890eeb885bf231421100ac23a1ff535648473156ee98355399756" },
        .{ 13, false, "6bf14602818cfc0112372753bc9324a173daa1ed178012cba91dcc6be51a08bb" },
        .{ 19, true, "129d8e03a84167b945aeef6e754e451ab23c1e6b4d3c2ba9d2d270d81854fa7e" },
        .{ 64, true, "7f86cd0abc391afdf1cebcc464717675d7fde835c2824118e36258ffa748d910" },
    } else [_]struct { u32, bool, *const [64]u8 }{
        .{ 2, false, "a098a864959b07ec4dea30f2fbf6f3eadfd99785c32272a28280a8929b132e87" },
        .{ 7, false, "751af35e9d7699d91bcba81a7eae1a5d996835dfdf9429b774c9354c11a28b8d" },
        .{ 8, false, "db4b9876d9e0a9f2b86520ad71169ffdf1b29a755b83c78d51663ab7e97232a9" },
        .{ 13, false, "4324ef49f0adabdc13b211db321c51d98750608402b90dfcb9af413893d4e538" },
        .{ 19, true, "b6646cd8310f429ad6c2481b1fabe11f52bfdae4e0b6a6e8a5d5d80dd99c4e14" },
        .{ 64, true, "1fc260c3cea8e3336270b051a4e3c79769498ee0d0e6677df1a6494a24624416" },
    };
    var bufs: inputs.Buffers = .{ .device = &device };
    defer bufs.deinit();
    var rng: inputs.Stream = .{ .s = 0x504C4552 };
    var tt: TestTables = undefined;
    const ple = try drawLayer(&bufs, &rng, &tt);
    for (cases) |c| {
        const n, const prefix, const want = c;
        var case_bufs: inputs.Buffers = .{ .device = &device };
        defer case_bufs.deinit();
        const hyper = try case_bufs.bf16(&rng, n * width, 125, 4, null);
        var state: State = .{ .conv = try case_bufs.alloc(conv_state_bytes) };
        if (prefix) {
            rng.bf16(state.conv.slice(u16)[0 .. 9 * width], 125, 4, null);
            state.history = .{ 1000, eos - 1 };
        } else @memset(state.conv.slice(u16)[0 .. 9 * width], 0);
        const staged = try case_bufs.alloc(n * @sizeOf(Staged));
        var picked: [heads][64]u32 = undefined;
        for (0..n) |t| {
            // Token 3 is EOS, so later trigrams read past it.
            const id: u32 = if (t == 3) eos else @intCast((t * 7919 + 13) % inv.vocab);
            var rows = nextRows(&state, id);
            for (rows, 0..) |r, h| picked[h][t] = @intCast(r);
            for (&rows) |*r| r.* %= 64;
            staged.slice(Staged)[t] = try gather(&tt.tables, rows);
        }
        var ws = try metal.Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        try encodeRows(&ws, p, &ple, &state, staged, n, hyper);
        try ws.commitAndWait();

        var h = std.crypto.hash.sha2.Sha256.init(.{});
        for (&picked) |*r| h.update(std.mem.sliceAsBytes(r[0..n]));
        h.update(hyper.slice(u8)[0 .. n * width * 2]);
        h.update(state.conv.slice(u8)[0..conv_state_bytes]);
        const digest = std.fmt.bytesToHex(h.finalResult(), .lower);
        std.testing.expectEqualStrings(want, &digest) catch |err| {
            std.debug.print("{d} tokens differ from mlx-lm\n", .{n});
            return err;
        };
    }
}

/// Test tables of 64 random q4 rows; row r of a real table reads as r % 64.
const TestTables = struct {
    words: [heads][64 * 16]u32,
    scales: [heads][64 * 2]u16,
    biases: [heads][64 * 2]u16,
    tables: [heads]Table,
};

/// The layer and tables ple_golden.py and ple_rows_golden.py draw.
fn drawLayer(bufs: *inputs.Buffers, rng: *inputs.Stream, tt: *TestTables) !weights.Ple {
    const ple: weights.Ple = .{
        .key_proj = try bufs.q4(rng, 1, width, hidden),
        .value_proj = try bufs.q4(rng, 1, hidden, hidden),
        .norm_key = try bufs.bf16(rng, width, 126, 2, false),
        .norm_query = try bufs.bf16(rng, width, 126, 2, false),
        .norm_conv = try bufs.bf16(rng, width, 126, 2, false),
        .conv_weight = try bufs.bf16(rng, width * 4, 123, 4, null),
    };
    for (&tt.tables, 0..) |*t, h| {
        rng.words(&tt.words[h]);
        rng.bf16(&tt.scales[h], 120, 1, false);
        rng.bf16(&tt.biases[h], 123, 1, true);
        t.* = .{ .weight = std.mem.sliceAsBytes(&tt.words[h]), .scales = std.mem.sliceAsBytes(&tt.scales[h]), .biases = std.mem.sliceAsBytes(&tt.biases[h]) };
    }
    return ple;
}
