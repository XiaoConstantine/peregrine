//! Native token-level parity and throughput check. No HTTP or prompt
//! formatting in the timed path. JSON lines on stdout preserve every run.
const std = @import("std");
const gl = @import("model/glimmer/model.zig");
const gen = @import("model/glimmer/generate.zig");
const proposal = @import("model/glimmer/draft.zig");
const terminal = @import("model/glimmer/format.zig").terminal;
const cfg = @import("model/glimmer/config.zig");
const synthetic = @import("glimmer_synthetic.zig");
const Repository = @import("model/safetensors.zig").Repository;
const Disk = @import("server/glimmer_disk.zig");
const time = @import("runtime/time.zig");
const Hash = std.crypto.hash.sha2.Sha256;
const S = []const u8;

/// Deliberately serial. Waiting at a phase boundary changes overlap and
/// adds fixed cost, so profiled rows must never be used for speed claims.
pub const GlimmerProbe = struct {
    const Phase = gl.Model.Phase;
    const W = @import("runtime/metal.zig").Workspace;
    ns: std.EnumArray(Phase, u64) = .initFill(0),
    splits: u64 = 0,

    pub fn split(self: *GlimmerProbe, ws: *W, part: Phase) !u64 {
        // Keep a valid command in the workspace on every error path.
        const tail = try ws.queue.beginConcurrentCommandBuffer();
        var pending = ws.cmd.commit();
        ws.cmd = tail;
        const elapsed = try pending.waitProfile() orelse return error.NoGpuTiming;
        self.ns.getPtr(part).* += elapsed;
        self.splits += 1;
        return elapsed;
    }

    pub fn jsonStringify(self: GlimmerProbe, json: *std.json.Stringify) !void {
        try json.beginObject();
        try json.objectField("splits");
        try json.write(self.splits);
        inline for (std.meta.fields(Phase)) |field| {
            try json.objectField(field.name);
            try json.write(self.ns.get(@enumFromInt(field.value)));
        }
        try json.endObject();
    }
};

const Case = struct {
    profile_decode: bool = false,
    compact: bool = false,
    name: S,
    prompt_ids: []const u32,
    steps: usize = 8,
    reset: bool = true,
    // With prefix_cache_dir, look for an SSD checkpoint before prefill. Off
    // replays RAM state even when the SSD holds a longer match; saves stay on.
    disk_lookup: bool = true,
    until_end: bool = false,
    draft_width: usize = 0,
    tree_rows: usize = cfg.proposals,
    forecast_rows: usize = cfg.proposals,
    reanchor: proposal.AnchorMode = .off,
    reanchor_rows: u32 = 6,
    reanchor_overlap: u32 = 1,
    copy_mode: gen.CopyMode = .standard,
    edit_records: bool = false,
    // Run a one-row oracle in isolation and a speculative batch on
    // exactly the same inputs, including each stream's own RNG seed.
    batch_width: ?usize = null,
    assistant_blocks: []const []const u32 = &.{},
    sampling: gl.sampling.Options = .{},
    greedy: ?[]const u32 = null,
    logits_sha256: ?S = null,
    // An optional reference suffix tests multi-row verification. The last
    // token of a full block can be intentionally corrupted then discarded.
    verify: usize = 1,
    reject: bool = false,
};
const Suite = struct {
    decode: cfg.Decode = .mlx,
    bits: ?u8 = null,
    capacity: usize,
    cache_tokens: usize = 0,
    prefix_cache_dir: ?S = null,
    prefix_cache_disk_gib: u32 = 32,
    sparse_kv: bool = false,
    cache_retries: bool = false,
    global_tree: bool = false,
    fused_gate: bool = false,
    compact_tiles: bool = false,
    shortlist: proposal.Shortlist = .standard,
    tile_q8: bool = false,
    cases: []const Case,
    // Indices of isolated cases to replay concurrently, with the same seeds.
    batches: []const []const usize = &.{},
    batch_policy: gen.BatchPolicy = .independent,
    batch_order: []const gen.BatchPolicy = &.{},
    prefill_mode: PrefillMode = .separate,
    prefill_order: []const PrefillMode = &.{},
};

// Reject unsupported combinations before allocating weights or running
// the isolated cases. Batch rows must be reproducible at a fixed length.
fn checkedStreams(suite: Suite) !usize {
    if (suite.cases.len == 0) return error.MissingTestCases;
    for (suite.cases) |case| {
        if (case.profile_decode and (suite.batches.len > 0 or case.steps == 0 or case.verify != 1))
            return error.RequiresIsolatedDecode;
    }
    var width: usize = 1;
    for (suite.batches) |group| {
        if (group.len < 2 or group.len > cfg.max_streams) return error.InvalidTestCase;
        for (group) |index| {
            if (index >= suite.cases.len) return error.InvalidTestCase;
            const case = suite.cases[index];
            if (case.until_end) return error.BatchRequiresFixedSteps;
            if (case.verify != 1 or (case.sampling.stochastic() and case.sampling.seed == null)) return error.InvalidTestCase;
        }
        width = @max(width, group.len);
    }
    return width;
}

test "diagnostic splits require isolated decode and batches use fixed steps" {
    const t = std.testing;
    var rows = [_]Case{.{ .name = "split", .prompt_ids = &.{42}, .profile_decode = true }};
    var suite = Suite{ .capacity = cfg.chunk, .cases = &rows };
    try t.expectEqual(1, try checkedStreams(suite));
    rows[0].steps = 0;
    try t.expectError(error.RequiresIsolatedDecode, checkedStreams(suite));
    rows[0].steps = 2;
    suite.batches = &.{&.{ 0, 0 }};
    try t.expectError(error.RequiresIsolatedDecode, checkedStreams(suite));
    rows[0].profile_decode = false;
    rows[0].until_end = true;
    try t.expectError(error.BatchRequiresFixedSteps, checkedStreams(suite));
    rows[0].until_end = false;
    try t.expectEqual(2, try checkedStreams(suite));
    suite.batches = &.{&.{ 0, 1 }};
    try t.expectError(error.InvalidTestCase, checkedStreams(suite));
}

fn perSecond(tokens: usize, ns: u64) f64 {
    if (ns == 0) return 0;
    return @as(f64, @floatFromInt(tokens)) * 1e9 / @as(f64, @floatFromInt(ns));
}

const Reference = struct {
    logits: [32]u8,
    ids: [32]u8,
    next: u32,

    fn init(h: *Hash, ids: []const u32, next: u32) Reference {
        var r = Reference{ .ids = undefined, .logits = h.finalResult(), .next = next };
        Hash.hash(std.mem.sliceAsBytes(ids), &r.ids, .{});
        return r;
    }
};

// A target-only digest cannot detect a broken draft. Probe the first
// proposal block without the tree scheduler, starting from fresh KV on
// each width. The target context is read-only and no sample is drawn.
fn checkAssistant(model: *gl.Model, state: *gl.State, draft: *gen.Draft, anchor: u32, blocks: []const []const u32) !bool {
    defer draft.context = .{};
    var ok = true;
    for (blocks) |expected| {
        if (expected.len < 2 or expected.len > cfg.proposals) return error.InvalidTestCase;
        draft.context = .{};
        var ws = try model.begin();
        _ = draft.encode(model, state, &ws, state.pos, anchor, expected.len, false) catch |err| {
            ws.abort();
            return err;
        };
        try model.wait(&ws);
        const got = draft.ids.slice(u32)[0..expected.len];
        if (!std.mem.eql(u32, got, expected)) {
            std.debug.print("assistant mismatch at {d} tokens, width {d}: expected {any}, got {any}\n", .{ state.pos.length, expected.len, expected, got });
            ok = false;
        }
    }
    return ok;
}

fn checkCase(a: std.mem.Allocator, io: std.Io, model: *gl.Model, state: *gl.State, draft: ?*gen.Draft, disk: ?*Disk, distinct: ?usize, case: Case, numbers: ?*const gen.edits.Numbers, record: *Reference, w: *std.Io.Writer) !bool {
    if (case.prompt_ids.len == 0 or case.steps > state.capacity -| case.prompt_ids.len or
        case.verify == 0 or case.verify > cfg.proposals or
        (case.verify > 1 and case.greedy == null) or
        (case.until_end and case.greedy != null) or
        (case.greedy != null and case.greedy.?.len != case.steps)) return error.InvalidTestCase;
    if (case.reset) state.invalidate();
    const before_prompt = time.monotonicNowNs();
    var stats: Disk.Stats = .{};
    if (disk) |d| if (case.disk_lookup) try d.restore(state, case.prompt_ids, &.{}, &stats);
    var pre = try model.prefill(state, case.prompt_ids);
    if (disk) |d| {
        d.save(state, &stats);
        pre.elapsed_ns += stats.restore_ns + stats.write_ns;
    }
    var sampling = if (case.sampling.enabled()) try gl.sampling.Sampler.init(a, io, case.sampling, cfg.vocab, case.prompt_ids) else null;
    defer if (sampling) |*sampler| sampler.deinit(a);
    var seq = gen.Generation{ .model = model, .state = state, .draft = draft, .lookup = .{ .prompt = case.prompt_ids, .mode = case.copy_mode }, .sampler = if (sampling) |*sampler| sampler else null, .width = case.draft_width, .tree_rows = case.tree_rows, .forecast_rows = case.forecast_rows };
    const prepare = if (case.reanchor != .off) time.monotonicNowNs() else 0;
    var shift = if (case.reanchor != .off) try proposal.Reanchor.init(model, draft.?, case.reanchor, case.reanchor_rows, case.reanchor_overlap, case.prompt_ids) else null;
    defer if (shift) |*sh| sh.deinit();
    const prepare_ns = if (shift != null) time.monotonicNowNs() - prepare else 0;
    if (shift) |*sh| seq.reanchor = sh;
    const first = try seq.next(case.steps + 1, null);
    const ttft_ns = time.monotonicNowNs() - before_prompt;
    const ok_draft = case.assistant_blocks.len == 0 or try checkAssistant(model, state, draft orelse return error.MissingAssistant, first, case.assistant_blocks);
    var hash = Hash.init(.{});
    hash.update(std.mem.sliceAsBytes(state.row(0)));
    const storage = try a.alloc(u32, case.steps);
    defer a.free(storage);
    var ids = storage;
    var cursor: gen.edits.Cursor = .{};
    var edit_rounds: usize = 0;
    var edit_offered: usize = 0;
    var edit_hits: usize = 0;
    var editing = false;
    var next = first;
    var at: usize = 0;
    var calls: usize = 0;
    var rejected: usize = 0;
    var hash_ns: u64 = 0;
    var probe: GlimmerProbe = .{};
    if (case.profile_decode) model.probe = &probe;
    defer model.probe = null;
    const gpu = model.gpu_ns;
    const start = time.monotonicNowNs();
    if (case.verify == 1) {
        for (storage, 0..) |*id, i| {
            // The first prediction belongs to prefill. At a natural
            // stop the final prediction ("next") is the end token.
            // Keep its logits in the hash without asking for another.
            if (case.until_end and terminal(next)) {
                ids = storage[0..i];
                break;
            }
            id.* = next;
            if (case.edit_records and seq.active == null) {
                editing = false;
                if (seq.editStep(case.steps - i, storage[0 .. i + 1], numbers.?, &cursor)) |job| {
                    try gen.batch(&.{job});
                    edit_rounds += 1;
                    edit_offered += job.wanted - 1;
                    editing = true;
                }
            }
            const accepted = seq.stats.accepted;
            next = try seq.next(case.steps - i, null);
            if (editing) edit_hits += seq.stats.accepted - accepted;
            const t = time.monotonicNowNs();
            hash.update(std.mem.sliceAsBytes(state.row(seq.last_row)));
            hash_ns += time.monotonicNowNs() - t;
        }
        calls = seq.stats.steps;
        rejected = seq.stats.drafted - seq.stats.accepted;
    } else while (at < case.steps) {
        const rows = @min(case.steps - at, model.verifyWidth(state.pos.length, case.verify));
        var input: [cfg.proposals]u32 = undefined;
        input[0] = next;
        if (rows > 1) @memcpy(input[1..rows], case.greedy.?[at + 1 ..][0 .. rows - 1]);
        if (rows > 1 and case.reject) input[rows - 1] = (input[rows - 1] + 1) % cfg.vocab;
        const pos = try model.verify(state, input[0..rows]);
        calls += 1;
        const t = time.monotonicNowNs();
        var accepted: usize = 0;
        for (input[0..rows], 0..) |id, i| {
            if (next != id) break;
            ids[at] = next;
            at += 1;
            accepted += 1;
            hash.update(std.mem.sliceAsBytes(state.row(i)));
            next = state.greedy(i);
        }
        hash_ns += time.monotonicNowNs() - t;
        rejected += rows - accepted;
        state.pos = pos.advanced(accepted, .verify);
    }
    const elapsed = time.monotonicNowNs() - start - hash_ns;
    record.* = Reference.init(&hash, ids, next);
    const digest = std.fmt.bytesToHex(record.logits, .lower);
    // Let an external scorer verify the exact prompt without putting the
    // expected answer or the reference logits in the timed process.
    var prompt_hash: [32]u8 = undefined;
    Hash.hash(std.mem.sliceAsBytes(case.prompt_ids), &prompt_hash, .{});
    const prompt_digest = std.fmt.bytesToHex(prompt_hash, .lower);
    const ok_ids = if (case.greedy) |expected| std.mem.eql(u32, ids, expected) else true;
    const ok_logits = if (case.logits_sha256) |expected| std.mem.eql(u8, &digest, expected) else true;
    try std.json.Stringify.value(.{
        .name = case.name,
        .decode_phases_ns = model.probe,
        .synthetic_layers = distinct,
        .decode = @tagName(model.kernels.decode),
        .bits = @intFromEnum(model.bits),
        .tile_q8 = model.weights.tile_q8,
        .global_tree = model.kernels.global_tree != null,
        .fused_gate = model.kernels.fused_gate != null,
        .compact_tiles = model.kernels.compact != null,
        .shortlist = if (draft) |d| @tagName(d.shortlist()) else "standard",
        .prompt = case.prompt_ids.len,
        .prompt_sha256 = @as(S, &prompt_digest),
        .sampled = case.sampling.enabled(),
        .verify = case.verify,
        .steps = ids.len,
        .reused = pre.reused,
        .disk_lookup = disk != null and case.disk_lookup,
        .disk_prefix_tokens = stats.restored,
        .disk_read_bytes = stats.read,
        .disk_write_bytes = stats.written,
        .disk_restore_ms = time.msFromNs(stats.restore_ns),
        .disk_write_ms = time.msFromNs(stats.write_ns),
        .cache_retries = model.cache_retries,
        .saved = pre.saved,
        .ttft_ms = time.msFromNs(ttft_ns),
        .prefill_ms = time.msFromNs(pre.elapsed_ns),
        .prefill_gpu_ms = time.msFromNs(pre.gpu_ns),
        .prefill_tps = perSecond(case.prompt_ids.len - pre.reused, pre.elapsed_ns),
        .decode_ms = time.msFromNs(elapsed),
        .decode_gpu_ms = time.msFromNs(model.gpu_ns - gpu),
        .decode_tps = perSecond(ids.len, elapsed),
        .peak_bytes = model.device.memory.peak,
        .calls = calls,
        .draft_width = if (draft == null) 1 else case.draft_width,
        .tree_rows = case.tree_rows,
        .forecast_rows = case.forecast_rows,
        .reanchor = @tagName(case.reanchor),
        .reanchor_setup_ns = prepare_ns,
        .reanchor_cap = case.reanchor_rows,
        .reanchor_overlap = case.reanchor_overlap,
        .reanchor_attempts = if (shift) |sh| sh.attempts else 0,
        .reanchor_attachments = if (shift) |sh| sh.attachments else 0,
        .reanchor_rows = if (shift) |sh| sh.rows else 0,
        .reanchor_hits = if (shift) |sh| sh.hits else 0,
        .reanchor_collisions = if (shift) |sh| sh.collisions else 0,
        .reanchor_extended = if (shift) |sh| sh.extended else 0,
        .alternate_rows = seq.stats.alternate_rows,
        .alternate_continuations = seq.stats.alternate_continuations,
        .drafted = seq.stats.drafted,
        .accepted = seq.stats.accepted,
        .assistant_blocks = case.assistant_blocks.len,
        .assistant_ok = if (case.assistant_blocks.len > 0) @as(?bool, ok_draft) else null,
        .draft_rounds = seq.stats.rounds,
        .copy_mode = @tagName(case.copy_mode),
        .edit_records = case.edit_records,
        .edit_rounds = edit_rounds,
        .edit_offered = edit_offered,
        .edit_hits = edit_hits,
        .copy_rounds = seq.stats.copy_rounds,
        .long_copy_rounds = seq.stats.long_copy_rounds,
        .copy_rows = seq.stats.copy_rows,
        .copied = seq.stats.copied,
        .rejected = rejected,
        .next = next,
        .ids = if (case.compact) @as(?[]const u32, null) else ids,
        .seed = case.sampling.seed,
        .logits_sha256 = @as(S, &digest),
        .ids_ok = if (case.greedy != null) @as(?bool, ok_ids) else null,
        .logits_ok = if (case.logits_sha256 != null) @as(?bool, ok_logits) else null,
    }, .{}, w);
    try w.writeByte('\n');
    try w.flush();
    return ok_draft and ok_ids and ok_logits;
}

const PrefillMode = enum { separate, interleaved, shared, layered, background };
const GroupPrefill = struct {
    prompt: usize = 0,
    reused: usize = 0,
    shared: usize = 0,
    gpu_ns: u64 = 0,
    elapsed_ns: u64 = 0,
    by_stream: [cfg.max_streams]usize = @splat(0),
    yields: usize = 0,
};

/// Start every slot cold. Interleave the same chunk tickets as the HTTP
/// scheduler, or give each slot its whole prefill before the next.
fn prefillGroup(model: *gl.Model, streams: []gen.Stream, suite: Suite, indices: []const usize) !GroupPrefill {
    const layered = suite.prefill_mode == .layered or suite.prefill_mode == .background;
    if (layered and !suite.tile_q8) return error.InvalidTestCase;
    var result: GroupPrefill = .{};
    var peers: [cfg.max_streams]*const gl.State = undefined;
    for (streams, indices, 0..) |*stream, index, i| {
        const case = suite.cases[index];
        stream.state.invalidate();
        peers[i] = &stream.state;
        result.prompt += case.prompt_ids.len;
    }
    const available = if (suite.prefill_mode == .shared) peers[0..streams.len] else &.{};
    var first = true;
    var done: [cfg.max_streams]bool = @splat(false);
    var states: [cfg.max_streams]gl.Prefill = @splat(.{ .background = suite.prefill_mode == .background });
    var pending = streams.len;
    const start = time.monotonicNowNs();
    while (pending != 0) {
        for (streams, indices, 0..) |*stream, index, i| {
            if (done[i]) continue;
            const ids = suite.cases[index].prompt_ids;
            const p = &states[i];
            if (suite.prefill_mode == .separate) {
                p.* = try model.prefill(&stream.state, ids);
            } else if (!try model.prefillTurn(&stream.state, ids, first, p, available, layered)) continue;
            result.yields += p.yields;
            if (p.shared > p.reused or p.reused > ids.len) return error.InvalidCheckpoint;
            if (p.reused == ids.len and (p.shared != ids.len or !suite.cache_retries)) return error.InvalidCheckpoint;
            result.by_stream[i] = p.shared;
            result.shared += p.shared;
            result.reused += p.reused;
            result.gpu_ns += p.gpu_ns;
            done[i] = true;
            pending -= 1;
        }
        first = false;
    }
    result.elapsed_ns = time.monotonicNowNs() - start;
    return result;
}

/// Decode one shared model step, consume each stream's accepted prefix,
/// and compare every sampled ID and BF16 logit to its isolated run above.
fn checkBatch(a: std.mem.Allocator, io: std.Io, model: *gl.Model, streams: []gen.Stream, distinct: ?usize, suite: Suite, refs: []const Reference, indices: []const usize, w: *std.Io.Writer) !bool {
    const Run = struct {
        seq: gen.Generation,
        sampler: ?gl.sampling.Sampler,
        h: Hash,
        next: u32,
        ids: []u32,
        at: usize = 0,
    };
    var all: [cfg.max_streams]Run = undefined;
    const runs = all[0..indices.len];
    var total: usize = 0;
    var initialized: usize = 0;
    defer for (runs[0..initialized]) |*run| {
        if (run.sampler) |*sampler| sampler.deinit(a);
        a.free(run.ids);
    };
    const pre = try prefillGroup(model, streams[0..runs.len], suite, indices);
    for (runs, streams[0..runs.len], indices) |*run, *stream, index| {
        const case = suite.cases[index];
        run.* = .{ .ids = try a.alloc(u32, case.steps), .next = undefined, .seq = undefined, .sampler = null, .h = Hash.init(.{}) };
        initialized += 1;
        if (case.sampling.enabled()) run.sampler = try gl.sampling.Sampler.init(a, io, case.sampling, cfg.vocab, case.prompt_ids);
        run.seq = stream.generation(model, case.prompt_ids, if (run.sampler) |*sampler| sampler else null);
        run.seq.lookup.mode = case.copy_mode;
        run.seq.width = case.batch_width orelse case.draft_width;
        if (run.seq.width > cfg.proposals) return error.InvalidTestCase;
        run.next = try run.seq.next(case.steps + 1, null);
        run.h.update(std.mem.sliceAsBytes(stream.state.row(0)));
        total += run.ids.len;
    }
    const start = time.monotonicNowNs();
    var overhead: u64 = 0;
    var calls: usize = 0;
    var peak: usize = 0;
    var full_calls: usize = 0;
    var full_tokens: usize = 0;
    var combined_calls: usize = 0;
    var wide_calls: usize = 0;
    var short_trees: usize = 0;
    var max_rows: usize = 0;
    var full_ns: u64 = 0;
    while (true) {
        var jobs: [cfg.max_streams]gen.Step = undefined;
        var n: usize = 0;
        for (runs) |*run| {
            if (run.at < run.ids.len) {
                jobs[n] = try run.seq.requestStep(run.ids.len - run.at);
                n += 1;
            }
        }
        if (n == 0) break;
        const round_start = time.monotonicNowNs();
        const prior = overhead;
        var committed: usize = 0;
        var prior_shared: usize = 0;
        for (jobs[0..n]) |job| prior_shared += job.seq.stats.combined_rounds;
        try gen.batchWithPolicy(jobs[0..n], suite.batch_policy);
        var shared: usize = 0;
        var rows: usize = 0;
        for (jobs[0..n]) |job| {
            shared += job.seq.stats.combined_rounds;
            const count = job.seq.stats.last_rows;
            rows += count;
            if (count < 6 and job.seq.active.?.depth != null) short_trees += 1;
        }
        wide_calls += @intFromBool(rows > cfg.proposals);
        max_rows = @max(max_rows, rows);
        combined_calls += @intFromBool(shared > prior_shared);
        calls += 1;
        peak = @max(peak, n);
        for (runs) |*run| {
            while (run.seq.active != null) {
                run.ids[run.at] = run.next;
                run.next = try run.seq.next(run.ids.len - run.at, null);
                const t = time.monotonicNowNs();
                run.h.update(std.mem.sliceAsBytes(run.seq.state.row(run.seq.last_row)));
                overhead += time.monotonicNowNs() - t;
                run.at += 1;
                committed += 1;
            }
        }
        if (n == runs.len) {
            full_calls += 1;
            full_tokens += committed;
            full_ns += time.monotonicNowNs() - round_start - (overhead - prior);
        }
    }
    const elapsed = time.monotonicNowNs() - start - overhead;
    var ok = true;
    for (runs, indices) |*run, index| {
        if (!std.meta.eql(refs[index], Reference.init(&run.h, run.ids, run.next))) {
            std.debug.print("batch mismatch for {s}\n", .{suite.cases[index].name});
            ok = false;
        }
    }
    var drafted: usize = 0;
    var accepted: usize = 0;
    for (runs) |*run| {
        drafted += run.seq.stats.drafted;
        accepted += run.seq.stats.accepted;
    }
    try std.json.Stringify.value(.{
        .batch = indices,
        .synthetic_layers = distinct,
        .prefill_mode = @tagName(suite.prefill_mode),
        .prompt = pre.prompt,
        .reused = pre.reused,
        .cache_retries = model.cache_retries,
        .shared = pre.shared,
        .shared_by_stream = pre.by_stream[0..indices.len],
        .prefill_yields = pre.yields,
        .computed = pre.prompt - pre.reused,
        .prefill_ms = time.msFromNs(pre.elapsed_ns),
        .prefill_gpu_ms = time.msFromNs(pre.gpu_ns),
        .batch_policy = @tagName(suite.batch_policy),
        .sparse_kv = suite.sparse_kv,
        .tile_q8 = suite.tile_q8,
        .global_tree = model.kernels.global_tree != null,
        .fused_gate = model.kernels.fused_gate != null,
        .compact_tiles = model.kernels.compact != null,
        .combined_calls = combined_calls,
        .wide_calls = wide_calls,
        .short_trees = short_trees,
        .max_rows = max_rows,
        .max_batch = peak,
        .full_calls = full_calls,
        .full_tokens = full_tokens,
        .full_ms = time.msFromNs(full_ns),
        .full_tps = perSecond(full_tokens, full_ns),
        .drafted = drafted,
        .accepted = accepted,
        .steps = total,
        .calls = calls,
        .decode_ms = time.msFromNs(elapsed),
        .decode_tps = perSecond(total, elapsed),
        .peak_bytes = model.device.memory.peak,
        .serial_match = ok,
    }, .{}, w);
    try w.writeByte('\n');
    try w.flush();
    return ok;
}

const Inputs = struct {
    suite: Suite,
    draft: ?S = null,

    fn load(a: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !Inputs {
        if (args.len < 3) return error.Usage;
        if (std.mem.eql(u8, args[2], "--run")) return benchmark(a, io, args);
        if (args.len > 4) return error.Usage;
        const file = try std.Io.Dir.cwd().readFileAlloc(io, args[2], a, .limited(128 << 20));
        return .{
            .suite = try std.json.parseFromSliceLeaky(Suite, a, file, .{ .ignore_unknown_fields = true }),
            .draft = if (args.len == 4) args[3] else null,
        };
    }

    // Use one fixed coding task at every length. The middle contains source
    // material; the final instruction remains identical. Time the same number
    // of target positions even if the model emits an early turn delimiter.
    fn code(a: std.mem.Allocator, tok: *const Tokenizer, length: usize) ![]u32 {
        const lead = try tok.encode(a, "<|begin_of_text|><|start|>user<|message|>Review these Go helpers.\n\n");
        const task = try tok.encode(a, "\nImplement a streaming JSON-lines parser in Go. Return the full implementation, error handling and unit tests.<|eot|><|start|>assistant to=user<|message|>");
        const ids = try a.alloc(u32, length);
        const n = @min(length, lead.len);
        @memcpy(ids[0..n], lead[0..n]);
        const end = length - @min(length - n, task.len);
        @memcpy(ids[end..], task[task.len - (length - end) ..]);
        var at = n;
        var index: usize = 0;
        while (at < end) {
            var tmp = std.heap.ArenaAllocator.init(std.heap.smp_allocator);
            defer tmp.deinit();
            var lines = std.Io.Writer.Allocating.init(tmp.allocator());
            for (0..128) |_| {
                try lines.writer.print("func add{d}(a, b int) int {{\n\tif a > {d} {{ return b }}\n\treturn a + b\n}}\n\n", .{ index, (index * 7919) % 521 });
                index += 1;
            }
            const part = try tok.encode(tmp.allocator(), lines.written());
            const count = @min(end - at, part.len);
            @memcpy(ids[at..][0..count], part[0..count]);
            at += count;
        }
        return ids;
    }

    const Tokenizer = @import("model/tokenizer.zig").Tokenizer;
    fn benchmark(a: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !Inputs {
        if (args.len < 5) return error.Usage;
        const runs = try std.fmt.parseInt(u16, args[3], 10);
        if (runs == 0) return error.Usage;
        var draft: ?S = null;
        var steps: usize = 128;
        var streams: usize = 1;
        var width: usize = 0;
        var sample: gl.sampling.Options = .{};
        var decode: cfg.Decode = .auto;
        var prompts: std.ArrayList([]const u32) = .empty;
        var tok = try Tokenizer.loadGlimmer(std.heap.smp_allocator, io, args[1]);
        defer tok.deinit();
        var i: usize = 4;
        while (i < args.len) : (i += 1) {
            const key = args[i];
            if (!std.mem.startsWith(u8, key, "--")) {
                const length = try std.fmt.parseInt(u32, key, 10);
                if (length == 0 or length >= cfg.context) return error.Usage;
                try prompts.append(a, try code(a, &tok, length));
                continue;
            }
            i += 1;
            if (i == args.len) return error.Usage;
            const v = args[i];
            if (std.mem.eql(u8, key, "--dflash-dir")) {
                draft = v;
            } else if (std.mem.eql(u8, key, "--batch")) {
                streams = try std.fmt.parseInt(u8, v, 10);
                if (streams == 0 or streams > cfg.max_streams) return error.Usage;
            } else if (std.mem.eql(u8, key, "--steps")) {
                steps = try std.fmt.parseInt(u32, v, 10);
            } else if (std.mem.eql(u8, key, "--width")) {
                width = try std.fmt.parseInt(u8, v, 10);
                if (width > cfg.proposals) return error.Usage;
            } else if (std.mem.eql(u8, key, "--glimmer-decode")) {
                decode = std.meta.stringToEnum(cfg.Decode, v) orelse return error.Usage;
            } else if (std.mem.eql(u8, key, "--seed")) {
                sample = .{ .temperature = 1, .top_p = 0.95, .top_k = 64, .seed = try std.fmt.parseInt(u64, v, 10) };
            } else if (std.mem.eql(u8, key, "--prompt-file")) {
                const data = try std.Io.Dir.cwd().readFileAlloc(io, v, a, .limited(32 << 20));
                try prompts.append(a, try tok.encode(a, data));
            } else return error.Usage;
        }
        if (prompts.items.len == 0 or (draft == null and width > 1)) return error.Usage;
        const cases = try a.alloc(Case, prompts.items.len * runs);
        var capacity: usize = 0;
        for (cases, 0..) |*case, j| {
            const ids = prompts.items[j % prompts.items.len];
            if (ids.len == 0 or ids.len + steps > cfg.context) return error.InvalidTestCase;
            capacity = @max(capacity, ids.len + steps);
            case.* = .{
                .name = try std.fmt.allocPrint(a, "run-{d}-{d}", .{ j / prompts.items.len + 1, ids.len }),
                .compact = true,
                .prompt_ids = ids,
                .steps = steps,
                .draft_width = width,
                .sampling = sample,
            };
        }
        const groups = try a.alloc([]const usize, if (streams > 1) cases.len else 0);
        for (groups, 0..) |*g, idx| {
            const indices = try a.alloc(usize, streams);
            @memset(indices, idx);
            g.* = indices;
        }
        return .{ .suite = .{ .decode = decode, .cases = cases, .capacity = capacity, .batches = groups }, .draft = draft };
    }
};

pub fn main(init: std.process.Init) !void {
    const started = time.monotonicNowNs();
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    const distinct = if (args.len >= 2) try synthetic.layers(args[1]) else null;
    if (distinct != null and args.len >= 3 and std.mem.eql(u8, args[2], "--run")) return error.SyntheticRequiresSuite;
    const inputs = Inputs.load(a, init.io, args) catch |e| {
        std.debug.print("usage: glimmer-bench MODEL SUITE.json [DRAFT_DIR]\n       glimmer-bench synthetic:N SUITE.json [synthetic]\n       glimmer-bench MODEL --run RUNS ROWS... [--steps N] [--seed N] [--batch N] [--glimmer-decode auto|mlx|nax] [--dflash-dir DIR] [--width N]\n", .{});
        return e;
    };
    const suite = inputs.suite;
    const width = try checkedStreams(suite);
    const bits: cfg.Bits = if (distinct != null) .q8 else try cfg.detect(a, init.io, args[1]);
    if (suite.bits != null and suite.bits.? != @intFromEnum(bits)) return error.WrongCheckpoint;
    if (distinct != null) {
        if (suite.prefix_cache_dir != null) return error.SyntheticDiskUnsupported;
        if (inputs.draft) |path| if (!std.mem.eql(u8, path, "synthetic")) return error.InvalidDraft;
    }
    var repo: ?Repository = if (distinct == null) try Repository.open(a, init.io, args[1]) else null;
    defer if (repo) |*r| r.deinit();
    if (suite.shortlist != .standard and (bits != .q8 or suite.decode != .nax or inputs.draft == null or suite.batches.len != 0)) return error.RequiresSoloGlimmer8BitNaxDraft;
    var long_copy = false;
    var numbers: ?gen.edits.Numbers = null;
    for (suite.cases) |case| {
        if (case.edit_records) {
            if (distinct != null) return error.SyntheticNeedsTokenizer;
            if (!case.copy_mode.expands() or case.verify != 1 or case.reanchor != .off)
                return error.InvalidEditCase;
            if (numbers == null) {
                var tok = try Inputs.Tokenizer.loadGlimmer(std.heap.smp_allocator, init.io, args[1]);
                defer tok.deinit();
                numbers = gen.edits.Numbers.init(tok.vocab);
            }
        }
        if (case.reanchor != .off and (case.verify != 1 or !case.reanchor.valid(case.reanchor_rows, case.reanchor_overlap))) return error.BadAnchorConfig;
        if (case.forecast_rows < cfg.proposals or case.forecast_rows > case.tree_rows or
            (case.forecast_rows > cfg.proposals and (case.reanchor != .off or case.verify != 1))) return error.InvalidForecast;
        if (case.tree_rows < cfg.proposals or case.tree_rows > cfg.wide_rows) return error.InvalidTreeWidth;
        if ((case.tree_rows > cfg.proposals or case.reanchor != .off or case.edit_records) and (case.draft_width != 0 or inputs.draft == null or suite.batches.len != 0 or bits != .q8 or suite.decode != .nax))
            return error.RequiresSoloGlimmer8BitNaxDraft;
        long_copy = long_copy or case.reanchor != .off or case.copy_mode.expands() or case.tree_rows > cfg.proposals;
    }
    if (suite.prefix_cache_dir != null and (suite.capacity <= cfg.chunk or suite.cache_tokens < cfg.chunk or suite.prefix_cache_disk_gib == 0 or width != 1)) return error.InvalidTestCase;
    const settings = gl.Config{
        .long_copy = long_copy,
        .cache_retries = suite.cache_retries,
        .decode = suite.decode,
        .tile_q8 = suite.tile_q8,
        .global_tree = suite.global_tree,
        .fused_gate = suite.fused_gate,
        .compact_tiles = suite.compact_tiles,
        .wide_verifier = suite.batch_policy == .combined32 or std.mem.indexOfScalar(gen.BatchPolicy, suite.batch_order, .combined32) != null,
        .draft_dir = inputs.draft,
        .capacity = suite.capacity,
        .cache_tokens = suite.cache_tokens,
        .disk_staging_bytes = if (suite.prefix_cache_dir != null) Disk.staging_bytes else 0,
        .streams = width,
        .kv_pool_tokens = if (suite.sparse_kv) cfg.stripes(suite.capacity) * cfg.chunk * width else null,
    };
    const model = if (distinct) |n|
        try gl.Model.openWith(std.heap.smp_allocator, bits, settings, synthetic.Source{ .distinct = n, .with_draft = inputs.draft != null })
    else
        try gl.Model.open(std.heap.smp_allocator, init.io, &repo.?, bits, settings);
    defer model.close();
    if (distinct) |n| std.debug.print("Synthetic Glimmer benchmark, {d} distinct target layers. Not a throughput or model-quality result.\n", .{n});
    var disk = if (suite.prefix_cache_dir) |path| try Disk.open(init.io, model, null, path, @as(u64, suite.prefix_cache_disk_gib) << 30) else null;
    defer if (disk) |*d| d.close();
    const streams = try a.alloc(gen.Stream, width);
    var initialized: usize = 0;
    defer for (streams[0..initialized]) |*s| s.deinit();
    for (streams, 0..) |*s, i| {
        s.* = try gen.Stream.init(model, settings, if (i == 0) null else &streams[0]);
        initialized += 1;
    }
    if (streams[0].draft) |*d| try d.setShortlist(model, suite.shortlist);
    const refs = try a.alloc(Reference, suite.cases.len);
    var storage: [16384]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &storage);
    var matched: usize = 0;
    if (disk != null) std.debug.print("Glimmer startup including SSD index: {d:.1} ms\n", .{time.msFromNs(time.monotonicNowNs() - started)});
    for (suite.cases, refs) |case, *ref| {
        matched += @intFromBool(try checkCase(a, init.io, model, &streams[0].state, if (streams[0].draft) |*d| d else null, if (disk) |*d| d else null, distinct, case, if (numbers) |*num| num else null, ref, &stdout.interface));
    }
    const policies = if (suite.batch_order.len == 0) @as([]const gen.BatchPolicy, &.{suite.batch_policy}) else suite.batch_order;
    const modes = if (suite.prefill_order.len == 0) @as([]const PrefillMode, &.{suite.prefill_mode}) else suite.prefill_order;
    for (suite.batches) |indices| {
        for (policies) |policy| for (modes) |mode| {
            var trial = suite;
            trial.prefill_mode = mode;
            trial.batch_policy = policy;
            if (!try checkBatch(a, init.io, model, streams, distinct, trial, refs, indices, &stdout.interface)) return error.ParityMismatch;
            matched += 1;
        };
    }
    const count = suite.cases.len + suite.batches.len * policies.len * modes.len;
    if (!suite.cases[0].compact) std.debug.print("Glimmer {d}/{d} cases passed\n", .{ matched, count });
    if (matched != count) return error.ParityMismatch;
}
