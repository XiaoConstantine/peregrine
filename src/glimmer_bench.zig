//! Native token-level parity and throughput check. No HTTP or prompt
//! formatting in the timed path. JSON lines on stdout preserve every run.
const std = @import("std");
const gl = @import("model/glimmer/model.zig");
const gen = @import("model/glimmer/generate.zig");
const kernel = @import("model/glimmer/kernels.zig");
const cfg = @import("model/glimmer/config.zig");
const Repository = @import("model/safetensors.zig").Repository;
const time = @import("runtime/time.zig");
const Hash = std.crypto.hash.sha2.Sha256;
const S = []const u8;

const Case = struct {
    name: S,
    prompt_ids: []const u32,
    steps: usize = 8,
    reset: bool = true,
    draft_width: usize = 0,
    sampling: gl.sampling.Options = .{},
    greedy: ?[]const u32 = null,
    logits_sha256: ?S = null,
    // An optional reference suffix tests multi-row verification. The last
    // token of a full block can be intentionally corrupted then discarded.
    verify: usize = 1,
    reject: bool = false,
};
const Suite = struct {
    bits: ?u8 = null,
    capacity: usize,
    cache_tokens: usize = 0,
    cases: []const Case,
};

fn perSecond(tokens: usize, ns: u64) f64 {
    if (ns == 0) return 0;
    return @as(f64, @floatFromInt(tokens)) * 1e9 / @as(f64, @floatFromInt(ns));
}

fn checkCase(a: std.mem.Allocator, io: std.Io, model: *gl.Model, state: *gl.State, draft: ?*gen.Draft, case: Case, w: *std.Io.Writer) !bool {
    if (case.prompt_ids.len == 0 or case.steps > state.capacity -| case.prompt_ids.len or
        case.verify == 0 or case.verify > cfg.proposals or
        (case.verify > 1 and case.greedy == null) or
        (case.greedy != null and case.greedy.?.len != case.steps)) return error.InvalidTestCase;
    if (case.reset) state.checkpoint = 0;
    const pre = try model.prefill(state, case.prompt_ids);
    var sampling = if (case.sampling.enabled()) try gl.sampling.Sampler.init(a, io, case.sampling, cfg.vocab, case.prompt_ids) else null;
    defer if (sampling) |*sampler| sampler.deinit(a);
    var seq = gen.Generation{ .model = model, .state = state, .draft = draft, .sampler = if (sampling) |*sampler| sampler else null, .width = case.draft_width };
    const first = try seq.next(case.steps + 1, null);
    var hash = Hash.init(.{});
    hash.update(std.mem.sliceAsBytes(state.row(0)));
    const ids = try a.alloc(u32, case.steps);
    defer a.free(ids);
    var next = first;
    var at: usize = 0;
    var calls: usize = 0;
    var rejected: usize = 0;
    var hash_ns: u64 = 0;
    const gpu = model.gpu_ns;
    const start = time.monotonicNowNs();
    if (case.verify == 1) {
        for (ids, 0..) |*id, i| {
            id.* = next;
            next = try seq.next(case.steps - i, null);
            const t = time.monotonicNowNs();
            hash.update(std.mem.sliceAsBytes(state.row(seq.last_row)));
            hash_ns += time.monotonicNowNs() - t;
        }
        calls = seq.stats.steps;
        rejected = seq.stats.drafted - seq.stats.accepted;
    } else while (at < case.steps) {
        const rows = @min(case.steps - at, kernel.verifyWidth(state.pos.length, case.verify));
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
    const digest = std.fmt.bytesToHex(hash.finalResult(), .lower);
    const ok_ids = if (case.greedy) |expected| std.mem.eql(u32, ids, expected) else true;
    const ok_logits = if (case.logits_sha256) |expected| std.mem.eql(u8, &digest, expected) else true;
    try std.json.Stringify.value(.{
        .name = case.name,
        .bits = @intFromEnum(model.bits),
        .prompt = case.prompt_ids.len,
        .steps = case.steps,
        .reused = pre.reused,
        .saved = pre.saved,
        .prefill_ms = time.msFromNs(pre.elapsed_ns),
        .prefill_gpu_ms = time.msFromNs(pre.gpu_ns),
        .prefill_tps = perSecond(case.prompt_ids.len - pre.reused, pre.elapsed_ns),
        .decode_ms = time.msFromNs(elapsed),
        .decode_gpu_ms = time.msFromNs(model.gpu_ns - gpu),
        .decode_tps = perSecond(case.steps, elapsed),
        .peak_bytes = model.device.memory.peak,
        .calls = calls,
        .draft_width = if (draft == null) 1 else case.draft_width,
        .drafted = seq.stats.drafted,
        .accepted = seq.stats.accepted,
        .draft_rounds = seq.stats.rounds,
        .rejected = rejected,
        .next = next,
        .ids = ids,
        .logits_sha256 = @as(S, &digest),
        .ids_ok = if (case.greedy != null) @as(?bool, ok_ids) else null,
        .logits_ok = if (case.logits_sha256 != null) @as(?bool, ok_logits) else null,
    }, .{}, w);
    try w.writeByte('\n');
    try w.flush();
    return ok_ids and ok_logits;
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3 and args.len != 4) {
        std.debug.print("usage: glimmer-bench MODEL SUITE.json [DRAFT_DIR]\n", .{});
        return error.Usage;
    }
    const file = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], a, .limited(128 << 20));
    const suite = try std.json.parseFromSliceLeaky(Suite, a, file, .{ .ignore_unknown_fields = true });
    if (suite.cases.len == 0) return error.MissingTestCases;
    const bits = try cfg.detect(a, init.io, args[1]);
    if (suite.bits != null and suite.bits.? != @intFromEnum(bits)) return error.WrongCheckpoint;
    var repo = try Repository.open(a, init.io, args[1]);
    defer repo.deinit();
    const settings = gl.Config{ .draft_dir = if (args.len == 4) args[3] else null, .capacity = suite.capacity, .cache_tokens = suite.cache_tokens };
    const model = try gl.Model.open(std.heap.smp_allocator, init.io, &repo, bits, settings);
    defer model.close();
    var state = try model.state(settings);
    defer state.deinit();
    var draft = if (settings.draft_dir != null) try gen.Draft.init(model) else null;
    defer if (draft) |*d| d.deinit();
    var storage: [16384]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &storage);
    var matched: usize = 0;
    for (suite.cases) |case| {
        matched += @intFromBool(try checkCase(a, init.io, model, &state, if (draft) |*d| d else null, case, &stdout.interface));
    }
    std.debug.print("Glimmer {d}/{d} cases passed\n", .{ matched, suite.cases.len });
    if (matched != suite.cases.len) return error.ParityMismatch;
}
