//! Generate directly from prompt IDs with the same Qwen4 engine used by
//! the server. Optional logit hashing is a separate, untimed audit.
const std = @import("std");
const metal = @import("runtime/metal.zig");
const safetensors = @import("model/safetensors.zig");
const inv = @import("model/qwen4/inventory.zig");
const weights = @import("model/qwen4/weights.zig");
const q = @import("model/qwen4/model.zig");
const df = @import("model/qwen4/dflash.zig");
const spec = @import("model/qwen4/spec.zig");
const verify = @import("model/qwen4/chain.zig");
const Hash = std.crypto.hash.sha2.Sha256;
const print = std.debug.print;

const Job = struct { label: []const u8, ids: []const u32, limit: u32 = 768, stop_after: usize = 0 };
const Suite = struct { cases: []const Job };
const Event = struct { width: usize, take: usize, draft_ns: u64, verify_ns: u64, draft_gpu: u64, verify_gpu: u64, block: ?df.Block, source: spec.Proposal };
extern fn prg_chain_qos() c_int;
extern fn prg_chain_clock() u64;
const Sink = struct {
    ids: []u32,
    events: []Event,
    n: usize = 0,
    rounds: usize = 0,
    hash: ?Hash = null,
    taps: ?Hash = null,
    n_taps: usize = 0,
    stop_round: usize = 0,
    interrupt: usize = 0,
    start: u64 = 0,
    pub fn forceFallback(self: *Sink, rounds: usize) bool {
        return self.stop_round == rounds;
    }
    pub fn observe(self: *Sink, logits: []const u8, taps: []const u8) void {
        if (self.taps) |*h| {
            h.update(taps);
            self.n_taps += taps.len / (df.features * 2);
        }
        if (self.hash) |*h| h.update(logits);
    }
    pub fn token(self: *Sink, id: u32) !bool {
        if (self.n == 0) self.start = prg_chain_clock();
        self.ids[self.n] = id;
        self.n += 1;
        return self.n < self.ids.len and self.n != self.interrupt;
    }
    pub fn recordRound(self: *Sink, block: ?df.Block, source: spec.Proposal, r: verify.Result, width: usize, draft_ns: u64, verify_ns: u64) void {
        self.events[self.rounds] = .{ .width = width, .take = r.accepted, .draft_ns = draft_ns, .verify_ns = verify_ns, .draft_gpu = if (block) |b| b.gpu_ns else 0, .source = source, .verify_gpu = r.stats.gpu, .block = block };
        self.rounds += 1;
    }
};

/// Force even the widths a drafter rarely proposes at long positions.
/// Each round commits its entire span, then a scalar step checks the
/// resulting state. The widest run also supplies the shorter prefix hashes.
fn auditWidths(engine: *spec.Spec, pool: *metal.ScratchPool, s: *q.State, checkpoint: *const q.Snapshot, job: Job, ids: []const u32, full: [32]u8) !void {
    const c = &engine.chain;
    var expected: [verify.width + 1][32]u8 = undefined;
    expected[verify.width] = full;
    var scratch = engine.scratchBytes();
    var width: usize = verify.width;
    while (width >= 2) : (width -= 1) {
        s.rewind(@intCast(job.ids.len - 1), checkpoint);
        s.capture = engine.capture(s.pos);
        const result = try c.verify(s, job.ids[job.ids.len - 1], ids[0 .. width - 1], width);
        s.capture = null;
        _ = try c.finish(s);
        scratch = @max(scratch, engine.scratchBytes());
        if (result.accepted != width or !std.mem.eql(u32, result.next[0..width], ids[0..width])) return error.WideTokenMismatch;
        var hash = Hash.init(.{});
        for (0..width) |i| {
            hash.update(c.rowLogits(i));
            if (width == verify.width) {
                var prefix = hash;
                expected[i] = prefix.finalResult();
            }
        }
        _ = try c.model.step(c.device, c.queue, pool, s, ids[width - 1]);
        hash.update(s.logits.slice(u8)[0 .. inv.vocab * 2]);
        if (!std.mem.eql(u8, &hash.finalResult(), &expected[width])) return error.WideLogitMismatch;
    }
    print("WIDE,{s},{d},{d}\n", .{ job.label, verify.width, scratch });
    if (scratch > spec.Spec.scratch_reserve) return error.SpeculativeScratchExceeded;
}

fn run(gpa: std.mem.Allocator, engine: *spec.Spec, pools: *[2]metal.ScratchPool, job: Job, audit: bool, trace: bool, stop_round: usize, tight: bool) !void {
    if (job.ids.len < 1 or job.ids.len + job.limit > inv.max_context_tokens or job.limit < 2) return error.InvalidJob;
    const c = &engine.chain;
    var s = try c.model.initState(c.device, @intCast(job.ids.len + job.limit - @as(usize, @intFromBool(tight))));
    defer s.deinit();
    s.capture = engine.promptCapture(job.ids.len);
    var sink: Sink = .{ .ids = try gpa.alloc(u32, job.limit), .events = &.{} };
    defer gpa.free(sink.ids);
    sink.stop_round = stop_round;
    if (job.stop_after >= job.limit) return error.BadInterrupt;
    sink.interrupt = job.stop_after;
    if (audit) {
        sink.hash = Hash.init(.{});
        sink.taps = Hash.init(.{});
    }
    sink.events = try gpa.alloc(Event, job.limit);
    defer gpa.free(sink.events);
    const t = prg_chain_clock();
    try c.model.prefill(c.device, c.queue, &s, job.ids);
    // The long goldens have exactly one full verifier width of output.
    // Actual draft proposals can be much shorter. Keep the rolling state
    // to audit all widths after generation, without a second KV.
    var checkpoint = if (audit and !tight and job.limit == verify.width)
        try s.snapshotRolling(gpa)
    else
        null;
    defer if (checkpoint) |*snap| snap.deinit(gpa);
    const stats = try engine.generate(pools, &s, job.ids, job.limit, &sink);
    if (job.stop_after != 0) {
        // Test a real stop inside a verified span. Continue one token at a
        // time from that prefix and include every row in the full hash.
        if (sink.n != job.stop_after or s.pos != job.ids.len + sink.n - 1 or s.capture != null or
            stats.fallback != 0 or stats.emitted + 1 != sink.n or sink.rounds == 0 or
            stats.prompt_emitted + stats.repeat_emitted > stats.emitted) return error.BadInterrupt;
        var consumed = sink.n - 1;
        for (sink.events[0 .. sink.rounds - 1]) |event| consumed -= event.take;
        const last = sink.events[sink.rounds - 1];
        if (consumed == 0 or consumed >= last.take) return error.NotInsideProposal;
        print("CUT,{s},{d},{s},{d},{d},{d}\n", .{ job.label, sink.n, @tagName(last.source), last.width, last.take, consumed });
        while (sink.n < job.limit) {
            const id = try c.model.step(c.device, c.queue, &pools[0], &s, sink.ids[sink.n - 1]);
            sink.observe(s.logits.slice(u8)[0 .. inv.vocab * 2], &.{});
            _ = try sink.token(id);
        }
    }
    const end = prg_chain_clock();
    if (sink.n != job.limit or s.pos != job.ids.len + job.limit - 1 or s.capture != null) return error.BadLength;
    var digest: [32]u8 = undefined;
    Hash.hash(std.mem.sliceAsBytes(sink.ids), &digest, .{});
    const rate = @as(f64, @floatFromInt(sink.n - 1)) * 1e9 / @as(f64, @floatFromInt(end - sink.start));
    print("SPEC,{s},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d:.3},{x}\n", .{ job.label, job.limit, sink.start - t, end - sink.start, stats.rounds, stats.rows, stats.emitted, stats.fallback, stats.draft_ns, stats.draft_gpu_ns, stats.verify_ns, stats.verify_gpu_ns, rate, &digest });
    print("LOOKUP,{s},{d},{d}\n", .{ job.label, stats.prompt_rounds, stats.prompt_emitted });
    print("REPEAT,{s},{d},{d}\n", .{ job.label, stats.repeat_rounds, stats.repeat_emitted });
    if (sink.hash) |*h| {
        var prefix = h.*;
        print("LOGITS,{s},{x}\n", .{ job.label, &prefix.finalResult() });
        // The MLX golden also hashes the row after the last generated
        // token. This step checks that the scalar decoder can continue.
        if (!tight) {
            _ = try c.model.step(c.device, c.queue, &pools[0], &s, sink.ids[sink.n - 1]);
            h.update(s.logits.slice(u8)[0 .. inv.vocab * 2]);
            const full = h.finalResult();
            print("FULL,{s},{x}\n", .{ job.label, &full });
            if (checkpoint) |*snap| try auditWidths(engine, &pools[0], &s, snap, job, sink.ids, full);
        }
    }
    if (sink.taps) |*h| print("TAPS,{s},{d},{x}\n", .{ job.label, sink.n_taps, &h.finalResult() });
    if (trace) {
        var pos: usize = 1;
        for (sink.events[0..sink.rounds]) |e| {
            print("ROUND,{s},{d},{d},{d},{d},{d},{d},{d}", .{ job.label, pos, e.width, e.take, e.draft_ns, e.draft_gpu, e.verify_ns, e.verify_gpu });
            if (e.source != .dflash) print(",{s}", .{@tagName(e.source)}) else for (e.block.?.path) |choice| print(",{d},{d:.4}", .{ choice.token, choice.odds });
            print("\n", .{});
            pos += e.take;
        }
    }
}

pub fn main(init: std.process.Init) !void {
    if (prg_chain_qos() != 0) return error.ThreadQoS;
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 5 or args.len > 6) return error.NeedTargetDraftSuiteAction;
    const gpa = init.gpa;
    const data = try std.Io.Dir.cwd().readFileAlloc(init.io, args[3], a, .limited(32 << 20));
    const suite = try std.json.parseFromSliceLeaky(Suite, a, data, .{ .ignore_unknown_fields = true });
    if (suite.cases.len == 0) return error.EmptySuite;
    var capacity: usize = 0;
    for (suite.cases) |job| capacity = @max(capacity, job.ids.len + job.limit);
    if (capacity > inv.max_context_tokens) return error.InvalidJob;
    // A full long prefill can take minutes. Warm the same kernels on a
    // short prefix and reserve the actual context for the measured pass.
    var warm = suite.cases[0];
    warm.label = "warm";
    warm.stop_after = 0;
    warm.ids = warm.ids[0..@min(warm.ids.len, 2049)];
    warm.limit = 80;
    capacity = @max(capacity, warm.ids.len + warm.limit);
    const Action = enum { time, audit, tight, handoff, interrupt, neural };
    const mode = std.meta.stringToEnum(Action, args[4]) orelse return error.InvalidAction;
    const tight = mode == .tight;
    const audit = mode != .time and mode != .neural;
    if ((args.len == 6) != (mode == .handoff)) return error.MissingOrExtraHandoffRound;
    const stop_round = if (mode == .handoff) try std.fmt.parseInt(usize, args[5], 10) else 0;
    if (mode == .handoff and stop_round == 0) return error.InvalidHandoffRound;
    var repo = try safetensors.Repository.open(gpa, init.io, args[1]);
    defer repo.deinit();
    try inv.validate(&repo);
    var d = try metal.Device.create();
    defer d.destroy();
    var queue = try d.createQueue();
    defer queue.destroy();
    var lib = try d.loadDefaultLibrary();
    defer lib.destroy();
    var w = try weights.Weights.upload(gpa, &d, &queue, &repo);
    defer w.deinit(gpa);
    var m = try q.Model.init(&d, lib, &w, &repo, @intCast(capacity));
    defer m.deinit();
    const pools = try a.create([2]metal.ScratchPool);
    for (pools) |*p| p.* = .{};
    defer for (pools) |*p| p.deinit();
    var tok = try @import("model/tokenizer.zig").Tokenizer.load(gpa, init.io, args[1]);
    defer tok.deinit();
    const before = d.memory.current;
    const engine = try spec.Spec.create(gpa, init.io, &m, &d, &queue, lib, args[2], tok.id_to_token);
    defer engine.destroy();
    m.speculative_bytes = d.memory.current - before + spec.Spec.scratch_reserve;
    if (capacity > m.maxCapacity(&d)) return error.ContextTooLarge;
    engine.local_proposals = mode != .neural;
    // No second set of tuning defaults. Audit exactly what serve loads.
    print("MODE,{s},server,method={s},short_columns={d},lead=1,rate={d:.2},copy={d},handoff={d}\n", .{
        args[4], if (engine.local_proposals) "mixed" else "dflash", df.short_vocab, spec.Spec.target_per_ms, if (engine.local_proposals) verify.width else @as(usize, 0), stop_round,
    });
    try run(gpa, engine, pools, warm, false, false, 0, false);
    const trace = std.c.getenv("DF_TRACE") != null;
    for (suite.cases) |job| {
        if ((job.stop_after != 0) != (mode == .interrupt)) return error.BadInterrupt;
        try run(gpa, engine, pools, job, audit, trace, stop_round, tight);
    }
    const scratch = engine.scratchBytes();
    print("SCRATCH,{d},{d}\n", .{ scratch, spec.Spec.scratch_reserve });
    if (audit and scratch > spec.Spec.scratch_reserve) return error.SpeculativeScratchExceeded;
    print("DONE\n", .{});
}
