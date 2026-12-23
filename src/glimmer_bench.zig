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
    compact: bool = false,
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
        .ids = if (case.compact) @as(?[]const u32, null) else ids,
        .seed = case.sampling.seed,
        .logits_sha256 = @as(S, &digest),
        .ids_ok = if (case.greedy != null) @as(?bool, ok_ids) else null,
        .logits_ok = if (case.logits_sha256 != null) @as(?bool, ok_logits) else null,
    }, .{}, w);
    try w.writeByte('\n');
    try w.flush();
    return ok_ids and ok_logits;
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
        var width: usize = 0;
        var sample: gl.sampling.Options = .{};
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
            } else if (std.mem.eql(u8, key, "--steps")) {
                steps = try std.fmt.parseInt(u32, v, 10);
            } else if (std.mem.eql(u8, key, "--width")) {
                width = try std.fmt.parseInt(u8, v, 10);
                if (width > cfg.proposals) return error.Usage;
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
        return .{ .suite = .{ .cases = cases, .capacity = capacity }, .draft = draft };
    }
};

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    const inputs = Inputs.load(a, init.io, args) catch |e| {
        std.debug.print("usage: glimmer-bench MODEL SUITE.json [DRAFT_DIR]\n       glimmer-bench MODEL --run RUNS ROWS... [--steps N] [--seed N] [--dflash-dir DIR] [--width N]\n", .{});
        return e;
    };
    const suite = inputs.suite;
    if (suite.cases.len == 0) return error.MissingTestCases;
    const bits = try cfg.detect(a, init.io, args[1]);
    if (suite.bits != null and suite.bits.? != @intFromEnum(bits)) return error.WrongCheckpoint;
    var repo = try Repository.open(a, init.io, args[1]);
    defer repo.deinit();
    const settings = gl.Config{ .draft_dir = inputs.draft, .capacity = suite.capacity, .cache_tokens = suite.cache_tokens };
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
    if (!suite.cases[0].compact) std.debug.print("Glimmer {d}/{d} cases passed\n", .{ matched, suite.cases.len });
    if (matched != suite.cases.len) return error.ParityMismatch;
}
