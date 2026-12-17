//! Time Model.prefill with the real checkpoint and a fresh state per run.
//! Step the last prompt token outside the timer to check the first result.
//! Then time 128 tokens of serial and pipelined decode from the same prompt.
const std = @import("std");
const metal = @import("runtime/metal.zig");
const safetensors = @import("model/safetensors.zig");
const inventory = @import("model/qwen4/inventory.zig");
const weights = @import("model/qwen4/weights.zig");
const qwen4 = @import("model/qwen4/model.zig");
const Tokenizer = @import("model/tokenizer.zig").Tokenizer;
const Stream = @import("model/qwen4/test_inputs.zig").Stream;
const Timestamp = std.Io.Timestamp;
const print = std.debug.print;
const max_tokens = inventory.max_context_tokens;
const decode_tokens = 128;

// Use GPU timestamps for both intervals. Host time also includes submission
// of the first command and draining the last command in each timed run.
const Timing = struct {
    commands: usize = 0,
    busy: u64 = 0,
    gap: u64 = 0,
    last_end: u64 = 0,

    fn record(self: *Timing, interval: ?metal.PendingCommandBuffer.Interval) void {
        const t = interval orelse return;
        if (self.last_end != 0) self.gap += t.start_ns -| self.last_end;
        self.last_end = t.start_ns + t.duration_ns;
        self.busy += t.duration_ns;
        self.commands += 1;
    }

    fn report(self: Timing, runs: usize) void {
        if (self.commands != runs * decode_tokens) return;
        const rounds: f64 = @floatFromInt(self.commands);
        const gaps: f64 = @floatFromInt(self.commands - runs);
        print("  Metal mean per round {d:.4} ms GPU, {d:.4} ms gap between commands\n", .{
            @as(f64, @floatFromInt(self.busy)) / 1e6 / rounds,
            @as(f64, @floatFromInt(self.gap)) / 1e6 / gaps,
        });
    }
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 4) {
        print("usage: zig build bench-qwen4 -Doptimize=ReleaseFast -- DIR RUNS ([--batch N] ROWS [ROWS ...] | --prompt-file FILE | (--goldens | --packed-goldens) FILE WIDTH [WIDTH ...])\n", .{});
        return error.Usage;
    }
    const runs = try std.fmt.parseInt(u16, args[2], 10);
    if (runs == 0) return error.Usage;
    const times = try arena.alloc(f64, runs);
    const batch: usize = if (std.mem.eql(u8, args[3], "--batch")) blk: {
        if (args.len < 6) return error.Usage;
        const n = try std.fmt.parseInt(usize, args[4], 10);
        if (n == 0 or n > qwen4.max_batch) return error.InvalidBatch;
        break :blk n;
    } else 0;
    const gpa = init.gpa;
    const pack = std.mem.eql(u8, args[3], "--packed-goldens");
    const suite = if (pack or std.mem.eql(u8, args[3], "--goldens")) blk: {
        if (args.len < 6) return error.Usage;
        break :blk try Suite.read(arena, init.io, args[4]);
    } else null;
    const prompt = if (std.mem.eql(u8, args[3], "--prompt-file")) blk: {
        if (args.len != 5) return error.Usage;
        const text = try std.Io.Dir.cwd().readFileAlloc(init.io, args[4], gpa, .unlimited);
        defer gpa.free(text);
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        var tokenizer = try Tokenizer.load(gpa, init.io, args[1]);
        defer tokenizer.deinit();
        const ids = try tokenizer.encode(arena, text);
        if (ids.len < 2) return error.PromptTooShort;
        break :blk ids;
    } else null;
    // Decide whether lookup tables fit using the largest requested job.
    // A short benchmark should not have to reserve the full 1M context.
    const inputs = args[if (batch == 0) @as(usize, 3) else 5..];
    var longest: usize = 0;
    if (suite) |s| {
        longest = s.capacity - s.steps;
    } else if (prompt) |ids| {
        longest = ids.len;
    } else for (inputs) |arg| {
        const rows = try std.fmt.parseInt(u32, arg, 10);
        if (rows == 0 or rows >= max_tokens - decode_tokens) return error.InvalidRows;
        longest = @max(longest, rows + 1);
    }
    const steps = if (suite) |s| s.steps else decode_tokens;
    if (longest > max_tokens - steps) return error.InvalidRows;
    const capacity: u32 = @intCast(longest + steps);
    var repo = try safetensors.Repository.open(gpa, init.io, args[1]);
    defer repo.deinit();
    try inventory.validate(&repo);
    var device = try metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var w = try weights.Weights.upload(gpa, &device, &queue, &repo);
    defer w.deinit(gpa);
    var model = try qwen4.Model.init(&device, library, &w, &repo, capacity);
    defer model.deinit();
    print("Qwen4 decode lookup: {s}\n", .{if (model.resident != null) "GPU" else "CPU"});
    const pool = try arena.create(metal.ScratchPool);
    pool.* = .{};
    defer pool.deinit();
    const pools = try arena.create([2]metal.ScratchPool);
    pools.* = .{ .{}, .{} };
    defer for (pools) |*pl| pl.deinit();
    var arch: [64]u8 = undefined;
    const f = model.pipelines.linear.family;
    print("GPU {s}, dispatch generation {d} class {c}, {d} runs after warmup\n", .{ device.architecture(&arch), f.gen, f.class, runs });
    if (capacity > model.maxCapacity(&device)) return error.ContextTooLarge;
    if (suite) |s| {
        if (model.resident == null) return error.BatchRequiresGpuLookup;
        for (args[5..]) |arg| {
            const width = try std.fmt.parseInt(usize, arg, 10);
            if (width == 0 or width > qwen4.max_batch or s.jobs.len % width != 0) return error.InvalidBatch;
            if (device.memory.current + qwen4.Model.batchBytes(capacity, width) > device.recommendedWorkingSet()) return error.ContextTooLarge;
            try s.measureWidth(arena, init.io, &device, &queue, pool, pools, &model, width, runs, pack);
        }
        return;
    }
    if (prompt) |ids| {
        return measure(init.io, &device, &queue, pool, pools, &model, ids, times);
    }
    if (batch != 0 and model.resident == null) return error.BatchRequiresGpuLookup;
    if (batch != 0 and device.memory.current + qwen4.Model.batchBytes(capacity, batch) > device.recommendedWorkingSet())
        return error.ContextTooLarge;
    for (inputs) |arg| {
        const rows = try std.fmt.parseInt(u32, arg, 10);
        if (batch != 0) {
            try measureBatch(gpa, init.io, &device, &queue, pool, pools, &model, rows, batch, times);
            continue;
        }
        const ids = try gpa.alloc(u32, rows + 1);
        defer gpa.free(ids);
        var stream: Stream = .{ .s = 42 };
        for (ids) |*id| id.* = @intCast(stream.next() % 32000);
        try measure(init.io, &device, &queue, pool, pools, &model, ids, times);
    }
}

fn measure(io: std.Io, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, pools: *[2]metal.ScratchPool, model: *const qwen4.Model, ids: []const u32, times: []f64) !void {
    const rows: u32 = @intCast(ids.len - 1);
    const runs = times.len;
    var reference: [32]u8 = undefined;
    var next: u32 = undefined;
    var peak: usize = 0;
    for (0..times.len + 1) |i| {
        var state = try model.initState(device, rows + 1);
        defer state.deinit();
        const resident = device.memory.current;
        device.memory.peak = resident;
        const start = Timestamp.now(io, .awake);
        try model.prefill(device, queue, &state, ids);
        const ns = start.durationTo(Timestamp.now(io, .awake)).toNanoseconds();
        peak = @max(peak, device.memory.peak - resident);
        if (device.memory.current != resident) return error.PrefillBufferLeak;
        if (state.pos != rows) return error.IncompletePrefill;
        const token = try model.step(device, queue, pool, &state, ids[rows]);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(state.logits.slice(u8), &digest, .{});
        if (i == 0) {
            reference = digest;
            next = token;
        } else {
            if (token != next or !std.mem.eql(u8, &reference, &digest)) return error.InconsistentLogits;
            times[i - 1] = @as(f64, @floatFromInt(ns)) / 1e6;
        }
    }
    std.mem.sort(f64, times, {}, std.sort.asc(f64));
    const ms = (times[(runs - 1) / 2] + times[runs / 2]) / 2;
    print("{d} rows: {d:.3} ms median [{d:.3}, {d:.3}], {d:.1} tok/s, {d:.1} MiB temporary, next={d} logits={x}\n", .{
        rows, ms, times[0], times[runs - 1], 1e3 * @as(f64, @floatFromInt(rows)) / ms, @as(f64, @floatFromInt(peak)) / (1 << 20), next, &reference,
    });
    // Decode one step at a time, then pipelined as serve does; both
    // must give the same tokens and last logits. Each mode's second
    // run is timed.
    var tokens: [2][decode_tokens]u32 = undefined;
    var logits: [2][32]u8 = undefined;
    var ms_per_token: [2]f64 = undefined;
    var timing: Timing = .{};
    for (0..2) |mode| for (0..2) |_| {
        var state = try model.initState(device, rows + 1 + decode_tokens);
        defer state.deinit();
        // prefill already leaves the last token for step or decode.
        try model.prefill(device, queue, &state, ids);
        if (state.pos != rows) return error.IncompletePrefill;
        var gen: struct {
            out: *[decode_tokens]u32,
            n: usize = 0,
            timing: Timing = .{},

            pub fn recordDecodeInterval(g: *@This(), interval: ?metal.PendingCommandBuffer.Interval) void {
                g.timing.record(interval);
            }

            pub fn token(g: *@This(), t: u32) !bool {
                g.out[g.n] = t;
                g.n += 1;
                return g.n < decode_tokens;
            }
        } = .{ .out = &tokens[mode] };
        const start = Timestamp.now(io, .awake);
        if (mode == 0) {
            var t = ids[rows];
            while (try gen.token(try model.step(device, queue, pool, &state, t))) t = gen.out[gen.n - 1];
        } else try model.decodeBounded(device, queue, pools, &state, ids[rows], decode_tokens, &gen);
        const ns = start.durationTo(Timestamp.now(io, .awake)).toNanoseconds();
        if (mode == 1) timing = gen.timing;
        if (gen.n != decode_tokens or gen.out[0] != next) return error.InconsistentDecode;
        ms_per_token[mode] = @as(f64, @floatFromInt(ns)) / 1e6 / decode_tokens;
        std.crypto.hash.sha2.Sha256.hash(state.logits.slice(u8), &logits[mode], .{});
    };
    if (!std.mem.eql(u32, &tokens[0], &tokens[1]) or !std.mem.eql(u8, &logits[0], &logits[1])) return error.InconsistentDecode;
    print("  decode {d} tokens: {d:.3} ms/token step by step, {d:.3} pipelined ({d:.1} tok/s), logits={x}\n", .{
        decode_tokens, ms_per_token[0], ms_per_token[1], 1e3 / ms_per_token[1], &logits[1],
    });
    timing.report(1);
}

/// Measure steady-state decode at a fixed concurrency. Distinct prompts
/// use seeds 42.., and every run checks each stream against isolated steps.
fn measureBatch(gpa: std.mem.Allocator, io: std.Io, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, pools: *[2]metal.ScratchPool, model: *const qwen4.Model, rows: u32, width: usize, times: []f64) !void {
    const Case = struct {
        ids: []u32,
        tokens: [decode_tokens]u32,
        logits: [32]u8,
        state: qwen4.State,
        stream: qwen4.DecodeStream,
    };
    const cases = try gpa.alloc(Case, width);
    defer gpa.free(cases);
    const prompts = try gpa.alloc(u32, width * (rows + 1));
    defer gpa.free(prompts);
    const capacity = rows + decode_tokens;
    for (cases, 0..) |*c, i| {
        c.ids = prompts[i * (rows + 1) ..][0 .. rows + 1];
        var rng: Stream = .{ .s = 42 + i };
        for (c.ids) |*id| id.* = @intCast(rng.next() % 32000);
        var state = try model.initState(device, capacity);
        defer state.deinit();
        try model.prefill(device, queue, &state, c.ids);
        var token = c.ids[rows];
        for (&c.tokens) |*out| {
            token = try model.step(device, queue, pool, &state, token);
            out.* = token;
        }
        std.crypto.hash.sha2.Sha256.hash(state.logits.slice(u8), &c.logits, .{});
    }
    // These hashes let independent builds compare all streams. Feed
    // each lane's 128 little-endian IDs and full final BF16 logit row
    // in seed order. Hash only after the last timed interval ends.
    var id_hash = std.crypto.hash.sha2.Sha256.init(.{});
    var logits_hash = std.crypto.hash.sha2.Sha256.init(.{});
    var timing: Timing = .{};
    for (0..times.len + 1) |run| {
        timing.last_end = 0; // Exclude the prefill between runs.
        var streams: [qwen4.max_batch]*qwen4.DecodeStream = undefined;
        var initialized: usize = 0;
        defer for (cases[0..initialized]) |*c| {
            c.stream.deinit();
            c.state.deinit();
        };
        for (cases, 0..) |*c, i| {
            c.state = try model.initState(device, capacity);
            errdefer c.state.deinit();
            try model.prefill(device, queue, &c.state, c.ids);
            c.stream = try qwen4.DecodeStream.initTerminal(device, &c.state, c.ids[rows], width);
            streams[i] = &c.stream;
            initialized += 1;
        }
        const start = Timestamp.now(io, .awake);
        var pending = try model.submitBatch(device, queue, &pools[0], streams[0..width]);
        for (0..decode_tokens) |t| {
            var ahead: ?metal.PendingCommandBuffer = null;
            if (t + 1 < decode_tokens) {
                ahead = model.submitBatch(device, queue, &pools[(t + 1) % 2], streams[0..width]) catch |err| {
                    pending.wait() catch {};
                    return err;
                };
            }
            errdefer if (ahead) |*cmd| cmd.wait() catch {};
            if (run == 0) try pending.wait() else timing.record(try pending.waitTimed());
            for (cases) |*c| if (c.stream.accept() != c.tokens[t]) return error.InconsistentDecode;
            if (ahead) |cmd| pending = cmd;
        }
        const ns = start.durationTo(Timestamp.now(io, .awake)).toNanoseconds();
        if (run != 0) times[run - 1] = @as(f64, @floatFromInt(ns)) / 1e6 / decode_tokens;
        for (cases) |c| {
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(c.state.logits.slice(u8), &digest, .{});
            if (!std.mem.eql(u8, &c.logits, &digest)) return error.InconsistentLogits;
            if (run == times.len) {
                id_hash.update(std.mem.sliceAsBytes(&c.tokens));
                logits_hash.update(c.state.logits.slice(u8)[0 .. inventory.vocab * 2]);
            }
        }
    }
    std.mem.sort(f64, times, {}, std.sort.asc(f64));
    const ms = (times[(times.len - 1) / 2] + times[times.len / 2]) / 2;
    print("{d} rows, batch {d}, {d} tokens per stream: {d:.3} ms/round median [{d:.3}, {d:.3}], {d:.1} tok/s aggregate, {d:.1} per stream, tokens and final logits match, ids={x} logits={x}\n", .{
        rows, width, decode_tokens, ms, times[0], times[times.len - 1], 1e3 * @as(f64, @floatFromInt(width)) / ms, 1e3 / ms, &id_hash.finalResult(), &logits_hash.finalResult(),
    });
    timing.report(times.len);
}

/// Use the same requests at every concurrency, including width one.
/// The untimed pass hashes every logit plus the post-output row. Timed
/// passes still check every ID, with no teacher forcing or shared KV.
const Suite = struct {
    jobs: []const Job,
    steps: usize,
    capacity: usize,

    const Hash = std.crypto.hash.sha2.Sha256;
    const Job = struct { prompt_ids: []const u32, greedy: []const u32, logits_sha256: []const u8 };
    const Lane = struct { state: qwen4.State, stream: qwen4.DecodeStream, sha: Hash };

    fn read(arena: std.mem.Allocator, io: std.Io, path: []const u8) !Suite {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(32 << 20));
        const root = try std.json.parseFromSliceLeaky(std.json.Value, arena, data, .{});
        if (root != .object) return error.InvalidSuite;
        var it = root.object.iterator();
        var jobs: std.ArrayList(Job) = .empty;
        var capacity: usize = 0;
        while (it.next()) |item| {
            if (std.mem.eql(u8, "_pins", item.key_ptr.*)) continue;
            const job = try std.json.parseFromValueLeaky(Job, arena, item.value_ptr.*, .{ .ignore_unknown_fields = true });
            if (job.prompt_ids.len == 0 or job.greedy.len == 0 or job.logits_sha256.len != 64 or
                job.prompt_ids.len + job.greedy.len > max_tokens or
                (jobs.items.len > 0 and jobs.items[0].greedy.len != job.greedy.len)) return error.InvalidSuite;
            for (job.prompt_ids) |id| if (id >= inventory.vocab) return error.InvalidToken;
            for (job.greedy) |id| if (id >= inventory.vocab) return error.InvalidToken;
            capacity = @max(capacity, job.prompt_ids.len + job.greedy.len);
            try jobs.append(arena, job);
        }
        if (jobs.items.len == 0) return error.InvalidSuite;
        return .{ .jobs = jobs.items, .steps = jobs.items[0].greedy.len, .capacity = capacity };
    }

    fn measureWidth(s: Suite, arena: std.mem.Allocator, io: std.Io, device: *metal.Device, queue: *metal.Queue, pool: *metal.ScratchPool, pools: *[2]metal.ScratchPool, model: *const qwen4.Model, width: usize, runs: usize, pack: bool) !void {
        const lanes = try arena.alloc(Lane, width);
        const streams = try arena.alloc(*qwen4.DecodeStream, width);
        const total = s.steps * s.jobs.len;
        for (0..runs + 1) |run| {
            var timing: Timing = .{};
            var elapsed: u64 = 0;
            var prefill_ns: u64 = 0;
            var packed_prompts: usize = 0;
            var first: usize = 0;
            device.memory.peak = device.memory.current;
            const rows = s.steps + @as(usize, @intFromBool(run == 0));
            while (first < s.jobs.len) : (first += width) {
                const jobs = s.jobs[first..][0..width];
                var capacity: u32 = 0;
                var initialized: usize = 0;
                var prepared: usize = 0;
                defer {
                    for (lanes[0..prepared]) |*l| l.stream.deinit();
                    for (lanes[0..initialized]) |*l| l.state.deinit();
                }
                const before = Timestamp.now(io, .awake);
                while (initialized < width) {
                    const begin = initialized;
                    const end = if (pack) @min(width, begin + qwen4.max_prompts) else begin + 1;
                    var group: [qwen4.max_prompts]qwen4.Prompt = undefined;
                    while (initialized < end) : (initialized += 1) {
                        const ids = jobs[initialized].prompt_ids;
                        if (initialized != begin and (!model.canPack(jobs[begin].prompt_ids.len) or !model.canPack(ids.len))) break;
                        const l = &lanes[initialized];
                        l.state = try model.initState(device, @intCast(ids.len + s.steps));
                        capacity = @max(capacity, l.state.capacity);
                        group[initialized - begin] = .{ .state = &l.state, .ids = ids };
                    }
                    if (initialized - begin > 1) {
                        try model.prefillTogether(device, queue, pool, group[0 .. initialized - begin], {});
                        packed_prompts += initialized - begin;
                    } else try model.prefillInterleaved(device, queue, pool, group[0].state, group[0].ids, {});
                    while (prepared < initialized) : (prepared += 1) {
                        const l = &lanes[prepared];
                        const ids = jobs[prepared].prompt_ids;
                        l.stream = try qwen4.DecodeStream.initTerminal(device, &l.state, ids[ids.len - 1], width);
                        streams[prepared] = &l.stream;
                        l.sha = Hash.init(.{});
                    }
                }
                timing.last_end = 0;
                const start = Timestamp.now(io, .awake);
                prefill_ns += @intCast(before.durationTo(start).toNanoseconds());
                var pending = try model.submitBatch(device, queue, &pools[0], streams);
                for (0..rows) |t| {
                    var ahead: ?metal.PendingCommandBuffer = null;
                    if (t + 1 < rows) {
                        ahead = model.submitBatch(device, queue, &pools[(t + 1) % 2], streams) catch |err| {
                            pending.wait() catch {};
                            return err;
                        };
                    }
                    errdefer if (ahead) |*cmd| cmd.wait() catch {};
                    timing.record(try pending.waitTimed());
                    for (jobs, lanes, 0..) |job, *l, i| {
                        const actual = l.stream.accept();
                        if (t < s.steps and actual != job.greedy[t]) {
                            print("case {d} token {d}: got {d}, expected {d}\n", .{ first + i, t, actual, job.greedy[t] });
                            return error.InconsistentDecode;
                        }
                        if (run == 0) l.sha.update(l.state.logits.slice(u8)[0 .. inventory.vocab * 2]);
                    }
                    if (ahead) |cmd| pending = cmd;
                }
                elapsed += @intCast(start.durationTo(Timestamp.now(io, .awake)).toNanoseconds());
                if (run == 0) {
                    const limit = qwen4.Model.decodePoolBytes(capacity, width);
                    print("SCRATCH,{d},{d},{d},{d},{d},{d}\n", .{ width, first, capacity, pools[0].retainedBytes(), pools[1].retainedBytes(), limit });
                    for (pools) |*pl| if (pl.retainedBytes() > limit) return error.ScratchOverBudget;
                }
                if (run == 0) for (jobs, lanes, 0..) |job, *l, i| {
                    const digest = std.fmt.bytesToHex(l.sha.finalResult(), .lower);
                    if (!std.mem.eql(u8, &digest, job.logits_sha256)) {
                        print("case {d} logits: got {s}, expected {s}\n", .{ first + i, &digest, job.logits_sha256 });
                        return error.InconsistentLogits;
                    }
                };
            }
            if (run == 0) {
                if (pack) {
                    print("PACKED,{d},{d},{d}\n", .{ width, packed_prompts, s.jobs.len });
                    if (packed_prompts == 0) return error.NoPackedPrompts;
                }
                print("AUDIT,{d},{d},{d},all IDs and logits match\n", .{ width, total, total + s.jobs.len });
            } else {
                const rate = @as(f64, @floatFromInt(total)) * 1e9 / @as(f64, @floatFromInt(elapsed));
                print("PREFILL_AND_SETUP,{d},{d},{d}\n", .{ width, run, prefill_ns });
                print("THROUGHPUT,{d},{d},{d},{d},{d},{d},{d},{d:.3}\n", .{ width, run, total, elapsed, timing.busy, timing.gap, device.memory.peak, rate });
            }
        }
    }
};
