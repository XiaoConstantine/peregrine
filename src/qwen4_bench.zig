//! Time Model.prefill with the real checkpoint and a fresh state per run.
//! Step the last prompt token outside the timer to check the first result.
//! Then time 128 tokens of serial and pipelined decode from the same prompt.
const std = @import("std");
const metal = @import("runtime/metal.zig");
const safetensors = @import("model/safetensors.zig");
const inventory = @import("model/qwen4/inventory.zig");
const weights = @import("model/qwen4/weights.zig");
const qwen4 = @import("model/qwen4/model.zig");
const ple = @import("model/qwen4/ple.zig");
const Tokenizer = @import("model/tokenizer.zig").Tokenizer;
const Stream = @import("model/qwen4/test_inputs.zig").Stream;
const Timestamp = std.Io.Timestamp;
const print = std.debug.print;
const max_tokens = @import("model/state.zig").MAX_CONTEXT_TOKENS;
const decode_tokens = 128;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 4) {
        print("usage: zig build bench-qwen4 -Doptimize=ReleaseFast -- DIR RUNS (ROWS [ROWS ...] | --prompt-file FILE)\n", .{});
        return error.Usage;
    }
    const runs = try std.fmt.parseInt(u16, args[2], 10);
    if (runs == 0) return error.Usage;
    const times = try arena.alloc(f64, runs);
    const gpa = init.gpa;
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
    var model: qwen4.Model = .{
        .weights = &w,
        .embed = try qwen4.Embed.init(&repo),
        .tables = try ple.tables(&repo),
        .pipelines = try qwen4.Pipelines.init(&device, library),
    };
    defer model.pipelines.deinit();
    const pool = try arena.create(metal.ScratchPool);
    pool.* = .{};
    defer pool.deinit();
    const pools = try arena.create([2]metal.ScratchPool);
    pools.* = .{ .{}, .{} };
    defer for (pools) |*pl| pl.deinit();
    var arch: [64]u8 = undefined;
    const f = model.pipelines.linear.family;
    print("GPU {s}, dispatch generation {d} class {c}, {d} runs after warmup\n", .{ device.architecture(&arch), f.gen, f.class, runs });
    // Reserve room for decode and check the row count before computing
    // rows + 1 or allocating the synthetic prompt.
    const max_prompt = @min(model.maxCapacity(&device), max_tokens) -| decode_tokens;
    if (prompt) |ids| {
        if (ids.len > max_prompt) return error.InvalidRows;
        return measure(init.io, &device, &queue, pool, pools, &model, ids, times);
    }
    for (args[3..]) |arg| {
        const rows = try std.fmt.parseInt(u32, arg, 10);
        if (rows == 0 or rows >= max_prompt) return error.InvalidRows;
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
    for (0..2) |mode| for (0..2) |_| {
        var state = try model.initState(device, rows + 1 + decode_tokens);
        defer state.deinit();
        // prefill already leaves the last token for step or decode.
        try model.prefill(device, queue, &state, ids);
        if (state.pos != rows) return error.IncompletePrefill;
        var gen: struct {
            out: *[decode_tokens]u32,
            n: usize = 0,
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
        } else try model.decode(device, queue, pools, &state, ids[rows], &gen);
        const ns = start.durationTo(Timestamp.now(io, .awake)).toNanoseconds();
        if (gen.n != decode_tokens or gen.out[0] != next) return error.InconsistentDecode;
        ms_per_token[mode] = @as(f64, @floatFromInt(ns)) / 1e6 / decode_tokens;
        std.crypto.hash.sha2.Sha256.hash(state.logits.slice(u8), &logits[mode], .{});
    };
    if (!std.mem.eql(u32, &tokens[0], &tokens[1]) or !std.mem.eql(u8, &logits[0], &logits[1])) return error.InconsistentDecode;
    print("  decode {d} tokens: {d:.3} ms/token step by step, {d:.3} pipelined ({d:.1} tok/s), logits={x}\n", .{
        decode_tokens, ms_per_token[0], ms_per_token[1], 1e3 / ms_per_token[1], &logits[1],
    });
}
