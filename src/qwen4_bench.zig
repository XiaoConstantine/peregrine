//! Time Model.prefill with the real checkpoint and a fresh state per run.
//! The last prompt token goes through step outside the timer as in serve.
const std = @import("std");
const metal = @import("runtime/metal.zig");
const safetensors = @import("model/safetensors.zig");
const inventory = @import("model/qwen4/inventory.zig");
const weights = @import("model/qwen4/weights.zig");
const qwen4 = @import("model/qwen4/model.zig");
const ple = @import("model/qwen4/ple.zig");
const Stream = @import("model/qwen4/test_inputs.zig").Stream;
const Timestamp = std.Io.Timestamp;
const print = std.debug.print;
const max_tokens = @import("model/state.zig").MAX_CONTEXT_TOKENS;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 4) {
        print("usage: zig build bench-qwen4 -Doptimize=ReleaseFast -- DIR RUNS ROWS [ROWS ...]\n", .{});
        return error.Usage;
    }
    const runs = try std.fmt.parseInt(u16, args[2], 10);
    if (runs == 0) return error.Usage;
    const times = try arena.alloc(f64, runs);
    const gpa = init.gpa;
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
    var arch: [64]u8 = undefined;
    const f = model.pipelines.linear.family;
    print("GPU {s}, dispatch generation {d} class {c}, {d} runs after warmup\n", .{ device.architecture(&arch), f.gen, f.class, runs });
    for (args[3..]) |arg| {
        const rows = try std.fmt.parseInt(u32, arg, 10);
        // The server's limit too; past it, attention sizes overflow u32.
        if (rows == 0 or rows >= @min(model.maxCapacity(&device), max_tokens)) return error.InvalidRows;
        const ids = try gpa.alloc(u32, rows + 1);
        defer gpa.free(ids);
        var stream: Stream = .{ .s = 42 };
        for (ids) |*id| id.* = @intCast(stream.next() % 32000);
        var reference: [32]u8 = undefined;
        var next: u32 = undefined;
        for (0..times.len + 1) |i| {
            var state = try model.initState(&device, rows + 1);
            defer state.deinit();
            const start = Timestamp.now(init.io, .awake);
            try model.prefill(&device, &queue, &state, ids);
            const ns = start.durationTo(Timestamp.now(init.io, .awake)).toNanoseconds();
            if (state.pos != rows) return error.IncompletePrefill;
            next = try model.step(&device, &queue, pool, &state, ids[rows]);
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(state.logits.slice(u8), &digest, .{});
            if (i == 0) {
                reference = digest;
            } else {
                if (!std.mem.eql(u8, &reference, &digest)) return error.InconsistentLogits;
                times[i - 1] = @as(f64, @floatFromInt(ns)) / 1e6;
            }
        }
        std.mem.sort(f64, times, {}, std.sort.asc(f64));
        const ms = (times[(runs - 1) / 2] + times[runs / 2]) / 2;
        print("{d} rows: {d:.3} ms median [{d:.3}, {d:.3}], {d:.1} tok/s, next={d} logits={x}\n", .{
            rows, ms, times[0], times[runs - 1], 1e3 * @as(f64, @floatFromInt(rows)) / ms, next, &reference,
        });
    }
}
