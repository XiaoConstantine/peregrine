//! Replay independently captured mixed inputs, exposing just the committed
//! prefix to the proposal model. Timings here exclude the target verifier.
const std = @import("std");
const metal = @import("runtime/metal.zig");
const safetensors = @import("model/safetensors.zig");
const inv = @import("model/qwen4/inventory.zig");
const weights = @import("model/qwen4/weights.zig");
const q = @import("model/qwen4/model.zig");
const df = @import("model/qwen4/dflash.zig");
const print = std.debug.print;
const Target = struct { first_output_context: u32, greedy: []const u32 };
extern fn prg_chain_qos() c_int;
extern fn prg_chain_clock() u64;

fn replay(io: std.Io, gpa: std.mem.Allocator, d: *metal.Device, queue: *metal.Queue, draft: *df.Draft, root: []const u8, taps: []const u8, label: []const u8, verbose: bool) !void {
    var mem = std.heap.ArenaAllocator.init(gpa);
    defer mem.deinit();
    const a = mem.allocator();
    const file = try std.fmt.allocPrint(a, "{s}/{s}.json", .{ root, label });
    const data = try std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(1 << 20));
    const job = try std.json.parseFromSliceLeaky(Target, a, data, .{ .ignore_unknown_fields = true });
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/{s}.bf16", .{ taps, label }), a, .limited(1 << 26));
    const p = job.first_output_context;
    const truth = job.greedy;
    if (truth.len < 775 or p > 2048 or p == 0 or raw.len < (p + 767) * df.features * 2) return error.InvalidCase;
    var j: u32 = 0;
    var prev: u32 = 0;
    var rounds: u32 = 0;
    var wall: u64 = 0;
    var gpu_ns: u64 = 0;
    var steps: u32 = 0;
    var full: u32 = 0;
    var n: u32 = 0;
    while (j < 767) {
        const here = p + j;
        const next = raw[prev * df.features * 2 .. here * df.features * 2];
        @memcpy(draft.taps.slice(u8)[0..next.len], next);
        const begin = prg_chain_clock();
        const block = try draft.propose(d, queue, truth[j], here, here - prev);
        const ns = prg_chain_clock() - begin;
        var take: u32 = 1;
        for (block.path, 1..) |c, k| {
            if (c.token != truth[j + k]) break;
            take += 1;
        }
        if (rounds >= 3) {
            gpu_ns += block.gpu_ns;
            wall += ns;
            n += 1;
        }
        if (j + 8 <= 767) {
            full += 1;
            steps += take;
        }
        if (verbose) {
            print("PATH,{s},{d},{d},{d},{d}", .{ label, j, take, ns, block.gpu_ns });
            for (block.path) |c| print(",{d},{d:.3}", .{ c.token, c.odds });
            print("\n", .{});
        }
        prev = here;
        j += if (std.c.getenv("DF_ALL") != null) @as(u32, 1) else take;
        rounds += 1;
    }
    print("DRAFT,{s},{d},{d},{d},{d},{d:.4},{d:.4},{d:.4}\n", .{ label, draft.columns, rounds, full, steps, @as(f64, @floatFromInt(steps)) / @as(f64, @floatFromInt(full)), @as(f64, @floatFromInt(wall)) / @as(f64, @floatFromInt(n)) / 1e6, @as(f64, @floatFromInt(gpu_ns)) / @as(f64, @floatFromInt(n)) / 1e6 });
}

pub fn main(init: std.process.Init) !void {
    if (prg_chain_qos() != 0) return error.ThreadQoS;
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 6) return error.NeedTargetDraftGoldenTapsLabel;
    const gpa = init.gpa;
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
    var m = try q.Model.init(&d, lib, &w, &repo, 32768);
    defer m.deinit();
    const pool = try a.create(metal.ScratchPool);
    pool.* = .{};
    defer pool.deinit();
    var draft: df.Draft = undefined;
    {
        var drafter = try safetensors.Repository.openSingle(gpa, init.io, args[2]);
        defer drafter.deinit();
        try draft.init(&m, &d, lib, pool, &drafter);
    }
    defer draft.deinit();
    try draft.prepare(&d, &queue);
    const trace = std.c.getenv("DF_TRACE") != null;
    for (args[5..]) |label| try replay(init.io, gpa, &d, &queue, &draft, args[3], args[4], label, trace);
    print("DONE\n", .{});
}
