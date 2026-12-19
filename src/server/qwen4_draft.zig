//! Optional Qwen4 draft discovery and admission. Only the source launcher
//! downloads files. The native server can also find a previously cached pin.
const std = @import("std");
const metal = @import("../runtime/metal.zig");
const qwen4 = @import("../model/qwen4/model.zig");
const Spec = @import("../model/qwen4/spec.zig").Spec;
const log = std.log.scoped(.peregrine_serve);
const revision = std.mem.trimEnd(u8, @embedFile("../model/qwen4/dflash-revision.txt"), "\r\n");
const snapshot = "models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/" ++ revision;

fn env(comptime key: [:0]const u8) ?[]const u8 {
    const value = std.mem.span(std.c.getenv(key) orelse return null);
    return if (value.len == 0) null else value;
}

fn cached(gpa: std.mem.Allocator, io: std.Io) ![]u8 {
    // Same precedence as scripts/peregrine_setup.py. Resolve relative
    // cache roots once, before handing the directory to the weight loader.
    const bases = .{
        .{ "HF_HUB_CACHE", "" },
        .{ "HUGGINGFACE_HUB_CACHE", "" },
        .{ "HF_HOME", "hub" },
        .{ "XDG_CACHE_HOME", "huggingface/hub" },
        .{ "HOME", ".cache/huggingface/hub" },
    };
    inline for (bases) |base| {
        if (env(base[0])) |root| {
            const cwd = if (std.fs.path.isAbsolute(root)) null else try std.process.currentPathAlloc(io, gpa);
            defer if (cwd) |buf| gpa.free(buf);
            return std.fs.path.join(gpa, &.{ cwd orelse "", root, base[1], snapshot });
        }
    }
    return error.NoCacheDirectory;
}

/// 'available' excludes all target settings, including automatic cache space.
pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *qwen4.Model,
    device: *metal.Device,
    queue: *metal.Queue,
    library: metal.Library,
    pieces: []const []const u8,
    requested: ?[]const u8,
    available: u64,
) !?*Spec {
    if (model.resident == null or !model.pipelines.linear.family.m5Ultra()) {
        log.warn("DFlash2 needs native M5 Ultra GPU lookup. Using ordinary decoding.", .{});
        return null;
    }
    if (available < Spec.scratch_reserve) {
        log.warn("Too little spare memory for DFlash2. Keeping the context, batch and prefix cache.", .{});
        return null;
    }
    const automatic = if (requested == null) cached(gpa, io) catch |err| {
        log.warn("Cannot find the DFlash2 cache ({s}). Using ordinary decoding.", .{@errorName(err)});
        return null;
    } else null;
    defer if (automatic) |path| gpa.free(path);
    const path = requested orelse automatic.?;
    std.debug.print("Checking the DFlash2 draft…\n", .{});
    const prior = device.memory.current;
    const engine = Spec.create(gpa, io, model, device, queue, library, path, pieces) catch |err| {
        if (err == error.BufferCreateFailed or err == error.OutOfMemory) {
            log.warn("DFlash2 buffers unavailable. Using ordinary decoding.", .{});
            return null;
        }
        if (requested != null) switch (err) {
            error.FileNotFound, error.NotDir, error.MalformedHeader, error.TruncatedHeader, error.UnexpectedEndOfInput, error.SyntaxError => return error.IncompatibleDFlash2,
            else => return err,
        };
        log.warn("Cached DFlash2 unavailable ({s}). Using ordinary decoding. Check '{s}/model.safetensors' or supply --dflash-dir DIR.", .{ @errorName(err), path });
        return null;
    };
    const bytes = device.memory.current - prior + Spec.scratch_reserve;
    if (bytes > available) {
        engine.destroy();
        log.warn("Too little spare memory for DFlash2. Keeping the context, batch and prefix cache.", .{});
        return null;
    }
    model.speculative_bytes = bytes;
    log.info("Qwen4 DFlash2 draft loaded", .{});
    if (engine.chain.prepared.wide(32)) log.info("Qwen4 wide verifier passed startup checks", .{});
    return engine;
}
