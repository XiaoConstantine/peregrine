//! In-process Glimmer vision runtime. A text-only build has no interpreter
//! dependency. Only the embedded code and the build-time package path run.
const std = @import("std");
const build = @import("build_options");
const image = @import("image.zig");
const c = @import("config.zig");
const st = @import("../safetensors.zig");
const A = std.mem.Allocator;
const S = []const u8;
const enabled = build.glimmer_vision;
pub const layers = 50;

extern fn prg_vision_init([*:0]const u8, [*:0]const u8, [*:0]const u8) c_int;
extern fn prg_vision_deinit() void;
extern fn prg_vision_config([*]const u8, usize, [*]const u8, usize) c_int;
extern fn prg_vision_probe([*]const u8, usize, c_int, u32, *[4]u32) c_int;
extern fn prg_vision_mlx(usize) c_int;
extern fn prg_vision_weight([*]const u8, usize, u32, u32, [*]const u8, usize) c_int;
extern fn prg_vision_call([*:0]const u8) c_int;
extern fn prg_vision_prepare([*]const u8, usize, c_int, u32, u32, u32) c_int;
extern fn prg_vision_layers(u32, u32) c_int;
extern fn prg_vision_finish([*]u8, usize) c_int;

fn init() !void {
    if (!enabled) {
        std.log.err("--glimmer-vision needs a vision build. Use ./peregrine serve --model glimmer --glimmer-vision or build with -Dvision-python=/absolute/path/to/python.", .{});
        return error.VisionNotBuilt;
    }
    if (prg_vision_init(build.vision_home, build.vision_packages, @embedFile("vision.py")) == 0) {
        std.log.err("Cannot start the local image processor. Check NumPy and Pillow in {s}.", .{build.vision_packages});
        return error.VisionUnavailable;
    }
}

/// Validate the configuration and tile layout before loading the text
/// model. No Python imports happen in a text-only invocation.
pub fn open(a: A, io: std.Io, path: S, repo: *const st.Repository) !void {
    try init();
    errdefer close();
    var dir = try std.Io.Dir.openDirAbsolute(io, path, .{});
    defer dir.close(io);
    const config = try dir.readFileAlloc(io, "config.json", a, .limited(4 << 20));
    defer a.free(config);
    const proc = dir.readFileAlloc(io, "processor_config.json", a, .limited(1 << 20)) catch |err| {
        std.log.err("Glimmer vision requires processor_config.json in {s}.", .{path});
        return err;
    };
    defer a.free(proc);
    if (!enabled or prg_vision_config(config.ptr, config.len, proc.ptr, proc.len) == 0) return error.UnsupportedVisionConfig;
    var it = repo.tensors.iterator();
    var count: usize = 0;
    var size: usize = 0;
    while (it.next()) |entry| {
        if (!isImageWeight(entry.key_ptr.*)) continue;
        size = try std.math.add(usize, size, try length(entry.value_ptr.*));
        count += 1;
    }
    if (count != 809 or size != image.weight_bytes) return error.InvalidVisionWeights;
}

fn isImageWeight(key: S) bool {
    for ([_]S{ "vision_tower.", "vision_projection.", "vision_adapter." }) |stem| {
        if (std.mem.startsWith(u8, key, stem)) return true;
    }
    return false;
}

const largest = c.dim * 4096 * 2;

fn length(info: st.TensorInfo) !usize {
    if (info.dtype != .bf16 or info.shape.len == 0 or info.shape.len > 2) return error.InvalidVisionWeights;
    var n: usize = 2;
    for (info.shape) |width| {
        if (width == 0 or width > 8960) return error.InvalidVisionWeights;
        n *= width;
    }
    if (n > largest or info.end -| info.begin != n) return error.InvalidVisionWeights;
    return n;
}

/// Called only after the joint memory check. Stream one tensor at a time,
/// without mapping a second model or importing checkpoint-provided code.
pub fn load(a: A, repo: *const st.Repository) !void {
    if (!enabled) return error.VisionNotBuilt;
    if (prg_vision_mlx(image.weight_bytes + image.encoder_scratch) == 0) {
        std.log.err("Cannot start the image encoder. Check MLX in {s}.", .{build.vision_packages});
        return error.VisionUnavailable;
    }
    const buf = try a.alloc(u8, largest);
    defer a.free(buf);
    var it = repo.tensors.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        if (!isImageWeight(key)) continue;
        const info = entry.value_ptr.*;
        const data = buf[0..try length(info)];
        try repo.readInto(info, data);
        const shape = info.shape;
        if (prg_vision_weight(key.ptr, key.len, @intCast(shape[0]), if (shape.len == 2) @intCast(shape[1]) else 0, data.ptr, data.len) == 0)
            return error.InvalidVisionWeights;
    }
    if (prg_vision_call("ready") == 0) return error.InvalidVisionWeights;
}

pub fn close() void {
    if (enabled) prg_vision_deinit();
}

pub fn probe(bytes: S, kind: image.Kind, budget: u32) !image.Grid {
    if (!enabled) return error.VisionDisabled;
    var data: [4]u32 = undefined;
    return switch (prg_vision_probe(bytes.ptr, bytes.len, @intFromBool(kind == .jpeg), budget, &data)) {
        1 => .{ .width = data[0], .height = data[1], .cols = data[2], .rows = data[3] },
        -1 => error.ImageTooLarge,
        else => error.InvalidImage,
    };
}

/// Only one image may be in flight from prepare to clear. Probe is safe
/// during that time. All GPU stages evaluate completely before returning.
pub fn prepare(im: image.Image) !void {
    if (!enabled) return error.VisionDisabled;
    const g = im.key.grid;
    if (prg_vision_prepare(im.bytes.ptr, im.bytes.len, @intFromBool(im.kind == .jpeg), g.cols, g.rows, im.budget) == 0) return error.InvalidImage;
}

pub fn clear() void {
    if (enabled) _ = prg_vision_call("clear");
}

pub fn stage(index: usize, dst: []u8) !void {
    if (!enabled) return error.VisionDisabled;
    const ok = switch (index) {
        0 => prg_vision_call("begin"),
        1...layers => prg_vision_layers(@intCast(index - 1), @intCast(index)),
        layers + 1 => prg_vision_finish(dst.ptr, dst.len),
        else => unreachable,
    };
    if (ok == 0) return error.ImageEncoderFailed;
}

test "Glimmer image optional runtime probes and decodes a synthetic PNG without a GPU" {
    if (!enabled) return error.SkipZigTest;
    try init();
    defer close();
    const encoded = "iVBORw0KGgoAAAANSUhEUgAAADkAAAAdCAIAAACfR1PyAAAATElEQVR4nNXOQREAIAzAsFINKEET/jWgYS+uUZC1zyVCOqRDOqRDOqRDOqRDOqRDOqRDOqRDOqRDOqRDOqRDOqRDOqRDOqRDOvwdGHg4HQDkGUXKTwAAAABJRU5ErkJggg==";
    var data: [try std.base64.standard.Decoder.calcSizeForSlice(encoded)]u8 = undefined;
    try std.base64.standard.Decoder.decode(&data, encoded);
    try std.testing.expectError(error.InvalidImage, probe(&data, .jpeg, image.max_tokens));
    const g = try probe(&data, .png, image.max_tokens);
    try std.testing.expectEqual(image.Grid{ .width = 57, .height = 29, .cols = 2, .rows = 1 }, g);
    try prepare(.{ .kind = .png, .bytes = &data, .key = .{ .grid = g, .digest = undefined } });
    clear();
    const reduced = try probe(&data, .png, 1);
    try std.testing.expectEqual(image.Grid{ .width = 57, .height = 29, .cols = 1, .rows = 1 }, reduced);
    try prepare(.{ .kind = .png, .bytes = &data, .budget = 1, .key = .{ .grid = reduced, .digest = undefined } });
    clear();
    try std.testing.expectError(error.InvalidImage, prepare(.{ .kind = .png, .bytes = &data, .budget = 1, .key = .{ .grid = g, .digest = undefined } }));
    data[35] ^= 1;
    try std.testing.expectError(error.InvalidImage, probe(&data, .png, image.max_tokens));
}
