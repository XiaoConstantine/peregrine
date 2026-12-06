//! Greedy argmax helpers for Kestrel-style q4 lm-head partial maxima on the GPU.

const std = @import("std");
const metal = @import("../runtime/metal.zig");

const q4_affine_fast_argmax_outputs_per_partial: u32 = 8;
const argmax_pairs_threads: u32 = 256;

pub fn q4AffineFastArgmaxPartialCount(vocab_size: u32) !u32 {
    if (vocab_size == 0 or vocab_size % q4_affine_fast_argmax_outputs_per_partial != 0) return error.UnsupportedQuantization;
    return vocab_size / q4_affine_fast_argmax_outputs_per_partial;
}

pub fn encodePairsF32U32(
    ws: *metal.Workspace,
    pipeline: metal.Pipeline,
    input_values: metal.Buffer,
    input_indices: metal.Buffer,
    output_index: metal.Buffer,
    pair_count: u32,
) !void {
    if (pair_count == 0) return error.InvalidArgmaxInput;
    const values_bytes = std.math.mul(usize, @as(usize, pair_count), @sizeOf(f32)) catch return error.ContextSizeOverflow;
    if (input_values.length < values_bytes) return error.InputBufferTooSmall;
    const indices_bytes = std.math.mul(usize, @as(usize, pair_count), @sizeOf(u32)) catch return error.ContextSizeOverflow;
    if (input_indices.length < indices_bytes) return error.InputBufferTooSmall;
    if (output_index.length < @sizeOf(u32)) return error.OutputBufferTooSmall;
    const pair_count_buf = try ws.u32buf(pair_count);
    try ws.cmd.dispatch1DWithThreadgroup(
        pipeline,
        &.{ input_values, input_indices, output_index, pair_count_buf },
        @as(usize, argmax_pairs_threads),
        @as(usize, argmax_pairs_threads),
    );
}

test "argmax pairs breaks ties toward the smaller token id" {
    var device = metal.Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var library = try device.loadDefaultLibrary();
    defer library.destroy();
    var pipeline = try device.createPipeline(library, "argmax_pairs_f32_u32");
    defer pipeline.destroy();

    // Pair p holds the max of lm-head rows 8p..8p+7, so its id grows with p.
    // Pairs 128 and 256 tie; one thread strides over pair 256 and another
    // over pair 128, so the reduction tree must compare ids, not slots.
    const pair_count = 300;
    var values = try device.createSharedBuffer(pair_count * @sizeOf(f32));
    defer values.destroy();
    var indices = try device.createSharedBuffer(pair_count * @sizeOf(u32));
    defer indices.destroy();
    var output = try device.createSharedBuffer(@sizeOf(u32));
    defer output.destroy();
    for (values.slice(f32)[0..pair_count], indices.slice(u32)[0..pair_count], 0..) |*v, *i, p| {
        v.* = -1.0;
        i.* = @intCast(p * 8 + 3);
    }
    values.slice(f32)[128] = 23.875;
    values.slice(f32)[256] = 23.875;

    var pool: metal.ScratchPool = .{};
    defer pool.deinit();
    var ws = try metal.Workspace.beginWithScratchPool(&device, &queue, &pool);
    try encodePairsF32U32(&ws, pipeline, values, indices, output, pair_count);
    try ws.commitAndWait();
    try std.testing.expectEqual(@as(u32, 128 * 8 + 3), output.slice(u32)[0]);
}
