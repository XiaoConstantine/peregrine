//! CPU oracle client for scripts/check-glimmer-inputs. Use a fixed template date.
const std = @import("std");
const glimmer = @import("glimmer_chat.zig");
const image = @import("model/glimmer/image.zig");

// The CPU-only oracle generates PNGs with dimensions that are exact
// multiples of 28. Test rendering independently of Pillow and the encoder.
fn fixtureGrid(bytes: []const u8, kind: image.Kind, _: u32) !image.Grid {
    if (kind != .png or bytes.len < 24) return error.InvalidImage;
    const width = std.mem.readInt(u32, bytes[16..20], .big);
    const height = std.mem.readInt(u32, bytes[20..24], .big);
    if (width % 28 != 0 or height % 28 != 0) return error.InvalidImage;
    return .{ .width = width, .height = height, .cols = width / 28, .rows = height / 28 };
}
const Tokenizer = @import("model/tokenizer.zig").Tokenizer;

const decisions = @import("model/glimmer/decision.zig");
const systemone = @import("systemone.zig");
const api = @import("api/response.zig");
const config = @import("model/glimmer/config.zig");
const weights = @import("model/glimmer/weights.zig");
const Repository = @import("model/safetensors.zig").Repository;
pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 3) return error.Usage;
    if (std.mem.eql(u8, args[1], "inspect")) {
        const bits = try config.detect(a, io, args[2]);
        var repo = try Repository.open(a, io, args[2]);
        defer repo.deinit();
        std.debug.print("target {s} {any}\n", .{ @tagName(bits), try weights.inspect(&repo, bits, weights.Target) });
        if (args.len == 4) {
            try config.verifyDraft(a, io, args[3]);
            var draft = try Repository.openSingle(a, io, args[3]);
            defer draft.deinit();
            std.debug.print("draft {any}\n", .{try weights.inspect(&draft, .q8, weights.Draft)});
        }
        return;
    }
    var template = try glimmer.Template.load(a, io, args[1]);
    defer template.deinit();
    var tok = try Tokenizer.loadGlimmer(a, io, args[1]);
    defer tok.deinit();
    var storage: [65536]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &storage);
    const w = &stdout.interface;
    // The decision fixtures exercise the production split-tokenization
    // path. No model repository is opened outside the inspect command.
    api.served = api.glimmer_q8;
    var labels: ?decisions.Labels = null;
    for (args[2..]) |file| {
        const json = try std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(32 << 20));
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
        if (root != .object) return error.InvalidRequestJson;
        if (root.object.contains("questions")) {
            if (labels == null) labels = try decisions.labelIds(a, &tok);
            var req = try systemone.parseUser(a, json, api.isServedModelId);
            defer req.deinit();
            const input = try decisions.prepare(a, &tok, &template, &req, config.context, null);
            try std.json.Stringify.value(.{
                .labels = labels.?,
                .prefix = input.storage[0..input.prefix_tokens],
                .suffixes = input.suffixes,
                .tokens = input.input_tokens,
            }, .{}, w);
            try w.writeByte('\n');
            continue;
        }
        var images = image.List{ .a = a, .probe = fixtureGrid };
        defer images.deinit();
        const prompt = try glimmer.renderWithImages(a, &root.object, &template, "2026-12-22", &images);
        const ids = try tok.encode(a, prompt.text);
        try std.json.Stringify.value(.{ .text = prompt.text, .ids = ids }, .{}, w);
        try w.writeByte('\n');
    }
    try w.flush();
}

test {
    _ = @import("server/glimmer_output.zig");
    _ = @import("server/glimmer_batch.zig");
    _ = @import("model/glimmer/draft.zig");
    _ = @import("model/glimmer/generate.zig");
    _ = @import("model/glimmer/state.zig");
    _ = @import("model/glimmer/kernels.zig");
    _ = weights;
    _ = config;
    _ = @import("model/glimmer/format.zig");
    _ = @import("api/request.zig");
    _ = @import("api/responses.zig");
    _ = @import("api/messages.zig");
    _ = @import("model/tokenizer.zig");
}
