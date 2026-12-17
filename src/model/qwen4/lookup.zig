//! Optional resident copies of the input and n-gram tables. A decode step
//! consumes the previous command's [token, previous, older] and produces
//! the same triple for its successor, without a host read between them.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const inv = @import("inventory.zig");
const ple = @import("ple.zig");
const gpu = @import("gpu.zig");

const Params = extern struct {
    multipliers: [3]u64,
    rows: [inv.ngram_heads]u32,
    offsets: [inv.ngram_heads]u32,
    eos: u32,
};

const layout = blk: {
    var p: Params = .{ .multipliers = ple.multipliers, .rows = undefined, .offsets = undefined, .eos = ple.eos };
    var total: u32 = 0;
    for (inv.ngram_table_rows, 0..) |rows, i| {
        p.rows[i] = @intCast(rows);
        p.offsets[i] = total;
        total += @intCast(rows);
    }
    break :blk .{ .params = p, .rows = @as(usize, total) };
};

const sizes = [_]usize{
    inv.vocab * (inv.hidden / 2),
    inv.vocab * (inv.hidden / 64 * 2),
    inv.vocab * (inv.hidden / 64 * 2),
    layout.rows * 64,
    layout.rows * 4,
    layout.rows * 4,
};

pub const bytes = blk: {
    var sum: u64 = 0;
    for (sizes) |n| sum += n;
    break :blk sum;
};

pub const Tables = struct {
    buffers: [sizes.len]metal.Buffer,
    lookup: metal.Pipeline,
    prompt: metal.Pipeline,

    pub fn init(device: *metal.Device, library: metal.Library, embed: [3][]const u8, tables: *const [inv.ngram_heads]ple.Table) !Tables {
        var result: Tables = undefined;
        result.lookup = try device.createPipelineWithBoolConstants(library, "qwen4_lookup", &.{.{ .index = 6, .value = true }});
        errdefer result.lookup.destroy();
        result.prompt = try device.createPipelineWithBoolConstants(library, "qwen4_lookup", &.{.{ .index = 6, .value = false }});
        errdefer result.prompt.destroy();
        // Allocate all six buffers before paging in any of the tables.
        for (&result.buffers, sizes, 0..) |*buf, length, i| {
            errdefer for (result.buffers[0..i]) |*b| b.destroy();
            buf.* = try device.createSharedBuffer(length);
        }
        for (result.buffers[0..3], embed) |buf, src| @memcpy(buf.slice(u8), src);
        // Concatenate the heads in each resource. Their three columns have
        // identical row offsets, and the shader only needs three bindings.
        for (tables, layout.params.offsets) |t, start| {
            for (result.buffers[3..], [_][]const u8{ t.weight, t.scales, t.biases }, [_]usize{ 64, 4, 4 }) |buf, src, width| {
                @memcpy(buf.slice(u8)[@as(usize, start) * width ..][0..src.len], src);
            }
        }
        return result;
    }

    pub fn deinit(self: *Tables) void {
        for (&self.buffers) |*b| b.destroy();
        self.prompt.destroy();
        self.lookup.destroy();
    }

    /// Upload just the checked token IDs and two predecessors. Keep the
    /// gathered rows in a private buffer until the PLE layer consumes them.
    pub fn encodePrompt(self: *const Tables, ws: *metal.Workspace, history: [2]u32, ids: []const u32, hyper: metal.Buffer, staged: metal.Buffer) !void {
        return self.encodePromptAt(ws, history, ids, hyper, staged, 0);
    }

    pub fn encodePromptAt(self: *const Tables, ws: *metal.Workspace, history: [2]u32, ids: []const u32, hyper: metal.Buffer, staged: metal.Buffer, start: u32) !void {
        const input = try ws.constant((ids.len + 2) * @sizeOf(u32));
        const tokens = input.slice(u32);
        tokens[0..2].* = history;
        @memcpy(tokens[2..], ids);
        if (start == 0) return self.encodeIds(ws, input, @intCast(ids.len), hyper, staged);
        // The two preceding tokens belong to this prompt. Offset only the
        // output bindings, so no n-gram straddles a prompt boundary.
        const args = self.buffers ++ [_]metal.Buffer{ input, hyper, staged, try ws.valueBuf(Params, layout.params) };
        var bindings: [args.len]metal.IndexedBuffer = undefined;
        for (args, 0..) |b, i| bindings[i] = .{ .index = i, .buffer = b };
        bindings[7].offset = start * inv.hc_dim * 2;
        bindings[8].offset = start * @sizeOf(ple.Staged);
        try ws.cmd.dispatchThreadgroups3D(self.prompt, &bindings, .{ .x = inv.hidden / 2 / 32, .y = ids.len }, .{ .x = 32 });
        ws.barrier();
    }
    pub fn encodeIds(self: *const Tables, ws: *metal.Workspace, input: metal.Buffer, n: u32, hyper: metal.Buffer, staged: metal.Buffer) !void {
        const args = self.buffers ++ [_]metal.Buffer{ input, hyper, staged, try ws.valueBuf(Params, layout.params) };
        try gpu.dispatchRows(ws, self.prompt, &args, inv.hidden / 2, 32, n);
        ws.barrier();
    }

    pub fn encode(self: *const Tables, ws: *metal.Workspace, input: metal.Buffer, next: metal.Buffer, hyper: metal.Buffer) !metal.Buffer {
        const staged = try ws.scratch(@sizeOf(ple.Staged));
        try self.encodeRow(ws, input, next, hyper, staged, 0);
        ws.barrier();
        return staged;
    }

    pub fn encodeRow(self: *const Tables, ws: *metal.Workspace, input: metal.Buffer, next: metal.Buffer, hyper: metal.Buffer, staged: metal.Buffer, row: usize) !void {
        const args = self.buffers ++ [_]metal.Buffer{ input, hyper, staged, try ws.valueBuf(Params, layout.params), next };
        try gpu.dispatchRow(ws, self.lookup, row, &args, &.{ 0, 0, 0, 0, 0, 0, 0, inv.hc_dim * 2, @sizeOf(ple.Staged), 0, 0 }, inv.hidden / 2, 32);
    }
};
