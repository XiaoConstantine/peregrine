//! Optional wide verifier. Check cooperative tensor coordinates, edge
//! exponents and the exact/repair boundary once on the active device.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");

pub const Wide = struct {
    pack: metal.Pipeline,
    project: metal.Pipeline,

    pub fn init(d: *metal.Device, lib: metal.Library, queue: *metal.Queue, vector_pack: metal.Pipeline, vector_project: metal.Pipeline) !Wide {
        var pack = try d.createPipeline(lib, "verify_prepare_wide");
        errdefer pack.destroy();
        var project = try d.createPipeline(lib, "verify_project_wide");
        errdefer project.destroy();
        if (project.maxThreads() < 1024) return error.UnsupportedVerifier;
        var probe = try d.createPipeline(lib, "verify_probe_wide");
        defer probe.destroy();
        try check(d, queue, pack, probe, project, vector_pack, vector_project);
        return .{ .pack = pack, .project = project };
    }

    pub fn deinit(self: *Wide) void {
        self.project.destroy();
        self.pack.destroy();
    }

    // VerifyInput contains 512 BF16s, 32 FP32s and four mask/padding words.
    const stride = 292;
    pub fn bytes(width: u32) usize {
        return @as(usize, width / 16) * stride * 4;
    }

    const k = 2048;
    const masks = [_]u32{ 0, 1, 0x80000000, 0x80000001, 0xff7fffff, 0xffffffff, 0x5410a012, 0x55aaaa55 };

    fn check(d: *metal.Device, queue: *metal.Queue, pack: metal.Pipeline, probe: metal.Pipeline, project: metal.Pipeline, vector_pack: metal.Pipeline, vector_project: metal.Pipeline) !void {
        var x = try d.createSharedBuffer(32 * k * 2);
        defer x.destroy();
        const channels = 32;
        var w = try d.createSharedBuffer(channels * k / 2);
        defer w.destroy();
        var inputs = try d.createSharedBuffer(bytes(k));
        defer inputs.destroy();
        var result = try d.createSharedBuffer(16 * 32 * (k / 16) * 4);
        defer result.destroy();
        @memset(result.slice(u32), 0x7fc00000);

        // In units of 2^(e-127), fifteen values near one give a
        // maximum same-sign mass in [8,16). An odd mantissa nine
        // exponents lower is just inside the certificate. Vary its
        // position, sign and distance across the edge of the bound.
        for (x.slice(u16), 0..) |*v, idx| {
            const t = idx / k;
            const s = idx % k / 16;
            const j = idx % 16;
            if (s == 0) {
                v.* = if (t < 16 or j % 2 == 0) 0x8000 else 0;
                continue;
            }
            const bad = masks[s % masks.len] >> @intCast(t) & 1 != 0;
            const e: u16 = switch (s / 8 % 4) {
                0 => 127,
                1 => 73,
                2 => if (bad) 190 else 189,
                else => 189,
            };
            const shift: u16 = if (!bad or s / 8 % 4 == 2) 9 else if (s / 8 % 4 == 3) 23 else 10;
            const small = j == (s + 3 * t) % 16;
            const exp = if (small) e - shift else e;
            // Reverse all signs halfway through the input. Exercise the
            // mass bound with either polarity dominant at each edge.
            const negative = t % 4 != 0 and (j * 3 + t + s) % 7 < 3;
            const sign: u16 = if (negative != (s >= k / 32)) 0x8000 else 0;
            const fraction: u16 = if (small) @intCast(2 * ((t + s) % 64) + 1) else @intCast((t + s + 5 * j) % 6);
            v.* = sign | (exp << 7) | fraction;
        }
        for (w.slice(u8), 0..) |*v, i| {
            v.* = if (i < k / 2) 0xff else @truncate((i * 157 + (i / (k / 2)) * 37) ^ (i >> 3));
        }

        // Also exercise the actual projection pipelines, including
        // multiple K blocks, affine terms and the final SIMD reduction.
        var sc = try d.createSharedBuffer(channels * k / 64 * 2);
        defer sc.destroy();
        var bi = try d.createSharedBuffer(sc.length);
        defer bi.destroy();
        for (sc.slice(u16), bi.slice(u16), 0..) |*scale, *bias, i| {
            scale.* = @intCast(0x3a00 + (31 * i) % 511);
            bias.* = @intCast(0xbd00 + (73 * i) % 511);
        }
        var expected_y = try d.createSharedBuffer(channels * 32 * 2);
        defer expected_y.destroy();
        var y = try d.createSharedBuffer(expected_y.length);
        defer y.destroy();
        var pool: metal.ScratchPool = .{};
        defer pool.deinit();
        // Compare a padded odd tail and a full tile. The full input also
        // feeds the raw-dot check, before the BF16 output conversion.
        for ([_]u32{ 17, 32 }) |count| {
            @memset(y.slice(u16), 0x7fc0);
            @memset(expected_y.slice(u16), 0xffff);
            var ws = try metal.Workspace.beginConcurrentWithScratchPool(d, queue, &pool);
            {
                errdefer ws.abort();
                const width = try ws.u32buf(k);
                const n = try ws.u32buf(channels);
                const rows = try ws.u32buf(count);
                const vec = try ws.scratch((k / 16) * 1152);
                try ws.cmd.dispatch1DWithThreadgroup(vector_pack, &.{ x, vec }, count * k / 16, 64);
                try ws.cmd.dispatch1DWithThreadgroup(pack, &.{ x, inputs, width, rows }, k / 16 * 32, 32);
                ws.barrier();
                if (count == 32) try ws.cmd.dispatch1DWithThreadgroup(probe, &.{ w, inputs, result, width }, k / 16 * 32, 32);
                try ws.cmd.dispatch1DWithThreadgroup(project, &.{ w, sc, bi, inputs, y, width, n, rows }, channels / 16 * 1024, 1024);
                try @import("gpu.zig").dispatchRows(&ws, vector_project, &.{ w, sc, bi, vec, expected_y, width, n, rows }, channels / 2 * 32, 64, (count + 3) / 4);
            }
            try ws.commitAndWait();
            const valid = count * channels;
            if (!std.mem.eql(u16, y.slice(u16)[0..valid], expected_y.slice(u16)[0..valid])) return error.WideProjectionMismatch;
            for (y.slice(u16)[valid..]) |v| if (v != 0x7fc0) return error.WidePaddingWrite;
        }
        for (0..k / 16) |s| {
            if (inputs.slice(u32)[s * stride + 288] != masks[s % masks.len]) return error.WideGuardMismatch;
        }
        // Compare unrounded dots. Each nibble product is exactly
        // representable. Retain the original 4-by-4 addition tree.
        for (result.slice(f32), 0..) |got, i| {
            const row = i / (32 * k / 16);
            const token = i / (k / 16) % 32;
            const slot = i % (k / 16);
            var expected: f32 = 0;
            for (0..4) |g| {
                var part: f32 = 0;
                for (0..4) |j| {
                    const at = slot * 16 + g * 4 + j;
                    const packed_w = w.slice(u8)[(row * k + at) / 2];
                    const nibble = (packed_w >> @intCast(at % 2 * 4)) & 15;
                    const bits = @as(u32, x.slice(u16)[token * k + at]) << 16;
                    part += @as(f32, @bitCast(bits)) * @as(f32, @floatFromInt(nibble));
                }
                expected += part;
            }
            if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(expected))) return error.WideDotMismatch;
        }
    }
};
