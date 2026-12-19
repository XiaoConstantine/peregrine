//! Timing and correctness are deliberately separate. During timing even
//! the reference token IDs are unavailable. No work is queued across rounds.
const std = @import("std");
const metal = @import("runtime/metal.zig");
const safetensors = @import("model/safetensors.zig");
const inv = @import("model/qwen4/inventory.zig");
const weights = @import("model/qwen4/weights.zig");
const q = @import("model/qwen4/model.zig");
const verify = @import("model/qwen4/chain.zig");
const Hash = std.crypto.hash.sha2.Sha256;
const Timestamp = std.Io.Timestamp;
const print = std.debug.print;
const max_tokens = @import("model/state.zig").MAX_CONTEXT_TOKENS;
const Action = enum { check, time, widths, oracle, stress, interleave, streams };
const Job = struct { label: []const u8, prompt: []const u32, proposals: []const []const u32 };
const Event = struct { result: verify.Result, ns: u64, at: u32, width: u32 };
const App = struct {
    chain: *verify.Chain,
    io: std.Io,
    pool: *metal.ScratchPool,
    gpa: std.mem.Allocator,

    fn elapsed(self: App, t: Timestamp) u64 {
        return @intCast(t.durationTo(Timestamp.now(self.io, .awake)).toNanoseconds());
    }

    fn start(self: App, prompt: []const u32, capacity: u32, state: *q.State) !u32 {
        const c = self.chain;
        state.* = try c.model.initState(c.device, capacity);
        errdefer state.deinit();
        try c.model.prefill(c.device, c.queue, state, prompt);
        return c.model.step(c.device, c.queue, self.pool, state, prompt[prompt.len - 1]);
    }

    fn warm(self: App) !void {
        var state: q.State = undefined;
        var next = try self.start(&.{ 123, 456 }, 512, &state);
        defer state.deinit();
        const dummy = [_]u32{ 2, 9, 100, 733, 124, 786, 4999 };
        for (0..3) |_| for (2..9) |w| {
            const r = try self.chain.verify(&state, next, dummy[0 .. w - 1], w);
            next = r.next[r.accepted - 1];
        };
        _ = try self.chain.finish(&state);
    }

    /// Deliberately change both the packed order and the accepted prefix
    /// on each pass. Compare even discarded rows with a scalar execution
    /// of the divergent suffix. A removed stream must be resumable alone.
    fn interleave(self: App) !void {
        const c = self.chain;
        if (c.mode != .adaptive) return error.AdaptiveModeRequired;
        const gpa = self.gpa;
        const Stream = struct {
            state: q.State,
            scalar: q.State,
            cursor: verify.Cursor = .{},
            anchor: u32,
            ids: [verify.width]u32 = undefined,
            next: [verify.width]u32 = undefined,
            take: usize = 0,
        };
        const positions = [_]u32{ 8, 13, 997, 1021, 2045, 2048, 4093, 8190 };
        const streams = try gpa.alloc(Stream, positions.len);
        defer gpa.free(streams);
        var made: usize = 0;
        defer for (streams[0..made]) |*s| {
            s.state.deinit();
            s.scalar.deinit();
        };
        for (streams, positions) |*s, pos| {
            const ids = try gpa.alloc(u32, pos);
            defer gpa.free(ids);
            var rng = @import("model/qwen4/test_inputs.zig").Stream{ .s = pos + 7 };
            for (ids) |*id| id.* = @intCast(rng.next() % 32000);
            const first = try self.start(ids, pos + 256, &s.state);
            errdefer s.state.deinit();
            s.scalar = try c.model.initState(c.device, pos + 256);
            errdefer s.scalar.deinit();
            var initial = try s.state.snapshot(gpa);
            defer initial.deinit(gpa);
            try s.scalar.restore(&initial);
            s.cursor = .{};
            s.anchor = first;
            made += 1;
        }
        const waves = [_][positions.len]u8{
            .{ 2, 3, 4, 5, 6, 7, 8, 8 }, // fused state, cooperative projection
            .{ 19, 9, 10, 8, 7, 6, 3, 2 },
            .{ 4, 2, 3, 5, 0, 0, 0, 0 }, // fused state, prepared vector projection
            .{ 0, 0, 0, 2, 2, 0, 0, 0 },
            .{ 3, 3, 5, 4, 0, 4, 8, 6 },
            .{ 0, 0, 33, 0, 0, 31, 0, 0 },
            .{ 0, 0, 2, 0, 0, 0, 0, 0 },
            .{ 2, 3, 2, 0, 0, 0, 0, 0 },
            .{ 0, 0, 0, 1, 1, 1, 1, 1 }, // first tokens share one pass
            .{ 1, 0, 0, 3, 0, 6, 0, 0 }, // join an already running group
            .{ 3, 0, 0, 0, 1, 0, 1, 0 },
            .{ 64, 0, 0, 0, 64, 0, 0, 0 }, // full double-width pass
            .{ 15, 1, 2, 7, 12, 8, 5, 47 }, // partial fourth tile
            .{ 0, 1, 0, 0, 2, 0, 0, 3 }, // retain from the last tile
        };
        const row_bytes = inv.vocab * 2;
        const expected = try gpa.alloc(u8, verify.batch_width * row_bytes);
        defer gpa.free(expected);
        var total: usize = 0;
        for (waves, 0..) |lengths, r| {
            var parts: [verify.max_chains]verify.Part = undefined;
            var order: [verify.max_chains]usize = undefined;
            var count: usize = 0;
            var rows: usize = 0;
            for (0..positions.len) |j| {
                const i = (j * 3 + r) % positions.len;
                const n = lengths[i];
                if (n == 0) continue;
                const s = &streams[i];
                const take = switch ((i + r) % 4) {
                    0 => @as(usize, 1),
                    1 => @max(n / 2, 1),
                    2 => @max(n - 1, 1),
                    else => n,
                };
                s.take = take;
                const clipped = (i + 2 * r) % 3 == 0;
                var restore: ?q.Snapshot = null;
                defer if (restore) |*v| v.deinit(gpa);
                var token = s.anchor;
                for (0..n) |k| {
                    if (k == take) {
                        restore = try s.scalar.snapshot(gpa);
                        if (!clipped) token = if (token == 248044) 1 else 248044;
                    }
                    s.ids[k] = token;
                    token = try c.model.step(c.device, c.queue, self.pool, &s.scalar, token);
                    s.next[k] = token;
                    @memcpy(expected[(rows + k) * row_bytes ..][0..row_bytes], s.scalar.logits.slice(u8)[0..row_bytes]);
                }
                if (restore) |*v| {
                    var resumed = try c.model.initState(c.device, s.scalar.capacity);
                    errdefer resumed.deinit();
                    try resumed.restore(v);
                    s.scalar.deinit();
                    s.scalar = resumed;
                }
                s.anchor = s.next[take - 1];
                parts[count] = .{ .state = &s.state, .cursor = &s.cursor, .ids = s.ids[0..n], .limit = if (clipped) take else n };
                order[count] = i;
                count += 1;
                rows += n;
            }
            if (r == 0) {
                try std.testing.expectError(error.DuplicateStream, c.verifyBatch(&.{ parts[0], parts[0] }));
                try std.testing.expectError(error.InvalidBatch, c.verifyBatch(&.{}));
                var too_long = parts[0];
                const over = [_]u32{0} ** (verify.width + 1);
                too_long.ids = &over;
                try std.testing.expectError(error.InvalidBatch, c.verifyBatch(&.{too_long}));
            }
            _ = try c.verifyBatch(parts[0..count]);
            for (order[0..count]) |i| {
                const s = &streams[i];
                if (s.cursor.accepted != s.take or s.state.pos != s.scalar.pos) return error.BadAcceptance;
                for (0..lengths[i]) |k| {
                    const at = s.cursor.first() + k;
                    if (c.next.slice(u32)[at] != s.next[k] or !std.mem.eql(u8, c.rowLogits(at), expected[at * row_bytes ..][0..row_bytes])) {
                        print("Interleaved logits mismatch, wave {d}, stream {d}, row {d}\n", .{ r, i, k });
                        return error.InterleavedMismatch;
                    }
                }
                if (r + 1 < waves.len and waves[r + 1][i] != 0) continue;
                try c.finishPart(&s.state, &s.cursor);
                var a = try s.state.snapshot(gpa);
                defer a.deinit(gpa);
                var b = try s.scalar.snapshot(gpa);
                defer b.deinit(gpa);
                if (!std.mem.eql(u32, &a.history, &b.history) or !std.mem.eql(u8, a.bytes, b.bytes)) return error.StateMismatch;
                const next = try c.model.step(c.device, c.queue, self.pool, &s.state, s.anchor);
                const truth = try c.model.step(c.device, c.queue, self.pool, &s.scalar, s.anchor);
                if (next != truth or !std.mem.eql(u8, s.state.logits.slice(u8)[0..row_bytes], s.scalar.logits.slice(u8)[0..row_bytes])) return error.BadScalarResume;
                s.anchor = truth;
            }
            total += rows;
            print("PACKED,{d},{d},{d},{d}\n", .{ r, count, rows, c.pools[1].retainedBytes() });
        }
        print("PASS {d} interleaved rows, all logits, state and continuation\n", .{total});
    }

    fn oracle(self: App, stress: bool) !void {
        // Cross the single/two-pass boundary, first indexed query,
        // pooled block boundaries and the scalar rank-to-sort switch.
        const c = self.chain;
        const gpa = self.gpa;
        if (stress and c.mode != .adaptive) return error.AdaptiveModeRequired;
        if (stress and !c.prepared.wide(32)) return error.WideVerifierDisabled;
        const max = verify.width;
        const cases_at: []const u32 = if (stress) &.{ 9, 1020, 2045, 4093, 8191, 8194 } else &.{ 0, 9, 1020, 2045, 8191, 8194 };
        for (cases_at) |pos| {
            const cap = pos + 2 * max + 1;
            var rng = @import("model/qwen4/test_inputs.zig").Stream{ .s = 1234 + pos };
            const prompt = try gpa.alloc(u32, pos + 1);
            defer gpa.free(prompt);
            for (prompt) |*v| v.* = @intCast(rng.next() % 32000);
            if (pos > 0) prompt[pos - 1] = 248044; // starts one test with EOS in history
            var main_state = try c.model.initState(c.device, cap);
            defer main_state.deinit();
            try c.model.prefill(c.device, c.queue, &main_state, prompt);
            var prefix = try main_state.snapshot(gpa);
            defer prefix.deinit(gpa);
            var truth: [2 * max + 2]u32 = undefined;
            truth[0] = if (pos == 0) inv.vocab - 1 else prompt[pos];
            const last: usize = if (stress) max else 8;
            const serial_bytes = try gpa.alloc(u8, 2 * last * inv.vocab * 2);
            defer gpa.free(serial_bytes);
            for (0..2 * last) |r| {
                truth[r + 1] = try c.model.step(c.device, c.queue, self.pool, &main_state, truth[r]);
                @memcpy(serial_bytes[r * inv.vocab * 2 ..][0 .. inv.vocab * 2], main_state.logits.slice(u8)[0 .. inv.vocab * 2]);
            }
            var cases: usize = 0;
            var verified: usize = 0;
            var rejects: usize = 0;
            var resumes: usize = 0;
            for (2..last + 1) |w| for (1..w + 1) |good| {
                // Exhaust every width and rejection index at a short prefix.
                // Exercise both ends and a middle cut at routing boundaries.
                if (stress and pos != 9 and w > 8 and good != 1 and good != w / 2 and good != w - 1 and good != w) continue;
                var a = try c.model.initState(c.device, cap);
                defer a.deinit();
                try a.restore(&prefix);
                var proposed = truth[0..max].*;
                if (good < w) {
                    proposed[good] = if (truth[good] != 248044) 248044 else 1;
                    for (good + 1..w) |j| proposed[j] = @intCast(rng.next() % inv.vocab);
                }
                const r = try c.verify(&a, truth[0], proposed[1..w], w);
                if (r.accepted != good or a.pos != pos + good) return error.InjectedReject;
                // Recompute even the divergent suffix with the unmodified
                // serial state machine. Compare every byte, not just argmax.
                {
                    var serial = try c.model.initState(c.device, cap);
                    defer serial.deinit();
                    try serial.restore(&prefix);
                    for (0..w) |j| {
                        const token = try c.model.step(c.device, c.queue, self.pool, &serial, proposed[j]);
                        if (token != r.next[j] or !std.mem.eql(u8, c.rowLogits(j), serial.logits.slice(u8)[0 .. inv.vocab * 2])) {
                            print("serial mismatch pos {d}, width {d}, accepted {d}, slot {d}\n", .{ pos, w, good, j });
                            return error.InjectedMismatch;
                        }
                    }
                }
                verified += w;
                rejects += w - good;
                // Resume immediately from the computed correction. Force
                // an early output limit every other time even if all match.
                const w2 = 2 + ((good + w) % (last - 1));
                const limit = if ((good + w) % 2 == 0) (w2 + 1) / 2 else w2;
                const resumed = try c.verify(&a, r.next[good - 1], truth[good + 1 .. good + w2], limit);
                if (resumed.accepted != limit or a.pos != pos + good + limit) return error.BadResumeCount;
                for (0..w2) |j| {
                    if (resumed.next[j] != truth[good + 1 + j] or !std.mem.eql(u8, c.rowLogits(j), serial_bytes[(good + j) * inv.vocab * 2 ..][0 .. inv.vocab * 2])) return error.BadResume;
                }
                resumes += w2;
                _ = try c.finish(&a);
                // A plain scalar continuation must see exactly the same
                // entire persistent prefix (including unused recent pooled keys).
                var serial = try c.model.initState(c.device, cap);
                defer serial.deinit();
                try serial.restore(&prefix);
                for (0..good + limit) |j| {
                    if (try c.model.step(c.device, c.queue, self.pool, &serial, truth[j]) != truth[j + 1]) return error.SerialTruth;
                }
                var snap = try serial.snapshot(gpa);
                defer snap.deinit(gpa);
                var got = try a.snapshot(gpa);
                defer got.deinit(gpa);
                if (got.pos != snap.pos or !std.mem.eql(u32, &got.history, &snap.history) or !std.mem.eql(u8, got.bytes, snap.bytes)) {
                    print("state mismatch pos {d} width {d} accepted {d} final {d} offset {?d}\n", .{ pos, w, good, got.pos, std.mem.indexOfDiff(u8, got.bytes, snap.bytes) });
                    return error.StateMismatch;
                }
                const input = resumed.next[limit - 1];
                const lhs = try c.model.step(c.device, c.queue, self.pool, &serial, input);
                const rhs = try c.model.step(c.device, c.queue, self.pool, &a, input);
                if (lhs != rhs or !std.mem.eql(u8, a.logits.slice(u8)[0 .. inv.vocab * 2], serial.logits.slice(u8)[0 .. inv.vocab * 2])) return error.BadScalarResume;
                print("CASE,{s},{d},{d},{d},{d},{d},{d},{d}\n", .{ @tagName(c.mode), pos, w, good, w2, limit, a.pos, rhs });
                cases += 1;
            };
            print("ORACLE,{s},{d},{d},{d},{d},{d}\n", .{ @tagName(c.mode), pos, cases, verified, rejects, resumes });
        }
    }

    // Read the plans actually consumed by the grouped kernels, in layer
    // and then unsorted slot order. No reference routes enter this process.
    fn planDigest(self: App, label: []const u8, at: u32, w: usize) !void {
        const c = self.chain;
        if (!c.grouping(w)) return;
        const plans = c.audit_plans orelse return error.MissingPlans;
        var hash = Hash.init(.{});
        var histogram = [_]u32{0} ** 5;
        for (plans) |buf| {
            const words = buf.slice(u32)[0 .. w * 8 * 2];
            hash.update(std.mem.sliceAsBytes(words));
            var rows: usize = 0;
            for (0..w * 8) |i| {
                const n = words[2 * i] >> 8;
                if (n > c.groups.tileFor(w)) return error.BadTileCount;
                rows += n;
                histogram[n] += 1;
            }
            if (rows != w * 8) return error.BadTileCoverage;
        }
        var h: [32]u8 = undefined;
        hash.final(&h);
        print("PLAN,{s},{d},{d},{d},{d},{d},{d},{x}\n", .{ label, at, w, histogram[1], histogram[2], histogram[3], histogram[4], &h });
    }

    // Hold the prompt and perfect generated continuation fixed. Wait and
    // decide after each verification, even when every proposal matches.
    fn widths(self: App, runs: usize) !void {
        var rng = @import("model/qwen4/test_inputs.zig").Stream{ .s = 42 };
        var prompt: [129]u32 = undefined;
        for (&prompt) |*t| t.* = @intCast(rng.next() % 32000);
        var truth: [128 * 8 + 1]u32 = undefined;
        var ref: [128 * 8][32]u8 = undefined;
        const c = self.chain;
        {
            var serial = try c.model.initState(c.device, 1200);
            defer serial.deinit();
            try c.model.prefill(c.device, c.queue, &serial, &prompt);
            truth[0] = prompt[128];
            for (0..ref.len) |i| {
                truth[i + 1] = try c.model.step(c.device, c.queue, self.pool, &serial, truth[i]);
                Hash.hash(serial.logits.slice(u8)[0 .. inv.vocab * 2], &ref[i], .{});
            }
        }
        for (2..9) |w| for (0..runs + 1) |rep| {
            var s = try c.model.initState(c.device, 1200);
            defer s.deinit();
            try c.model.prefill(c.device, c.queue, &s, &prompt);
            var next = prompt[128];
            var busy: u64 = 0;
            var span: u64 = 0;
            const t = Timestamp.now(self.io, .awake);
            for (0..128) |i| {
                const k = i * w;
                const res = try c.verify(&s, next, truth[k + 1 .. k + w], w);
                if (res.accepted != w or !std.mem.eql(u32, res.next[0..w], truth[k + 1 .. k + 1 + w])) return error.BadOracle;
                next = res.next[w - 1];
                busy += res.stats.gpu;
                span += res.stats.last -| res.stats.first;
                if (rep == 0) for (0..w) |j| {
                    var digest: [32]u8 = undefined;
                    Hash.hash(c.rowLogits(j), &digest, .{});
                    if (!std.mem.eql(u8, &digest, &ref[k + j])) return error.BadOracleLogits;
                };
            }
            const flush = try c.finish(&s);
            const ns = self.elapsed(t);
            busy += flush.gpu;
            if (rep != 0) print("WIDTH,{s},{d},{d},{d},128,{d},{d},{d}\n", .{ @tagName(c.mode), c.split, w, rep, ns, busy, span });
        };
    }

    fn checkDigest(row: []const u8, record: []const u8, label: []const u8, at: usize, slot: usize, index: usize, token: u32) !void {
        var h: [32]u8 = undefined;
        Hash.hash(row, &h, .{});
        if (!std.mem.eql(u8, &h, record[0..32])) {
            print("{s} logit mismatch at {d} slot {d}, got {x} expected {x}\n", .{ label, at, slot, &h, record[0..32] });
            return error.LogitsMismatch;
        }
        print("OBS,{s},{d},{d},{d},{d},{x}\n", .{ label, index, at, slot, token, &h });
    }

    fn run(self: App, root: []const u8, label: []const u8, audit: bool, rep: usize) !void {
        var arena = std.heap.ArenaAllocator.init(self.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const name = try std.fmt.allocPrint(a, "{s}/{s}.json", .{ root, label });
        const json = try std.Io.Dir.cwd().readFileAlloc(self.io, name, a, .limited(512 * 1024));
        const job = try std.json.parseFromSliceLeaky(Job, a, json, .{});
        const c = self.chain;
        if (!std.mem.eql(u8, job.label, label) or job.prompt.len < 2 or job.prompt.len > 2048 or job.proposals.len > 767 or job.proposals.len == 0) return error.BadJob;
        var rows: usize = 1;
        for (job.proposals) |b| {
            if (b.len == 0 or b.len > 7) return error.InvalidWidth;
            rows += b.len + 1;
        }
        const ref_name = try std.fmt.allocPrint(a, "{s}/{s}.ref", .{ root, label });
        // In timing mode the scorer opens its reference only after the timer.
        var reference: []const u8 = &.{};
        if (audit) {
            reference = try std.Io.Dir.cwd().readFileAlloc(self.io, ref_name, a, .limited(1 << 20));
            if (reference.len != rows * 36) return error.RecordLength;
        }
        const events = try a.alloc(Event, job.proposals.len);
        var state: q.State = undefined;
        const seed = try self.start(job.prompt, @intCast(job.prompt.len + 775), &state);
        defer state.deinit();
        if (audit) try checkDigest(state.logits.slice(u8)[0 .. inv.vocab * 2], reference[0..36], label, 0, 0, 0, seed);
        var next = seed;
        var at: u32 = 0;
        var off: usize = 36;
        const begin = Timestamp.now(self.io, .awake);
        var prior: u64 = 0;
        for (job.proposals, events) |proposed, *ev| {
            if (at >= 767) return error.EarlyCompletion;
            const r = try c.verify(&state, next, proposed, 767 - at);
            const w = proposed.len + 1;
            next = r.next[r.accepted - 1];
            ev.* = .{ .result = r, .at = at, .width = @intCast(w), .ns = 0 };
            at += r.accepted;
            const cur = self.elapsed(begin);
            ev.ns = cur - prior;
            prior = cur;
            if (audit) try self.planDigest(label, ev.at, w);
            if (audit) for (0..w) |j| {
                try checkDigest(c.rowLogits(j), reference[off..][0..36], label, ev.at, j, off / 36, r.next[j]);
                off += 36;
            };
        }
        const flush = try c.finish(&state);
        const wall = self.elapsed(begin);
        if (at != 767 or state.pos != job.prompt.len + 767) return error.MissingOutputs;
        if (!audit) reference = try std.Io.Dir.cwd().readFileAlloc(self.io, ref_name, a, .limited(1 << 20));
        if (reference.len != rows * 36 or seed != std.mem.readInt(u32, reference[32..36], .little)) return error.RefMismatch;
        off = 36;
        var busy: u64 = flush.gpu;
        var emitted = Hash.init(.{});
        emitted.update(std.mem.asBytes(&seed));
        for (events, job.proposals, 0..) |ev, prop, j| {
            const r = ev.result;
            for (0..ev.width) |i| {
                if (r.next[i] != std.mem.readInt(u32, reference[off + 32 ..][0..4], .little)) {
                    print("{s} token mismatch at {d} slot {d}\n", .{ label, ev.at, i });
                    return error.WrongToken;
                }
                off += 36;
            }
            var accepted: usize = 1;
            while (accepted < @min(767 - ev.at, ev.width) and prop[accepted - 1] == r.next[accepted - 1]) accepted += 1;
            if (accepted != r.accepted) return error.WrongMatch;
            emitted.update(std.mem.sliceAsBytes(r.next[0..accepted]));
            busy += r.stats.gpu;
            if (!audit) {
                // Time stopped before printing IDs, including rejected rows.
                var ids: [8 * 4]u8 = @splat(0);
                @memcpy(ids[0 .. ev.width * 4], std.mem.sliceAsBytes(r.next[0..ev.width]));
                print("ROUND,{s},{d},{s},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{x}\n", .{ @tagName(c.mode), rep, label, j, ev.at, ev.width, r.accepted, ev.ns, r.stats.gpu, r.stats.first, r.stats.last, r.stats.count, r.stats.committed, r.stats.returned, r.stats.entered, r.stats.ready, r.stats.sent, r.stats.done, &ids });
            }
        }
        var digest: [32]u8 = undefined;
        emitted.final(&digest);
        if (audit) {
            print("AUDIT,{s},{d},{s},{d},{d},{x}\n", .{ @tagName(c.mode), rep, label, events.len, rows - 1, &digest });
            return;
        }
        print("TIME,{s},{d},{s},{d},{d},{d},{d},{d},{d},{x}\n", .{ @tagName(c.mode), rep, label, events.len, rows - 1, wall, busy, wall - prior, flush.gpu, &digest });
    }
};

// Feed the production multi-client path only prompts and lengths. Hash every
// accepted logit row plus the first ordinary step after each individual exit.
fn auditStreams(init: std.process.Init, model: *q.Model, d: *metal.Device, queue: *metal.Queue, lib: metal.Library, pool: *metal.ScratchPool, args: []const [:0]const u8, count: usize) !void {
    const spec = @import("model/qwen4/spec.zig");
    const multi = @import("model/qwen4/spec_batch.zig");
    const df = @import("model/qwen4/dflash.zig");
    if (args.len != 8 or count < 2 or count > multi.max_streams) return error.InvalidBatch;
    const a = init.arena.allocator();
    const Prompt = struct { label: []const u8, ids: []const u32, limit: usize };
    const data = try std.Io.Dir.cwd().readFileAlloc(init.io, args[7], a, .limited(32 << 20));
    const suite = try std.json.parseFromSliceLeaky(struct { cases: []const Prompt }, a, data, .{});
    if (suite.cases.len == 0) return error.EmptySuite;
    var tok = try @import("model/tokenizer.zig").Tokenizer.load(init.gpa, init.io, args[1]);
    defer tok.deinit();
    const engine = try spec.Spec.create(init.gpa, init.io, model, d, queue, lib, args[6], tok.id_to_token);
    defer engine.destroy();
    var batch = try multi.Batch.init(engine, count);
    defer batch.deinit();
    const before = d.memory.current;
    try engine.chain.expandBatch();
    if (d.memory.current - before > multi.Batch.wider_bytes - multi.Batch.wider_scratch) return error.SpeculativeStorageExceeded;
    const Stream = struct {
        state: q.State,
        ids: Hash = Hash.init(.{}),
        logits: Hash = Hash.init(.{}),
        left: usize,

        fn finish(self: *@This(), chain: *verify.Chain, steps: *metal.ScratchPool, lane: *multi.Lane, prompt: Prompt) !void {
            self.state.capture = null;
            try chain.finishPart(&self.state, &lane.cursor);
            _ = try chain.model.step(chain.device, chain.queue, steps, &self.state, lane.ids[0]);
            if (self.state.pos != prompt.ids.len + prompt.limit) return error.BadLength;
            self.logits.update(self.state.logits.slice(u8)[0 .. inv.vocab * 2]);
            print("SPEC,{s},{d},{x}\nFULL,{s},{x}\n", .{ prompt.label, prompt.limit, &self.ids.finalResult(), prompt.label, &self.logits.finalResult() });
        }
    };
    const active = try a.alloc(Stream, count);
    var packed_inputs: usize = 0;
    var mixed_seed = false;
    var groups = std.mem.window(Prompt, suite.cases, count, count);
    while (groups.next()) |prompts| {
        var live: usize = 0;
        defer for (active[0..live]) |*s| s.state.deinit();
        for (prompts, 0..) |prompt, i| {
            const size = prompt.ids.len + prompt.limit;
            if (size > inv.max_context_tokens or prompt.ids.len == 0 or prompt.limit == 0) return error.InvalidJob;
            const s = &active[i];
            s.* = .{ .state = try model.initState(d, @intCast(size)), .left = prompt.limit - 1 };
            live += 1;
            const lane = &batch.lanes[i];
            const origin: u32 = @intCast(prompt.ids.len -| df.window);
            s.state.capture = lane.capture(engine, origin);
        }
        // Use the same packed prompt path as a queued burst. The model
        // chooses which lengths can share prefill without changing logits.
        var begin: usize = 0;
        while (begin < live) {
            var pack: [q.max_prompts]q.Prompt = undefined;
            var n: usize = 0;
            for (prompts[begin..], begin..) |prompt, i| {
                if (n == pack.len or !model.canPack(prompt.ids.len)) break;
                pack[n] = .{ .state = &active[i].state, .ids = prompt.ids };
                n += 1;
            }
            if (n < 2) {
                try model.prefill(d, queue, &active[begin].state, prompts[begin].ids);
                begin += 1;
            } else {
                var scratch: metal.ScratchPool = .{};
                defer scratch.deinit();
                try model.prefillTogether(d, queue, &scratch, pack[0..n], {});
                begin += n;
                packed_inputs += n;
            }
        }
        // Seed together, including cases where some requests need
        // their first row while others already have a proposal.
        mixed_seed = !mixed_seed;
        for (prompts, active[0..live], batch.lanes[0..live], 0..) |prompt, *s, *lane, i| {
            if (live > 1 and (i != 0 or !mixed_seed or prompt.limit == 1)) {
                lane.begin(engine, s.state.capture.?.origin, prompt.ids, &.{});
                s.left += 1;
                continue;
            }
            const first = try model.step(d, queue, pool, &s.state, prompt.ids[prompt.ids.len - 1]);
            s.ids.update(std.mem.asBytes(&first));
            s.logits.update(s.state.logits.slice(u8)[0 .. inv.vocab * 2]);
            lane.begin(engine, s.state.capture.?.origin, prompt.ids, &.{first});
            if (s.left == 0) try s.finish(&engine.chain, pool, lane, prompt);
        }
        var turn: usize = 0;
        while (true) : (turn += 1) {
            var jobs: [multi.max_streams]multi.Job = undefined;
            var n: usize = 0;
            for (0..live) |j| {
                const i = (turn + j) % live;
                const s = &active[i];
                if (s.left == 0) continue;
                const p = prompts[i];
                jobs[n] = .{ .state = &s.state, .lane = &batch.lanes[i], .remaining = s.left, .seed = if (p.limit == s.left) p.ids[p.ids.len - 1] else null };
                n += 1;
            }
            if (n == 0) break;
            try batch.verifyRound(jobs[0..n]);
            for (active[0..live], prompts, 0..) |*s, prompt, i| {
                if (s.left == 0) continue;
                const lane = &batch.lanes[i];
                const ids = engine.chain.acceptedTokens(lane.cursor);
                if (ids.len == 0 or ids.len > s.left) return error.BadLength;
                s.ids.update(std.mem.sliceAsBytes(ids));
                for (ids, 0..) |id, k| {
                    lane.append(id);
                    s.logits.update(engine.chain.rowLogits(lane.cursor.first() + k));
                }
                s.left -= ids.len;
                if (s.left != 0) continue;
                try s.finish(&engine.chain, pool, lane, prompt);
            }
        }
    }
    print("PACKED,{d}\n", .{packed_inputs});
    print("SCRATCH,{d},{d}\nDONE\n", .{ engine.scratchBytes(), spec.Spec.scratch_reserve + multi.Batch.wider_scratch });
}

extern fn prg_chain_qos() c_int;
pub fn main(init: std.process.Init) !void {
    if (prg_chain_qos() != 0) return error.ThreadQoS;
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 7) return error.NeedCheckpointModeSplitActionRunsInputs;
    const mode = std.meta.stringToEnum(verify.Mode, args[2]) orelse return error.BadMode;
    const split = try std.fmt.parseInt(u32, args[3], 10);
    const action = std.meta.stringToEnum(Action, args[4]) orelse return error.BadAction;
    const reps = try std.fmt.parseInt(u32, args[5], 10);
    if (reps == 0 or split > 40) return error.BadCount;
    const root = args[6];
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
    var m = try q.Model.init(&d, lib, &w, &repo, max_tokens);
    defer m.deinit();
    var arch: [64]u8 = undefined;
    if (!std.mem.eql(u8, d.architecture(&arch), "applegpu_g17d") or m.resident == null) return error.GpuLookupRequired;
    const pools = try a.alloc(metal.ScratchPool, 3);
    for (pools) |*p| p.* = .{};
    defer for (pools) |*p| p.deinit();
    if (action == .streams) return auditStreams(init, &m, &d, &queue, lib, &pools[0], args, reps);
    const c = try a.create(verify.Chain);
    try c.init(&m, &d, lib, &queue, pools[1..], mode, split);
    defer c.deinit();
    var captures: [inv.num_layers]metal.Buffer = undefined;
    var created: usize = 0;
    defer for (captures[0..created]) |*v| v.destroy();
    if (action == .check and c.grouping(8)) {
        for (&captures) |*buf| {
            buf.* = try d.createSharedBuffer(8 * 8 * 8);
            created += 1;
        }
        c.audit_plans = &captures;
    }
    const app: App = .{ .chain = c, .pool = &pools[0], .io = init.io, .gpa = gpa };
    print("BEGIN,applegpu_g17d,GPU,{s},{d},{s},{d}\n", .{ @tagName(mode), split, @tagName(action), reps });
    if (action == .interleave) try c.expandBatch();
    try app.warm();
    if (action == .widths) {
        try app.widths(reps);
        print("DONE\n", .{});
        return;
    }
    if (action == .interleave) {
        try app.interleave();
        print("DONE\n", .{});
        return;
    }
    if (action == .oracle or action == .stress) {
        try app.oracle(action == .stress);
        print("DONE\n", .{});
        return;
    }
    const order_file = try std.fmt.allocPrint(a, "{s}/order", .{root});
    const order = try std.Io.Dir.cwd().readFileAlloc(init.io, order_file, a, .limited(16384));
    for (0..reps) |rep| {
        if (args.len > 7) {
            for (args[7..]) |label| try app.run(root, label, action == .check, rep + 1);
        } else {
            var labels = std.mem.tokenizeScalar(u8, order, '\n');
            while (labels.next()) |label| try app.run(root, label, action == .check, rep + 1);
        }
    }
    print("DONE\n", .{});
}
