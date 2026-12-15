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
const Action = enum { check, time, widths, oracle, stress };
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
    try app.warm();
    if (action == .widths) {
        try app.widths(reps);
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
