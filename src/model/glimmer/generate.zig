//! One caller-visible token per next(). Only the target samples. An
//! unexamined or rejected proposal never advances the sampler or KV cursor.
const std = @import("std");
const gl = @import("model.zig");
const c = @import("config.zig");
const proposal = @import("draft.zig");
const Sampler = gl.sampling.Sampler;
pub const Draft = proposal.Draft;
pub const edits = @import("edits.zig");

pub const Stream = struct {
    state: gl.State,
    draft: ?Draft,

    pub fn init(model: *gl.Model, cfg: gl.Config, first: ?*const Stream) !Stream {
        var state = try model.state(cfg);
        errdefer state.deinit();
        return .{ .state = state, .draft = if (model.draft == null) null else if (first) |f| try f.draft.?.cloneEmpty(model) else try Draft.init(model) };
    }

    pub fn deinit(self: *Stream) void {
        if (self.draft) |*d| d.deinit();
        self.state.deinit();
    }

    pub fn generation(self: *Stream, model: *gl.Model, prompt: []const u32, sampler: ?*Sampler) Generation {
        return .{
            .model = model,
            .state = &self.state,
            .draft = if (self.draft) |*d| d else null,
            .sampler = sampler,
            .lookup = .{ .prompt = prompt, .mode = if (model.long_copy) .wide else .standard },
        };
    }
};

pub const Stats = struct {
    steps: usize = 0,
    max_batch: usize = 1,
    // Keep the producing step even after the last token consumes its block.
    last_batch: usize = 1,
    last_rows: usize = 1,
    drafted: usize = 0,
    accepted: usize = 0,
    rounds: usize = 0,
    combined_rounds: usize = 0,
    alternate_rows: usize = 0,
    alternate_continuations: usize = 0,
    copy_rounds: usize = 0,
    long_copy_rounds: usize = 0,
    copy_rows: usize = 0,
    copied: usize = 0,
};

/// Adapt to the actual run of tokens, not the task label. Fixed widths
/// are also useful for measuring the crossover on a new GPU.
const Policy = struct {
    width: usize = 8,
    rounds: usize = 0,
    emitted: usize = 0,
    full: usize = 0,
    pause: usize = 0,

    // Verification streams the same weights at every width. At 108K,
    // ten rows captured most of the extra matches on M5 Ultra without
    // paying for sixteen rows of attention on low-acceptance prompts.
    fn matrixDefault(pos: usize) usize {
        return if (pos >= 80 * 1024) 10 else c.proposals;
    }

    fn recordMatrix(self: *Policy, rows: usize, used: usize, pos: usize) void {
        if (rows == 1) self.pause -|= 1;
        // Shared slots, tile boundaries and the output cap can truncate
        // a block independently of what the model accepted.
        if (rows < self.width) return;
        self.rounds += 1;
        self.emitted += used;
        self.full += @intFromBool(used >= 8);
        if (self.rounds < 16) return;

        // Recover the cost of drafting at least one token every five
        // rounds. Re-probe after 16 plain tokens, even on long answers.
        self.* = if (self.emitted < 20)
            .{ .width = 8, .pause = 16 }
        else if (self.emitted < 40 and self.full == 0)
            .{ .width = 8 }
        else if (self.full >= 4)
            .{ .width = c.proposals }
        else
            .{ .width = matrixDefault(pos) };
    }

    fn record(self: *Policy, rows: usize, used: usize) void {
        if (rows == 1) {
            self.pause -|= 1;
            return;
        }
        self.rounds += 1;
        self.emitted += used;
        self.full += @intFromBool(used == rows);
        if (self.rounds < 8) return;
        if (self.emitted < 12) {
            self.pause = 24;
            self.width = 4;
        } else if (self.full >= 4) {
            self.width = @min(c.proposals, 2 * self.width);
        } else if (self.emitted < 3 * self.rounds or (self.width > 8 and self.full == 0)) {
            self.width = @max(4, self.width / 2);
        } else if (self.width == 4 and self.emitted >= 24) self.width = 8;
        self.rounds = 0;
        self.emitted = 0;
        self.full = 0;
    }
};

const Block = struct {
    origin: gl.Position,
    ids: []const u32,
    from_prompt: bool = false,
    at: usize = 0,
    row: usize = 0,
    // The main path is stored first, followed by contiguous alternate
    // paths. Low byte = logical row. High bytes = prior rows on this
    // alternate path, zero for the first node after the fork.
    depth: ?[]const u32 = null,

    fn consume(self: *Block, id: u32, state: *gl.State, stats: *Stats) bool {
        const alternate = self.row != self.at;
        const span = if (alternate) self.depth.?[self.row] >> 8 else 0;
        if (alternate) {
            // The row whose logits we just consumed is committed even
            // when no child matches the new target token.
            state.pending_path = .{ .shift = self.row - self.at, .rows = 1 + span };
            stats.alternate_rows += 1;
            stats.alternate_continuations += @intFromBool(span != 0);
        }
        self.at += 1;
        state.pos = self.origin.advanced(self.at, .verify);
        if (alternate) {
            // Never jump from the last child to an unrelated sibling.
            self.row += 1;
            const child = self.at | ((span + 1) << 8);
            if (self.row >= self.ids.len or self.depth.?[self.row] != child) return false;
        } else {
            self.row = self.at;
            if (self.depth) |depth| {
                while (self.row < self.ids.len) : (self.row += 1) {
                    if (depth[self.row] == self.at and self.ids[self.row] == id) break;
                }
            }
        }
        if (self.row >= self.ids.len or self.ids[self.row] != id) return false;
        stats.copied += @intFromBool(self.from_prompt);
        stats.accepted += 1;
        return true;
    }
};

pub const CopyMode = enum {
    standard,
    early,
    wide,
    adaptive,
    consensus,
    agreement,

    pub fn expands(self: CopyMode) bool {
        return self == .wide or self == .adaptive or self == .consensus or self == .agreement;
    }
};

/// Use a full block of matching output before skipping the assistant.
/// Shorter matches are common in code and tables even when every line
/// needs an edit. Prompt IDs are borrowed until generation finishes.
const Lookup = struct {
    const window = c.proposals;
    mode: CopyMode = .standard,
    prompt: []const u32 = &.{},
    suffix: [window]u32 = @splat(0),
    have: usize = 0,
    cooldown: usize = 0,

    fn push(self: *Lookup, id: u32) void {
        if (self.prompt.len < window + 3) return;
        @memmove(self.suffix[0 .. window - 1], self.suffix[1..]);
        self.suffix[window - 1] = id;
        self.have = @min(window, self.have + 1);
        self.cooldown -|= 1;
    }

    const Match = struct { at: usize, expand: bool };

    // First try the regular 16-token anchor. Shorter matches only
    // replace the assistant in the explicit benchmark trials. A match
    // exhausted by the scan cap is not evidence of agreement.
    fn continuation(self: *const Lookup, comptime span: usize, comptime policy: CopyMode) ?Match {
        const required = if (policy == .consensus) 12 else 8;
        if (self.have < span or self.cooldown != 0 or self.prompt.len < span + 8) return null;
        const suffix = self.suffix[window - span ..];
        const key = std.mem.findScalar(u32, suffix, std.mem.max(u32, suffix)).?;
        const candidates = self.prompt[key..][0 .. self.prompt.len - span - 8 + 1];
        var offset: usize = 0;
        var found: ?usize = null;
        var repeated = false;
        var long = true;
        for (0..128) |_| {
            const i = std.mem.findScalarPos(u32, candidates, offset, suffix[key]) orelse {
                const at = found orelse return null;
                if (span == 4 and !repeated) return null;
                return .{ .at = at, .expand = policy == .consensus or (policy == .agreement and repeated and long) };
            };
            if (std.mem.eql(u32, self.prompt[i..][0..span], suffix)) {
                const next = i + span;
                const following = self.prompt[next..];
                if (following.len < required) return null;
                if (found) |other| {
                    const prior = self.prompt[other..];
                    if (policy == .early or !std.mem.eql(u32, prior[0..required], following[0..required])) return null;
                    repeated = true;
                    // Two agreeing 8-token continuations justify a trial.
                    // Spend 32 verifier rows only with 16-token agreement.
                    if (policy == .agreement and long)
                        long = prior.len >= 16 and following.len >= 16 and std.mem.eql(u32, prior[8..16], following[8..16]);
                }
                found = next;
            }
            offset = i + 1;
        }
        return null;
    }

    fn shorter(self: *const Lookup) ?Match {
        return switch (self.mode) {
            .standard, .wide => null,
            .early, .adaptive => self.continuation(8, .early),
            .consensus => self.continuation(8, .consensus) orelse self.continuation(4, .consensus),
            .agreement => self.continuation(8, .agreement) orelse self.continuation(4, .agreement),
        };
    }

    fn match(self: *const Lookup) ?usize {
        if (self.have < window or self.cooldown != 0) return null;
        // High BPE IDs tend to be less frequent. Use one as a filter
        // for a vectorized search, then compare the entire suffix. Keep
        // at least three continuation tokens. Bound work on repeated text.
        const key = std.mem.findScalar(u32, &self.suffix, std.mem.max(u32, &self.suffix)).?;
        const candidates = self.prompt[key..][0 .. self.prompt.len - window - 2];
        var offset: usize = 0;
        var found: ?usize = null;
        for (0..128) |_| {
            const i = std.mem.findScalarPos(u32, candidates, offset, self.suffix[key]) orelse break;
            if (std.mem.eql(u32, self.prompt[i..][0..window], &self.suffix)) found = i + window;
            offset = i + 1;
        }
        return found;
    }
};

pub const Step = struct {
    // Borrowed prompt span or an edited continuation. The caller keeps
    // it alive through submission. The verifier owns its copy afterwards.
    continuation: ?[]const u32 = null,
    seq: *Generation,
    wanted: usize,
};

pub const Driver = struct {
    context: *anyopaque,
    submit: *const fn (*anyopaque, Step) anyerror!void,
};

/// One anchor per stream is mandatory. Share the remaining verifier rows
/// fairly. Every truncated block is still a prefix of independent draws.
fn widths(wanted: []const usize, result: []usize, limit: usize) void {
    std.debug.assert(wanted.len > 0 and wanted.len <= c.max_streams and result.len == wanted.len);
    @memset(result, 1);
    var free = limit - result.len;
    while (free > 0) {
        const before = free;
        for (wanted, result) |w, *n| {
            if (n.* == w) continue;
            n.* += 1;
            free -= 1;
            if (free == 0) break;
        }
        if (free == before) break;
    }
}

/// Only the draft projections can be combined. Each stream always has
/// its own target draws, draft history, KV state and pending proposals.
pub const BatchPolicy = enum { independent, combined, combined32 };

pub fn batch(jobs: []const Step) !void {
    return batchWithPolicy(jobs, .independent);
}

pub fn batchWithPolicy(jobs: []const Step, policy: BatchPolicy) !void {
    if (jobs.len == 0 or jobs.len > c.max_streams) return error.InvalidBlock;
    const model = jobs[0].seq.model;
    var requested: [c.max_streams]usize = undefined;
    var granted: [c.max_streams]usize = undefined;
    for (jobs, 0..) |job, i| {
        const seq = job.seq;
        const mode: Generation.Expansion = if (job.continuation != null) .copy else if (jobs.len == 1) .tree else .none;
        if (seq.model != model or seq.active != null or seq.anchor == null or seq.anchor.? >= c.vocab or
            job.wanted == 0 or job.wanted > seq.model.verifyWidth(seq.state.pos.length, seq.rowLimit(mode)) or
            (job.wanted > 1 and seq.draft == null)) return error.InvalidBlock;
        if (job.continuation) |ids| {
            if (job.wanted < 2 or job.wanted - 1 > ids.len) return error.InvalidBlock;
            for (ids[0 .. job.wanted - 1]) |id| if (id >= c.vocab) return error.InvalidToken;
        }
        for (jobs[0..i]) |prev| if (prev.seq.state == seq.state) return error.InvalidBlock;
        requested[i] = job.wanted;
    }
    const wide = policy == .combined32 or (jobs.len == 1 and requested[0] > c.proposals);
    if (wide and model.kernels.wide == null) return error.MissingGlimmerPipeline;
    widths(requested[0..jobs.len], granted[0..jobs.len], if (wide) c.wide_rows else c.proposals);
    if (policy != .independent and (model.bits != .q8 or model.kernels.decode != .nax or model.draft == null))
        return error.RequiresGlimmer8BitNaxDraft;
    const combine = policy != .independent and jobs.len > 1;
    var pieces: [c.max_streams]gl.Model.Piece = undefined;
    var next: [c.max_streams]proposal.Context = undefined;
    var segments: [c.max_streams]Draft.Segment = undefined;
    var count: usize = 0;
    var shifting: ?*proposal.Reanchor = null;
    var ws = try model.begin();
    var submitted = false;
    errdefer if (!submitted) ws.abort();
    for (jobs, 0..) |job, i| {
        const seq = job.seq;
        // A second row is cheap when the whole batch shares a draft
        // pass. A two-row independent draft still pays the full cost.
        const n = if (!combine and granted[i] < 3 and seq.width == 0) 1 else granted[i];
        const pos = try seq.state.prepare(&model.kernels, &ws, n);
        // Short forks help when long contexts share 32 rows. Keep
        // short prompts and the ordinary assistant path unchanged.
        const short = policy == .combined32 and combine and model.kernels.global_tree != null and pos.length >= 16 * 1024;
        const tree = job.continuation == null and model.kernels.decode == .nax and pos.length + 1 >= 128 and
            (n >= 6 or (short and n >= 4));
        const ids = if (n > 1) blk: {
            if (job.continuation) |span| {
                // Propose the continuation in the same input buffer.
                // Draft context catches up from committed features on
                // its next use. Every token still has a target draw.
                const proposal_ids = seq.draft.?.ids;
                const input = proposal_ids.slice(u32);
                input[0] = seq.anchor.?;
                @memcpy(input[1..n], span[0 .. n - 1]);
                next[i] = seq.draft.?.context;
                break :blk proposal_ids;
            }
            if (seq.reanchor) |sh| {
                if (jobs.len == 1 and n >= c.proposals and tree and (sh.mode == .prompt or sh.offset > 0)) {
                    const suffix = seq.lookup.suffix[c.proposals - seq.lookup.have ..];
                    next[i] = try sh.offer(seq.draft.?, model, seq.state, &ws, pos, seq.anchor.?, n, suffix);
                    shifting = sh;
                    break :blk seq.draft.?.ids;
                }
            }
            if (combine) {
                segments[count] = seq.draft.?.stage(seq.state, pos, seq.anchor.?, n, tree);
                next[i] = segments[count].extension.next;
                count += 1;
            } else {
                next[i] = try seq.draft.?.forecast(model, seq.state, &ws, pos, seq.anchor.?, n, tree, seq.forecast_rows);
            }
            break :blk seq.draft.?.ids;
        } else try ws.u32buf(seq.anchor.?);
        pieces[i] = .{ .s = seq.state, .pos = pos, .ids = ids, .rows = n, .depth = if (tree) seq.draft.?.depth else null };
    }
    if (count > 0) try Draft.project(model, &ws, segments[0..count]);
    submitted = true;
    try model.verifyBatch(&ws, pieces[0..jobs.len]);
    if (shifting) |sh| sh.ready();
    for (jobs, pieces[0..jobs.len], 0..) |job, p, i| {
        const seq = job.seq;
        if (p.rows == 1) {
            seq.scalar[0] = seq.anchor.?;
            seq.active = .{ .origin = p.pos, .ids = &seq.scalar };
        } else {
            seq.draft.?.context = next[i];
            seq.active = .{ .origin = p.pos, .ids = p.ids.slice(u32)[0..p.rows], .depth = if (p.depth) |b| b.slice(u32)[0..p.rows] else null };
            seq.active.?.from_prompt = job.continuation != null;
            seq.stats.combined_rounds += @intFromBool(count > 1 and job.continuation == null);
            if (seq.active.?.from_prompt) {
                seq.stats.copy_rounds += 1;
                seq.stats.long_copy_rounds += @intFromBool(p.rows > c.proposals);
                seq.stats.copy_rows += p.rows - 1;
            }
            seq.stats.drafted += p.rows - 1;
            seq.stats.rounds += 1;
        }
        seq.stats.steps += 1;
        seq.stats.max_batch = @max(seq.stats.max_batch, jobs.len);
        seq.stats.last_batch = jobs.len;
        seq.stats.last_rows = p.rows;
    }
}

pub const Generation = struct {
    model: *gl.Model,
    state: *gl.State,
    draft: ?*Draft = null,
    sampler: ?*Sampler = null,
    driver: ?Driver = null,
    // Zero adapts to observed acceptance. One is ordinary decode.
    width: usize = 0,
    // A direct draft can spend extra verifier rows on branches without
    // extending its forecast. A group uses its own grant policy.
    tree_rows: usize = c.proposals,
    forecast_rows: usize = c.proposals,
    // The optional diagnostic is owned by the benchmark caller.
    reanchor: ?*proposal.Reanchor = null,
    policy: Policy = .{},
    lookup: Lookup = .{},
    stats: Stats = .{},
    anchor: ?u32 = null,
    active: ?Block = null,
    scalar: [1]u32 = undefined,
    last_row: usize = 0,

    fn pick(self: *Generation, i: usize) u32 {
        self.last_row = i;
        if (self.sampler) |s| return s.next(self.state.row(i));
        return self.state.greedy(i);
    }

    const Expansion = enum { none, copy, tree };

    fn rowLimit(self: *const Generation, mode: Expansion) usize {
        const desired = switch (mode) {
            .none => return c.proposals,
            .copy => if (self.lookup.mode.expands()) c.wide_rows else return c.proposals,
            .tree => if (self.tree_rows > c.proposals and self.driver == null) self.tree_rows else return c.proposals,
        };
        if (!self.model.long_copy or self.model.kernels.decode != .nax or self.state.pos.length + 1 < 128) return c.proposals;
        return @min(desired, gl.State.copyRoom(self.state.pos));
    }

    pub fn requestStep(self: *Generation, budget: usize) !Step {
        const automatic = self.width == 0 and self.draft != null;
        const search = automatic and budget >= 4 and self.model.kernels.decode == .nax;
        const full = if (search) self.lookup.match() else null;
        const shorter = if (search and full == null) self.lookup.shorter() else null;
        const at = if (shorter) |hit| hit.at else full;
        const can_expand = if (shorter) |hit| hit.expand else full != null;
        var n = if (at) |index| self.lookup.prompt.len - index + 1 else if (self.width == 0) self.policy.width else self.width;
        // The stock Q8 dot can reuse each weight across six rows. Crossing
        // that boundary streams the target again. Fixed-width tests and
        // the matrix decoder select their own block sizes.
        if (automatic and self.model.bits == .q8 and self.model.kernels.decode == .mlx) n = @min(n, 6);
        const tree = search and at == null and n == c.proposals;
        const limit = self.rowLimit(if (can_expand) .copy else if (tree) .tree else .none);
        if (tree) n = limit;
        n = self.model.verifyWidth(self.state.pos.length, @min(n, budget, limit, self.state.capacity - self.state.pos.length));
        if (n == 0) return error.ContextExceeded;
        if (self.draft == null or (self.width == 0 and ((at == null and self.policy.pause != 0) or n < 3))) n = 1;
        const span = if (n > 1 and at != null) self.lookup.prompt[at.?..] else null;
        return .{ .seq = self, .wanted = n, .continuation = span };
    }

    /// The single-stream benchmark may predict a repeated transformation
    /// instead of an exact copy. The caller submits this step synchronously.
    pub fn editStep(self: *Generation, budget: usize, emitted: []const u32, numbers: *const edits.Numbers, cursor: *edits.Cursor) ?Step {
        if (self.driver != null or self.active != null or self.anchor == null or self.draft == null or
            self.width != 0 or self.lookup.cooldown != 0 or budget < 4) return null;
        const pos = self.state.pos.length;
        const n = self.model.verifyWidth(pos, @min(self.rowLimit(.copy), budget, self.state.capacity -| pos));
        if (n < 4) return null;
        const span = cursor.continuation(self.lookup.prompt, emitted, numbers) orelse return null;
        return .{ .seq = self, .wanted = @min(n, span.len + 1), .continuation = span };
    }

    fn start(self: *Generation, budget: usize) !void {
        const step = try self.requestStep(budget);
        if (self.driver) |d| return d.submit(d.context, step);
        return batch(&.{step});
    }

    /// budget includes the token about to be selected. An override is an
    /// injected model control token and never a sampled proposal. Consume
    /// one draw even then, and reset penalties once insertion is complete.
    pub fn next(self: *Generation, budget: usize, override: ?u32) !u32 {
        if (budget == 0) return error.ContextExceeded;
        if (override) |id| if (id >= c.vocab) return error.InvalidToken;
        if (self.anchor == null) {
            if (self.model.kernels.decode == .nax) self.policy.width = Policy.matrixDefault(self.state.pos.length);
            const sampled = self.pick(0);
            self.anchor = override orelse sampled;
            self.lookup.push(self.anchor.?);
            return self.anchor.?;
        }
        if (self.active == null) try self.start(if (override == null) budget else 1);
        const block = &self.active.?;
        const sampled = self.pick(block.row);
        const token = override orelse sampled;
        if (self.reanchor) |sh| sh.used(block.row);
        if (!block.consume(token, self.state, &self.stats)) {
            if (block.from_prompt) {
                // Frequent short matches can underperform an ordinary draft.
                if (block.at < 5 and block.at < block.ids.len) self.lookup.cooldown = 4 * c.proposals;
            } else if (self.width == 0) {
                if (self.model.kernels.decode == .nax) {
                    self.policy.recordMatrix(block.ids.len, block.at, self.state.pos.length);
                } else self.policy.record(block.ids.len, block.at);
            }
            if (self.reanchor) |sh| sh.finish(block, self.state);
            self.active = null;
        }
        self.lookup.push(token);
        self.anchor = token;
        return token;
    }
};

test "Glimmer lookup matches a full block, prefers the last continuation and never crosses the prompt" {
    const phrase = [_]u32{ 313, 3, 4, 63, 1019, 8, 31, 7, 208, 22, 97, 49, 312, 78, 32, 1 };
    const prompt = phrase ++ .{ 51, 52, 53, 54 } ++ phrase ++ .{ 91, 92, 93 };
    var lookup = Lookup{ .prompt = &prompt };
    for (phrase[0..15]) |id| lookup.push(id);
    try std.testing.expectEqual(null, lookup.match());
    lookup.push(phrase[15]);
    const at = lookup.match().?;
    try std.testing.expectEqualSlices(u32, &.{ 91, 92, 93 }, prompt[at..]);
    lookup.cooldown = 1;
    try std.testing.expectEqual(null, lookup.match());
    lookup.push(71);
    try std.testing.expectEqual(null, lookup.match());
    for (phrase, 0..) |id, i| lookup.push(if (i == 6) id + 1 else id);
    try std.testing.expectEqual(null, lookup.match());
    var short = Lookup{ .prompt = prompt[0..18] };
    for (phrase) |id| short.push(id);
    try std.testing.expectEqual(null, short.match());
}

test "Glimmer copied tokens consume target draws, excluding the first mismatch" {
    var state: gl.State = undefined;
    var stats: Stats = .{};
    var block = Block{ .origin = .{ .length = 127, .cursor = 127 }, .ids = &.{ 11, 12, 13, 14 }, .from_prompt = true };
    try std.testing.expect(block.consume(12, &state, &stats));
    try std.testing.expect(!block.consume(99, &state, &stats));
    try std.testing.expectEqual(1, stats.copied);
    try std.testing.expectEqual(1, stats.accepted);
    try std.testing.expectEqual(129, state.pos.length);
}

test "Glimmer proposal rejection commits only the anchor and the matching prefix" {
    const ids = [_]u32{ 1, 2, 3, 4 };
    var state: gl.State = undefined;
    var stats: Stats = .{};
    var block = Block{ .origin = .{ .length = 2500, .cursor = 2500 }, .ids = &ids };
    try std.testing.expect(block.consume(2, &state, &stats));
    try std.testing.expect(block.consume(3, &state, &stats));
    try std.testing.expect(!block.consume(91, &state, &stats));
    try std.testing.expectEqual(2503, state.pos.length);
    try std.testing.expectEqual(2503, state.pos.cursor);
    try std.testing.expectEqual(2, stats.accepted);
}

test "Glimmer sibling verification commits one KV row, no rejected siblings" {
    const ids = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const depth = [_]u32{ 0, 1, 2, 3, 4, 2, 2, 1 };
    var state: gl.State = undefined;
    const origin: gl.Position = .{ .length = 8190, .cursor = 4095 };
    for ([_]u32{ 3, 6, 7, 99 }, [_]usize{ 2, 5, 6, 8 }) |id, row| {
        state.pending_path = null;
        var stats: Stats = .{};
        var b = Block{ .origin = origin, .ids = &ids, .depth = &depth };
        try std.testing.expect(b.consume(2, &state, &stats));
        try std.testing.expectEqual(row < ids.len, b.consume(id, &state, &stats));
        try std.testing.expectEqual(row, b.row);
        try std.testing.expect(state.pending_path == null);
        try std.testing.expectEqual(8192, state.pos.length);
        if (row >= ids.len) continue;
        // 4 is a child of row 2 only. A leaf must start a new block.
        try std.testing.expectEqual(row == 2, b.consume(4, &state, &stats));
        try std.testing.expectEqual(row - 2, if (state.pending_path) |p| p.shift else 0);
        try std.testing.expectEqual(8193, state.pos.length);
        try std.testing.expectEqual(4098, state.pos.cursor);
        try std.testing.expectEqual(if (row == 2) @as(usize, 3) else 2, stats.accepted);
    }
}

test "Glimmer commits a contiguous alternate path only through the last accepted row" {
    // With a shift of one, the last two rows overlap their destination.
    // Cross both a 32-key tile boundary and the rotating KV wrap.
    const ids = [_]u32{ 1, 2, 3, 7, 8, 9, 10 };
    const depth = [_]u32{ 0, 1, 2, 2, 3 | 256, 4 | 512, 5 };
    const origin: gl.Position = .{ .length = 8189, .cursor = 4093, .rotation = 2045 };
    for (1..4) |n| {
        var state: gl.State = undefined;
        state.pending_path = null;
        var stats: Stats = .{};
        var b = Block{ .origin = origin, .ids = &ids, .depth = &depth };
        try std.testing.expect(b.consume(2, &state, &stats));
        try std.testing.expect(b.consume(7, &state, &stats));
        try std.testing.expect(state.pending_path == null);
        for (0..n) |j| {
            // 10 belongs to a different branch, even when its depth
            // happens to be the next logical input position.
            const more = j + 1 < n;
            try std.testing.expectEqual(more, b.consume(if (more) ids[4 + j] else 10, &state, &stats));
        }
        try std.testing.expectEqual(n, state.pending_path.?.rows);
        try std.testing.expectEqual(1, state.pending_path.?.shift);
        try std.testing.expectEqual(origin.advanced(2 + n, .verify), state.pos);
        try std.testing.expectEqual(c.window, state.pos.compacted().cursor);
        try std.testing.expectEqual(n + 1, stats.accepted);
        try std.testing.expectEqual(n, stats.alternate_rows);
        try std.testing.expectEqual(n - 1, stats.alternate_continuations);
    }
}

test "Glimmer speculation can re-probe after low acceptance" {
    var p: Policy = .{};
    for (0..8) |_| p.record(8, 1);
    try std.testing.expect(p.pause > 0);
    for (0..24) |_| p.record(1, 1);
    try std.testing.expectEqual(0, p.pause);
    for (0..8) |_| p.record(4, 4);
    try std.testing.expectEqual(8, p.width);
    for (0..16) |_| p.record(p.width, p.width);
    try std.testing.expectEqual(c.proposals, p.width);
}

test "Glimmer matrix widths include the long-context crossover and re-probe" {
    const pos = 108 * 1024;
    try std.testing.expectEqual(c.proposals, Policy.matrixDefault(60 * 1024));
    var p: Policy = .{ .width = Policy.matrixDefault(pos) };
    try std.testing.expectEqual(10, p.width);
    for (0..16) |_| p.recordMatrix(10, 2, pos);
    try std.testing.expectEqual(8, p.width);
    for (0..16) |_| p.recordMatrix(8, 4, pos);
    try std.testing.expectEqual(10, p.width);
    for (0..16) |_| p.recordMatrix(10, 8, pos);
    try std.testing.expectEqual(c.proposals, p.width);
    // Another stream taking verifier slots cannot retire this stream.
    for (0..32) |_| p.recordMatrix(8, 1, pos);
    try std.testing.expectEqual(0, p.rounds);
    for (0..16) |_| p.recordMatrix(c.proposals, 1, pos);
    try std.testing.expectEqual(16, p.pause);
    for (0..16) |_| p.recordMatrix(1, 1, pos);
    try std.testing.expectEqual(0, p.pause);
    try std.testing.expectEqual(8, p.width);
    for (0..16) |_| p.recordMatrix(8, 4, 0);
    try std.testing.expectEqual(c.proposals, p.width);
}

test "Glimmer packed decode grants an anchor to every stream without exceeding the verifier" {
    var rng = std.Random.DefaultPrng.init(572);
    for (1..c.max_streams + 1) |n| {
        var requested: [c.max_streams]usize = undefined;
        var got: [c.max_streams]usize = undefined;
        for (0..1024) |_| {
            var total: usize = 0;
            for (requested[0..n]) |*k| {
                k.* = 1 + rng.random().uintLessThan(usize, c.wide_rows);
                total += k.*;
            }
            const limit: usize = if (rng.random().boolean()) c.wide_rows else c.proposals;
            widths(requested[0..n], got[0..n], limit);
            var used: usize = 0;
            for (requested[0..n], got[0..n]) |r, k| {
                try std.testing.expect(k >= 1 and k <= r);
                used += k;
            }
            try std.testing.expectEqual(@min(limit, total), used);
        }
    }
}

test "early Glimmer lookups require a unique continuation and respect cooldown" {
    const span = [_]u32{ 17, 73, 61, 3, 0, 1, 2, 99 };
    const prompt = [_]u32{ 5, 6, 7, 8, 9 } ++ span ++ .{ 9, 10, 11, 12, 13, 14, 15, 16 };
    var lookup = Lookup{ .prompt = &prompt, .mode = .early };
    for (span[0..7]) |id| lookup.push(id);
    try std.testing.expectEqual(null, lookup.shorter());
    lookup.push(span[7]);
    try std.testing.expectEqual(null, lookup.match());
    try std.testing.expectEqual(13, lookup.shorter().?.at);
    lookup.cooldown = 1;
    try std.testing.expectEqual(null, lookup.shorter());
    lookup.cooldown = 0;
    const ambiguous = prompt ++ prompt;
    lookup.prompt = &ambiguous;
    try std.testing.expectEqual(null, lookup.shorter());
    lookup.prompt = prompt[0..20];
    try std.testing.expectEqual(null, lookup.shorter());
}

test "Glimmer short copies need consistent history before replacing the assistant" {
    const expect = std.testing.expectEqual;
    const suffix = [_]u32{ 23, 97, 1, 8, 13, 29, 3, 57 };
    const phrase = suffix ++ .{ 61, 7, 24, 13, 9, 11, 32, 19, 92, 66, 57, 33 };
    var prompt = phrase ++ phrase;
    var probe = Lookup{ .prompt = &prompt, .mode = .consensus };
    for (suffix[4..7]) |id| probe.push(id);
    try expect(null, probe.shorter());
    probe.push(suffix[7]);
    try expect(28, probe.shorter().?.at);
    probe.prompt = &phrase;
    try expect(null, probe.shorter());
    for (suffix) |id| probe.push(id);
    try expect(8, probe.shorter().?.at);
    probe.prompt = &prompt;
    try expect(28, probe.shorter().?.at);
    prompt[39] += 1;
    try expect(null, probe.shorter());
    prompt[39] -= 1;
    probe.cooldown = 1;
    try expect(null, probe.shorter());
    probe.cooldown = 0;
    probe.prompt = prompt[0..39];
    try expect(null, probe.shorter());
    const frequent = [_]u32{77} ** 2048;
    probe.prompt = &frequent;
    for (frequent[0..8]) |id| probe.push(id);
    try expect(null, probe.shorter());
}

test "Glimmer agreement grants wide rows only when all short anchors support a long copy" {
    const expect = std.testing.expectEqual;
    const anchor = [_]u32{ 31, 92, 23, 86, 721, 43, 257, 511 };
    const body = comptime blk: {
        var a: [32]u32 = undefined;
        for (&a, 0..) |*id, i| id.* = @intCast(1000 + i);
        break :blk a;
    };
    const phrase = anchor ++ body;
    var ids = phrase ** 3;
    var state: gl.State = undefined;
    state.capacity = 8192;
    state.pos = .{ .length = 400, .cursor = 400 };
    var model: gl.Model = undefined;
    model.bits = .q8;
    model.long_copy = true;
    model.kernels.decode = .nax;
    var draft: Draft = undefined;
    var seq = Generation{ .model = &model, .state = &state, .draft = &draft, .lookup = .{ .mode = .agreement, .prompt = &phrase } };
    // Even a 32-row forecast must respect the short-copy limits.
    seq.tree_rows = 32;
    seq.forecast_rows = 32;
    seq.policy.width = c.proposals;
    // Four needs two occurrences. Eight may use one, capped at 16.
    for (anchor[4..]) |id| seq.lookup.push(id);
    try expect(null, (try seq.requestStep(64)).continuation);
    try expect(32, (try seq.requestStep(64)).wanted);
    seq.lookup.prompt = &ids;
    const four = try seq.requestStep(64);
    try std.testing.expectEqualSlices(u32, ids[88..], four.continuation.?);
    try expect(32, four.wanted);
    for (anchor) |id| seq.lookup.push(id);
    seq.lookup.prompt = &phrase;
    const unique = try seq.requestStep(64);
    try std.testing.expectEqualSlices(u32, phrase[8..], unique.continuation.?);
    try expect(16, unique.wanted);
    try expect(null, (try seq.requestStep(3)).continuation);
    try expect(1, (try seq.requestStep(1)).wanted);
    seq.lookup.prompt = &ids;
    try expect(32, (try seq.requestStep(64)).wanted);
    ids[8 + 15] += 1;
    try expect(16, (try seq.requestStep(64)).wanted);
    ids[8 + 7] += 1;
    try expect(null, (try seq.requestStep(64)).continuation);
    ids[8 + 7] -= 1;
    ids[8 + 15] -= 1;
    try expect(5, (try seq.requestStep(5)).wanted);
    state.pos.length = 1279;
    try expect(null, (try seq.requestStep(64)).continuation);
    state.pos.length = 400;
    seq.lookup.cooldown = 1;
    try expect(null, (try seq.requestStep(64)).continuation);
    seq.lookup.cooldown = 0;
    seq.lookup.prompt = ids[0..96]; // Only eight positions remain after the last anchor.
    try expect(9, (try seq.requestStep(64)).wanted);
    seq.lookup.prompt = &([_]u32{9} ** 512);
    for (0..8) |_| seq.lookup.push(9);
    try expect(null, (try seq.requestStep(64)).continuation);
}

test "Glimmer consensus can verify a long copy but cannot widen an assistant step" {
    const prompt = comptime blk: {
        var ids: [128]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = i + 1;
        break :blk ids;
    };
    var model: gl.Model = undefined;
    model.bits = .q8;
    model.kernels.decode = .nax;
    model.long_copy = true;
    var draft: Draft = undefined;
    var state: gl.State = undefined;
    state.pos = .{ .length = 2660, .cursor = 2660 };
    state.capacity = 8192;
    var seq = Generation{ .model = &model, .state = &state, .draft = &draft, .lookup = .{ .prompt = &prompt, .mode = .consensus } };
    for (prompt[0..8]) |id| seq.lookup.push(id);
    const first = try seq.requestStep(64);
    try std.testing.expectEqualSlices(u32, prompt[8..], first.continuation.?);
    try std.testing.expectEqual(32, first.wanted);
    try std.testing.expectEqual(7, (try seq.requestStep(7)).wanted);
    seq.lookup.push(914);
    const next = try seq.requestStep(64);
    try std.testing.expectEqual(null, next.continuation);
    try std.testing.expect(next.wanted <= c.proposals);
}

test "Glimmer service widens only a complete lookup and clips before a split" {
    var stream: Stream = undefined;
    stream.draft = @as(Draft, undefined);
    var model: gl.Model = undefined;
    model.bits = .q8;
    model.kernels.decode = .nax;
    stream.state.capacity = 8192;
    const prompt = comptime blk: {
        var ids: [128]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = i + 1;
        break :blk ids;
    };
    for ([_]bool{ false, true }) |enabled| {
        model.long_copy = enabled;
        stream.state.pos = .{ .length = 4900, .cursor = 2800 };
        var seq = stream.generation(&model, &prompt, null);
        for (prompt[0 .. c.proposals - 1]) |id| seq.lookup.push(id);
        try std.testing.expectEqual(null, (try seq.requestStep(64)).continuation);
        seq.lookup.push(prompt[c.proposals - 1]);
        const block = try seq.requestStep(64);
        try std.testing.expectEqualSlices(u32, prompt[c.proposals..], block.continuation.?);
        try std.testing.expectEqual(if (enabled) @as(usize, c.wide_rows) else c.proposals, block.wanted);
        stream.state.pos.length = 5111;
        try std.testing.expectEqual(9, (try seq.requestStep(64)).wanted);
        stream.state.pos.length = 5119;
        try std.testing.expectEqual(1, (try seq.requestStep(64)).wanted);
    }
}

test "Glimmer long prompt copies never widen an actual draft" {
    var model: gl.Model = undefined;
    model.bits = .q8;
    model.kernels.decode = .nax;
    model.long_copy = true;
    var state: gl.State = undefined;
    state.pos = .{ .length = 7900, .cursor = 2400 };
    state.capacity = 12000;
    var draft: Draft = undefined;
    const ids = [_]u32{ 99, 100, 101, 102, 37, 73, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400 } ++ [1]u32{888} ** 44;
    var seq = Generation{ .model = &model, .state = &state, .draft = &draft, .lookup = .{ .prompt = &ids, .mode = .adaptive } };
    for (ids[0..16]) |id| seq.lookup.push(id);
    try std.testing.expectEqual(c.wide_rows, (try seq.requestStep(64)).wanted);
    try std.testing.expectEqual(21, (try seq.requestStep(21)).wanted);
    state.pos.cursor = 2 * c.window - 1;
    try std.testing.expectEqual(17, (try seq.requestStep(64)).wanted);
    state.pos.cursor = 2 * c.window;
    try std.testing.expectEqual(32, (try seq.requestStep(64)).wanted);
    state.pos.length = 2 * 1280 - 3;
    try std.testing.expectEqual(3, (try seq.requestStep(64)).wanted);
    state.pos.length = 7900;
    seq.lookup.mode = .standard;
    try std.testing.expectEqual(c.proposals, (try seq.requestStep(64)).wanted);
    seq.lookup.mode = .adaptive;
    seq.lookup.push(12);
    try std.testing.expectEqual(null, (try seq.requestStep(64)).continuation);
    try std.testing.expect((try seq.requestStep(64)).wanted <= c.proposals);
}

test "a wide direct tree clips at the turn budget, context, split and frozen KV bank" {
    var model: gl.Model = undefined;
    model.bits = .q8;
    model.kernels.decode = .nax;
    model.long_copy = true;
    var draft: Draft = undefined;
    var state: gl.State = undefined;
    state.pos = .{ .length = 300, .cursor = 300 };
    state.capacity = 8192;
    var seq = Generation{ .model = &model, .state = &state, .draft = &draft, .policy = .{ .width = c.proposals } };
    try std.testing.expectEqual(16, (try seq.requestStep(128)).wanted);
    seq.tree_rows = 32;
    try std.testing.expectEqual(32, (try seq.requestStep(128)).wanted);
    try std.testing.expectEqual(23, (try seq.requestStep(23)).wanted);
    state.capacity = 321;
    try std.testing.expectEqual(21, (try seq.requestStep(128)).wanted);
    state.capacity = 8192;
    state.pos = .{ .length = 620, .cursor = 620 };
    try std.testing.expectEqual(20, (try seq.requestStep(128)).wanted);
    state.pos = .{ .length = 4095, .cursor = 4095 };
    try std.testing.expectEqual(17, (try seq.requestStep(128)).wanted);
    state.pos = .{ .length = 4096, .cursor = 4096 };
    try std.testing.expectEqual(32, (try seq.requestStep(128)).wanted);
    seq.policy.width = 8;
    try std.testing.expectEqual(8, (try seq.requestStep(128)).wanted);
    seq.policy.width = c.proposals;
    model.long_copy = false;
    try std.testing.expectEqual(16, (try seq.requestStep(128)).wanted);
}

test "Glimmer edited spans obey copy bounds and use the original verifier validation" {
    var model: gl.Model = undefined;
    model.bits = .q8;
    model.kernels.decode = .nax;
    model.long_copy = true;
    var draft: Draft = undefined;
    var s: gl.State = undefined;
    s.pos = .{ .length = 400, .cursor = 400 };
    s.capacity = 4100;
    var seq = Generation{ .model = &model, .state = &s, .draft = &draft, .lookup = .{ .mode = .wide }, .anchor = 123 };
    var cur: edits.Cursor = .{ .start = 0, .len = 64 };
    for (cur.forecast[0..64], 0..) |*id, i| id.* = @intCast(i);
    cur.forecast[0] = 123;
    const answer = [_]u32{123};
    try std.testing.expectEqual(32, seq.editStep(64, &answer, &.{}, &cur).?.wanted);
    try std.testing.expectEqual(4, seq.editStep(4, &answer, &.{}, &cur).?.wanted);
    try std.testing.expectEqual(null, seq.editStep(1, &answer, &.{}, &cur));
    s.pos.length = 1278;
    try std.testing.expectEqual(null, seq.editStep(64, &answer, &.{}, &cur));
    s.pos.length = 4092;
    try std.testing.expectEqual(8, seq.editStep(64, &answer, &.{}, &cur).?.wanted);
    seq.lookup.cooldown = 1;
    try std.testing.expectEqual(null, seq.editStep(64, &answer, &.{}, &cur));
    // Invalid jobs fail before any Metal call or mutation of the stream.
    try std.testing.expectError(error.InvalidBlock, batch(&.{.{ .seq = &seq, .wanted = 3, .continuation = &.{1} }}));
    try std.testing.expectError(error.InvalidToken, batch(&.{.{ .seq = &seq, .wanted = 3, .continuation = &.{ 1, c.vocab } }}));
    try std.testing.expectEqual(null, seq.active);
}
