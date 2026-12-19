//! Request-local prompt lookup. A repeated span or replacement only
//! proposes tokens. The same greedy target verifies every proposal.
const std = @import("std");
/// A local proposal fills all but the anchor row of a verifier round.
pub const max_span = 64;
const match = 8;
const sync = 3;
const max_edit = 8;
const history = 1 + max_edit + sync;
const slots = 4096;
const buckets = 4;
const rules = 8;
const Token = u32;

const Rule = struct {
    from: []const Token,
    left: ?Token,
    to: [max_edit + 1]Token,
    len: usize,
};

const Scan = struct {
    pos: usize,
    rule: ?usize = null,
    offset: usize = 0,

    fn read(s: *Scan, table: *const Lookup) ?Token {
        if (s.pos >= table.prompt.len) return null;
        if (s.rule == null) s.rule = table.ruleAt(s.pos);
        if (s.rule) |i| {
            const change = &table.subs[i];
            const t = change.to[s.offset];
            s.offset += 1;
            if (s.offset == change.len) s.* = .{ .pos = s.pos + change.from.len };
            return t;
        }
        const t = table.prompt[s.pos];
        s.pos += 1;
        return t;
    }
};
const Gap = struct { source: usize, n: usize = 0 };

pub const Lookup = struct {
    prompt: []const Token,
    pieces: []const []const u8 = &.{},
    last: [history]Token = @splat(0),
    n: usize = 0,
    limit: usize,
    index: [slots][buckets]u32 = @splat(@splat(0)),
    cursor: ?Scan = null,
    gap: ?Gap = null,
    used: usize = 0,
    subs: [rules]Rule = undefined,
    output: [max_span - 1]Token = undefined,

    fn key(ids: []const Token) usize {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids)) % slots;
    }

    pub fn init(prompt: []const Token, limit: usize) Lookup {
        var self: Lookup = .{ .prompt = prompt, .limit = @min(max_span, limit) };
        if (limit > 1 and prompt.len > match) {
            for (match..prompt.len) |end| {
                const bucket = &self.index[key(prompt[end - match .. end])];
                std.mem.copyBackwards(u32, bucket[1..], bucket[0 .. buckets - 1]);
                bucket[0] = @intCast(end);
            }
        }
        return self;
    }

    // The same name can start a token or follow whitespace or
    // punctuation in that token. Compare the preceding word either way.
    fn sameLeft(self: *const Lookup, a: Token, b: Token) bool {
        if (a == b) return true;
        if (a >= self.pieces.len or b >= self.pieces.len) return false;
        const separators = " .\t()[]{}";
        const x = std.mem.trimStart(u8, self.pieces[a], separators);
        const y = std.mem.trimStart(u8, self.pieces[b], separators);
        return x.len > 0 and std.ascii.isAlphanumeric(x[0]) and std.mem.eql(u8, x, y);
    }

    // More specific matches take priority. A recently verified edit wins
    // ties. Contradicting a rule removes it for the rest of this scan.
    fn ruleAt(self: *const Lookup, pos: usize) ?usize {
        var best: ?usize = null;
        for (self.subs[0..self.used], 0..) |*r, i| {
            if (best != null and r.from.len < self.subs[best.?].from.len) continue;
            if (r.left) |id| {
                if (pos == 0 or !self.sameLeft(self.prompt[pos - 1], id)) continue;
            }
            if (std.mem.startsWith(Token, self.prompt[pos..], r.from)) best = i;
        }
        return best;
    }
    pub fn append(self: *Lookup, token: Token) void {
        if (self.limit < 2) return;
        std.mem.copyForwards(Token, self.last[0 .. history - 1], self.last[1..]);
        self.last[history - 1] = token;
        self.n += 1;
        if (self.cursor) |*cursor| {
            const source = cursor.pos;
            const progress = cursor.offset;
            if (cursor.read(self)) |proposal| {
                if (proposal == token) return;
                if (self.ruleAt(source)) |index| {
                    self.used -= 1;
                    std.mem.copyForwards(Rule, self.subs[index..self.used], self.subs[index + 1 .. self.used + 1]);
                }
                self.gap = .{ .source = source, .n = progress };
            }
            self.cursor = null;
        }
        if (self.gap) |*gap| {
            gap.n += 1;
            if (gap.n >= sync) self.realign(gap.*);
        }
    }

    // After a mismatch, search a short distance from the last known
    // position. A fresh 3-token match restores the pointer. Remember a
    // short replacement only after seeing its complete verified output.
    fn realign(self: *Lookup, gap: Gap) void {
        const lo = gap.source;
        const common = self.last[history - sync ..];
        const changed = gap.n - sync;
        for (0..max_edit + 1) |skipped| {
            const pos = lo + skipped;
            if (pos + sync > self.prompt.len) break;
            if (!std.mem.eql(Token, self.prompt[pos..][0..sync], common)) continue;
            // A pure insertion or deletion needs the preceding matching
            // token as an anchor so both sides of a rule are nonempty.
            const anchor: usize = @intFromBool(skipped == 0 or changed == 0);
            const begin = history - gap.n;
            // The original text can resume immediately after a rule was
            // contradicted. In that case only realign, without recording
            // a replacement that maps a token to itself.
            if ((skipped != 0 or changed != 0) and
                (anchor == 0 or (lo > 0 and self.last[begin - 1] == self.prompt[lo - 1])))
            {
                if (self.used == rules) {
                    std.mem.copyForwards(Rule, self.subs[0 .. rules - 1], self.subs[1..]);
                    self.used -= 1;
                }
                var rule = &self.subs[self.used];
                rule.from = self.prompt[lo - anchor .. pos];
                rule.len = changed + anchor;
                @memcpy(rule.to[0..rule.len], self.last[begin - anchor ..][0..rule.len]);
                // A common suffix can belong to several distinct names.
                // If the prompt contains the new form with the same left
                // context as the edit, keep that context on subsequent
                // substitutions. Also scope spelling variants separately.
                rule.left = null;
                if (anchor == 0 and lo > 0 and begin > 0 and self.last[begin - 1] == self.prompt[lo - 1]) {
                    const new_form = self.last[begin - 1 ..][0 .. changed + 1];
                    const left = self.prompt[lo - 1];
                    if (std.mem.indexOf(Token, self.prompt, new_form) != null) {
                        rule.left = left;
                    } else for (self.subs[0..self.used]) |*prior| {
                        if (prior.left != null and std.mem.eql(Token, prior.from, rule.from)) {
                            rule.left = left;
                            break;
                        }
                    }
                }
                self.used += 1;
            }
            self.cursor = .{ .pos = pos + sync };
            self.gap = null;
            return;
        }
        if (gap.n >= history - 1) self.gap = null;
    }

    pub fn next(self: *Lookup) []const Token {
        if (self.n < match or self.limit < 2) return &.{};
        var continued = self.cursor != null;
        if (!continued) {
            const recent = self.last[history - match ..];
            for (self.index[key(recent)]) |end| {
                if (end == 0) break;
                if (std.mem.eql(Token, self.prompt[end - match .. end], recent)) {
                    // Long verbatim matches need no short probe first.
                    continued = self.n >= history and end >= history and
                        std.mem.eql(Token, self.prompt[end - history .. end], &self.last);
                    self.cursor = .{ .pos = end };
                    self.gap = null;
                    break;
                }
            }
        }
        var scan = self.cursor orelse return &.{};
        const max = if (continued) self.limit else @min(8, self.limit);
        var size: usize = 0;
        while (size < max - 1) : (size += 1) {
            self.output[size] = scan.read(self) orelse break;
        }
        return self.output[0..size];
    }
};
