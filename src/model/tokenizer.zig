//! Byte-level BPE for Peregrine's Qwen and Muse Glimmer checkpoints.
//! The caller renders the template including any BOS. Unicode segmentation
//! is shared with tokenizer.m and the added tokens precede byte BPE.

const std = @import("std");

const MAX_TOKEN_ID = 1_000_000;

const SpecialToken = struct {
    content: []const u8,
    id: u32,
};

/// Invert the GPT-2 byte alphabet used by normal vocab entries in the JSON.
const byte_for_cp = blk: {
    var map = [_]i16{-1} ** 324;
    var next: usize = 256;
    for (0..256) |b| {
        switch (b) {
            '!'...'~', 0xa1...0xac, 0xae...0xff => map[b] = @intCast(b),
            else => {
                map[next] = @intCast(b);
                next += 1;
            },
        }
    }
    break :blk map;
};

fn vocabBytes(a: std.mem.Allocator, encoded: []const u8) ![]const u8 {
    const view = std.unicode.Utf8View.init(encoded) catch return error.InvalidTokenizer;
    var it = view.iterator();
    const buf = try a.alloc(u8, encoded.len);
    var len: usize = 0;
    while (it.nextCodepoint()) |cp| : (len += 1) {
        if (cp >= byte_for_cp.len or byte_for_cp[cp] < 0) return error.InvalidTokenizer;
        buf[len] = @intCast(byte_for_cp[cp]);
    }
    return buf[0..len];
}

fn jsonObject(v: std.json.Value) !std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => error.InvalidTokenizer,
    };
}

fn jsonArray(v: std.json.Value) !std.json.Array {
    return switch (v) {
        .array => |a| a,
        else => error.InvalidTokenizer,
    };
}

fn jsonString(v: std.json.Value) ![]const u8 {
    return switch (v) {
        .string => |s| s,
        else => error.InvalidTokenizer,
    };
}

fn jsonU32Value(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |n| blk: {
            if (n < 0) return error.InvalidTokenizer;
            const id = std.math.cast(u32, n) orelse return error.InvalidTokenizer;
            if (id > MAX_TOKEN_ID) return error.InvalidTokenizer;
            break :blk id;
        },
        else => error.InvalidTokenizer,
    };
}

fn jsonFieldObject(o: *const std.json.ObjectMap, field: []const u8) !std.json.ObjectMap {
    return jsonObject(o.get(field) orelse return error.InvalidTokenizer);
}

fn jsonFieldArray(o: *const std.json.ObjectMap, field: []const u8) !std.json.Array {
    return jsonArray(o.get(field) orelse return error.InvalidTokenizer);
}

fn jsonFieldString(o: *const std.json.ObjectMap, field: []const u8) ![]const u8 {
    return jsonString(o.get(field) orelse return error.InvalidTokenizer);
}

fn jsonFieldU32(o: *const std.json.ObjectMap, field: []const u8) !u32 {
    return jsonU32Value(o.get(field) orelse return error.InvalidTokenizer);
}

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,
    /// Both tables hold raw bytes, including partial UTF-8 sequences.
    vocab: std.StringHashMapUnmanaged(u32),
    id_to_token: [][]const u8,
    byte_ids: [256]u32,
    special_tokens: []SpecialToken,
    marker_ids: std.StringHashMapUnmanaged(u32) = .empty,
    special_start: [256]bool,
    /// tokenizer.json's normalizer is NFC (Qwen3.5) rather than none (Qwen4).
    nfc: bool,
    glimmer: bool = false,
    merges: std.AutoHashMapUnmanaged([2]u32, Merge),
    eos_id: u32,

    const no_id = std.math.maxInt(u32);
    const Merge = struct { rank: u32, id: u32 };

    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Load tokenizer.json from `dir_path`.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) !Tokenizer {
        return loadModel(gpa, io, dir_path, false);
    }

    pub fn loadGlimmer(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) !Tokenizer {
        return loadModel(gpa, io, dir_path, true);
    }

    fn loadModel(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, glimmer: bool) !Tokenizer {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
        defer dir.close(io);
        const json_bytes = try dir.readFileAlloc(io, "tokenizer.json", gpa, .limited(128 * 1024 * 1024));
        defer gpa.free(json_bytes);
        // Glimmer 1.5's special IDs, split expression and ignore_merges
        // behavior are a unit. Both supported affine packs use this file.
        if (glimmer) {
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(json_bytes, &digest, .{});
            if (!std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"))
                return error.UnsupportedTokenizer;
        }

        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{});
        defer parsed.deinit();
        const root = try jsonObject(parsed.value);
        const model = try jsonFieldObject(&root, "model");
        // Qwen3.5 normalizes to NFC; Qwen4 has no normalizer.
        const nfc = if (root.get("normalizer")) |v| switch (v) {
            .null => false,
            else => blk: {
                const normalizer = try jsonObject(v);
                if (!std.mem.eql(u8, try jsonFieldString(&normalizer, "type"), "NFC")) return error.UnsupportedTokenizer;
                break :blk true;
            },
        } else false;

        // vocab: { token: id }
        const vocab_obj = try jsonFieldObject(&model, "vocab");
        var vocab: std.StringHashMapUnmanaged(u32) = .empty;
        try vocab.ensureTotalCapacity(a, @intCast(vocab_obj.count()));
        var byte_ids = [_]u32{no_id} ** 256;
        var seen_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer seen_ids.deinit(gpa);
        var max_id: u32 = 0;
        {
            var it = vocab_obj.iterator();
            while (it.next()) |e| {
                const id = try jsonU32Value(e.value_ptr.*);
                if ((try seen_ids.getOrPut(gpa, id)).found_existing) return error.InvalidTokenizer;
                const bytes = try vocabBytes(a, e.key_ptr.*);
                vocab.putAssumeCapacityNoClobber(bytes, id);
                if (bytes.len == 1) byte_ids[bytes[0]] = id;
                if (id > max_id) max_id = id;
            }
        }

        // added/special tokens: { id, content }
        var added: std.AutoHashMapUnmanaged(u32, []const u8) = .empty;
        defer added.deinit(gpa);
        var special_tokens: std.ArrayList(SpecialToken) = .empty;
        var special_start = [_]bool{false} ** 256;
        var eos_id: u32 = 0;
        var saw_eos = false;
        if (root.get("added_tokens")) |at| {
            const added_tokens = switch (at) {
                .null => null,
                .array => |arr| arr,
                else => return error.InvalidTokenizer,
            };
            if (added_tokens) |arr| {
                for (arr.items) |tok| {
                    const o = try jsonObject(tok);
                    const id = try jsonFieldU32(&o, "id");
                    if ((try seen_ids.getOrPut(gpa, id)).found_existing) return error.InvalidTokenizer;
                    const content = try a.dupe(u8, try jsonFieldString(&o, "content"));
                    try added.put(gpa, id, content);
                    try special_tokens.append(a, .{ .content = content, .id = id });
                    if (content.len != 0) special_start[content[0]] = true;
                    if (id > max_id) max_id = id;
                    if (std.mem.eql(u8, content, if (glimmer) "<|eot|>" else "<|im_end|>")) {
                        eos_id = id;
                        saw_eos = true;
                    }
                }
            }
        }
        if (!saw_eos) return error.InvalidTokenizer;
        std.mem.sort(SpecialToken, special_tokens.items, {}, struct {
            fn lt(_: void, lhs: SpecialToken, rhs: SpecialToken) bool {
                return lhs.content.len > rhs.content.len;
            }
        }.lt);

        var marker_ids: std.StringHashMapUnmanaged(u32) = .empty;
        if (glimmer) {
            try marker_ids.ensureTotalCapacity(a, @intCast(special_tokens.items.len));
            for (special_tokens.items) |t| marker_ids.putAssumeCapacityNoClobber(t.content, t.id);
        }

        // id -> raw bytes, including literal special-token contents
        const token_count = std.math.add(usize, @as(usize, max_id), 1) catch return error.InvalidTokenizer;
        const id_to_token = try a.alloc([]const u8, token_count);
        @memset(id_to_token, "");
        {
            var it = vocab.iterator();
            while (it.next()) |e| {
                id_to_token[e.value_ptr.*] = e.key_ptr.*;
            }
        }
        {
            var it = added.iterator();
            while (it.next()) |e| {
                id_to_token[e.key_ptr.*] = e.value_ptr.*;
            }
        }

        // merges: [[left, right], ...], rank = index
        var rules: std.AutoHashMapUnmanaged([2]u32, Merge) = .empty;
        const merges = try jsonFieldArray(&model, "merges");
        try rules.ensureTotalCapacity(a, std.math.cast(u32, merges.items.len) orelse return error.InvalidTokenizer);
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(gpa);
        for (merges.items, 0..) |m, rank| {
            // Newer tokenizer.json files store a merge as ["l", "r"], older
            // ones as "l r". Byte-level symbols never contain a space.
            const names: [2][]const u8 = switch (m) {
                .string => |merge| blk: {
                    const space = std.mem.indexOfScalar(u8, merge, ' ') orelse return error.InvalidTokenizer;
                    if (std.mem.indexOfScalarPos(u8, merge, space + 1, ' ') != null) return error.InvalidTokenizer;
                    break :blk .{ merge[0..space], merge[space + 1 ..] };
                },
                else => blk: {
                    const pair = try jsonArray(m);
                    if (pair.items.len != 2) return error.InvalidTokenizer;
                    break :blk .{ try jsonString(pair.items[0]), try jsonString(pair.items[1]) };
                },
            };
            const left = try jsonFieldU32(&vocab_obj, names[0]);
            const right = try jsonFieldU32(&vocab_obj, names[1]);
            joined.clearRetainingCapacity();
            try joined.appendSlice(gpa, id_to_token[left]);
            try joined.appendSlice(gpa, id_to_token[right]);
            const entry = rules.getOrPutAssumeCapacity(.{ left, right });
            if (entry.found_existing) return error.InvalidTokenizer;
            entry.value_ptr.* = .{ .rank = @intCast(rank), .id = vocab.get(joined.items) orelse return error.InvalidTokenizer };
        }

        return .{
            .arena = arena,
            .vocab = vocab,
            .id_to_token = id_to_token,
            .byte_ids = byte_ids,
            .special_tokens = try special_tokens.toOwnedSlice(a),
            .special_start = special_start,
            .marker_ids = marker_ids,
            .nfc = nfc,
            .glimmer = glimmer,
            .merges = rules,
            .eos_id = eos_id,
        };
    }

    /// Decode ids to UTF-8 text. Normal tokens are byte-level decoded; special
    /// tokens are emitted as their literal content. Caller owns the result.
    pub fn decode(self: *const Tokenizer, gpa: std.mem.Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (ids) |id| {
            if (id >= self.id_to_token.len) return error.InvalidTokenId;
            try out.appendSlice(gpa, self.id_to_token[id]);
        }
        return out.toOwnedSlice(gpa);
    }

    /// Encode UTF-8 text to ids: pre-tokenize, then merge byte ids using BPE.
    /// Caller owns the result. Glimmer's case-sensitive splitting and
    /// 1–3 digit groups also apply to all-ASCII input.
    pub fn encode(self: *const Tokenizer, gpa: std.mem.Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        var nodes: std.ArrayList(Node) = .empty;
        defer nodes.deinit(gpa);
        var queue: MergeQueue = .empty;
        defer queue.deinit(gpa);

        var split: Encoder = .{ .tok = self, .gpa = gpa, .nodes = &nodes, .queue = &queue, .out = &out };
        var i: usize = 0;
        while (i < text.len) {
            if (self.matchSpecial(text[i..])) |special| {
                try out.append(gpa, special.id);
                i += special.content.len;
                continue;
            }
            // Added tokens are split out before pre-tokenization (as in HF), so
            // no pre-token may run into the next one: `.<|im_end|>` must stay
            // `.` + `<|im_end|>`, not a punctuation run that swallows `<|`.
            const end = self.nextSpecial(text, i + 1);
            try split.segment(text[i..end]);
            i = end;
        }
        return out.toOwnedSlice(gpa);
    }

    extern fn prg_split_unicode(
        text: [*]const u16,
        len: usize,
        nfc: bool,
        glimmer: bool,
        context: *Encoder,
        emit: *const fn (*Encoder, [*]const u8, usize) callconv(.c) bool,
    ) bool;

    /// Both splitters feed pre-tokens to the same BPE state.
    const Encoder = struct {
        tok: *const Tokenizer,
        gpa: std.mem.Allocator,
        nodes: *std.ArrayList(Node),
        queue: *MergeQueue,
        out: *std.ArrayList(u32),
        failure: ?anyerror = null,

        // One Unicode comment should not send an entire source file through
        // Foundation. Keep short ASCII islands with the Unicode on either side
        // so we don't pay for a regex invocation at each change of script.
        fn segment(s: *Encoder, text: []const u8) !void {
            var pending: usize = 0;
            var start: usize = 0;
            while (start < text.len) {
                var end = start;
                while (end < text.len and std.ascii.isAscii(text[end])) end += 1;
                if (start == 0 and end == text.len) return s.encodeAscii(text);
                if (!s.tok.glimmer) break;
                if (end - start >= 64) {
                    var lo = start;
                    var hi = end;
                    while (lo < hi and !glimmerBoundary(text, lo)) lo += 1;
                    while (hi > lo and !glimmerBoundary(text, hi)) hi -= 1;
                    if (lo < hi) {
                        if (pending < lo) try s.encodeUnicode(text[pending..lo]);
                        try s.encodeAscii(text[lo..hi]);
                        pending = hi;
                    }
                }
                start = end + 1;
            }
            if (pending < text.len) try s.encodeUnicode(text[pending..]);
        }

        fn encodeUnicode(s: *Encoder, text: []const u8) !void {
            // NSString's UTF-8 initializer strips a leading U+FEFF, which
            // is prompt content even at the start of a span.
            const units = try std.unicode.utf8ToUtf16LeAlloc(s.gpa, text);
            defer s.gpa.free(units);
            if (!prg_split_unicode(units.ptr, units.len, s.tok.nfc, s.tok.glimmer, s, emit)) return s.failure orelse error.InvalidUtf8;
        }

        fn encodeAscii(s: *Encoder, text: []const u8) !void {
            var i: usize = 0;
            while (i < text.len) {
                const end = if (s.tok.glimmer) nextPreToken(text, i, true) else nextPreToken(text, i, false);
                std.debug.assert(end > i);
                try s.tok.bpe(s.gpa, text[i..end], s.nodes, s.queue, s.out);
                i = end;
            }
        }

        fn emit(s: *Encoder, ptr: [*]const u8, len: usize) callconv(.c) bool {
            s.tok.bpe(s.gpa, ptr[0..len], s.nodes, s.queue, s.out) catch |err| {
                s.failure = err;
                return false;
            };
            return true;
        }
    };

    fn nextSpecial(self: *const Tokenizer, text: []const u8, start: usize) usize {
        var i = start;
        if (self.glimmer) {
            // Only the pinned Glimmer vocabulary guarantees this initial byte.
            while (std.mem.findScalarPos(u8, text, i, '<')) |pos| {
                if (self.matchSpecial(text[pos..]) != null) return pos;
                i = pos + 1;
            }
            return text.len;
        }
        while (i < text.len and self.matchSpecial(text[i..]) == null) i += 1;
        return i;
    }

    fn matchSpecial(self: *const Tokenizer, text: []const u8) ?SpecialToken {
        if (!self.special_start[text[0]]) return null;
        // All 2,048 Glimmer markers begin with <|. Avoid scanning the full
        // table for every angle bracket in tool output and source code.
        if (self.glimmer) {
            if (text.len < 2 or text[1] != '|') return null;
            // The pinned vocabulary has no marker containing an interior
            // '>'. Bound the search even for malformed marker-like text.
            const bound = @min(self.special_tokens[0].content.len, text.len);
            const last = std.mem.indexOfScalar(u8, text[0..bound], '>') orelse return null;
            const key = text[0 .. last + 1];
            return .{ .content = key, .id = self.marker_ids.get(key) orelse return null };
        }
        for (self.special_tokens) |special| {
            if (special.content.len > 0 and std.mem.startsWith(u8, text, special.content)) {
                return special;
            }
        }
        return null;
    }

    const Node = struct { prev: usize, next: usize, id: u32 };
    const Candidate = struct {
        start: usize,
        end: usize,
        rule: Merge,

        fn order(_: void, a: Candidate, b: Candidate) std.math.Order {
            if (a.rule.rank == b.rule.rank) return std.math.order(a.start, b.start);
            return std.math.order(a.rule.rank, b.rule.rank);
        }
    };
    const MergeQueue = std.PriorityQueue(Candidate, void, Candidate.order);

    fn queuePair(self: *const Tokenizer, gpa: std.mem.Allocator, nodes: []const Node, start: usize, queue: *MergeQueue) !void {
        const left = nodes[start];
        if (left.next == nodes.len) return;
        const right = nodes[left.next];
        if (self.merges.get(.{ left.id, right.id })) |rule| {
            try queue.push(gpa, .{ .start = start, .end = right.next, .rule = rule });
        }
    }

    fn bpe(
        self: *const Tokenizer,
        gpa: std.mem.Allocator,
        word: []const u8,
        nodes: *std.ArrayList(Node),
        queue: *MergeQueue,
        out: *std.ArrayList(u32),
    ) !void {
        if (word.len == 1) {
            const id = self.byte_ids[word[0]];
            if (id == no_id) return error.UnknownToken;
            return out.append(gpa, id);
        }
        // Required by Glimmer's ignore_merges=true. For Qwen this is an
        // equivalent shortcut since its vocabulary re-merges to its own IDs.
        if (self.vocab.get(word)) |id| {
            try out.append(gpa, id);
            return;
        }
        try nodes.resize(gpa, word.len);
        for (word, nodes.items, 0..) |b, *node, i| {
            const id = self.byte_ids[b];
            if (id == no_id) return error.UnknownToken;
            node.* = .{ .id = id, .prev = i -| 1, .next = i + 1 };
        }
        for (0..word.len - 1) |i| try self.queuePair(gpa, nodes.items, i, queue);
        while (queue.pop()) |c| {
            const left = &nodes.items[c.start];
            const mid = left.next;
            // Spans only grow. If either symbol merged elsewhere, this pair
            // no longer covers [start,end); consumed nodes point to word.len.
            if (mid >= c.end or nodes.items[mid].next != c.end) continue;
            left.id = c.rule.id;
            left.next = c.end;
            nodes.items[mid].next = word.len;
            if (c.end < word.len) nodes.items[c.end].prev = c.start;
            if (c.start != 0) try self.queuePair(gpa, nodes.items, left.prev, queue);
            try self.queuePair(gpa, nodes.items, c.start, queue);
        }
        var i: usize = 0;
        while (i < word.len) : (i = nodes.items[i].next) try out.append(gpa, nodes.items[i].id);
    }
};

fn isAlpha(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z');
}
fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}
fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c;
}
fn lower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + 32 else c;
}

// These are sufficient cuts in the ordered Glimmer expression. A horizontal
// space cannot finish a pre-token that ends in visible ASCII. After LF the
// punctuation suffix can still consume a slash and a whitespace match can
// cross another line, so only cut before visible ASCII other than '/'.
fn glimmerBoundary(text: []const u8, i: usize) bool {
    if (i == 0 or i == text.len) return true;
    const left = text[i - 1];
    const right = text[i];
    return ((right == ' ' or right == '\t') and left >= '!' and left <= '~') or
        (left == '\n' and right >= '!' and right <= '~' and right != '/');
}

fn contractionEnd(t: []const u8, i: usize) usize {
    const n = t.len;
    if (i + 1 < n and t[i] == '\'') {
        const c1 = lower(t[i + 1]);
        if (i + 2 < n) {
            const c2 = lower(t[i + 2]);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return i + 3;
        }
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return i + 2;
    }
    return i;
}

/// ASCII forms of the checkpoint's ordered regex alternatives. Any
/// span that includes Unicode uses the full expression in tokenizer.m.
fn nextPreToken(t: []const u8, i: usize, comptime glimmer: bool) usize {
    const n = t.len;
    // Glimmer attaches an optional contraction to the preceding word.
    // Qwen takes it as a separate match at the current position.
    if (!glimmer) {
        const end = contractionEnd(t, i);
        if (end != i) return end;
    }
    // 2. Optional non-letter/digit lead, then letters.
    {
        const opt = t[i] != '\r' and t[i] != '\n' and !isAlpha(t[i]) and !isDigit(t[i]);
        const ls = if (opt) i + 1 else i;
        if (ls < n and isAlpha(t[ls])) {
            if (glimmer) {
                // In ASCII the two Unicode word alternatives collapse
                // to one nonempty run of capitals followed by lowercase,
                // with either part individually optional.
                var j = ls;
                while (j < n and std.ascii.isUpper(t[j])) j += 1;
                while (j < n and std.ascii.isLower(t[j])) j += 1;
                return contractionEnd(t, j);
            }
            var j = ls + 1;
            while (j < n and isAlpha(t[j])) j += 1;
            return j;
        }
    }
    // 3. Up to three consecutive digits for Glimmer, one for Qwen.
    if (isDigit(t[i])) {
        var end = i + 1;
        if (glimmer) while (end < n and end < i + 3 and isDigit(t[end])) {
            end += 1;
        };
        return end;
    }
    // 4. " ?[^\s\p{L}\p{N}]+[\r\n]*"  (optional one space, punctuation run, trailing CRLF)
    {
        var j = i;
        if (t[j] == ' ' and j + 1 < n and !isSpace(t[j + 1]) and !isAlpha(t[j + 1]) and !isDigit(t[j + 1])) j += 1;
        if (j < n and !isSpace(t[j]) and !isAlpha(t[j]) and !isDigit(t[j])) {
            while (j < n and !isSpace(t[j]) and !isAlpha(t[j]) and !isDigit(t[j])) j += 1;
            while (j < n and (t[j] == '\r' or t[j] == '\n' or (glimmer and t[j] == '/'))) j += 1;
            return j;
        }
    }
    // run of whitespace [i, j)
    var j = i;
    while (j < n and isSpace(t[j])) j += 1;
    // 5. \s*[\r\n]+  (match up to and including the last CRLF in the run)
    {
        var k = j;
        while (k > i and !(t[k - 1] == '\r' or t[k - 1] == '\n')) k -= 1;
        if (k > i) return k;
    }
    // 6. \s+(?!\S) and 7. \s+
    if (j == n) return j; // trailing whitespace -> all of it
    if (j - i >= 2) return j - 1; // leave the last ws char for the following word
    return i + 1; // a lone ws char before a word
}

test "Glimmer ASCII runs cut only at complete pre-token boundaries" {
    for ([_][]const u8{ "", "a", "foo bar", "?!\t_", "a\r\n//word", "\n\n  tool", "\n \r\n", "A's\tB", " !\n/Z", "\nA/!", " \t \na" }) |text| {
        var i: usize = 0;
        while (i < text.len) {
            const end = nextPreToken(text, i, true);
            for (i + 1..end) |cut| try std.testing.expect(!glimmerBoundary(text, cut));
            i = end;
        }
    }
    try std.testing.expect(glimmerBoundary("a b", 1));
    try std.testing.expect(glimmerBoundary("!\nz", 2));
    try std.testing.expect(!glimmerBoundary("!\n//", 2));
    try std.testing.expect(!glimmerBoundary("\n \n", 1));
}

test "Glimmer ASCII split keeps acronyms, contractions, grouped numbers and slash suffixes" {
    const t = "parseHTTPResponse42N7 we'll O'REILLY 1234567 !\r\n//hi\n  \tEnd";
    const want = [_][]const u8{ "parse", "HTTPResponse", "42", "N", "7", " we'll", " O'RE", "ILLY", " ", "123", "456", "7", " !\r\n//", "hi", "\n", "  ", "\tEnd" };
    var i: usize = 0;
    for (want) |piece| {
        const end = nextPreToken(t, i, true);
        try std.testing.expectEqualStrings(piece, t[i..end]);
        i = end;
    }
    try std.testing.expectEqual(t.len, i);
}

test "jsonU32Value validates tokenizer id ranges" {
    try std.testing.expectEqual(@as(u32, 7), try jsonU32Value(.{ .integer = 7 }));
    try std.testing.expectError(error.InvalidTokenizer, jsonU32Value(.{ .integer = -1 }));
    try std.testing.expectError(error.InvalidTokenizer, jsonU32Value(.{ .integer = std.math.maxInt(u32) }));
    try std.testing.expectError(error.InvalidTokenizer, jsonU32Value(.{ .integer = @as(i64, std.math.maxInt(u32)) + 1 }));
    try std.testing.expectError(error.InvalidTokenizer, jsonU32Value(.{ .string = "not an id" }));
}

test "byte BPE preserves merge priority, leftmost ties, and literal special tokens" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "tokenizer.json",
        .data =
        \\{"model":{"vocab":{"a":0,"b":1,"c":2,"aa":4,"bc":5,"abc":6,"aaabc":7,"cc":8,"Ġ":9,"Ã":10,"©":11},
        \\"merges":[["a","a"],["b","c"],["c","c"],["a","bc"],["aa","abc"]]},
        \\"added_tokens":[{"id":3,"content":"<|im_end|>"}]}
        ,
    });
    var path_buf: [4096]u8 = undefined;
    const path_len = try tmp.dir.realPath(std.testing.io, &path_buf);

    var tok = try Tokenizer.load(gpa, std.testing.io, path_buf[0..path_len]);
    defer tok.deinit();
    try std.testing.expectEqual(@as(u32, 3), tok.eos_id);
    const input = " aaaaabcc<|im_end|>é";
    const ids = try tok.encode(gpa, input);
    defer gpa.free(ids);
    // aa|aa|a|bc|c after the first two ranks; cc no longer exists, and
    // a+bc then aa+abc must both be discovered to the left of the merge.
    try std.testing.expectEqualSlices(u32, &.{ 9, 4, 7, 2, 3, 10, 11 }, ids);
    const decoded = try tok.decode(gpa, ids);
    defer gpa.free(decoded);
    try std.testing.expectEqualStrings(input, decoded);
}

test "encode splits added tokens before pre-tokenization; string merges load" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "tokenizer.json",
        .data =
        \\{"model":{"vocab":{".":0,"a":1,"b":2,"ab":3,"<":4,"|":5},"merges":["a b"]},"added_tokens":[{"id":6,"content":"<|im_end|>"}]}
        ,
    });
    var path_buf: [4096]u8 = undefined;
    const path_len = try tmp.dir.realPath(std.testing.io, &path_buf);

    var tok = try Tokenizer.load(gpa, std.testing.io, path_buf[0..path_len]);
    defer tok.deinit();
    // Punctuation before a control token must not absorb its leading `<|`.
    const ids = try tok.encode(gpa, "ab.<|im_end|>ab");
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 3, 0, 6, 3 }, ids);
}

test "non-ASCII spans take the Unicode split, with NFC only when the tokenizer asks" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [4096]u8 = undefined;
    const path_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    // "aÃ©" is a + é (C3 A9) and "ï»¿" is U+FEFF in byte-level form.
    const model =
        \\"model":{"vocab":{"a":0,"aÃ©":1,"ï»¿":2},"merges":[]},"added_tokens":[{"id":3,"content":"<|im_end|>"}]
    ;
    for ([_][]const u8{ "{\"type\":\"NFC\"}", "null", "{\"type\":\"NFKC\"}" }, 0..) |normalizer, i| {
        const json = try std.fmt.allocPrint(gpa, "{{\"normalizer\":{s},{s}}}", .{ normalizer, model });
        defer gpa.free(json);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer.json", .data = json });
        if (i == 2) {
            try std.testing.expectError(error.UnsupportedTokenizer, Tokenizer.load(gpa, std.testing.io, path_buf[0..path_len]));
            continue;
        }
        var tok = try Tokenizer.load(gpa, std.testing.io, path_buf[0..path_len]);
        defer tok.deinit();
        // é as e + U+0301 composes only under NFC. A U+FEFF right after an
        // added token is kept, though Foundation drops a leading one from
        // UTF-8.
        if (i == 0) {
            const ids = try tok.encode(gpa, "ae\u{301}<|im_end|>\u{feff}");
            defer gpa.free(ids);
            try std.testing.expectEqualSlices(u32, &.{ 1, 3, 2 }, ids);
        } else {
            try std.testing.expectError(error.UnknownToken, tok.encode(gpa, "ae\u{301}"));
            const ids = try tok.encode(gpa, "a\u{e9}<|im_end|>\u{feff}");
            defer gpa.free(ids);
            try std.testing.expectEqualSlices(u32, &.{ 1, 3, 2 }, ids);
        }
    }
}

test "load rejects malformed tokenizer JSON shape" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "tokenizer.json",
        .data =
        \\{"model":{"vocab":{"a":-1},"merges":[["a","b"]]},"added_tokens":[{"id":3,"content":"<|im_end|>"}]}
        ,
    });
    var path_buf: [4096]u8 = undefined;
    const path_len = try tmp.dir.realPath(std.testing.io, &path_buf);

    try std.testing.expectError(error.InvalidTokenizer, Tokenizer.load(gpa, std.testing.io, path_buf[0..path_len]));
}
