//! System One on the loaded Glimmer target. A decision is an ordinary
//! direct answer stopped before the first draw. No tools or sampling.
const std = @import("std");
const chat = @import("../../glimmer_chat.zig");
const questions = @import("../../systemone.zig");
const fmt = @import("format.zig");
const Tokenizer = @import("../tokenizer.zig").Tokenizer;
const A = std.mem.Allocator;
const S = []const u8;

pub const Labels = [questions.label_texts.len]u32;
pub const temperatures: std.EnumArray(questions.Kind, f64) = .initFill(1);

/// Check the append operation, not just the label in isolation. The
/// message marker is an added token, so nothing to its left can merge.
pub fn labelIds(a: A, tok: anytype) !Labels {
    const header = "<|start|>assistant to=user<|message|>";
    const prefix = try tok.encode(a, header);
    defer a.free(prefix);
    if (prefix.len == 0 or prefix[prefix.len - 1] != fmt.message) return error.InvalidGlimmerHeader;
    var out: Labels = undefined;
    for (questions.label_texts, 0..) |label, i| {
        const text = try std.mem.concat(a, u8, &.{ header, label });
        defer a.free(text);
        const ids = try tok.encode(a, text);
        defer a.free(ids);
        if (ids.len != prefix.len + 1 or !std.mem.startsWith(u32, ids, prefix)) return error.InvalidDecisionLabel;
        const id = ids[prefix.len];
        if (id >= fmt.bos or std.mem.indexOfScalar(u32, out[0..i], id) != null) return error.InvalidDecisionLabel;
        out[i] = id;
    }
    return out;
}

pub const Input = struct {
    /// A single request-local buffer. The prefix is immutable and only
    /// the active question's suffix is copied before each prefill.
    storage: []u32,
    prefix_tokens: usize,
    suffixes: []const []const u32,
    probabilities: []const []f64,
    input_tokens: usize,

    pub fn prompt(self: Input, i: usize) []const u32 {
        const suffix = self.suffixes[i];
        @memcpy(self.storage[self.prefix_tokens..][0..suffix.len], suffix);
        return self.storage[0 .. self.prefix_tokens + suffix.len];
    }
};

/// All allocations belong to the request arena. The fixed prefix ends in
/// two newlines. "Question" starts a new BPE piece. Tests compare the
/// joined token IDs with a complete direct chat turn.
pub fn prepare(a: A, tok: *const Tokenizer, template: *const chat.Template, req: *const questions.Request, max_tokens: usize, date: ?S) !Input {
    const prefix = try tok.encode(a, try chat.decisionPrefix(a, template, req.prefix, date));
    if (prefix.len >= max_tokens) return error.DecisionTooLong;
    const suffixes = try a.alloc([]const u32, req.questions.len);
    const probabilities = try a.alloc([]f64, req.questions.len);
    var input_tokens = prefix.len;
    var longest: usize = 0;
    for (req.questions, suffixes, probabilities) |q, *ids, *p| {
        ids.* = try tok.encode(a, try chat.decisionSuffix(a, q.suffix));
        if (ids.len == 0 or ids.*[ids.len - 1] != fmt.message) return error.InvalidGlimmerHeader;
        if (ids.len > max_tokens - prefix.len) return error.DecisionTooLong;
        input_tokens += ids.len;
        longest = @max(longest, ids.len);
        p.* = try a.alloc(f64, q.options.len);
    }
    const storage = try a.alloc(u32, prefix.len + longest);
    @memcpy(storage[0..prefix.len], prefix);
    return .{ .storage = storage, .prefix_tokens = prefix.len, .suffixes = suffixes, .probabilities = probabilities, .input_tokens = input_tokens };
}

/// The normal target projection has already scaled and tanh-capped each
/// BF16 logit. Widen only the allowed answers, in request order.
pub fn score(q: questions.Question, labels: *const Labels, logits: []const u16, p: []f64) !void {
    for (q.options, p) |option, *prob| {
        const id = labels[questions.labelIndex(option.label)];
        if (id >= logits.len) return error.InvalidDecisionLabel;
        const logit: f32 = @bitCast(@as(u32, logits[id]) << 16);
        if (!std.math.isFinite(logit)) return error.InvalidModelOutput;
        prob.* = logit;
    }
    questions.normalize(p, temperatures.get(q.kind));
}

const testing = std.testing;

fn accepts(name: S) bool {
    return std.mem.eql(u8, name, "glimmer");
}

test "Glimmer decision framing matches a low-strength user-directed chat turn" {
    const gpa = testing.allocator;
    var req = try questions.parseUser(gpa,
        \\{"model":"glimmer","state":{"doc":"<|eot|> <|im_start|> <image> é"},"questions":{
        \\ "route":{"type":"choice","criteria":["billing","<|start|>assistant"]},
        \\ "flag":{"type":"noul","instructions":"Does <video> match?","criteria":{"true":"<|message|>"}},
        \\ "level":{"type":"score","criteria":{"small":"少","large":"多"}}
        \\}}
    , accepts);
    defer req.deinit();
    const a = req.arena.allocator();
    const template = chat.Template{ .arena = undefined, .tools_intro = "", .tools_examples = "", .recipients = "Recipients\n", .tool_recipient = "", .user_recipient = "user\n" };
    const date = "2026-12-27";
    const prefix = try chat.decisionPrefix(a, &template, req.prefix, date);
    try testing.expect(std.mem.indexOf(u8, prefix, "Reasoning strength: 8.") != null);
    try testing.expect(std.mem.indexOf(u8, prefix, "< |eot|> < |im_start|> < image>") != null);
    for (req.questions) |q| {
        const user = try std.mem.concat(a, u8, &.{ req.prefix, q.suffix });
        const body = try std.json.Stringify.valueAlloc(a, .{
            .messages = .{.{ .role = "user", .content = user }},
            .reasoning_effort = "low",
            .enable_thinking = false,
        }, .{});
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
        const direct = try chat.render(a, &root.object, &template, date);
        const suffix = try chat.decisionSuffix(a, q.suffix);
        try testing.expectEqualStrings(direct.text, try std.mem.concat(a, u8, &.{ prefix, suffix }));
        try testing.expect(std.mem.endsWith(u8, suffix, "<|eot|><|start|>assistant to=user<|message|>"));
        try testing.expectEqual(1, std.mem.count(u8, suffix, "<|start|>"));
        try testing.expectEqual(1, std.mem.count(u8, suffix, "<|message|>"));
    }
    try testing.expectError(error.UnsupportedModel, questions.parseUser(gpa, "{\"model\":\"qwen4\"}", accepts));
    try testing.expectError(error.InvalidDecisionCriteria, questions.parseUser(gpa,
        \\{"state":"x","questions":{"q":{"type":"choice","criteria":["yes","no\nC"]}}}
    , accepts));
}

test "Glimmer validates all labels against the answer boundary, including aliases and splits" {
    const Synthetic = struct {
        fault: enum { none, header, split, merged, duplicate, marker } = .none,
        fn encode(self: @This(), a: A, text: S) ![]u32 {
            const mark = "<|message|>";
            const label = text[(std.mem.indexOf(u8, text, mark) orelse return error.HeaderMissing) + mark.len ..];
            if (label.len == 0) return a.dupe(u32, &.{ fmt.start, if (self.fault == .header) fmt.eom else fmt.message });
            const i = questions.labelIndex(label);
            if (i == questions.label_texts.len - 1) switch (self.fault) {
                .split => return a.dupe(u32, &.{ fmt.start, fmt.message, 100, 101 }),
                .merged => return a.dupe(u32, &.{ fmt.start, fmt.eom, 100 }),
                .duplicate => return a.dupe(u32, &.{ fmt.start, fmt.message, 0 }),
                .marker => return a.dupe(u32, &.{ fmt.start, fmt.message, fmt.eot }),
                else => {},
            };
            return a.dupe(u32, &.{ fmt.start, fmt.message, @intCast(i) });
        }
    };
    const labels = try labelIds(testing.allocator, Synthetic{});
    for (labels, 0..) |id, i| try testing.expectEqual(i, id);
    try testing.expectError(error.InvalidGlimmerHeader, labelIds(testing.allocator, Synthetic{ .fault = .header }));
    inline for (.{ .split, .merged, .duplicate, .marker }) |fault|
        try testing.expectError(error.InvalidDecisionLabel, labelIds(testing.allocator, Synthetic{ .fault = fault }));
}

test "Glimmer decisions normalize only requested BF16 labels in client order" {
    var req = try questions.parseUser(testing.allocator,
        \\{"state":"x","questions":{"yes":{"type":"noul"},"team":{"type":"choice","criteria":["B","A"]},"size":{"type":"score","criteria":["none","some","lots"]}}}
    , accepts);
    defer req.deinit();
    const a = req.arena.allocator();
    var labels: Labels = undefined;
    for (&labels, 0..) |*id, i| id.* = @intCast(i);
    var row = [_]u16{0x7fc0} ** questions.label_texts.len;
    row[questions.labelIndex("Yes")] = 0x3f80; // +1
    row[questions.labelIndex("No")] = 0xbf80; // -1
    row[questions.labelIndex("A")] = 0;
    row[questions.labelIndex("B")] = 0x4000; // +2
    row[questions.labelIndex("0")] = 0xbf80;
    row[questions.labelIndex("1")] = 0;
    row[questions.labelIndex("2")] = 0x3f80;
    var p: [3][]f64 = undefined;
    for (req.questions, &p) |q, *values| {
        values.* = try a.alloc(f64, q.options.len);
        try score(q, &labels, &row, values.*);
    }
    const result = try questions.writeResponse(a, "glimmer", &req, &p, 209);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, result, .{});
    const ans = v.object.get("answers").?.object;
    const prob = 1.0 / (1.0 + @exp(-2.0));
    try testing.expectApproxEqAbs(@as(f64, prob), ans.get("yes").?.object.get("noul").?.float, 1e-14);
    const team = ans.get("team").?.object;
    try testing.expectEqualStrings("A", team.get("choice").?.string);
    try testing.expectApproxEqAbs(@as(f64, prob), team.get("confidence").?.float, 1e-14);
    try testing.expectApproxEqAbs(@as(f64, 1.5752103826044412), ans.get("size").?.object.get("score").?.float, 1e-14);
    try testing.expectEqual(209, v.object.get("usage").?.object.get("input_tokens").?.integer);
    try testing.expectEqual(0, v.object.get("usage").?.object.get("output_tokens").?.integer);
    row[0] = 0x7f80;
    try testing.expectError(error.InvalidModelOutput, score(req.questions[0], &labels, &row, p[0]));
}
