//! Keep contiguous Glimmer recipient spans in generation order. An ATEM
//! call becomes visible only after its complete envelope has parsed.
const std = @import("std");
const fmt = @import("../model/glimmer/format.zig");
const api = @import("../api/response.zig");
const request = @import("../api/request.zig");
const validation = @import("../response_format.zig");
const stops = @import("../stop_sequences.zig");
const utf8 = @import("../utf8_prefix.zig");
const repeat = @import("repetition.zig");
const A = std.mem.Allocator;
const S = []const u8;
const Self = @This();

// The arena is per request. The HTTP writers must use the general allocator
// since they allocate and free a short-lived JSON envelope for every delta.
arena: A,
gpa: A,
reader: fmt.Reader,
encoder: *api.Stream,
writer: ?*std.http.BodyWriter = null,
params: *const request.ChatParams,
pending: std.ArrayList(u8) = .empty,
content: std.ArrayList(u8) = .empty,
reasoning: std.ArrayList(u8) = .empty,
calls: std.ArrayList(api.ToolCall) = .empty,
stopped: bool = false,
stop_sequence: ?S = null,
first_in_block: ?usize = null,
detector: repeat.Detector = .{},
report: repeat.Report = .{},
thinking_limit: ?usize,
close: bool = false,
force_user: bool = false,

pub fn init(gpa: A, a: A, params: *const request.ChatParams, encoder: *api.Stream, cap: usize) !Self {
    const tools = if (params.tools) |t| try std.json.parseFromSliceLeaky(std.json.Value, a, t, .{}) else .null;
    return .{
        .arena = a,
        .gpa = gpa,
        .params = params,
        .encoder = encoder,
        .reader = fmt.Reader.init(a, tools, params.thinking_disabled),
        .thinking_limit = repeat.thinkingLimit(cap, .{
            .max_tokens = params.max_thinking_tokens,
            .tools = params.tools != null,
            .guard = params.repetition_guard,
        }),
    };
}

fn delta(self: *Self, bytes: S, thinking: bool) !void {
    if (bytes.len == 0) return;
    const out = if (thinking) &self.reasoning else &self.content;
    try out.appendSlice(self.arena, bytes);
    if (self.writer) |w| {
        if (thinking) {
            try api.writeSseReasoning(self.gpa, w, self.encoder, bytes);
        } else {
            try api.writeSseContent(self.gpa, w, self.encoder, bytes);
        }
        try api.flushSse(w);
    } else if (self.encoder.* == .responses) try self.encoder.responses.delta(bytes, thinking);
}

/// Keep an unfinished UTF-8 scalar and a possible stop-string prefix off the wire.
/// Never let either carry across a recipient boundary.
fn flush(self: *Self, final: bool, thinking: bool) !void {
    var rest: S = self.pending.items;
    while (rest.len != 0) {
        const len = utf8.validPrefixLen(rest);
        const invalid = len != rest.len and utf8.prefixLenIncludingFirstInvalidByte(rest) > len;
        const applied = stops.apply(rest[0..len], self.params.stop);
        if (applied.stopped) {
            try self.delta(applied.text, thinking);
            self.stop_sequence = applied.sequence;
            self.stopped = true;
            rest = "";
            break;
        }
        const n = if (final or invalid or self.params.stop.len == 0) len else stops.streamEmitDecision(rest[0..len], self.params.stop).emit_len;
        try self.delta(rest[0..n], thinking);
        rest = rest[n..];
        if (!invalid and !final) break;
        if (rest.len != 0) {
            try self.delta("\u{fffd}", thinking);
            rest = if (invalid) rest[1..] else "";
        }
    }
    std.mem.copyForwards(u8, self.pending.items[0..rest.len], rest);
    self.pending.shrinkRetainingCapacity(rest.len);
}

/// `ids` contains only the committed target tokens through this call.
pub fn feed(self: *Self, prompt: []const u32, ids: []const u32, piece: S) !void {
    const id = ids[ids.len - 1];
    const before = self.reader.state;
    const event = try self.reader.feed(id, piece);
    switch (event) {
        .none => {
            // A model may return to self after a capped thought. Do not
            // spend another reasoning token, or force a second tool choice.
            if (self.reader.state == .reasoning and self.reader.reasoning_tokens >= (self.thinking_limit orelse std.math.maxInt(usize))) {
                self.close = true;
                self.force_user = true;
            }
        },
        .body => {
            const thought = before == .reasoning;
            try self.pending.appendSlice(self.arena, piece);
            try self.flush(false, thought);
            if (self.stopped) return;
            if (self.first_in_block == null) self.first_in_block = ids.len - 1;
            const period = if (self.params.repetition_guard)
                self.detector.check(ids[self.first_in_block.?..], thought, if (thought) self.reasoning.items else self.content.items, prompt)
            else
                null;
            const limit = thought and self.reader.reasoning_tokens >= (self.thinking_limit orelse std.math.maxInt(usize));
            if (period != null or limit) {
                const hit = repeat.Hit{ .at_token = ids.len, .reason = if (period != null) .repetition else .reasoning_budget, .period = period };
                if (thought) {
                    self.force_user = self.params.tools == null or self.report.closed_thinking != null;
                    self.close = true;
                    if (self.report.closed_thinking == null) self.report.closed_thinking = hit;
                } else {
                    self.report.stopped = hit;
                    self.stopped = true;
                }
            }
        },
        .boundary => {
            try self.flush(true, before == .reasoning);
            if (self.encoder.* == .responses) try self.encoder.responses.boundary();
            self.first_in_block = null;
            self.detector = .{};
        },
        .call => |call| {
            try self.calls.append(self.arena, call);
            if (self.writer) |w| {
                try api.writeSseToolCall(self.gpa, w, self.encoder, call, self.calls.items.len - 1);
                try api.flushSse(w);
            } else if (self.encoder.* == .responses) try self.encoder.responses.tool(call);
            if (self.params.tool_mode == .single) self.stopped = true;
        },
    }
    if (fmt.terminal(id)) self.stopped = true;
}

pub fn finish(self: *Self, c: *api.Completion) !void {
    try self.flush(true, self.reader.state == .reasoning);
    c.hit_max = !self.stopped;
    c.text = self.content.items;
    c.reasoning_tokens = self.reader.reasoning_tokens;
    c.tool_calls = self.calls.items.len;
    c.stop_sequence = self.stop_sequence;
    if (!c.hit_max and self.report.stopped == null and self.stop_sequence == null and c.tool_calls == 0 and std.mem.trim(u8, c.text, " \r\n\t").len == 0) {
        self.report.stopped = .{ .reason = .no_answer, .at_token = c.completion_tokens };
    }
    if (self.report.closed_thinking != null or self.report.stopped != null) c.loop = self.report;
    c.stopped_in_reasoning = self.reader.state == .reasoning;
    if (c.tool_calls == 0 and !c.hit_max and !c.loopStopped()) _ = try validation.validateOutput(self.gpa, c.text, self.params.response_format_validation);
}

pub fn json(self: *Self, c: api.Completion) ![]u8 {
    if (self.encoder.* == .responses) return self.encoder.responses.finishJson(self.gpa, c);
    return api.buildJsonOutput(self.gpa, self.params, c, .{
        .content = self.content.items,
        .reasoning_content = if (self.reasoning.items.len > 0) self.reasoning.items else null,
        .tool_calls = self.calls.items,
    });
}

const Part = struct { u32, S };

fn fixture(endpoint: request.Endpoint, streaming: bool, max_thinking: ?u32) request.ChatParams {
    return .{
        .endpoint = endpoint,
        .prompt = &.{},
        .max_new_tokens = 64,
        .max_thinking_tokens = max_thinking,
        .stop = &.{},
        .stream = streaming,
        .stream_include_usage = true,
        .thinking_disabled = false,
        .response_format_validation = .none,
    };
}

test "Glimmer sends reasoning, split UTF-8, commentary and tool calls over all APIs" {
    const gpa = std.testing.allocator;
    const call =
        \\<atem:function_calls>
        \\<atem:invoke name="read">
        \\<atem:parameter name="line">17</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
    ;
    // An invalid argument in the second call must not discard the first call
    // or the text already sent to a streaming client.
    const invalid =
        \\<atem:function_calls>
        \\<atem:invoke name="read">
        \\<atem:parameter name="line">last ten</atem:parameter>
        \\<atem:parameter name="extra">retry-key</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
    ;
    const parts = [_]Part{
        .{ 1, " to=self" },          .{ fmt.message, "" },              .{ 2, "inspect" },    .{ fmt.eom, "" },
        .{ fmt.start, "" },          .{ 3, "assistant to=commentary" }, .{ fmt.message, "" }, .{ 4, "Opening \xe6" },
        .{ 5, "\x96" },              .{ 6, "\x87" },                    .{ fmt.eom, "" },     .{ fmt.start, "" },
        .{ 7, "assistant to=read" }, .{ fmt.message, "" },              .{ 8, call },         .{ fmt.eom, "" },
        .{ fmt.start, "" },          .{ 9, "assistant to=tool" },       .{ fmt.message, "" }, .{ 10, invalid },
        .{ fmt.eot, "" },
    };
    for ([_]request.Endpoint{ .chat, .responses, .messages }) |ep| for ([_]bool{ false, true }) |streaming| {
        var storage = std.heap.ArenaAllocator.init(gpa);
        defer storage.deinit();
        const a = storage.allocator();
        var params = fixture(ep, streaming, null);
        params.tools = try a.dupe(u8,
            \\[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"line":{"type":"integer"}}}}}]
        );
        var wire: std.Io.Writer.Allocating = .init(gpa);
        defer wire.deinit();
        var buf: [256]u8 = undefined;
        var stream: std.http.BodyWriter = .{
            .http_protocol_output = &wire.writer,
            .state = .none,
            .writer = .{ .buffer = &buf, .vtable = &.{ .drain = std.http.BodyWriter.noneDrain } },
        };
        var enc = try api.Stream.init(gpa, &params, 25);
        defer enc.deinit(gpa);
        var out = try init(gpa, a, &params, &enc, 64);
        if (streaming) {
            out.writer = &stream;
            try api.writeSseRole(gpa, &stream, &enc);
        }
        var ids: [parts.len]u32 = undefined;
        for (parts, 0..) |part, i| {
            ids[i] = part[0];
            try out.feed(&.{}, ids[0 .. i + 1], part[1]);
        }
        var c = api.Completion{ .text = "", .prompt_tokens = 25, .completion_tokens = ids.len, .hit_max = false };
        try out.finish(&c);
        try std.testing.expectEqual(1, c.reasoning_tokens);
        try std.testing.expectEqual(2, c.tool_calls);
        try std.testing.expectEqualStrings("Opening 文", c.text);
        try std.testing.expectEqualStrings("{\"line\":17}", out.calls.items[0].arguments_json);
        try std.testing.expectEqualStrings("{\"line\":\"last ten\",\"extra\":\"retry-key\"}", out.calls.items[1].arguments_json);
        try std.testing.expect(!std.mem.eql(u8, out.calls.items[0].id, out.calls.items[1].id));
        try std.testing.expect(c.loop == null and !c.hit_max);
        const payload = if (streaming) blk: {
            try api.writeSseFinish(gpa, &stream, &enc, api.finishReason(c), c, true);
            try api.writeSseDone(&stream, &enc);
            try stream.end();
            break :blk try wire.toOwnedSlice();
        } else try out.json(c);
        defer gpa.free(payload);
        try std.testing.expect(std.unicode.utf8ValidateSlice(payload));
        try std.testing.expect(std.mem.indexOf(u8, payload, "atem:") == null);
        try std.testing.expect(std.mem.indexOf(u8, payload, "read") != null);
        try std.testing.expect(std.mem.indexOf(u8, payload, "last ten") != null);
        try std.testing.expect(std.mem.indexOf(u8, payload, "retry-key") != null);
        try std.testing.expect(std.mem.indexOf(u8, payload, "文") != null);
        try std.testing.expect((std.mem.indexOf(u8, payload, "inspect") != null) == (ep != .messages));
        if (streaming) {
            var lines = std.mem.splitScalar(u8, payload, '\n');
            while (lines.next()) |line| {
                if (std.mem.startsWith(u8, line, "data: ") and !std.mem.eql(u8, line, "data: [DONE]"))
                    _ = try std.json.parseFromSliceLeaky(std.json.Value, a, line[6..], .{});
            }
        } else {
            const body = try std.json.parseFromSliceLeaky(std.json.Value, a, payload, .{});
            if (ep == .responses) {
                const items = body.object.get("output").?.array.items;
                try std.testing.expectEqual(4, items.len);
                for (items, [_]S{ "reasoning", "message", "function_call", "function_call" }) |item, kind|
                    try std.testing.expectEqualStrings(kind, item.object.get("type").?.string);
            }
        }
    };
}

test "Glimmer closes a thought at the budget and holds a stop across pieces" {
    const gpa = std.testing.allocator;
    var storage = std.heap.ArenaAllocator.init(gpa);
    defer storage.deinit();
    const a = storage.allocator();
    var p = fixture(.responses, false, 1);
    var stop = [_][]u8{try a.dupe(u8, "BEGIN")};
    p.stop = &stop;
    var enc = try api.Stream.init(gpa, &p, 9);
    defer enc.deinit(gpa);
    var out = try init(gpa, a, &p, &enc, 64);
    const parts = [_]Part{
        .{ 1, " to=self" },  .{ fmt.message, "" },        .{ 2, "brief" },      .{ fmt.eom, "" },
        .{ fmt.start, "" },  .{ 3, "assistant to=user" }, .{ fmt.message, "" }, .{ 4, "OK BE" },
        .{ 5, "GINsecret" },
    };
    var ids: [parts.len]u32 = undefined;
    for (parts, 0..) |part, i| {
        ids[i] = part[0];
        try out.feed(&.{}, ids[0 .. i + 1], part[1]);
        if (i == 2) {
            try std.testing.expect(out.close and out.force_user);
            out.close = false;
        }
    }
    var c = api.Completion{ .text = "", .prompt_tokens = 9, .completion_tokens = ids.len, .hit_max = true };
    try out.finish(&c);
    try std.testing.expectEqualStrings("BEGIN", c.stop_sequence.?);
    try std.testing.expectEqualStrings("OK ", c.text);
    try std.testing.expectEqual(repeat.Reason.reasoning_budget, c.loop.?.closed_thinking.?.reason);
    try std.testing.expect(!c.hit_max and !c.loopStopped());
    const body = try out.json(c);
    defer gpa.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "secret") == null);
}
