//! Stateless Responses output. The same items back the JSON reply, SSE
//! output_item.done, and the terminal response replayed by agent clients.
const std = @import("std");
const chat = @import("response.zig");
const events = @import("events.zig");
const Options = @import("agent_input.zig").ResponseOptions;
const Writer = std.Io.Writer;
const String = []const u8;
const Responses = @This();

arena: std.heap.ArenaAllocator,
identity: events.Identity,
id: String,
options: Options,
writer: ?*Writer = null,
sequence: usize = 0,
items: std.ArrayList(Item) = .empty,
active: ?Item = null,
buffer: std.ArrayList(u8) = .empty,

const Status = enum { in_progress, completed, incomplete };
const Kind = enum { reasoning, message, function_call };
const Text = struct { type: String = "output_text", text: String, annotations: []const struct {} = &.{} };
const Reasoning = struct { type: String = "reasoning_text", text: String };
const Summary = struct { type: String = "summary_text", text: String };

const Item = struct {
    id: String,
    kind: Kind,
    status: Status = .in_progress,
    text: String = "",
    name: String = "",
    call_id: String = "",

    pub fn jsonStringify(self: Item, j: *std.json.Stringify) !void {
        const opening = self.status == .in_progress;
        switch (self.kind) {
            .message => try j.write(.{
                .type = "message",
                .id = self.id,
                .status = self.status,
                .role = "assistant",
                .content = if (opening) &[_]Text{} else &[_]Text{.{ .text = self.text }},
            }),
            .reasoning => try j.write(.{
                .type = "reasoning",
                .id = self.id,
                .status = self.status,
                // Local models have one thought. Summary readers and clients
                // replaying the original content share the same text.
                .summary = if (opening) &[_]Summary{} else &[_]Summary{.{ .text = self.text }},
                .content = if (opening) &[_]Reasoning{} else &[_]Reasoning{.{ .text = self.text }},
            }),
            .function_call => try j.write(.{
                .type = "function_call",
                .id = self.id,
                .status = self.status,
                .call_id = self.call_id,
                .name = self.name,
                .arguments = self.text,
            }),
        }
    }
};

const Usage = struct {
    input_tokens: usize,
    input_tokens_details: struct { cached_tokens: usize, cache_write_tokens: usize },
    output_tokens: usize,
    output_tokens_details: struct { reasoning_tokens: usize },
    total_tokens: usize,
};

const Response = struct {
    object: String = "response",
    id: String,
    created_at: u64,
    status: Status,
    model: String,
    store: bool = false,
    parallel_tool_calls: bool,
    tool_choice: String,
    tools: events.Json,
    @"error": ?String = null,
    incomplete_details: ?struct { reason: String } = null,
    output: []const Item,
    usage: ?Usage = null,
};

pub fn init(gpa: std.mem.Allocator, options: Options) !Responses {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const identity = events.Identity.init();
    const id = try identity.id(arena.allocator(), "resp", 0);
    return .{ .arena = arena, .identity = identity, .id = id, .options = options };
}

pub fn deinit(self: *Responses) void {
    self.arena.deinit();
}

fn emit(self: *Responses, kind: String, fields: anytype) !void {
    const w = self.writer orelse return;
    try events.emit(w, kind, self.sequence, fields);
    self.sequence += 1;
}

fn envelope(self: *Responses) Response {
    return .{
        .id = self.id,
        .created_at = self.identity.created,
        .model = chat.served.id,
        .status = .in_progress,
        .parallel_tool_calls = self.options.parallel_tool_calls,
        .tool_choice = @tagName(self.options.tool_choice),
        .tools = .{ .bytes = self.options.tools orelse "[]" },
        .output = self.items.items,
    };
}

pub fn start(self: *Responses, w: *Writer) !void {
    self.writer = w;
    try self.emit("response.created", .{ .response = self.envelope() });
    try self.emit("response.in_progress", .{ .response = self.envelope() });
}

pub fn fail(self: *Responses, code: String, message: String) !void {
    try self.emit("error", .{ .code = code, .message = message, .param = @as(?String, null) });
}

fn added(self: *Responses, item: Item) !void {
    try self.emit("response.output_item.added", .{ .output_index = self.items.items.len, .item = item });
}

fn done(self: *Responses, item: Item) !void {
    const i = self.items.items.len;
    try self.items.append(self.arena.allocator(), item);
    try self.emit("response.output_item.done", .{ .output_index = i, .item = item });
}

/// Text is sent incrementally, with one part per contiguous output item.
pub fn delta(self: *Responses, bytes: String, reasoning: bool) !void {
    if (bytes.len == 0) return;
    const a = self.arena.allocator();
    const kind: Kind = if (reasoning) .reasoning else .message;
    if (self.active) |item| if (item.kind != kind) try self.close(.completed);
    const index = self.items.items.len;
    if (self.active == null) {
        const item: Item = .{ .kind = kind, .id = try self.identity.id(a, if (reasoning) "rs" else "msg", index) };
        self.active = item;
        try self.added(item);
        if (reasoning) {
            try self.emit("response.reasoning_summary_part.added", .{ .item_id = item.id, .output_index = index, .summary_index = 0, .part = Summary{ .text = "" } });
        } else {
            try self.emit("response.content_part.added", .{ .item_id = item.id, .output_index = index, .content_index = 0, .part = Text{ .text = "" } });
        }
    }
    const s = try events.utf8(a, bytes);
    try self.buffer.appendSlice(a, s);
    const id = self.active.?.id;
    // Emit each chunk once. llm-go uses the summary channel for live progress.
    if (reasoning) return self.emit("response.reasoning_summary_text.delta", .{
        .item_id = id,
        .output_index = index,
        .summary_index = 0,
        .delta = s,
    });
    try self.emit("response.output_text.delta", .{
        .item_id = id,
        .output_index = index,
        .content_index = 0,
        .delta = s,
        .logprobs = &[_]struct {}{},
    });
}

fn close(self: *Responses, status: Status) !void {
    var item = self.active orelse return;
    const i = self.items.items.len;
    item.text = self.buffer.items;
    item.status = status;
    self.buffer = .empty;
    self.active = null;
    if (item.kind == .reasoning) {
        try self.emit("response.reasoning_summary_text.done", .{ .item_id = item.id, .output_index = i, .summary_index = 0, .text = item.text });
        const part = Summary{ .text = item.text };
        if (status == .incomplete) {
            try self.emit("response.reasoning_summary_part.done", .{ .item_id = item.id, .output_index = i, .summary_index = 0, .part = part, .status = "incomplete" });
        } else {
            try self.emit("response.reasoning_summary_part.done", .{ .item_id = item.id, .output_index = i, .summary_index = 0, .part = part });
        }
    } else {
        try self.emit("response.output_text.done", .{ .item_id = item.id, .output_index = i, .content_index = 0, .text = item.text, .logprobs = &[_]struct {}{} });
        try self.emit("response.content_part.done", .{ .item_id = item.id, .output_index = i, .content_index = 0, .part = Text{ .text = item.text } });
    }
    try self.done(item);
}

/// Only send arguments once the call has been parsed and
/// converted to typed JSON by the model's existing tool reader.
pub fn tool(self: *Responses, call: chat.ToolCall) !void {
    try self.close(.completed);
    const a = self.arena.allocator();
    const i = self.items.items.len;
    var item: Item = .{
        .kind = .function_call,
        .id = try self.identity.id(a, "fc", i),
        .call_id = try self.identity.id(a, "call", i),
        .name = try a.dupe(u8, call.name),
    };
    try self.added(item);
    item.text = try a.dupe(u8, call.arguments_json);
    item.status = .completed;
    try self.emit("response.function_call_arguments.delta", .{ .item_id = item.id, .output_index = i, .delta = item.text });
    try self.emit("response.function_call_arguments.done", .{ .item_id = item.id, .output_index = i, .arguments = item.text, .name = item.name });
    try self.done(item);
}

fn finish(self: *Responses, c: chat.Completion) !events.Final(Response) {
    // A complete call remains usable when only subsequent reasoning loops.
    // An interrupted answer or another unfinished call is still incomplete.
    const call_ready = c.tool_calls != 0 and c.stopped_in_reasoning;
    const status: Status = if (c.hit_max or (c.loopStopped() and !call_ready)) .incomplete else .completed;
    try self.close(status);
    var result = self.envelope();
    result.status = status;
    if (status == .incomplete) result.incomplete_details = .{ .reason = if (c.loopStopped()) @tagName(c.loop.?.stopped.?.reason) else "max_output_tokens" };
    result.usage = .{
        .input_tokens = c.prompt_tokens,
        .input_tokens_details = .{ .cached_tokens = c.cached_tokens, .cache_write_tokens = c.cache_write_tokens },
        .output_tokens = c.completion_tokens,
        .output_tokens_details = .{ .reasoning_tokens = c.reasoning_tokens },
        .total_tokens = c.prompt_tokens + c.completion_tokens,
    };
    return .{ .payload = result, .report = c.report() };
}

/// Boundaries within a single assistant turn matter for Glimmer's
/// recipient-based format, even when the next item has the same type.
pub fn boundary(self: *Responses) !void {
    try self.close(.completed);
}

/// Serialize in the same order that the model emitted the items.
pub fn finishJson(self: *Responses, a: std.mem.Allocator, c: chat.Completion) ![]u8 {
    return std.json.Stringify.valueAlloc(a, try self.finish(c), .{});
}

pub fn end(self: *Responses, c: chat.Completion) !void {
    const result = try self.finish(c);
    try self.emit(if (result.payload.status == .incomplete) "response.incomplete" else "response.completed", .{ .response = result });
}

pub fn json(gpa: std.mem.Allocator, options: Options, c: chat.Completion, assistant: chat.AssistantOutput) ![]u8 {
    var self = try init(gpa, options);
    defer self.deinit();
    if (assistant.reasoning_content) |s| if (s.len != 0) try self.delta(s, true);
    if (assistant.content.len != 0) try self.delta(assistant.content, false);
    if (assistant.tool_call) |call| try self.tool(call);
    for (assistant.tool_calls) |call| try self.tool(call);
    return self.finishJson(gpa, c);
}

fn expectThought(item: std.json.ObjectMap, thought: String) !void {
    try std.testing.expectEqualStrings("reasoning", item.get("type").?.string);
    inline for (.{ "summary", "content" }, .{ "summary_text", "reasoning_text" }) |key, kind| {
        const parts = item.get(key).?.array.items;
        try std.testing.expectEqual(1, parts.len);
        try std.testing.expectEqualStrings(kind, parts[0].object.get("type").?.string);
        try std.testing.expectEqualStrings(thought, parts[0].object.get("text").?.string);
    }
}

test "Responses streams one live summary per thought and marks an interrupted part" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |cut| {
        var out: Writer.Allocating = .init(gpa);
        defer out.deinit();
        var r = try init(gpa, .{});
        defer r.deinit();
        try r.start(&out.writer);
        try r.delta("", true);
        try std.testing.expectEqual(2, r.sequence);
        try r.delta("first\n", true);
        // A summary-only client can display progress before the next token.
        try std.testing.expectEqual(5, r.sequence);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"delta\":\"first\\n\"") != null);
        try r.delta("🐦", true);
        const thought = "first\n🐦";
        if (!cut) try r.delta("answer", false);
        try r.end(.{ .text = "", .prompt_tokens = 1, .completion_tokens = if (cut) 2 else 3, .reasoning_tokens = 2, .hit_max = cut });
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "response.reasoning_text.") == null);
        var lines = std.mem.tokenizeScalar(u8, out.written(), '\n');
        const expected = [_]struct { String, String }{
            .{ "response.created", "" },
            .{ "response.in_progress", "" },
            .{ "response.output_item.added", "" },
            .{ "response.reasoning_summary_part.added", "" },
            .{ "response.reasoning_summary_text.delta", "first\n" },
            .{ "response.reasoning_summary_text.delta", "🐦" },
            .{ "response.reasoning_summary_text.done", thought },
            .{ "response.reasoning_summary_part.done", thought },
            .{ "response.output_item.done", thought },
        };
        for (expected, 0..) |frame, i| {
            const kind, const text = frame;
            const event = lines.next().?;
            try std.testing.expectEqualStrings(kind, event["event: ".len..]);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, lines.next().?["data: ".len..], .{});
            defer parsed.deinit();
            const e = parsed.value.object;
            try std.testing.expectEqualStrings(kind, e.get("type").?.string);
            try std.testing.expectEqual(i, @as(usize, @intCast(e.get("sequence_number").?.integer)));
            if (e.contains("response")) continue;
            try std.testing.expectEqual(0, e.get("output_index").?.integer);
            const opening = std.mem.endsWith(u8, kind, ".added");
            if (e.get("item")) |item| {
                try std.testing.expectEqualStrings(r.items.items[0].id, item.object.get("id").?.string);
                if (opening) {
                    try std.testing.expectEqual(0, item.object.get("summary").?.array.items.len);
                } else {
                    try expectThought(item.object, text);
                    try std.testing.expectEqualStrings(if (cut) "incomplete" else "completed", item.object.get("status").?.string);
                }
                continue;
            }
            try std.testing.expectEqualStrings(r.items.items[0].id, e.get("item_id").?.string);
            try std.testing.expectEqual(0, e.get("summary_index").?.integer);
            try std.testing.expect(!e.contains("content_index"));
            if (e.get("part")) |part| {
                try std.testing.expectEqualStrings("summary_text", part.object.get("type").?.string);
                try std.testing.expectEqualStrings(text, part.object.get("text").?.string);
                if (cut and !opening) {
                    try std.testing.expectEqualStrings("incomplete", e.get("status").?.string);
                } else try std.testing.expect(!e.contains("status"));
            } else if (std.mem.endsWith(u8, kind, ".delta")) {
                try std.testing.expectEqualStrings(text, e.get("delta").?.string);
            } else try std.testing.expectEqualStrings(text, e.get("text").?.string);
        }
    }
}

test "Responses event stream completes the same item IDs, text and arguments it announced" {
    const gpa = std.testing.allocator;
    var out: Writer.Allocating = .init(gpa);
    defer out.deinit();
    var r = try init(gpa, .{});
    defer r.deinit();
    try r.start(&out.writer);
    try r.delta("plan", true);
    try r.delta("hello ", false);
    try r.delta("🐦", false);
    const call = chat.ToolCall{ .id = @constCast("call_0"), .name = @constCast("f"), .arguments_json = @constCast("{\"n\":42}") };
    try r.tool(call);
    try r.tool(call);
    try r.end(.{ .text = "", .prompt_tokens = 30, .cached_tokens = 10, .completion_tokens = 8, .reasoning_tokens = 1, .hit_max = false });
    try std.testing.expectEqual(4, r.items.items.len);
    try std.testing.expectEqualStrings("hello 🐦", r.items.items[1].text);
    try std.testing.expect(!std.mem.eql(u8, r.items.items[2].call_id, r.items.items[3].call_id));

    var lines = std.mem.tokenizeScalar(u8, out.written(), '\n');
    var seq: usize = 0;
    var completed = false;
    while (lines.next()) |event| : (seq += 1) {
        const data = lines.next().?;
        try std.testing.expect(std.mem.startsWith(u8, event, "event: "));
        try std.testing.expect(std.mem.startsWith(u8, data, "data: "));
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, data[6..], .{});
        defer parsed.deinit();
        const e = parsed.value.object;
        try std.testing.expect(!completed);
        try std.testing.expectEqualStrings(event[7..], e.get("type").?.string);
        try std.testing.expectEqual(@as(i64, @intCast(seq)), e.get("sequence_number").?.integer);
        if (e.get("output_index")) |index| {
            const item = r.items.items[@intCast(index.integer)];
            const id = if (e.get("item")) |v| v.object.get("id").? else e.get("item_id").?;
            try std.testing.expectEqualStrings(item.id, id.string);
            if (e.get("arguments")) |args| try std.testing.expectEqualStrings(call.arguments_json, args.string);
        }
        if (std.mem.eql(u8, event[7..], "response.completed")) {
            completed = true;
            const res = e.get("response").?.object;
            try std.testing.expectEqualStrings(r.id, res.get("id").?.string);
            const output = res.get("output").?.array.items;
            try std.testing.expectEqual(4, output.len);
            try expectThought(output[0].object, "plan");
            for (output, r.items.items) |v, item| {
                try std.testing.expectEqualStrings(item.id, v.object.get("id").?.string);
                try std.testing.expectEqualStrings("completed", v.object.get("status").?.string);
            }
        }
    }
    try std.testing.expect(completed);
    try std.testing.expectEqual(seq, r.sequence);
}

test "Responses marks token limits incomplete and replaces a truncated UTF-8 suffix" {
    const gpa = std.testing.allocator;
    const body = try json(gpa, .{}, .{ .text = "", .prompt_tokens = 20, .completion_tokens = 2, .hit_max = true }, .{ .content = "hi \xf0" });
    defer gpa.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, body, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqualStrings("incomplete", o.get("status").?.string);
    try std.testing.expectEqualStrings("max_output_tokens", o.get("incomplete_details").?.object.get("reason").?.string);
    const item = o.get("output").?.array.items[0].object;
    try std.testing.expectEqualStrings("incomplete", item.get("status").?.string);
    try std.testing.expectEqualStrings("hi \u{fffd}", item.get("content").?.array.items[0].object.get("text").?.string);
}

test "Responses distinguishes a recovered thought, an interrupted answer and a normal reply" {
    const gpa = std.testing.allocator;
    var c = chat.Completion{ .text = "answer", .prompt_tokens = 5, .completion_tokens = 750, .reasoning_tokens = 256, .hit_max = false };
    for (0..3) |phase| {
        if (phase == 1) c.loop = .{ .closed_thinking = .{ .period = 4, .at_token = 256 } };
        if (phase == 2) c.loop.?.stopped = .{ .period = 7, .at_token = 750 };
        const body = try json(gpa, .{}, c, .{ .content = c.text, .reasoning_content = "plan" });
        defer gpa.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, body, .{});
        defer parsed.deinit();
        const response = parsed.value.object;
        try std.testing.expectEqualStrings(if (phase == 2) "incomplete" else "completed", response.get("status").?.string);
        try expectThought(response.get("output").?.array.items[0].object, "plan");
        try std.testing.expectEqual(phase != 0, response.contains("peregrine_loop"));
        if (phase == 0) continue;
        const report = response.get("peregrine_loop").?.object;
        try std.testing.expectEqual(256, report.get("closed_thinking").?.object.get("at_token").?.integer);
        if (phase == 1) {
            try std.testing.expect(report.get("stopped").? == .null);
            try std.testing.expect(response.get("incomplete_details").? == .null);
        } else {
            try std.testing.expectEqual(7, report.get("stopped").?.object.get("period").?.integer);
            try std.testing.expectEqualStrings("repetition", response.get("incomplete_details").?.object.get("reason").?.string);
        }
    }
}
