//! Anthropic Messages. A message is an ordered sequence of text/tool blocks.
//! Text goes out as soon as it is available. A tool block starts only after
//! the Qwen tool reader has parsed a complete call.
const std = @import("std");
const chat = @import("response.zig");
const events = @import("events.zig");
const Writer = std.Io.Writer;
const String = []const u8;
const Messages = @This();

arena: std.heap.ArenaAllocator,
identity: events.Identity,
id: String,
prompt_tokens: usize,
index: usize = 0,
text_open: bool = false,
has_calls: bool = false,
writer: *Writer = undefined, // set by start before the first event

const Block = union(enum) {
    text: String,
    tool: struct { id: String, name: String, input: events.Json },

    pub fn jsonStringify(self: Block, j: *std.json.Stringify) !void {
        switch (self) {
            .text => |s| try j.write(.{ .type = "text", .text = s }),
            .tool => |t| try j.write(.{ .type = "tool_use", .id = t.id, .name = t.name, .input = t.input }),
        }
    }
};

const Stop = enum { end_turn, max_tokens, tool_use, stop_sequence };
const Message = struct {
    id: String,
    type: String = "message",
    model: String,
    role: String = "assistant",
    content: []const Block = &.{},
    stop_reason: ?Stop = null,
    stop_sequence: ?String = null,
    usage: struct { input_tokens: usize, output_tokens: usize },
};

pub fn init(gpa: std.mem.Allocator, prompt_tokens: usize) !Messages {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const identity = events.Identity.init();
    const id = try identity.id(arena.allocator(), "msg", 0);
    return .{ .arena = arena, .identity = identity, .id = id, .prompt_tokens = prompt_tokens };
}

pub fn deinit(self: *Messages) void {
    self.arena.deinit();
}

fn reason(c: chat.Completion, has_calls: bool) Stop {
    if (has_calls) return .tool_use;
    if (c.stop_sequence != null) return .stop_sequence;
    return if (c.hit_max) .max_tokens else .end_turn;
}

fn message(self: *Messages) Message {
    return .{
        .id = self.id,
        .model = chat.served.id,
        .usage = .{ .input_tokens = self.prompt_tokens, .output_tokens = 0 },
    };
}

fn toolBlock(self: *Messages, call: chat.ToolCall, index: usize) !Block {
    return .{ .tool = .{
        .id = try self.identity.id(self.arena.allocator(), "toolu", index),
        .name = call.name,
        .input = .{ .bytes = call.arguments_json },
    } };
}

pub fn json(gpa: std.mem.Allocator, c: chat.Completion, assistant: chat.AssistantOutput) ![]u8 {
    var self = try init(gpa, c.prompt_tokens);
    defer self.deinit();
    const a = self.arena.allocator();
    var blocks: std.ArrayList(Block) = .empty;
    if (assistant.content.len != 0) try blocks.append(a, .{ .text = try events.utf8(a, assistant.content) });
    if (assistant.tool_call) |call| try blocks.append(a, try self.toolBlock(call, blocks.items.len));
    for (assistant.tool_calls) |call| try blocks.append(a, try self.toolBlock(call, blocks.items.len));
    var result = self.message();
    result.content = blocks.items;
    result.stop_reason = reason(c, assistant.tool_call != null or assistant.tool_calls.len > 0);
    if (result.stop_reason == .stop_sequence) result.stop_sequence = c.stop_sequence;
    result.usage.output_tokens = c.completion_tokens;
    return std.json.Stringify.valueAlloc(gpa, events.Final(Message){ .payload = result, .loop = c.loop }, .{});
}

fn emit(self: *Messages, kind: String, fields: anytype) !void {
    try events.emit(self.writer, kind, null, fields);
}

pub fn start(self: *Messages, w: *Writer) !void {
    self.writer = w;
    try self.emit("message_start", .{ .message = self.message() });
}

pub fn ping(self: *Messages) !void {
    try self.emit("ping", .{});
}

pub fn fail(self: *Messages, description: String) !void {
    try self.emit("error", .{ .@"error" = .{ .type = "api_error", .message = description } });
}

pub fn delta(self: *Messages, bytes: String) !void {
    if (bytes.len == 0) return;
    if (!self.text_open) {
        try self.emit("content_block_start", .{ .index = self.index, .content_block = Block{ .text = "" } });
        self.text_open = true;
    }
    try self.emit("content_block_delta", .{
        .index = self.index,
        .delta = .{ .type = "text_delta", .text = try events.utf8(self.arena.allocator(), bytes) },
    });
}

fn stopBlock(self: *Messages) !void {
    try self.emit("content_block_stop", .{ .index = self.index });
    self.text_open = false;
    self.index += 1;
}

pub fn tool(self: *Messages, call: chat.ToolCall) !void {
    if (self.text_open) try self.stopBlock();
    var block = try self.toolBlock(call, self.index);
    block.tool.input.bytes = "{}";
    try self.emit("content_block_start", .{ .index = self.index, .content_block = block });
    try self.emit("content_block_delta", .{
        .index = self.index,
        .delta = .{ .type = "input_json_delta", .partial_json = call.arguments_json },
    });
    try self.stopBlock();
    self.has_calls = true;
}

pub fn end(self: *Messages, c: chat.Completion) !void {
    if (self.text_open) try self.stopBlock();
    const stop = reason(c, self.has_calls);
    const finish = .{ .stop_reason = stop, .stop_sequence = if (stop == .stop_sequence) c.stop_sequence else null };
    const usage = .{ .output_tokens = c.completion_tokens };
    if (c.loop) |loop| {
        try self.emit("message_delta", .{ .delta = finish, .usage = usage, .peregrine_loop = loop });
    } else {
        try self.emit("message_delta", .{ .delta = finish, .usage = usage });
    }
    try self.emit("message_stop", .{});
}

test "Messages streams consecutive text and tool blocks with cumulative usage" {
    const gpa = std.testing.allocator;
    var out: Writer.Allocating = .init(gpa);
    defer out.deinit();
    var m = try init(gpa, 32);
    defer m.deinit();
    try m.start(&out.writer);
    try m.ping();
    try m.delta("read ");
    try m.delta("file");
    try m.tool(.{ .id = @constCast("call_0"), .name = @constCast("read"), .arguments_json = @constCast("{\"i\":2}") });
    try m.end(.{ .text = "", .prompt_tokens = 32, .completion_tokens = 8, .hit_max = false });

    var lines = std.mem.tokenizeScalar(u8, out.written(), '\n');
    const expected = [_]String{
        "message_start",       "ping",                "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
        "content_block_start", "content_block_delta", "content_block_stop",  "message_delta",       "message_stop",
    };
    for (expected, 0..) |name, i| {
        try std.testing.expectEqualStrings(name, lines.next().?[7..]);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, lines.next().?[6..], .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings(name, obj.get("type").?.string);
        if (i == 0) {
            const start_message = obj.get("message").?.object;
            try std.testing.expect(start_message.get("stop_reason").? == .null);
            try std.testing.expectEqual(0, start_message.get("content").?.array.items.len);
            try std.testing.expectEqual(32, start_message.get("usage").?.object.get("input_tokens").?.integer);
        }
        if (i >= 2 and i <= 8) try std.testing.expectEqual(@as(i64, if (i < 6) 0 else 1), obj.get("index").?.integer);
        if (i == 7) try std.testing.expectEqualStrings("{\"i\":2}", obj.get("delta").?.object.get("partial_json").?.string);
        if (i == 9) {
            try std.testing.expectEqualStrings("tool_use", obj.get("delta").?.object.get("stop_reason").?.string);
            try std.testing.expectEqual(8, obj.get("usage").?.object.get("output_tokens").?.integer);
        }
    }
    try std.testing.expect(lines.next() == null);
}

test "Messages distinguishes custom stops, token limits and end of turn" {
    const stops = @import("../stop_sequences.zig");
    const choices: []const String = &.{ "later", "here", stops.default_chat_stop };
    const cut = stops.apply("stop here later", choices);
    try std.testing.expectEqualStrings("here", cut.sequence.?);
    try std.testing.expect(stops.apply("done<|im_end|>", choices).sequence == null);
    var c: chat.Completion = .{ .prompt_tokens = 3, .completion_tokens = 1, .text = "stop ", .hit_max = false };
    try std.testing.expectEqual(Stop.end_turn, reason(c, false));
    c.hit_max = true;
    try std.testing.expectEqual(Stop.max_tokens, reason(c, false));
    c.hit_max = false;
    c.stop_sequence = cut.sequence;
    const body = try json(std.testing.allocator, c, .{ .content = c.text });
    defer std.testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("stop_sequence", parsed.value.object.get("stop_reason").?.string);
    try std.testing.expectEqualStrings("here", parsed.value.object.get("stop_sequence").?.string);
}
