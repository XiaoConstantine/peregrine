//! Convert stateless agent histories to the same message and function shapes
//! that both Qwen templates already support. All values live in the request's
//! JSON arena. Nothing from the history is kept after rendering.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Object = std.json.ObjectMap;
const Array = std.json.Array;

pub const Endpoint = enum {
    chat,
    responses,
    response_tokens,
    messages,
    message_tokens,

    pub fn fromPath(path: []const u8) ?Endpoint {
        if (eq(path, "/v1/chat/completions")) return .chat;
        if (eq(path, "/v1/responses")) return .responses;
        if (eq(path, "/v1/responses/input_tokens")) return .response_tokens;
        if (eq(path, "/v1/messages")) return .messages;
        if (eq(path, "/v1/messages/count_tokens")) return .message_tokens;
        return null;
    }

    pub fn countOnly(self: Endpoint) bool {
        return self == .response_tokens or self == .message_tokens;
    }

    pub fn anthropic(self: Endpoint) bool {
        return self == .messages or self == .message_tokens;
    }
};

/// Only Responses echoes the flat tool definitions. Keep their wire form
/// separate from the nested definitions used by the chat template.
pub const ResponseOptions = struct {
    tools: ?[]u8 = null,
    parallel_tool_calls: bool = true,
    tool_choice: enum { auto, none } = .auto,

    pub fn init(gpa: Allocator, src: Object) !ResponseOptions {
        const parallel = get(src, "parallel_tool_calls");
        const choice = get(src, "tool_choice");
        return .{
            .parallel_tool_calls = parallel != .bool or parallel.bool,
            .tool_choice = if (choice == .string and eq(choice.string, "none")) .none else .auto,
            .tools = if (get(src, "tools") == .array) try std.json.Stringify.valueAlloc(gpa, get(src, "tools"), .{}) else null,
        };
    }
};

fn eq(s: []const u8, other: []const u8) bool {
    return std.mem.eql(u8, s, other);
}

fn get(o: Object, key: []const u8) Value {
    return o.get(key) orelse .null;
}

fn string(s: []const u8) Value {
    return .{ .string = s };
}

fn text(v: Value) ![]const u8 {
    return if (v == .string) v.string else error.InvalidRequestJson;
}

fn required(o: Object, key: []const u8) ![]const u8 {
    const s = try text(get(o, key));
    if (s.len == 0) return error.InvalidRequestJson;
    return s;
}

fn obj(a: Allocator, fields: anytype) !Value {
    var o: Object = .empty;
    inline for (std.meta.fields(@TypeOf(fields))) |f| try o.put(a, f.name, @field(fields, f.name));
    return .{ .object = o };
}

/// Never silently lose an image, file, or other non-text input.
fn parts(a: Allocator, v: Value, kind: []const u8, separator: []const u8) ![]const u8 {
    if (v == .string) return v.string;
    if (v != .array) return error.UnsupportedMessageContent;
    var result: std.ArrayList(u8) = .empty;
    for (v.array.items, 0..) |item, i| {
        if (item != .object or !eq(try required(item.object, "type"), kind)) return error.UnsupportedMessageContent;
        if (i != 0) try result.appendSlice(a, separator);
        try result.appendSlice(a, try text(get(item.object, "text")));
    }
    return result.items;
}

/// A single assistant turn can be several reasoning, text and call items.
/// Keep calls together so the template can match parallel results by id.
const History = struct {
    a: Allocator,
    messages: Array,
    drop_reasoning: bool,
    glimmer: bool,
    // Position within the batch of parallel calls, or null once resolved.
    calls: std.StringHashMapUnmanaged(?usize) = .empty,
    pending: usize = 0,
    result_base: usize = 0,
    assistant_open: bool = false,

    fn add(self: *History, role: []const u8, content: []const u8) !void {
        // Glimmer can emit progress and reasoning *between* parallel
        // calls. Keep their order until the first result starts the tool
        // batch. Never accept another assistant item mid-result.
        if (self.pending != 0 and !(self.glimmer and self.assistant_open and eq(role, "assistant"))) return error.UnmatchedToolCall;
        if (self.glimmer and self.assistant_open and eq(role, "assistant")) {
            // A progress message followed by another assistant segment
            // in the same turn is addressed to commentary.
            const last = &self.messages.items[self.messages.items.len - 1].object;
            if ((try text(get(last.*, "content"))).len > 0) try last.put(self.a, "recipient", string("commentary"));
        }
        try self.messages.append(try obj(self.a, .{ .role = string(role), .content = string(content) }));
        self.assistant_open = eq(role, "assistant");
    }

    fn assistant(self: *History) !*Object {
        if (!self.assistant_open) try self.add("assistant", "");
        return &self.messages.items[self.messages.items.len - 1].object;
    }

    fn call(self: *History, id: []const u8, name: []const u8, args: Value) !void {
        const o = try self.assistant();
        const entry = try self.calls.getOrPut(self.a, id);
        if (entry.found_existing and (!self.glimmer or entry.value_ptr.* != null)) return error.UnmatchedToolCall;
        entry.value_ptr.* = self.pending;
        self.pending += 1;
        const arguments = if (args == .string) try std.json.parseFromSliceLeaky(Value, self.a, args.string, .{}) else args;
        if (arguments != .object) return error.InvalidToolArguments;
        if (!o.contains("tool_calls")) try o.put(self.a, "tool_calls", .{ .array = Array.init(self.a) });
        const function = try obj(self.a, .{ .name = string(name), .arguments = arguments });
        try o.getPtr("tool_calls").?.array.append(try obj(self.a, .{ .id = string(id), .type = string("function"), .function = function }));
    }

    fn result(self: *History, id: []const u8, content: []const u8) !void {
        const slot = self.calls.getPtr(id) orelse return error.UnmatchedToolCall;
        const index = slot.* orelse return error.UnmatchedToolCall;
        // Both templates omit the result ID from the rendered text, so
        // preserve call order even if the client completed tools out of order.
        if (self.assistant_open) {
            self.assistant_open = false;
            self.result_base = self.messages.items.len;
            try self.messages.resize(self.result_base + self.pending);
        }
        slot.* = null;
        self.pending -= 1;
        self.messages.items[self.result_base + index] = try obj(self.a, .{ .role = string("tool"), .content = string(content), .tool_call_id = string(id) });
    }
};

/// Normalize function definitions to Chat's nested form. Provider transport
/// fields (e.g. streaming hints) are not part of the model's tool schema.
fn tools(a: Allocator, definitions: Value, anthropic: bool) !Value {
    if (definitions != .array) return error.UnsupportedAgentTool;
    var functions = Array.init(a);
    for (definitions.array.items) |v| {
        if (v != .object) return error.UnsupportedAgentTool;
        const tool = v.object;
        const kind = get(tool, "type");
        if (anthropic) {
            if (kind != .null and !eq(try text(kind), "custom")) return error.UnsupportedAgentTool;
        } else if (kind != .string or !eq(kind.string, "function")) return error.UnsupportedAgentTool;
        var function = try obj(a, .{ .name = string(try required(tool, "name")) });
        const description = get(tool, "description");
        if (description != .null) try function.object.put(a, "description", string(try text(description)));
        const schema = get(tool, if (anthropic) "input_schema" else "parameters");
        if (anthropic and schema == .null) return error.UnsupportedAgentTool;
        if (schema != .null) {
            if (schema != .object) return error.UnsupportedAgentTool;
            try function.object.put(a, "parameters", schema);
        }
        try functions.append(try obj(a, .{ .type = string("function"), .function = function }));
    }
    return .{ .array = functions };
}

fn responseItem(h: *History, o: Object) !void {
    const kind = if (o.get("type")) |v| try text(v) else "message";
    if (eq(kind, "message")) {
        const role = try required(o, "role");
        const assistant = eq(role, "assistant");
        if (!assistant and !eq(role, "user") and !eq(role, "system") and !eq(role, "developer")) return error.UnsupportedMessageRole;
        const content = get(o, "content");
        // Preserve the order of Glimmer's user text and image parts.
        if (h.glimmer and eq(role, "user") and content == .array) {
            for (content.array.items) |v| {
                if (v != .object) return error.UnsupportedMessageContent;
                const ty = try required(v.object, "type");
                if (!eq(ty, "input_text") and !eq(ty, "input_image")) return error.UnsupportedMessageContent;
            }
            try h.add(role, "");
            const last = &h.messages.items[h.messages.items.len - 1].object;
            return last.put(h.a, "content", content);
        }
        // Easy input messages can also use input_text for assistant text.
        const output = assistant and content == .array and content.array.items.len > 0 and
            content.array.items[0] == .object and eq(try required(content.array.items[0].object, "type"), "output_text");
        const body = try parts(h.a, content, if (output) "output_text" else "input_text", "");
        if (assistant and h.assistant_open) {
            const last = try h.assistant();
            if ((try text(get(last.*, "content"))).len == 0 and !(h.glimmer and last.contains("tool_calls")))
                return last.put(h.a, "content", string(body));
        }
        return h.add(role, body);
    }
    if (eq(kind, "function_call")) {
        return h.call(try required(o, "call_id"), try required(o, "name"), get(o, "arguments"));
    }
    if (eq(kind, "function_call_output")) {
        return h.result(try required(o, "call_id"), try parts(h.a, get(o, "output"), "input_text", ""));
    }
    if (eq(kind, "reasoning")) {
        if (get(o, "encrypted_content") != .null) return error.UnsupportedResponseInput;
        const reasoning = if (get(o, "content") != .null)
            try parts(h.a, get(o, "content"), "reasoning_text", "\n")
        else
            try parts(h.a, get(o, "summary"), "summary_text", "\n");
        // Validate first, then omit the whole item. A standalone reasoning
        // item must not leave an empty assistant turn in the prompt.
        if (!h.drop_reasoning and reasoning.len != 0) {
            // A Glimmer turn can alternate private thoughts and progress
            // messages. Start a distinct segment instead of losing a thought.
            if (h.glimmer and h.assistant_open) try h.add("assistant", "");
            try (try h.assistant()).put(h.a, "reasoning_content", string(reasoning));
        }
        return;
    }
    return error.UnsupportedResponseInput;
}

fn responses(h: *History, src: Object, root: *Object, count: bool) !void {
    const a = h.a;
    for ([_][]const u8{ "previous_response_id", "conversation", "prompt" }) |name| {
        if (get(src, name) != .null) return error.UnsupportedResponseStorage;
    }
    for ([_][]const u8{ "store", "background" }) |name| {
        const v = get(src, name);
        if (v != .null and (v != .bool or v.bool)) return error.UnsupportedResponseStorage;
    }
    if (get(src, "truncation") != .null and !eq(try text(get(src, "truncation")), "disabled")) return error.UnsupportedResponseInput;
    if (get(src, "max_tool_calls") != .null) return error.UnsupportedAgentTool;
    if (get(src, "text") != .null) {
        const spec = get(src, "text");
        if (spec != .object) return error.InvalidRequestJson;
        if (spec.object.get("format")) |f| {
            if (f != .object or !eq(try required(f.object, "type"), "text")) return error.UnsupportedResponseInput;
        }
    }
    if (get(src, "reasoning") != .null) {
        const spec = get(src, "reasoning");
        if (spec != .object) return error.InvalidRequestJson;
        if (get(spec.object, "effort") != .null) {
            const effort = try required(spec.object, "effort");
            const level = if (eq(effort, "none")) "off" else if (eq(effort, "minimal")) "low" else if (!h.glimmer and eq(effort, "medium")) "high" else effort;
            if (!eq(level, "off") and !eq(level, "low") and !eq(level, "high") and !eq(level, "xhigh") and !(h.glimmer and eq(level, "medium"))) return error.UnsupportedReasoningEffort;
            try root.put(a, "reasoning_effort", string(level));
            try root.put(a, "enable_thinking", .{ .bool = !eq(level, "off") });
        }
    }
    const choice = get(src, "tool_choice");
    if (choice != .null) {
        if (choice != .string or (!eq(choice.string, "auto") and !eq(choice.string, "none"))) return error.UnsupportedAgentTool;
        try root.put(a, "tool_choice", choice);
    }
    if (src.get("parallel_tool_calls")) |v| try root.put(a, "parallel_tool_calls", v);
    if (!count) {
        if (src.get("max_output_tokens")) |v| try root.put(a, "max_output_tokens", v);
    }
    if (get(src, "instructions") != .null) try h.add("system", try text(get(src, "instructions")));
    switch (get(src, "input")) {
        .string => |s| try h.add("user", s),
        .array => |items| {
            if (items.items.len == 0) return error.MissingPrompt;
            for (items.items) |item| {
                if (item != .object) return error.UnsupportedResponseInput;
                try responseItem(h, item.object);
            }
        },
        else => return error.MissingPrompt,
    }
}

/// An Anthropic user message may start with several tool results followed
/// by ordinary text. Preserve those as distinct tool and user turns.
fn message(h: *History, o: Object) !void {
    const role = try required(o, "role");
    const assistant = eq(role, "assistant");
    if (!assistant and !eq(role, "user")) return error.UnsupportedMessageRole;
    const content = get(o, "content");
    if (content == .string) return h.add(role, content.string);
    if (content != .array or content.array.items.len == 0) return error.UnsupportedMessageContent;
    var body: std.ArrayList(u8) = .empty;
    if (assistant) try h.add("assistant", "");
    var has_text = false;
    var user_parts = Array.init(h.a);
    for (content.array.items) |v| {
        if (v != .object) return error.UnsupportedMessageContent;
        const part = v.object;
        const kind = try required(part, "type");
        if (!assistant and h.glimmer and (eq(kind, "text") or eq(kind, "image"))) {
            try user_parts.append(v);
        } else if (eq(kind, "text")) {
            has_text = true;
            try body.appendSlice(h.a, try text(get(part, "text")));
        } else if (assistant and eq(kind, "tool_use")) {
            const args = get(part, "input");
            if (args != .object) return error.InvalidToolArguments;
            try h.call(try required(part, "id"), try required(part, "name"), args);
        } else if (!assistant and eq(kind, "tool_result")) {
            if (has_text or user_parts.items.len != 0) return error.UnmatchedToolCall;
            const value = get(part, "content");
            const result = if (value == .null) "" else try parts(h.a, value, "text", "\n");
            const failed = get(part, "is_error");
            if (failed != .null and failed != .bool) return error.InvalidRequestJson;
            try h.result(try required(part, "tool_use_id"), if (failed == .bool and failed.bool)
                try std.mem.concat(h.a, u8, &.{ "Tool failed.\n", result })
            else
                result);
        } else return error.UnsupportedMessageContent;
    }
    if (assistant) {
        try (try h.assistant()).put(h.a, "content", string(body.items));
    } else if (user_parts.items.len != 0) {
        try h.add("user", "");
        const last = &h.messages.items[h.messages.items.len - 1].object;
        try last.put(h.a, "content", .{ .array = user_parts });
    } else if (has_text) try h.add("user", body.items);
}

fn messages(h: *History, src: Object, root: *Object, count: bool) !void {
    const a = h.a;
    if (!count) {
        if (src.get("max_tokens")) |max| {
            if (max == .null) return error.InvalidMaxTokens;
            try root.put(a, "max_tokens", max);
        }
    }
    const thinking = get(src, "thinking");
    if (thinking != .null and (thinking != .object or !eq(try required(thinking.object, "type"), "disabled")))
        return error.UnsupportedThinking;
    // Glimmer defaults to thinking. An explicit disabled block must also
    // select its direct recipient in the token-count endpoint.
    if (h.glimmer and thinking != .null) try root.put(a, "enable_thinking", .{ .bool = false });
    const output = get(src, "output_config");
    if (get(src, "output_format") != .null or (output != .null and (output != .object or get(output.object, "format") != .null)))
        return error.UnsupportedMessageFormat;
    if (src.get("stop_sequences")) |v| {
        if (v != .null and v != .array) return error.UnsupportedSamplingParameter;
        try root.put(a, "stop", v);
    }
    const choice = get(src, "tool_choice");
    if (choice != .null) {
        if (choice != .object) return error.UnsupportedAgentTool;
        const mode = try required(choice.object, "type");
        if (!eq(mode, "none") and !eq(mode, "auto")) return error.UnsupportedAgentTool;
        const single = get(choice.object, "disable_parallel_tool_use");
        if (single != .null) {
            if (single != .bool) return error.UnsupportedAgentTool;
            try root.put(a, "parallel_tool_calls", .{ .bool = !single.bool });
        }
        try root.put(a, "tool_choice", string(mode));
    }
    const system = get(src, "system");
    if (system != .null) try h.add("system", try parts(a, system, "text", "\n\n"));
    const items = get(src, "messages");
    if (items != .array) return error.MissingMessages;
    if (items.array.items.len == 0) return error.EmptyMessages;
    for (items.array.items) |v| {
        if (v != .object) return error.InvalidRequestJson;
        try message(h, v.object);
    }
}

pub fn normalize(a: Allocator, endpoint: Endpoint, src: Object, drop_reasoning: bool, glimmer: bool) !Object {
    if (endpoint == .chat) {
        // This JSON is private to the request. Only remove the two explicit
        // assistant fields. Visible text can contain literal thought tags.
        const messages_in = get(src, "messages");
        if (drop_reasoning and messages_in == .array) for (messages_in.array.items) |*item| {
            if (item.* != .object) continue;
            const role = get(item.object, "role");
            if (role != .string or !eq(role.string, "assistant")) continue;
            _ = item.object.orderedRemove("reasoning_content");
            _ = item.object.orderedRemove("reasoning");
        };
        return src;
    }
    var root: Object = .empty;
    for ([_][]const u8{
        "model",             "stream",             "metadata",  "repetition_guard", "temperature",
        "top_p",             "top_k",              "do_sample", "seed",             "presence_penalty",
        "frequency_penalty", "repetition_penalty", "logprobs",  "top_logprobs",     "n",
    }) |name| {
        if (src.get(name)) |v| try root.put(a, name, v);
    }
    if (get(src, "tools") != .null) try root.put(a, "tools", try tools(a, get(src, "tools"), endpoint.anthropic()));
    var history: History = .{ .a = a, .messages = Array.init(a), .drop_reasoning = drop_reasoning, .glimmer = glimmer };
    if (endpoint.anthropic())
        try messages(&history, src, &root, endpoint.countOnly())
    else
        try responses(&history, src, &root, endpoint.countOnly());
    if (history.pending != 0) return error.UnmatchedToolCall;
    try root.put(a, "messages", .{ .array = history.messages });
    return root;
}
