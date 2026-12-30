//! Prompt adapter for the Muse Glimmer 1.5 conversation format. The
//! checkpoint supplies the instructional prose. No template code is run.
const std = @import("std");
const chat = @import("qwen_chat.zig");
const image = @import("model/glimmer/image.zig");
const response_format = @import("response_format.zig");
const appendJson = @import("qwen4_chat.zig").appendPyJson;
const A = std.mem.Allocator;
const V = std.json.Value;
const Obj = std.json.ObjectMap;
const S = []const u8;

pub const Template = struct {
    arena: std.heap.ArenaAllocator,
    tools_intro: S,
    tools_examples: S,
    recipients: S,
    tool_recipient: S,
    user_recipient: S,

    pub fn load(gpa: A, io: std.Io, path: S) !Template {
        var dir = try std.Io.Dir.openDirAbsolute(io, path, .{});
        defer dir.close(io);
        const source = try dir.readFileAlloc(io, "chat_template.jinja", gpa, .limited(128 * 1024));
        defer gpa.free(source);
        return init(gpa, source);
    }

    pub fn init(gpa: A, source: S) !Template {
        var hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(source, &hash, .{});
        if (!eq(&std.fmt.bytesToHex(hash, .lower), "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"))
            return error.UnsupportedGlimmerTemplate;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        // Read literal output lines from the pinned template. This keeps
        // model-specific examples and instructions with the checkpoint.
        const tools = try section(source, "macro render_tool_defs(tools)", "endmacro");
        const examples = try section(tools, "td.fns -}}", "{%- ");
        const recipients = try section(source, "macro render_valid_recipients(tools)", "endmacro");
        return .{
            .tools_intro = try literals(a, try section(tools, "", "{%- set td")),
            .tools_examples = try flatToolExamples(try literals(a, examples)),
            .recipients = try literals(a, try section(recipients, "", "{%- if tools")),
            .tool_recipient = try literals(a, try section(recipients, "esc_header(name) ~ '\"'] -%}", "{%- endif -%}")),
            .user_recipient = try literals(a, try section(recipients, "{%- endif -%}\n    {%- set rns.recipients", "# Valid recipients")),
            .arena = arena,
        };
    }

    pub fn deinit(self: *Template) void {
        self.arena.deinit();
    }

    fn section(s: S, start: S, end: S) !S {
        const begin = (std.mem.indexOf(u8, s, start) orelse return error.UnsupportedGlimmerTemplate) + start.len;
        const finish = std.mem.indexOfPos(u8, s, begin, end) orelse return error.UnsupportedGlimmerTemplate;
        return s[begin..finish];
    }

    // Peregrine exposes flat functions. The checkpoint explains that case
    // but demonstrates namespaced calls. Strip just the example namespaces
    // at load time, preserving the prose and all caller-supplied names.
    fn flatToolExamples(text: []u8) !S {
        var examples = text;
        inline for (.{ "1", "2" }) |n| {
            const namespace = "example_tool_name_" ++ n ++ ".";
            inline for (.{ "\nto=", "\n<atem:invoke name=\"" }) |prefix| {
                const marker = prefix ++ namespace ++ "example_function_name_" ++ n;
                const start = std.mem.indexOf(u8, examples, marker) orelse return error.UnsupportedGlimmerTemplate;
                const pos = start + prefix.len;
                std.mem.copyForwards(u8, examples[pos..], examples[pos + namespace.len ..]);
                examples = examples[0 .. examples.len - namespace.len];
            }
        }
        return examples;
    }

    fn literals(a: A, source: S) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        var lines = std.mem.splitScalar(u8, source, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t");
            const start = "{{- '";
            const end = "' -}}";
            if (!std.mem.startsWith(u8, line, start) or !std.mem.endsWith(u8, line, end)) continue;
            const text = line[start.len .. line.len - end.len];
            var i: usize = 0;
            while (i < text.len) : (i += 1) {
                if (text[i] == '\\') {
                    i += 1;
                    try out.append(a, switch (text[i]) {
                        'n' => '\n',
                        '\'' => '\'',
                        else => return error.UnsupportedGlimmerTemplate,
                    });
                } else try out.append(a, text[i]);
            }
        }
        if (out.items.len == 0) return error.UnsupportedGlimmerTemplate;
        return out.items;
    }
};

test "Glimmer examples flatten both call headers but preserve the namespace explanation" {
    var input =
        ("Use `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`\n\n" ++
            "to=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n" ++
            "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\n" ++
            "to=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n" ++
            "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">").*;
    try std.testing.expectEqualStrings(
        "Use `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`\n\n" ++
            "to=example_function_name_1\n\n<atem:function_calls>\n" ++
            "<atem:invoke name=\"example_function_name_1\">\n\n" ++
            "to=example_function_name_2\n\n<atem:function_calls>\n" ++
            "<atem:invoke name=\"example_function_name_2\">",
        try Template.flatToolExamples(&input),
    );
}

fn eq(x: S, y: S) bool {
    return std.mem.eql(u8, x, y);
}
fn field(obj: Obj, key: S) V {
    return obj.get(key) orelse .null;
}
fn optional(obj: Obj, key: S) !S {
    return switch (field(obj, key)) {
        .null => "",
        .string => |s| s,
        else => error.InvalidRequestJson,
    };
}
fn message(v: V) !Obj {
    return if (v == .object) v.object else error.MalformedChatRequest;
}
fn role(v: V) !S {
    const obj = try message(v);
    return chat.chatMessageRole(&obj);
}

/// A generated call must be representable as a tool recipient on replay.
pub fn validToolName(name: S) bool {
    return name.len != 0 and std.mem.indexOfAny(u8, name, "\r\n<>|") == null and
        !eq(name, "self") and !eq(name, "user") and !eq(name, "commentary");
}

pub fn toolFunction(value: V) !Obj {
    if (value != .object) return error.UnsupportedAgentTool;
    const spec = value.object;
    const ty = try optional(spec, "type");
    if (ty.len != 0 and !eq(ty, "function")) return error.UnsupportedAgentTool;
    const func = spec.get("function") orelse value;
    if (func != .object) return error.UnsupportedAgentTool;
    const name = try optional(func.object, "name");
    if (!validToolName(name)) return error.UnsupportedAgentTool;
    if (func.object.get("defer_loading")) |d| if (d != .bool or d.bool) return error.UnsupportedAgentTool;
    return func.object;
}

const Renderer = struct {
    a: A,
    out: std.ArrayList(u8) = .empty,
    ids: std.StringHashMapUnmanaged(S) = .empty,
    images: ?*image.List = null,

    fn put(self: *Renderer, text: S) !void {
        try self.out.appendSlice(self.a, text);
    }

    fn escape(self: *Renderer, s: S) !void {
        var rest = s;
        while (std.mem.indexOfScalar(u8, rest, '<')) |i| {
            try self.put(rest[0 .. i + 1]);
            rest = rest[i + 1 ..];
            if (std.mem.startsWith(u8, rest, "|") or std.mem.startsWith(u8, rest, "image>") or std.mem.startsWith(u8, rest, "video>")) try self.put(" ");
        }
        try self.put(rest);
    }

    fn header(self: *Renderer, s: S) !void {
        const begin = self.out.items.len;
        try self.escape(s);
        for (self.out.items[begin..]) |*b| if (b.* == '\r' or b.* == '\n') {
            b.* = ' ';
        };
    }

    fn attr(self: *Renderer, s: S) !void {
        for (s) |c| switch (c) {
            '"' => try self.put("&quot;"),
            '\'' => try self.put("&#39;"),
            '&' => try self.put("&amp;"),
            '<' => try self.put("&lt;"),
            '>' => try self.put("&gt;"),
            '\r', '\n' => try self.put(" "),
            else => try self.out.append(self.a, c),
        };
    }

    fn json(self: *Renderer, v: V) !void {
        var buf: std.ArrayList(u8) = .empty;
        try appendJson(self.a, &buf, v);
        try self.escape(buf.items);
    }

    fn content(self: *Renderer, v: V) !S {
        if (v == .null) return "";
        if (v == .string) return v.string;
        if (v != .array) return error.UnsupportedMessageContent;
        var joined: std.ArrayList(u8) = .empty;
        for (v.array.items) |part| {
            if (part != .object) return error.UnsupportedMessageContent;
            const ty = try optional(part.object, "type");
            if (!eq(ty, "text") and !eq(ty, "input_text") and !eq(ty, "output_text")) return error.UnsupportedMessageContent;
            const text = field(part.object, "text");
            if (text != .string) return error.UnsupportedMessageContent;
            try joined.appendSlice(self.a, text.string);
        }
        return joined.items;
    }

    fn definitions(self: *Renderer, template: *const Template, tools: []const V) !void {
        try self.put("\n\n");
        try self.put(template.tools_intro);
        try self.put("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        for (tools) |tool| {
            const f = try toolFunction(tool);
            const name = try optional(f, "name");
            if ((try seen.getOrPut(self.a, name)).found_existing) return error.UnsupportedAgentTool;
            try self.put("\n{\"name\": ");
            try self.json(.{ .string = name });
            try self.put(", \"description\": ");
            try self.json(.{ .string = try optional(f, "description") });
            try self.put(", \"parameters\": ");
            const params = field(f, "parameters");
            if (params == .null or (params == .object and params.object.count() == 0)) {
                try self.put("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
            } else if (params == .object) {
                try self.json(params);
                if (!params.object.contains("additionalProperties")) {
                    _ = self.out.pop();
                    try self.put(", \"additionalProperties\": false}");
                }
            } else return error.UnsupportedAgentTool;
            try self.put("}");
        }
        try self.put(template.tools_examples);
    }

    fn call(self: *Renderer, item: V, end: S) !void {
        const f = try toolFunction(item);
        const name = try optional(f, "name");
        const id = try optional(item.object, "id");
        if (id.len > 0) try self.ids.put(self.a, id, name);
        const arg = field(f, "arguments");
        const args = if (arg == .string) std.json.parseFromSliceLeaky(V, self.a, arg.string, .{}) catch return error.InvalidToolArguments else arg;
        if (args != .object) return error.InvalidToolArguments;
        try self.put("<|start|>assistant to=");
        try self.put(name);
        try self.put("<|message|><atem:function_calls>\n<atem:invoke name=\"");
        try self.attr(name);
        try self.put("\">\n");
        var it = args.object.iterator();
        while (it.next()) |pair| {
            try self.put("<atem:parameter name=\"");
            try self.attr(pair.key_ptr.*);
            try self.put("\">");
            const v = pair.value_ptr.*;
            if (v == .string) try self.escape(v.string) else try self.json(v);
            try self.put("</atem:parameter>\n");
        }
        try self.put("</atem:invoke>\n</atem:function_calls>");
        try self.put(end);
    }

    fn assistant(self: *Renderer, m: Obj, text: S, has_more: bool) !void {
        var thought = try optional(m, "reasoning_content");
        if (thought.len == 0) thought = try optional(m, "reasoning");
        if (thought.len > 0) {
            try self.put("<|start|>assistant to=self<|message|>");
            try self.escape(thought);
            try self.put("<|eom|>");
        }
        const calls = field(m, "tool_calls");
        if (calls != .null and calls != .array) return error.InvalidToolArguments;
        const has_calls = calls == .array and calls.array.items.len != 0;
        if (text.len != 0 or (!has_calls and thought.len == 0)) {
            const recipient = if (has_calls) "commentary" else try optional(m, "recipient");
            const interim = eq(recipient, "commentary") or eq(recipient, "self");
            if (recipient.len > 0 and !interim and !eq(recipient, "user")) return error.UnsupportedMessageRole;
            try self.put("<|start|>assistant to=");
            try self.put(if (interim) recipient else "user");
            try self.put("<|message|>");
            try self.escape(text);
            try self.put(if (interim) "<|eom|>" else "<|eot|>");
        }
        if (has_calls) for (calls.array.items, 0..) |item, i| {
            try self.call(item, if (has_more or i + 1 < calls.array.items.len) "<|eom|>" else "<|eot|>");
        };
    }

    fn beginSystem(r: *Renderer, date_override: ?S) !void {
        try r.put("<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
        var date: [11]u8 = undefined;
        const today = date_override orelse if (prg_local_date(&date)) date[0..10] else return error.InvalidDate;
        try r.put("\n\nCurrent date: ");
        try r.put(today);
        try r.put(".");
    }

    fn endSystem(r: *Renderer, template: *const Template, tools: []const V, specified: ?S) !void {
        if (specified) |strength| {
            try r.put("\n\nReasoning strength: ");
            try r.put(strength);
            try r.put(".");
        }
        try r.put("\n\n");
        try r.put(template.recipients);
        if (tools.len > 0) try r.put(template.tool_recipient);
        try r.put(template.user_recipient);
        try r.put("\n# Valid recipients: \"self\", \"commentary\", ");
        if (tools.len > 0) {
            try r.put("\"[func_name] (e.g., ");
            try r.header(try optional(try toolFunction(tools[0]), "name"));
            try r.put(")\", ");
        }
        try r.put("\"user\".<|eot|>");
    }

    fn assistantHeader(r: *Renderer, direct: bool) !void {
        try r.put("<|start|>assistant");
        if (direct) try r.put(" to=user<|message|>");
    }

    fn userContent(self: *Renderer, parts: []const V) !void {
        // Escape adjacent text as a single string, so splitting a control
        // token between parts cannot manufacture an image marker.
        var run: std.ArrayList(u8) = .empty;
        for (parts) |part| {
            if (part != .object) return error.UnsupportedMessageContent;
            const ty = try optional(part.object, "type");
            if (eq(ty, "text") or eq(ty, "input_text") or eq(ty, "output_text")) {
                const text = field(part.object, "text");
                if (text != .string) return error.UnsupportedMessageContent;
                try run.appendSlice(self.a, text.string);
                continue;
            }
            try self.escape(run.items);
            run.clearRetainingCapacity();
            const list = self.images orelse return error.UnsupportedMessageContent;
            const tokens = try list.append(part);
            try self.put("<|image_start|>");
            for (0..tokens) |_| try self.put("<|patch|>");
            try self.put("<|image_end|>");
        }
        try self.escape(run.items);
    }

    fn turn(self: *Renderer, m: Obj, who: S, has_more: bool) !void {
        const value = field(m, "content");
        const user_parts = eq(who, "user") and value == .array;
        const text = if (user_parts) "" else try self.content(value);
        if (eq(who, "assistant")) return self.assistant(m, text, has_more);
        if (eq(who, "tool")) {
            var name = try optional(m, "name");
            if (name.len == 0) name = self.ids.get(try optional(m, "tool_call_id")) orelse return error.UnmatchedToolCall;
            if (std.mem.indexOfAny(u8, name, "\r\n<>|") != null) return error.InvalidToolArguments;
            try self.put("<|start|>tool ");
            try self.put(name);
            try self.put("<|message|><tool_output name=\"");
            try self.attr(name);
            try self.put("\">\n");
            try self.escape(text);
            return self.put("\n</tool_output><|eot|>");
        }
        if (!eq(who, "user") and !eq(who, "developer") and !eq(who, "system")) return error.UnsupportedMessageRole;
        if (!m.contains("content")) return error.MissingMessageContent;
        try self.put("<|start|>");
        try self.put(who);
        try self.put("<|message|>");
        const stamped = field(m, "render_timestamp");
        if (eq(who, "user") and stamped == .bool and stamped.bool) {
            const timestamp = try optional(m, "timestamp");
            if (timestamp.len != 0) {
                try self.put("[");
                try self.header(timestamp);
                try self.put("] ");
            }
        }
        if (user_parts) try self.userContent(value.array.items) else try self.escape(text);
        try self.put("<|eot|>");
    }
};

extern fn prg_local_date(buf: *[11]u8) bool;

pub const Prompt = struct { text: []u8, tools: ?[]u8, direct: bool, validation: response_format.Validation };

pub fn render(gpa: A, root: *const Obj, template: *const Template, date_override: ?S) !Prompt {
    return renderWithImages(gpa, root, template, date_override, null);
}

pub fn renderWithImages(gpa: A, root: *const Obj, template: *const Template, date_override: ?S, images: ?*image.List) !Prompt {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var r = Renderer{ .a = a, .images = images };
    const msgs = field(root.*, "messages");
    if (msgs != .array or msgs.array.items.len == 0) return error.MalformedChatRequest;
    if (field(root.*, "functions") != .null) return error.UnsupportedAgentTool;
    const format = try response_format.parse(root.get("response_format"));
    const messages = msgs.array.items;
    const raw_tools = field(root.*, "tools");
    if (raw_tools != .null and raw_tools != .array) return error.UnsupportedAgentTool;
    const tools: []const V = if (raw_tools == .array and !eq(try optional(root.*, "tool_choice"), "none")) raw_tools.array.items else &.{};
    const effort = try optional(root.*, "reasoning_effort");
    const enabled = field(root.*, "enable_thinking");
    if (enabled != .bool and enabled != .null) return error.InvalidRequestJson;
    const direct = (enabled == .bool and !enabled.bool) or eq(effort, "off") or eq(effort, "none");
    if (direct and tools.len != 0) return error.GlimmerToolsRequireThinking;
    const strength: S = if (direct or eq(effort, "low") or eq(effort, "minimal")) "8" else if (eq(effort, "medium")) "32" else if (eq(effort, "high")) "256" else if (effort.len == 0 or eq(effort, "xhigh")) "512" else return error.UnsupportedReasoningEffort;
    try r.beginSystem(date_override);
    const first_role = try role(messages[0]);
    const system = eq(first_role, "system") or eq(first_role, "developer");
    var explicit_strength = false;
    if (system) {
        var instructions = try r.content(field(messages[0].object, "content"));
        if (instructions.len > 0) {
            inline for (.{ "Reasoning effort", "Reasoning Effort", "reasoning effort", "REASONING EFFORT" }, .{ "Reasoning strength", "Reasoning Strength", "reasoning strength", "REASONING STRENGTH" }) |orig, repl| {
                if (std.mem.indexOf(u8, instructions, orig) != null) instructions = try std.mem.replaceOwned(u8, a, instructions, orig, repl);
            }
            explicit_strength = std.ascii.indexOfIgnoreCase(instructions, "reasoning strength:") != null;
            try r.put("\n\n");
            try r.escape(instructions);
        }
    }
    if (tools.len > 0) try r.definitions(template, tools);
    switch (format) {
        .text => {},
        .json_object => try r.put("\n\nRespond with a single valid JSON object."),
        .json_schema => |v| {
            const schema = field(v.object, "schema");
            if (schema != .object) return error.InvalidRequestJson;
            try r.put("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
            try r.json(schema);
        },
    }
    try r.endSystem(template, tools, if (explicit_strength) null else strength);
    for (messages, 0..) |item, i| {
        if (i == 0 and system) continue;
        const who = try role(item);
        try r.turn(item.object, who, i + 1 < messages.len and eq(try role(messages[i + 1]), who));
    }
    try r.assistantHeader(direct);
    const text = try gpa.dupe(u8, r.out.items);
    errdefer gpa.free(text);
    return .{ .text = text, .direct = direct, .validation = response_format.validationFor(format), .tools = if (tools.len == 0) null else try std.json.Stringify.valueAlloc(gpa, raw_tools, .{}) };
}

/// An ordinary low-effort user turn, split at the blank line before the
/// question. Use a single date for the entire request. The final recipient
/// is forced, so the first unfilled position belongs to the answer.
pub fn decisionPrefix(a: A, template: *const Template, content: S, date_override: ?S) ![]u8 {
    var r = Renderer{ .a = a };
    errdefer r.out.deinit(a);
    try r.beginSystem(date_override);
    try r.endSystem(template, &.{}, "8");
    try r.put("<|start|>user<|message|>");
    try r.escape(content);
    return r.out.toOwnedSlice(a);
}

pub fn decisionSuffix(a: A, content: S) ![]u8 {
    var r = Renderer{ .a = a };
    errdefer r.out.deinit(a);
    try r.escape(content);
    try r.put("<|eot|>");
    try r.assistantHeader(true);
    return r.out.toOwnedSlice(a);
}
