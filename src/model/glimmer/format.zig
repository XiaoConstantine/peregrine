//! Muse Glimmer messages end at token boundaries. Only a tool recipient
//! can produce a function call, never ATEM quoted in prose.
const std = @import("std");
const chat = @import("../../glimmer_chat.zig");
const response = @import("../../api/response.zig");
const Identity = @import("../../api/events.zig").Identity;
const V = std.json.Value;
const S = []const u8;
const A = std.mem.Allocator;

pub const bos = 200000;
pub const eos = 200001;
pub const eom = 200007;
pub const eot = 200008;
pub const start = 200022;
pub const message = 200023;
pub const mask = 201818;
pub const vocab = 202048;

pub fn terminal(id: u32) bool {
    return id == eot or id == eos;
}

pub const State = enum { header, between, reasoning, commentary, text, call, ended };
pub const Event = union(enum) {
    none,
    body: S,
    boundary,
    call: response.ToolCall,
};

pub const Reader = struct {
    // Request-arena storage. No buffers or references cross turns.
    a: A,
    tools: V,
    state: State = .header,
    header: std.ArrayList(u8) = .empty,
    body: std.ArrayList(u8) = .empty,
    recipient: S = "",
    identity: Identity,
    calls: usize = 0,
    reasoning_tokens: usize = 0,

    pub fn init(a: A, tools: V, direct: bool) Reader {
        return .{ .a = a, .tools = tools, .state = if (direct) .text else .header, .identity = Identity.init() };
    }

    pub fn feed(self: *Reader, id: u32, bytes: S) !Event {
        if (terminal(id) or id == eom) {
            const was = self.state;
            self.state = if (terminal(id)) .ended else .between;
            if (was != .call) return .boundary;
            const call = try parseCall(self.a, self.body.items, self.recipient, self.tools, self.identity, self.calls);
            self.calls += 1;
            return .{ .call = call };
        }
        if (id == start and self.state == .between) {
            self.header.clearRetainingCapacity();
            self.state = .header;
            return .none;
        }
        if (id == message and self.state == .header) {
            var header = trim(self.header.items);
            if (std.mem.startsWith(u8, header, "assistant ")) header = header["assistant ".len..];
            if (!std.mem.startsWith(u8, header, "to=")) return error.InvalidModelOutput;
            self.recipient = trim(header[3..]);
            self.state = if (eq(self.recipient, "self")) .reasoning else if (eq(self.recipient, "user")) .text else if (eq(self.recipient, "commentary")) .commentary else .call;
            if (self.state == .call) {
                if (self.recipient.len == 0 or self.tools != .array) return error.InvalidToolCall;
                self.body.clearRetainingCapacity();
            }
            return .none;
        }
        if (id >= bos) return error.InvalidModelOutput;
        switch (self.state) {
            .header => {
                if (self.header.items.len + bytes.len > 1024) return error.InvalidModelOutput;
                try self.header.appendSlice(self.a, bytes);
            },
            .between => if (trim(bytes).len != 0) return error.InvalidModelOutput,
            .call => try self.body.appendSlice(self.a, bytes),
            .ended => return error.InvalidModelOutput,
            .reasoning, .commentary, .text => {
                if (self.state == .reasoning) self.reasoning_tokens += 1;
                return .{ .body = bytes };
            },
        }
        return .none;
    }
};

fn eq(a: S, b: S) bool {
    return std.mem.eql(u8, a, b);
}
fn trim(s: S) S {
    return std.mem.trim(u8, s, " \t\r\n");
}

const Cursor = struct {
    rest: S,

    fn pop(self: *Cursor, literal: S) bool {
        if (!std.mem.startsWith(u8, self.rest, literal)) return false;
        self.rest = self.rest[literal.len..];
        return true;
    }

    fn require(self: *Cursor, literal: S) !void {
        self.rest = std.mem.trimStart(u8, self.rest, " \t\n\r");
        if (!self.pop(literal)) return error.InvalidToolCall;
    }

    fn through(self: *Cursor, literal: S) !S {
        const i = std.mem.indexOf(u8, self.rest, literal) orelse return error.InvalidToolCall;
        const s = self.rest[0..i];
        self.rest = self.rest[i + literal.len ..];
        return s;
    }

    fn name(self: *Cursor, a: A) !S {
        try self.require("name=\"");
        const encoded = try self.through("\"");
        try self.require(">");
        if (encoded.len == 0) return error.InvalidToolCall;
        if (std.mem.indexOfScalar(u8, encoded, '&') == null) return encoded;
        var decoded: std.ArrayList(u8) = .empty;
        var c = Cursor{ .rest = encoded };
        while (c.rest.len != 0) {
            if (c.rest[0] != '&') {
                try decoded.append(a, c.rest[0]);
                c.rest = c.rest[1..];
            } else {
                const ch: u8 = if (c.pop("&amp;")) '&' else if (c.pop("&quot;")) '"' else if (c.pop("&#39;")) '\'' else if (c.pop("&lt;")) '<' else if (c.pop("&gt;")) '>' else return error.InvalidToolCall;
                try decoded.append(a, ch);
            }
        }
        return decoded.items;
    }
};

fn isType(ty: V, name: S) bool {
    if (ty == .string) return eq(ty.string, name);
    if (ty == .array) for (ty.array.items) |item| {
        if (item == .string and eq(item.string, name)) return true;
    };
    return false;
}

fn argument(a: A, v: S, schema: V) !V {
    // Use the schema as a decoding hint. The client validates the call
    // and can return a tool error to the model, including the original value.
    // String arguments are deliberately unquoted in ATEM. In particular,
    // whitespace, escapes, "true" and "001" can be literal file contents.
    const ty = if (schema == .object) schema.object.get("type") orelse V.null else V.null;
    const raw = V{ .string = v };
    if (isType(ty, "string") and !(isType(ty, "null") and eq(v, "null"))) return raw;
    const value = std.json.parseFromSliceLeaky(V, a, v, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return raw,
    };
    if (ty != .null and !switch (value) {
        .integer, .number_string => isType(ty, "integer") or isType(ty, "number"),
        .float => isType(ty, "number"),
        .string => isType(ty, "string"),
        .bool => isType(ty, "boolean"),
        .null => isType(ty, "null"),
        .object => isType(ty, "object"),
        .array => isType(ty, "array"),
    }) return raw;
    return value;
}

fn parseCall(a: A, body: S, recipient: S, tools: V, identity: Identity, index: usize) !response.ToolCall {
    var c = Cursor{ .rest = body };
    try c.require("<atem:function_calls>");
    try c.require("<atem:invoke ");
    const name = try c.name(a);
    // "tool" is the template's generic recipient. Two conflicting named
    // destinations are ambiguous even when both tools are declared.
    if (!chat.validToolName(name) or (!eq(recipient, "tool") and !eq(name, recipient))) return error.InvalidToolCall;
    if (tools != .array or tools.array.items.len == 0) return error.InvalidToolCall;
    const params = for (tools.array.items) |tool| {
        const f = try chat.toolFunction(tool);
        if (eq(f.get("name").?.string, name)) break f.get("parameters") orelse V.null;
    } else V.null;
    const props = if (params == .object) params.object.get("properties") orelse V.null else V.null;
    const additional = if (params == .object) params.object.get("additionalProperties") orelse V.null else V.null;
    var args: std.json.ObjectMap = .empty;
    while (true) {
        c.rest = std.mem.trimStart(u8, c.rest, " \t\n\r");
        if (c.pop("</atem:invoke>")) break;
        try c.require("<atem:parameter ");
        const key = try c.name(a);
        const val = try c.through("</atem:parameter>");
        if (args.contains(key)) return error.InvalidToolCall;
        const schema = if (props == .object) props.object.get(key) else null;
        try args.put(a, key, try argument(a, val, schema orelse additional));
    }
    try c.require("</atem:function_calls>");
    if (trim(c.rest).len != 0) return error.InvalidToolCall;
    return .{
        .name = try a.dupe(u8, name),
        .id = @constCast(try identity.id(a, "call", index)),
        .arguments_json = try std.json.Stringify.valueAlloc(a, V{ .object = args }, .{}),
    };
}

test "Glimmer recognizes tool calls only at named recipient boundaries" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try std.json.parseFromSliceLeaky(V, a,
        \\[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer"}},"required":["path"]}}}]
    , .{});
    const call =
        \\<atem:function_calls>
        \\<atem:invoke name="read">
        \\<atem:parameter name="path"> 001
        \\</atem:parameter>
        \\<atem:parameter name="offset">5</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
    ;
    var r = Reader.init(a, tools, false);
    _ = try r.feed(1, " to=se");
    _ = try r.feed(1, "lf");
    _ = try r.feed(message, "");
    try std.testing.expectEqualStrings(call, (try r.feed(2, call)).body);
    _ = try r.feed(eom, "");
    _ = try r.feed(start, "");
    _ = try r.feed(2, "assistant to=read");
    _ = try r.feed(message, "");
    for (call) |byte| _ = try r.feed(3, &.{byte});
    const out = (try r.feed(eot, "")).call;
    try std.testing.expectEqualStrings("read", out.name);
    try std.testing.expectEqualStrings("{\"path\":\" 001\\n\",\"offset\":5}", out.arguments_json);
    try std.testing.expectEqual(@as(usize, 1), r.reasoning_tokens);
    try std.testing.expectEqual(@as(usize, 1), r.calls);
    try std.testing.expectError(error.InvalidToolCall, parseCall(a, call, "write", tools, r.identity, 0));
    try std.testing.expectError(error.InvalidToolCall, parseCall(a, call[0 .. call.len - 1], "read", tools, r.identity, 0));
    try std.testing.expectError(error.InvalidToolCall, parseCall(a, call, "read", .null, r.identity, 0));
}

test "Glimmer returns complete ATEM calls for client-side schema validation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try std.json.parseFromSliceLeaky(V, a,
        \\[{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"}},
        \\"required":["path"],"additionalProperties":false}},
        \\{"name":"write","parameters":{"additionalProperties":{"type":"string"}}}]
    , .{});
    const id = Identity.init();
    const open = "<atem:function_calls><atem:invoke name=\"read\">";
    const path = "<atem:parameter name=\"path\">001</atem:parameter>";
    const close = "</atem:invoke></atem:function_calls>";

    // Extra fields reach the client, even for a closed schema.
    const extra = try parseCall(a, open ++ path ++ "<atem:parameter name=\"other\">[1,2]</atem:parameter>" ++ close, "read", tools, id, 0);
    try std.testing.expectEqualStrings("{\"path\":\"001\",\"other\":[1,2]}", extra.arguments_json);
    // Preserve both malformed JSON and valid JSON of the wrong type verbatim.
    for ([_]S{ " 1x\n", "false", "2.5", "[1, 2]", "\"42\"", "" }) |v| {
        const body = try std.mem.concat(a, u8, &.{ open ++ path ++ "<atem:parameter name=\"line\">", v, "</atem:parameter>" ++ close });
        const call = try parseCall(a, body, "read", tools, id, 0);
        const args = try std.json.parseFromSliceLeaky(V, a, call.arguments_json, .{});
        try std.testing.expectEqualStrings(v, args.object.get("line").?.string);
    }
    const missing = try parseCall(a, open ++ close, "read", tools, id, 0);
    try std.testing.expectEqualStrings("{}", missing.arguments_json);
    const unknown = "<atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">  foo </atem:parameter>" ++ close;
    for ([_]S{ "lookup", "tool" }) |recipient| {
        const call = try parseCall(a, unknown, recipient, tools, id, 1);
        try std.testing.expectEqualStrings("lookup", call.name);
        try std.testing.expectEqualStrings("{\"q\":\"  foo \"}", call.arguments_json);
    }
    const typed = try parseCall(a, "<atem:function_calls><atem:invoke name=\"write\"><atem:parameter name=\"body\">true</atem:parameter>" ++ close, "tool", tools, id, 0);
    try std.testing.expectEqualStrings("{\"body\":\"true\"}", typed.arguments_json);
    // Two different named destinations are ambiguous even when both exist.
    try std.testing.expectError(error.InvalidToolCall, parseCall(a, open ++ path ++ close, "write", tools, id, 0));
    try std.testing.expectError(error.InvalidToolCall, parseCall(a, open ++ path ++ path ++ close, "read", tools, id, 0));
    try std.testing.expectError(error.InvalidToolCall, parseCall(a, open ++ "<atem:parameter name=\"line\">4" ++ close, "read", tools, id, 0));
    try std.testing.expectError(error.InvalidToolCall, parseCall(a, open ++ close ++ "junk", "read", tools, id, 0));
    try std.testing.expectError(error.InvalidToolCall, parseCall(a, "<atem:function_calls><atem:invoke name=\"self\">" ++ close, "tool", tools, id, 0));
}
