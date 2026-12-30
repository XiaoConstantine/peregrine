//! OpenAI-compatible request parsing for Peregrine's minimal serving surface.

const std = @import("std");

const response = @import("response.zig");
const agent_input = @import("agent_input.zig");
const Tokenizer = @import("../model/tokenizer.zig").Tokenizer;
const qwen_chat = @import("../qwen_chat.zig");
const qwen4_chat = @import("../qwen4_chat.zig");
const max_context_tokens = @import("../model/qwen4/inventory.zig").max_context_tokens;
const Sampling = @import("../model/qwen4/sampling.zig").Options;
const ToolLoop = @import("tool_loop.zig").Report;
const response_format = @import("../response_format.zig");
const stop_sequences = @import("../stop_sequences.zig");

pub const WarmupMode = qwen_chat.RenderMode;
pub const Endpoint = agent_input.Endpoint;
const glimmer_chat = @import("../glimmer_chat.zig");
const image = @import("../model/glimmer/image.zig");
const audio = @import("audio.zig");
pub const Template = enum { qwen35, qwen4, glimmer };

pub const ChatParams = struct {
    pub const ToolMode = enum { none, single, parallel };

    endpoint: Endpoint = .chat,
    response_options: agent_input.ResponseOptions = .{},
    prompt: []u8,
    images: []const image.Image = &.{},
    speech_report: audio.Report = .{},
    cache_prefix_prompt: ?[]u8 = null,
    max_new_tokens: u32,
    stream: bool,
    stream_include_usage: bool,
    thinking_disabled: bool,
    max_thinking_tokens: ?u32 = null,
    thinking_transition: []const u8 = "",
    repetition_guard: bool = true,
    drop_reasoning_history: bool = false,
    tool_loop: ?ToolLoop = null,
    collapsed: []u8 = &.{},
    sampling: Sampling = .{},
    tool_mode: ToolMode = .parallel,
    response_format_validation: response_format.Validation,
    stop: [][]u8,
    /// The offered tools as JSON (Qwen4), for typing the calls' arguments.
    tools: ?[]u8 = null,

    /// Both tokenizers have a dedicated tool closer. Stop after emitting
    /// it so the reader sees a complete call. Don't cut a quoted marker
    /// in reasoning. The output readers also enforce the single-call limit.
    pub fn encodeStops(self: *const ChatParams, gpa: std.mem.Allocator, tok: *const Tokenizer) ![][]u32 {
        if (self.tool_mode != .single or !self.thinking_disabled) return stop_sequences.encode(gpa, tok, self.stop);
        var seq: [stop_sequences.max_count + 2][]const u8 = undefined; // user stops, chat end, tool end
        for (self.stop, 0..) |s, i| seq[i] = s;
        seq[self.stop.len] = "</tool_call>";
        return stop_sequences.encode(gpa, tok, seq[0 .. self.stop.len + 1]);
    }

    pub fn deinit(self: *const ChatParams, gpa: std.mem.Allocator) void {
        if (self.response_options.tools) |t| gpa.free(t);
        if (self.tools) |t| gpa.free(t);
        if (self.cache_prefix_prompt) |prefix| gpa.free(prefix);
        gpa.free(self.thinking_transition);
        gpa.free(self.collapsed);
        gpa.free(self.prompt);
        image.free(gpa, self.images);
        stop_sequences.free(gpa, self.stop);
    }

    pub fn samplerOptions(self: *const ChatParams, base_seed: ?u64) Sampling {
        // Identical prompts must get independent attempts. An explicit
        // request seed can still reproduce one particular intervention.
        if (self.tool_loop != null) return self.sampling;
        return self.sampling.withBaseSeed(base_seed, self.prompt);
    }

    /// Qwen4 splits out im_start before BPE. The skipped turns start and
    /// end at those boundaries, so their count adds exactly to the model's.
    pub fn collapsedTokens(self: *const ChatParams, gpa: std.mem.Allocator, tok: *const Tokenizer) !usize {
        if (self.collapsed.len == 0) return 0;
        const ids = try tok.encode(gpa, self.collapsed);
        defer gpa.free(ids);
        return ids.len;
    }
};

pub fn parseChatParams(gpa: std.mem.Allocator, body: []const u8, default_new_tokens: u32, max_new_tokens: u32) !ChatParams {
    return parseGeneration(gpa, body, default_new_tokens, max_new_tokens, .qwen35, .chat);
}

/// parseChatParams with Qwen4's chat template.
pub fn parseQwen4ChatParams(gpa: std.mem.Allocator, body: []const u8, default_new_tokens: u32, max_new_tokens: u32) !ChatParams {
    return parseGeneration(gpa, body, default_new_tokens, max_new_tokens, .qwen4, .chat);
}

pub fn parseGeneration(gpa: std.mem.Allocator, body: []const u8, default_new_tokens: u32, max_new_tokens: u32, comptime template: Template, endpoint: Endpoint) !ChatParams {
    return parseGenerationWithDefaults(gpa, body, default_new_tokens, max_new_tokens, template, endpoint, .{});
}

pub const GenerationDefaults = struct {
    glimmer: ?*const glimmer_chat.Template = null,
    image_probe: ?image.Probe = null,
    speech: ?audio.Backend = null,
    date: ?[]const u8 = null,
    max_thinking_tokens: ?u32 = null,
    thinking_transition: []const u8 = "",
    sample_thinking: bool = false,
    drop_reasoning_history: bool = false,
    tool_loop_threshold: u32 = 0,
};

/// Qwen4's special tokens and tool markup all begin with '<'. A fixed
/// paragraph break separates the transition from any partial model tag.
pub fn thinkingTransition(text: []const u8) ![]const u8 {
    if (text.len == 0) return "";
    if (text.len > 512 or !std.unicode.utf8ValidateSlice(text) or
        std.mem.indexOfAny(u8, text, "<\x00") != null) return error.InvalidThinkingTransition;
    const trimmed = qwen4_chat.trim(text);
    if (trimmed.len == 0) return error.InvalidThinkingTransition;
    return trimmed;
}

const model_preset: Sampling = .{ .temperature = 1, .top_k = 20, .top_p = 0.95 };

pub fn parseGenerationWithDefaults(gpa: std.mem.Allocator, body: []const u8, default_new_tokens: u32, max_new_tokens: u32, comptime template: Template, endpoint: Endpoint, defaults: GenerationDefaults) !ChatParams {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.MalformedChatRequest;
    const drop = jsonBoolDefault(&parsed.value.object, "drop_reasoning_history", defaults.drop_reasoning_history) catch return error.InvalidReasoningHistory;
    if (drop and template == .qwen35) return error.ReasoningHistoryRequiresQwen4;
    const max_thinking: ?u32 = switch (parsed.value.object.get("max_thinking_tokens") orelse .null) {
        .null => defaults.max_thinking_tokens,
        .integer => |n| if (n > 0 and n <= max_context_tokens) @intCast(n) else return error.InvalidThinkingLimit,
        else => return error.InvalidThinkingLimit,
    };
    if (max_thinking != null and template == .qwen35) return error.ThinkingLimitRequiresQwen4;
    const transition = try thinkingTransition(switch (parsed.value.object.get("thinking_transition") orelse .null) {
        .null => defaults.thinking_transition,
        .string => |s| s,
        else => return error.InvalidThinkingTransition,
    });
    if (transition.len != 0 and template != .qwen4) return error.ThinkingTransitionRequiresQwen4;
    const threshold: u32 = switch (parsed.value.object.get("tool_loop_threshold") orelse .null) {
        .null => defaults.tool_loop_threshold,
        .integer => |n| std.math.cast(u32, n) orelse return error.InvalidToolLoopThreshold,
        else => return error.InvalidToolLoopThreshold,
    };
    if (threshold == 1) return error.InvalidToolLoopThreshold;
    if (threshold != 0 and template != .qwen4) return error.ToolLoopRequiresQwen4;
    var root = try agent_input.normalize(parsed.arena.allocator(), endpoint, parsed.value.object, drop, template == .glimmer);
    try validateRequestModel(&root);
    try validateChatTextOnlyOptions(&root);
    const mode = toolMode(if (template == .glimmer and endpoint == .chat) .responses else endpoint, &root);
    // Agent readers handle single-call turns. The Qwen4 chat template
    // rejects this option for legacy chat, whose behavior stays unchanged.
    if (endpoint != .chat) _ = root.orderedRemove("parallel_tool_calls");
    const stop = try stop_sequences.parse(gpa, &root);
    errdefer stop_sequences.free(gpa, stop);

    var tools: ?[]u8 = null;
    errdefer if (tools) |t| gpa.free(t);
    var tool_loop: ?ToolLoop = null;
    var collapsed: []u8 = &.{};
    errdefer gpa.free(collapsed);
    var images = image.List{ .a = gpa, .probe = defaults.image_probe };
    var speech_report: audio.Report = .{};
    defer images.deinit();
    const rendered: qwen_chat.Prompt = switch (template) {
        .qwen35 => try qwen_chat.renderRequestPrompt(gpa, &root),
        .glimmer => blk: {
            // Read from the original envelope on every API, including
            // count-only requests, before expanding any placeholders.
            images.budget = switch (parsed.value.object.get("max_image_tokens") orelse .null) {
                .null => image.max_tokens,
                .integer => |n| if (n >= 1 and n <= image.max_tokens) @intCast(n) else return error.InvalidImageTokenLimit,
                else => return error.InvalidImageTokenLimit,
            };
            if (endpoint == .chat) try audio.normalizeChat(parsed.arena.allocator(), &root, defaults.speech, &speech_report);
            const p = try glimmer_chat.renderWithImages(gpa, &root, defaults.glimmer orelse return error.UnsupportedGlimmerTemplate, defaults.date, &images);
            tools = p.tools;
            break :blk .{ .text = p.text, .thinking_disabled = p.direct, .response_format_validation = p.validation };
        },
        .qwen4 => blk: {
            const p = try qwen4_chat.renderWithToolGuard(gpa, &root, if (endpoint.countOnly()) 0 else threshold);
            tools = p.tools;
            tool_loop = p.tool_loop;
            collapsed = p.collapsed;
            break :blk .{ .text = p.text, .thinking_disabled = p.effort == .off };
        },
    };
    errdefer rendered.deinit(gpa);

    const options = if (endpoint == .responses) try agent_input.ResponseOptions.init(gpa, parsed.value.object) else agent_input.ResponseOptions{};
    errdefer if (options.tools) |t| gpa.free(t);
    var sampling = try generationOptions(&root, template, template == .glimmer or (defaults.sample_thinking and !rendered.thinking_disabled));
    if (tool_loop != null) {
        const seed = sampling.seed;
        sampling = model_preset;
        sampling.seed = seed;
    }
    const inputs = try images.finish();
    errdefer image.free(gpa, inputs);
    return .{
        .endpoint = endpoint,
        .speech_report = speech_report,
        .images = inputs,
        .response_options = options,
        .prompt = rendered.text,
        .cache_prefix_prompt = rendered.cache_prefix,
        .max_new_tokens = try requestedChatMaxTokens(&root, default_new_tokens, max_new_tokens),
        .max_thinking_tokens = max_thinking,
        .drop_reasoning_history = drop,
        .repetition_guard = if (template != .qwen35) try jsonBoolDefault(&root, "repetition_guard", true) else false,
        .tool_loop = tool_loop,
        .collapsed = collapsed,
        .sampling = sampling,
        .stream = try jsonBool(&root, "stream"),
        .stream_include_usage = try jsonStreamIncludeUsage(&root),
        .thinking_disabled = rendered.thinking_disabled,
        .tool_mode = mode,
        .response_format_validation = rendered.response_format_validation,
        .stop = stop,
        .tools = tools,
        .thinking_transition = try gpa.dupe(u8, transition),
    };
}

fn toolMode(endpoint: Endpoint, root: *const std.json.ObjectMap) ChatParams.ToolMode {
    if (endpoint == .chat) return .parallel; // Preserve legacy chat parsing.
    const offered = root.get("tools") orelse return .none;
    if (offered != .array or offered.array.items.len == 0) return .none;
    if (std.mem.eql(u8, jsonStringField(root, "tool_choice") orelse "", "none")) return .none;
    const parallel = root.get("parallel_tool_calls") orelse return .parallel;
    return if (parallel == .bool and !parallel.bool) .single else .parallel;
}

/// Count the complete rendered prompt. Do not submit a generation job or
/// reserve a slot, update the cache, or increment generation counters.
pub fn respondCount(gpa: std.mem.Allocator, req: *std.http.Server.Request, tok: *const Tokenizer, params: ChatParams) !void {
    const ids = try tok.encode(gpa, params.prompt);
    defer gpa.free(ids);
    var buf: [96]u8 = undefined;
    const body = if (params.endpoint.anthropic())
        try std.fmt.bufPrint(&buf, "{{\"input_tokens\":{d}}}", .{ids.len})
    else
        try std.fmt.bufPrint(&buf, "{{\"object\":\"response.input_tokens\",\"input_tokens\":{d}}}", .{ids.len});
    try req.respond(body, .{ .keep_alive = true, .extra_headers = &response.json_ct });
}

pub fn parseWarmupPrompt(gpa: std.mem.Allocator, body: []const u8) ![]u8 {
    return parseWarmupPromptWithDefaultMode(gpa, body, .full);
}

pub fn parseWarmupPromptWithDefaultMode(
    gpa: std.mem.Allocator,
    body: []const u8,
    default_mode: WarmupMode,
) ![]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, body, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.MalformedRequest,
    };
    try validateRequestModel(&root);
    if (root.get("prompt") != null or root.get("input") != null) {
        const prompt = try rawWarmupPrompt(&root);
        return try gpa.dupe(u8, prompt);
    }
    if (root.get("messages") != null) {
        const mode = try warmupRenderMode(&root, default_mode);
        return qwen_chat.renderPrompt(gpa, &root, mode);
    }
    return error.MalformedRequest;
}

fn warmupRenderMode(root: *const std.json.ObjectMap, default_mode: WarmupMode) !WarmupMode {
    const mode = jsonStringField(root, "warmup_mode") orelse return default_mode;
    if (std.mem.eql(u8, mode, "full")) return .full;
    if (std.mem.eql(u8, mode, "before_last_user_content")) return .before_last_user_content;
    if (std.mem.eql(u8, mode, "static_prefix")) return .before_last_user_content;
    if (std.mem.eql(u8, mode, "pi_static_prefix")) return .before_last_user_content;
    return error.MalformedRequest;
}

fn jsonStringField(root: *const std.json.ObjectMap, field: []const u8) ?[]const u8 {
    const value = root.get(field) orelse return null;
    return switch (value) {
        .string => |s| s,
        else => null,
    };
}

fn validateRequestModel(root: *const std.json.ObjectMap) !void {
    const value = root.get("model") orelse return;
    const requested = switch (value) {
        .string => |s| s,
        else => return error.InvalidModel,
    };
    if (response.isServedModelId(requested)) return;
    return error.UnsupportedModel;
}

fn validateChatTextOnlyOptions(root: *const std.json.ObjectMap) !void {
    try validateOptionalMetadata(root);
    try validateOptionalString(root, "user");
    try validateOpenAiRoutingNoopOptions(root, error.UnsupportedChatParameter);
    try validateOptionalNoneOrAutoString(root, "tool_choice");
    try validateOptionalNoopBool(root, "parallel_tool_calls");
    try validateOptionalNoneOrAutoString(root, "function_call");
    try validateOptionalModalities(root);
    try validateOptionalNullOnly(root, "audio");
    try validateOptionalNullOnly(root, "prediction");
    try validateOptionalEmptyObject(root, "logit_bias");
}

fn generationOptions(root: *const std.json.ObjectMap, comptime template: Template, preset_default: bool) !Sampling {
    try validateOptionalChoiceCount(root);
    try validateOptionalLogprobs(root, "logprobs", true);
    try validateOptionalLogprobs(root, "top_logprobs", false);
    try validateOptionalFalseBool(root, "store");

    // Glimmer samples by default. Explicit knobs override either
    // checkpoint preset and temperature zero always selects greedy.
    const sample: ?bool = switch (root.get("do_sample") orelse .null) {
        .null => null,
        .bool => |v| v,
        else => return error.InvalidDoSample,
    };
    const preset = sample orelse preset_default;
    const k: usize = switch (root.get("top_k") orelse .null) {
        .null => if (preset) (if (template == .glimmer) 64 else model_preset.top_k) else 0,
        .integer => |n| if (n >= 0) @intCast(n) else return error.InvalidTopK,
        else => return error.InvalidTopK,
    };
    const p = jsonOptionalF64(root, "top_p", if (preset) model_preset.top_p else 1) catch return error.InvalidTopP;
    if (!(p > 0 and p <= 1)) return error.InvalidTopP;
    const auto = preset or k > 1 or p < 1;
    const t = jsonOptionalF64(root, "temperature", if (auto) model_preset.temperature else 0) catch return error.InvalidTemperature;
    if (!(t >= 0 and t <= 2)) return error.InvalidTemperature;
    const repetition: f32 = @floatCast(jsonOptionalF64(root, "repetition_penalty", 1) catch return error.InvalidRepetitionPenalty);
    if (!(repetition > 0 and std.math.isFinite(repetition))) return error.InvalidRepetitionPenalty;
    // std.json retains integers above i64 as number_string. Never round
    // distinct seeds to the same floating-point value.
    const seed: ?u64 = switch (root.get("seed") orelse .null) {
        .null => null,
        .integer => |n| if (n >= 0) @intCast(n) else return error.InvalidGenerationSeed,
        .number_string, .string => |digits| blk: {
            if (digits.len == 0 or std.mem.indexOfNone(u8, digits, "0123456789") != null)
                return error.InvalidGenerationSeed;
            break :blk std.fmt.parseInt(u64, digits, 10) catch return error.InvalidGenerationSeed;
        },
        else => return error.InvalidGenerationSeed,
    };
    const options: Sampling = .{
        .temperature = if (sample == false) 0 else t,
        .top_k = k,
        .top_p = p,
        .presence_penalty = try penalty(root, "presence_penalty"),
        .frequency_penalty = try penalty(root, "frequency_penalty"),
        .repetition_penalty = repetition,
        .seed = seed,
    };
    if (template == .qwen35 and (options.enabled() or preset or t != 0 or k > 1 or p < 1)) return error.SamplingRequiresQwen4;
    return options;
}

fn validateOptionalMetadata(root: *const std.json.ObjectMap) !void {
    const value = root.get("metadata") orelse return;
    if (value == .null) return;
    const metadata = switch (value) {
        .object => |object| object,
        else => return error.InvalidRequestJson,
    };
    if (metadata.count() > 16) return error.InvalidRequestJson;
    var it = metadata.iterator();
    while (it.next()) |entry| {
        if (entry.key_ptr.*.len > 64) return error.InvalidRequestJson;
        const metadata_value = switch (entry.value_ptr.*) {
            .string => |string| string,
            else => return error.InvalidRequestJson,
        };
        if (metadata_value.len > 512) return error.InvalidRequestJson;
    }
}

fn validateOpenAiRoutingNoopOptions(root: *const std.json.ObjectMap, unsupported_error: anyerror) !void {
    try validateOptionalStringChoice(root, "service_tier", &.{ "auto", "default", "flex", "priority" }, unsupported_error);
    try validateOptionalString(root, "prompt_cache_key");
    try validateOptionalStringChoice(root, "prompt_cache_retention", &.{ "in-memory", "in_memory", "24h" }, unsupported_error);
    try validateOptionalString(root, "safety_identifier");
}

fn validateOptionalStringChoice(
    root: *const std.json.ObjectMap,
    field: []const u8,
    supported: []const []const u8,
    unsupported_error: anyerror,
) !void {
    const value = root.get(field) orelse return;
    const choice = switch (value) {
        .null => return,
        .string => |string| string,
        else => return error.InvalidRequestJson,
    };
    for (supported) |candidate| {
        if (std.mem.eql(u8, choice, candidate)) return;
    }
    return unsupported_error;
}

fn validateOptionalString(root: *const std.json.ObjectMap, field: []const u8) !void {
    const value = root.get(field) orelse return;
    switch (value) {
        .null, .string => {},
        else => return error.InvalidRequestJson,
    }
}

fn validateOptionalNoopBool(root: *const std.json.ObjectMap, field: []const u8) !void {
    const value = root.get(field) orelse return;
    switch (value) {
        .null, .bool => {},
        else => return error.InvalidRequestJson,
    }
}

fn validateOptionalNoneOrAutoString(root: *const std.json.ObjectMap, field: []const u8) !void {
    const value = root.get(field) orelse return;
    const choice = switch (value) {
        .null => return,
        .string => |s| s,
        else => return error.UnsupportedChatParameter,
    };
    if (std.mem.eql(u8, choice, "none") or std.mem.eql(u8, choice, "auto")) return;
    return error.UnsupportedChatParameter;
}

fn validateOptionalNullOnly(root: *const std.json.ObjectMap, field: []const u8) !void {
    const value = root.get(field) orelse return;
    if (value != .null) return error.UnsupportedChatParameter;
}

fn validateOptionalEmptyObject(root: *const std.json.ObjectMap, field: []const u8) !void {
    const value = root.get(field) orelse return;
    switch (value) {
        .null => {},
        .object => |object| if (object.count() != 0) return error.UnsupportedChatParameter,
        else => return error.InvalidRequestJson,
    }
}

fn validateOptionalFalseBool(root: *const std.json.ObjectMap, field: []const u8) !void {
    const value = root.get(field) orelse return;
    switch (value) {
        .null => {},
        .bool => |enabled| if (enabled) return error.UnsupportedSamplingParameter,
        else => return error.InvalidRequestJson,
    }
}

fn validateOptionalChoiceCount(root: *const std.json.ObjectMap) !void {
    const value = root.get("n") orelse return;
    if (value == .null) return;
    const count = try jsonUsize(value);
    if (count != 1) return error.UnsupportedSamplingParameter;
}

fn penalty(root: *const std.json.ObjectMap, field: []const u8) !f32 {
    const v = jsonOptionalF64(root, field, 0) catch return error.InvalidPenalty;
    if (!(v >= -2 and v <= 2)) return error.InvalidPenalty;
    return @floatCast(v);
}

fn validateOptionalLogprobs(root: *const std.json.ObjectMap, field: []const u8, allow_bool: bool) !void {
    const value = root.get(field) orelse return;
    switch (value) {
        .null => {},
        .bool => |enabled| {
            if (!allow_bool or enabled) return error.UnsupportedSamplingParameter;
        },
        .integer, .float => if (try jsonF64(value) != 0) return error.UnsupportedSamplingParameter,
        else => return error.UnsupportedSamplingParameter,
    }
}

fn validateOptionalModalities(root: *const std.json.ObjectMap) !void {
    const value = root.get("modalities") orelse return;
    if (value == .null) return;
    const modalities = switch (value) {
        .array => |array| array.items,
        else => return error.InvalidRequestJson,
    };
    if (modalities.len == 0) return error.UnsupportedChatParameter;
    for (modalities) |modality_value| {
        const modality = switch (modality_value) {
            .string => |s| s,
            else => return error.InvalidRequestJson,
        };
        if (!std.mem.eql(u8, modality, "text")) return error.UnsupportedChatParameter;
    }
}

fn jsonPositiveU32(value: std.json.Value) !?u32 {
    return switch (value) {
        .null => null,
        .integer => |n| blk: {
            if (n <= 0) return error.InvalidMaxTokens;
            if (n > std.math.maxInt(u32)) return error.MaxNewTokensTooLarge;
            break :blk @as(u32, @intCast(n));
        },
        else => error.InvalidMaxTokens,
    };
}

fn jsonUsize(value: std.json.Value) !usize {
    return switch (value) {
        .integer => |n| blk: {
            if (n < 0) return error.InvalidRequestJson;
            break :blk @as(usize, @intCast(n));
        },
        .float => |n| blk: {
            if (!(n >= 0 and n < 0x1p64) or @floor(n) != n) return error.InvalidRequestJson;
            break :blk @as(usize, @intFromFloat(n));
        },
        else => error.InvalidRequestJson,
    };
}

fn jsonF64(value: std.json.Value) !f64 {
    return switch (value) {
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        else => error.InvalidRequestJson,
    };
}

fn jsonOptionalF64(root: *const std.json.ObjectMap, field: []const u8, default_value: f64) !f64 {
    const value = root.get(field) orelse return default_value;
    if (value == .null) return default_value;
    return jsonF64(value);
}

fn rawWarmupPrompt(root: *const std.json.ObjectMap) ![]const u8 {
    const value = root.get("prompt") orelse root.get("input") orelse return error.MissingPrompt;
    return switch (value) {
        .string => |prompt| if (prompt.len == 0) error.EmptyPrompt else prompt,
        .array => |array| blk: {
            if (array.items.len == 0) return error.EmptyPrompt;
            if (array.items.len != 1) return error.MalformedRequest;
            const prompt = switch (array.items[0]) {
                .string => |prompt| prompt,
                else => return error.MalformedRequest,
            };
            if (prompt.len == 0) return error.EmptyPrompt;
            break :blk prompt;
        },
        else => error.InvalidRequestJson,
    };
}

fn requestedMaxTokens(
    root: *const std.json.ObjectMap,
    default_new_tokens: u32,
    max_new_tokens: u32,
    fields: []const []const u8,
) !u32 {
    for (fields) |field| {
        if (root.get(field)) |value| {
            // A null alias must not hide an explicit limit on a later field.
            const requested = (try jsonPositiveU32(value)) orelse continue;
            if (requested > max_new_tokens) return error.MaxNewTokensTooLarge;
            return requested;
        }
    }
    return default_new_tokens;
}

fn requestedChatMaxTokens(root: *const std.json.ObjectMap, default_new_tokens: u32, max_new_tokens: u32) !u32 {
    return requestedMaxTokens(
        root,
        default_new_tokens,
        max_new_tokens,
        &.{ "max_new_tokens", "max_completion_tokens", "max_tokens", "max_output_tokens" },
    );
}

fn jsonBool(root: *const std.json.ObjectMap, field: []const u8) !bool {
    return jsonBoolDefault(root, field, false);
}

fn jsonBoolDefault(root: *const std.json.ObjectMap, field: []const u8, default: bool) !bool {
    const value = root.get(field) orelse return default;
    return switch (value) {
        .null => default,
        .bool => |b| b,
        else => error.InvalidRequestJson,
    };
}

fn jsonStreamIncludeUsage(root: *const std.json.ObjectMap) !bool {
    const value = root.get("stream_options") orelse return false;
    if (value == .null) return false;
    const options = switch (value) {
        .object => |object| object,
        else => return error.InvalidRequestJson,
    };
    return switch (options.get("include_usage") orelse return false) {
        .null => false,
        .bool => |b| b,
        else => error.InvalidRequestJson,
    };
}

test "all generation APIs honor the server default when the client omits its limit" {
    const gpa = std.testing.allocator;
    const messages =
        \\{"messages":[{"role":"user","content":"hello"}]}
    ;
    const input =
        \\{"input":"hello"}
    ;
    inline for (.{ Template.qwen35, Template.qwen4 }) |t| {
        for ([_]Endpoint{ .chat, .responses, .messages }) |ep| {
            for ([_]u32{ 4096, 32 }) |limit| {
                const got = try parseGeneration(gpa, if (ep == .responses) input else messages, limit, 4096, t, ep);
                defer got.deinit(gpa);
                try std.testing.expectEqual(limit, got.max_new_tokens);
                try std.testing.expectEqual(t == .qwen4, got.repetition_guard);
            }
        }
    }
}

test "Qwen4 guard opt-out works across protocols and validates the flag" {
    const gpa = std.testing.allocator;
    for ([_]Endpoint{ .chat, .responses, .messages }) |ep| {
        const prefix = if (ep == .responses)
            \\{"input":"hello","repetition_guard":
        else
            \\{"messages":[{"role":"user","content":"hello"}],"repetition_guard":
        ;
        const body = try std.mem.concat(gpa, u8, &.{ prefix, "false}" });
        defer gpa.free(body);
        const got = try parseGeneration(gpa, body, 64, 64, .qwen4, ep);
        defer got.deinit(gpa);
        try std.testing.expect(!got.repetition_guard);
        const bad = try std.mem.concat(gpa, u8, &.{ prefix, "1}" });
        defer gpa.free(bad);
        try std.testing.expectError(error.InvalidRequestJson, parseGeneration(gpa, bad, 64, 64, .qwen4, ep));
    }
}

test "explicit chat limits override the default but cannot exceed the cap" {
    const gpa = std.testing.allocator;
    const mixed = try parseQwen4ChatParams(gpa,
        \\{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":null,"max_tokens":7}
    , 4096, 4096);
    defer mixed.deinit(gpa);
    try std.testing.expectEqual(7, mixed.max_new_tokens);
    inline for (.{ "max_new_tokens", "max_completion_tokens", "max_tokens", "max_output_tokens" }) |field| {
        const start = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"" ++ field ++ "\":";
        const got = try parseChatParams(gpa, start ++ "64}", 32, 64);
        defer got.deinit(gpa);
        try std.testing.expectEqual(64, got.max_new_tokens);
        try std.testing.expectError(error.MaxNewTokensTooLarge, parseChatParams(gpa, start ++ "65}", 32, 64));
        try std.testing.expectError(error.InvalidMaxTokens, parseChatParams(gpa, start ++ "0}", 32, 64));
    }
}

test "Responses replay renders the same prompt and tools as chat on both templates" {
    const gpa = std.testing.allocator;
    const input =
        \\{"instructions":"local","store":false,"stream":true,"max_output_tokens":32,"tools":[
        \\{"type":"function","name":"read","description":"Open","parameters":{"type":"object"},"strict":true}],
        \\"input":[{"role":"user","content":[{"type":"input_text","text":"read 🐦"}]},
        \\{"id":"rs_1","type":"reasoning","summary":[{"type":"summary_text","text":"abbreviated"}],"content":[{"type":"reasoning_text","text":"plan"}]},
        \\{"id":"msg_2","type":"message","role":"assistant","content":[{"type":"output_text","text":"Ok","annotations":[]}]},
        \\{"type":"function_call","call_id":"c1","name":"read","arguments":"{\"path\":\"1\"}"},
        \\{"type":"function_call","call_id":"c2","name":"read","arguments":"{\"path\":\"2\"}"},
        \\{"type":"function_call_output","call_id":"c2","output":[{"type":"input_text","text":"B"}]},
        \\{"type":"function_call_output","call_id":"c1","output":"A"}]}
    ;
    const chat =
        \\{"tools":[{"type":"function","function":{"name":"read","description":"Open","parameters":{"type":"object"}}}],
        \\"messages":[{"role":"system","content":"local"},{"role":"user","content":"read 🐦"},
        \\{"role":"assistant","reasoning_content":"plan","content":"Ok","tool_calls":[
        \\{"id":"c1","type":"function","function":{"name":"read","arguments":{"path":"1"}}},
        \\{"id":"c2","type":"function","function":{"name":"read","arguments":{"path":"2"}}}]},
        \\{"role":"tool","tool_call_id":"c1","content":"A"},{"role":"tool","tool_call_id":"c2","content":"B"}]}
    ;
    inline for (.{ Template.qwen35, Template.qwen4 }) |t| {
        const expected = try parseGeneration(gpa, chat, 64, 256, t, .chat);
        defer expected.deinit(gpa);
        const got = try parseGeneration(gpa, input, 64, 256, t, .responses);
        defer got.deinit(gpa);
        try std.testing.expectEqualStrings(expected.prompt, got.prompt);
        try std.testing.expectEqualStrings(expected.tools orelse "", got.tools orelse "");
        try std.testing.expect(got.stream and got.max_new_tokens == 32);
        const count = try parseGeneration(gpa, input, 64, 256, t, .response_tokens);
        defer count.deinit(gpa);
        try std.testing.expectEqualStrings(got.prompt, count.prompt);
    }
}

test "agent tool settings distinguish one call, parallel calls and disabled tools" {
    const gpa = std.testing.allocator;
    const single =
        \\{"tools":[{"type":"function","name":"read","parameters":{"type":"object"}}],
        \\"parallel_tool_calls":false,"input":"hello"}
    ;
    const messages =
        \\{"tools":[{"name":"read","input_schema":{"type":"object"}}],
        \\"tool_choice":{"type":"auto","disable_parallel_tool_use":true},
        \\"messages":[{"role":"user","content":"hello"}],"max_tokens":10}
    ;
    const disabled =
        \\{"tools":[{"type":"function","name":"read","parameters":{"type":"object"}}],
        \\"parallel_tool_calls":false,"tool_choice":"none","input":"hello"}
    ;
    inline for (.{ Template.qwen35, Template.qwen4 }) |t| {
        const r = try parseGeneration(gpa, single, 64, 256, t, .responses);
        defer r.deinit(gpa);
        const m = try parseGeneration(gpa, messages, 64, 256, t, .messages);
        defer m.deinit(gpa);
        const d = try parseGeneration(gpa, disabled, 64, 256, t, .responses);
        defer d.deinit(gpa);
        try std.testing.expect(r.tool_mode == .single and m.tool_mode == .single);
        try std.testing.expect(!r.response_options.parallel_tool_calls);
        try std.testing.expect(d.tool_mode == .none);
        try std.testing.expectEqualStrings(r.prompt, m.prompt);
        try std.testing.expectEqual(1, r.stop.len);
    }
}

test "Responses rejects unsupported history, non-text input and unmatched tools" {
    const parse = struct {
        fn run(s: []const u8) !ChatParams {
            return parseGeneration(std.testing.allocator, s, 64, 256, .qwen4, .responses);
        }
    }.run;
    try std.testing.expectError(error.UnsupportedResponseStorage, parse(
        \\{"input":"test","previous_response_id":"missing"}
    ));
    try std.testing.expectError(error.UnsupportedResponseStorage, parse(
        \\{"input":"test","store":true}
    ));
    try std.testing.expectError(error.UnsupportedMessageContent, parse(
        \\{"input":[{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]}
    ));
    try std.testing.expectError(error.UnmatchedToolCall, parse(
        \\{"input":[{"type":"function_call_output","call_id":"wrong","output":"x"}]}
    ));
    try std.testing.expectError(error.UnsupportedAgentTool, parse(
        \\{"input":"x","tools":[{"type":"web_search"}]}
    ));
}

test "Messages maps a system prompt, parallel tools and results to the chat template" {
    const gpa = std.testing.allocator;
    const body =
        \\{"max_tokens":48,"system":[{"type":"text","text":"local"},{"type":"text","text":"agent","cache_control":{"type":"ephemeral"}}],
        \\"tools":[{"name":"f","input_schema":{"type":"object"}}],"thinking":{"type":"disabled"},
        \\"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]},
        \\{"role":"assistant","content":[{"type":"text","text":"ok"},{"type":"tool_use","id":"a","name":"f","input":{"i":1}},{"type":"tool_use","id":"b","name":"f","input":{"i":2}}]},
        \\{"role":"user","content":[{"type":"tool_result","tool_use_id":"b","content":"second"},
        \\{"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"first"}]},{"type":"text","text":"next"}]}]}
    ;
    const chat =
        \\{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
        \\"messages":[{"role":"system","content":"local\n\nagent"},{"role":"user","content":"hi"},
        \\{"role":"assistant","content":"ok","tool_calls":[
        \\{"id":"a","function":{"name":"f","arguments":{"i":1}}},{"id":"b","function":{"name":"f","arguments":{"i":2}}}]},
        \\{"role":"tool","tool_call_id":"a","content":"first"},{"role":"tool","tool_call_id":"b","content":"second"},{"role":"user","content":"next"}]}
    ;
    inline for (.{ Template.qwen35, Template.qwen4 }) |t| {
        const expected = try parseGeneration(gpa, chat, 64, 256, t, .chat);
        defer expected.deinit(gpa);
        const got = try parseGeneration(gpa, body, 64, 256, t, .messages);
        defer got.deinit(gpa);
        try std.testing.expectEqualStrings(expected.prompt, got.prompt);
        try std.testing.expectEqualStrings(expected.tools orelse "", got.tools orelse "");
        try std.testing.expectEqualStrings(expected.cache_prefix_prompt orelse "", got.cache_prefix_prompt orelse "");
        try std.testing.expect(got.thinking_disabled and got.max_new_tokens == 48);
        const count = try parseGeneration(gpa, body, 64, 256, t, .message_tokens);
        defer count.deinit(gpa);
        try std.testing.expectEqualStrings(got.prompt, count.prompt);
    }
}

test "Messages validates generation only fields and never drops unsupported blocks" {
    const parse = struct {
        fn run(s: []const u8) !ChatParams {
            return parseGeneration(std.testing.allocator, s, 64, 256, .qwen4, .messages);
        }
    }.run;
    try std.testing.expectError(error.InvalidMaxTokens, parse(
        \\{"max_tokens":null,"messages":[{"role":"user","content":"hello"}]}
    ));
    try std.testing.expectError(error.UnsupportedMessageContent, parse(
        \\{"max_tokens":32,"messages":[{"role":"user","content":[{"type":"text","text":"yes"},{"type":"image"}]}]}
    ));
    try std.testing.expectError(error.UnsupportedThinking, parse(
        \\{"max_tokens":32,"messages":[],"thinking":{"type":"adaptive"}}
    ));
    try std.testing.expectError(error.UnmatchedToolCall, parse(
        \\{"max_tokens":32,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"missing","content":"no"}]}]}
    ));
    try std.testing.expectError(error.UnsupportedAgentTool, parse(
        \\{"max_tokens":32,"messages":[],"tools":[{"name":"x","type":"web_search_20250305"}]}
    ));
}

test "Qwen4 sampling defaults and neutral controls preserve greedy generation" {
    const a = std.testing.allocator;
    const Parse = struct {
        fn run(body: []const u8, comptime template: Template) !Sampling {
            var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{});
            defer parsed.deinit();
            return generationOptions(&parsed.value.object, template, false);
        }
    };
    for ([_][]const u8{
        "{}",
        \\{"temperature":0,"seed":42,"top_p":1,"top_k":0}
        ,
        \\{"do_sample":true,"temperature":0}
        ,
        \\{"top_k":1,"temperature":1,"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1}
        ,
        \\{"do_sample":false,"temperature":1,"top_k":20,"top_p":0.95}
        ,
    }) |body| try std.testing.expect(!(try Parse.run(body, .qwen4)).enabled());
    const thought = try parseGeneration(a,
        \\{"input":"hello","reasoning":{"effort":"xhigh"},"do_sample":true}
    , 4096, 4096, .qwen4, .responses);
    defer thought.deinit(a);
    try std.testing.expect(!thought.thinking_disabled);
    try std.testing.expectEqualDeep(Sampling{ .temperature = 1, .top_p = 0.95, .top_k = 20 }, thought.sampling);
    try std.testing.expect((try Parse.run("{\"top_p\":0.5}", .qwen4)).stochastic());
    try std.testing.expect((try Parse.run("{\"top_k\":2}", .qwen4)).stochastic());
    try std.testing.expectError(error.SamplingRequiresQwen4, Parse.run("{\"temperature\":0.5}", .qwen35));
    try std.testing.expectError(error.InvalidDoSample, Parse.run("{\"do_sample\":\"true\"}", .qwen4));
    try std.testing.expectError(error.InvalidTemperature, Parse.run("{\"temperature\":2.01}", .qwen4));
    try std.testing.expectError(error.InvalidTopK, Parse.run("{\"top_k\":1.5}", .qwen4));
    try std.testing.expectError(error.InvalidTopP, Parse.run("{\"top_p\":0}", .qwen4));
    try std.testing.expectError(error.InvalidPenalty, Parse.run("{\"presence_penalty\":-2.01}", .qwen4));
    try std.testing.expectError(error.InvalidPenalty, Parse.run("{\"frequency_penalty\":3}", .qwen4));
    try std.testing.expectError(error.InvalidRepetitionPenalty, Parse.run("{\"repetition_penalty\":0}", .qwen4));
    try std.testing.expectError(error.InvalidGenerationSeed, Parse.run("{\"seed\":1e40}", .qwen4));
    try std.testing.expectError(error.InvalidGenerationSeed, Parse.run("{\"seed\":0.25}", .qwen4));
    try std.testing.expectError(error.InvalidGenerationSeed, Parse.run("{\"seed\":18446744073709551616}", .qwen4));
    try std.testing.expectEqual(std.math.maxInt(u64), (try Parse.run("{\"seed\":18446744073709551615}", .qwen4)).seed.?);
    try std.testing.expectEqual(std.math.maxInt(u64), (try Parse.run("{\"seed\":\"18446744073709551615\"}", .qwen4)).seed.?);
    try std.testing.expectEqual(0, (try Parse.run("{\"seed\":\"0\"}", .qwen4)).seed.?);
    try std.testing.expectError(error.InvalidGenerationSeed, Parse.run("{\"seed\":\"18446744073709551616\"}", .qwen4));
    try std.testing.expectError(error.InvalidGenerationSeed, Parse.run("{\"seed\":\"1_2\"}", .qwen4));
    try std.testing.expectError(error.InvalidGenerationSeed, Parse.run("{\"seed\":\"\"}", .qwen4));
}

test "all three Qwen4 APIs pass sampling parameters through unchanged" {
    const a = std.testing.allocator;
    for ([_]Endpoint{ .chat, .responses, .messages }) |ep| {
        const prefix = if (ep == .responses)
            \\{"input":"hello",
        else
            \\{"messages":[{"role":"user","content":"hello"}],
        ;
        const controls =
            \\"temperature":0.6,"top_k":10,"top_p":0.88,"seed":0,"presence_penalty":2,"frequency_penalty":-2,"repetition_penalty":1.2}
        ;
        const body = try std.mem.concat(a, u8, &.{ prefix, controls });
        defer a.free(body);
        const params = try parseGeneration(a, body, 32, 4096, .qwen4, ep);
        defer params.deinit(a);
        try std.testing.expectEqualDeep(Sampling{ .temperature = 0.6, .top_k = 10, .top_p = 0.88, .seed = 0, .presence_penalty = 2, .frequency_penalty = -2, .repetition_penalty = 1.2 }, params.sampling);
    }
}

test "server thinking sampling can be enabled for mu without changing ordinary chat or explicit greedy" {
    const a = std.testing.allocator;
    const cases = [_]struct { body: []const u8, active: bool }{
        .{ .body =
        \\{"input":"hello","reasoning":{"effort":"xhigh"}}
        , .active = true },
        .{ .body =
        \\{"input":"hello","reasoning":{"effort":"high"},"temperature":0}
        , .active = false },
        .{ .body =
        \\{"input":"hello","reasoning":{"effort":"low"},"do_sample":false}
        , .active = false },
        .{ .body =
        \\{"input":"hello"}
        , .active = false },
    };
    for (cases) |case| {
        const params = try parseGenerationWithDefaults(a, case.body, 32, 4096, .qwen4, .responses, .{ .sample_thinking = true });
        defer params.deinit(a);
        try std.testing.expectEqual(case.active, params.sampling.enabled());
        if (case.active) try std.testing.expectEqualDeep(Sampling{ .temperature = 1, .top_k = 20, .top_p = 0.95 }, params.sampling);
    }
}

test "Qwen4 thinking transition inherits, overrides and disables without changing the prompt" {
    const a = std.testing.allocator;
    const defaults = GenerationDefaults{ .thinking_transition = "Act now." };
    const chat =
        \\{"messages":[{"role":"user","content":"hello"}]
    ;
    inline for (.{ Endpoint.chat, Endpoint.responses, Endpoint.messages }, .{ chat, "{\"input\":\"hello\"", chat }) |ep, body| {
        const off = try parseGeneration(a, body ++ "}", 64, 64, .qwen4, ep);
        defer off.deinit(a);
        try std.testing.expectEqualStrings("", off.thinking_transition);
        inline for (.{
            .{ "}", "Act now." },
            .{ ",\"thinking_transition\":null}", "Act now." },
            .{ ",\"thinking_transition\":\"\"}", "" },
            .{ ",\"thinking_transition\":\"  行动。\\n\"}", "行动。" },
        }) |example| {
            const p = try parseGenerationWithDefaults(a, body ++ example[0], 64, 64, .qwen4, ep, defaults);
            defer p.deinit(a);
            try std.testing.expectEqualStrings(example[1], p.thinking_transition);
            try std.testing.expectEqualStrings(off.prompt, p.prompt);
            try std.testing.expectEqual(off.thinking_disabled, p.thinking_disabled);
            try std.testing.expectEqual(off.max_thinking_tokens, p.max_thinking_tokens);
        }
        inline for (.{ "1", "true", "[]", "{}", "\" \"", "\"\\u0000\"", "\"\\u003c/think>\"", "\"<|im_start|>\"", "\"<tool_call>\"" }) |bad| {
            try std.testing.expectError(error.InvalidThinkingTransition, parseGeneration(a, body ++ ",\"thinking_transition\":" ++ bad ++ "}", 64, 64, .qwen4, ep));
        }
        try std.testing.expectError(error.ThinkingTransitionRequiresQwen4, parseGeneration(a, body ++ ",\"thinking_transition\":\"Act.\"}", 64, 64, .qwen35, ep));
    }
    try std.testing.expectEqual(512, (try thinkingTransition("🦅" ** 128)).len);
    try std.testing.expectError(error.InvalidThinkingTransition, thinkingTransition("🦅" ** 128 ++ "a"));
    try std.testing.expectError(error.InvalidThinkingTransition, thinkingTransition("\xff"));
}

test "Qwen4 thinking limit is a per-request override on all generation APIs" {
    const a = std.testing.allocator;
    const defaults = GenerationDefaults{ .max_thinking_tokens = 12288 };
    const chat =
        \\{"messages":[{"role":"user","content":"hello"}]
    ;
    inline for (.{ Endpoint.chat, Endpoint.responses, Endpoint.messages }, .{ chat, "{\"input\":\"hello\"", chat }) |ep, body| {
        const auto = try parseGeneration(a, body ++ "}", 4096, 16384, .qwen4, ep);
        defer auto.deinit(a);
        try std.testing.expectEqual(null, auto.max_thinking_tokens);
        const inherited = try parseGenerationWithDefaults(a, body ++ "}", 4096, 16384, .qwen4, ep, defaults);
        defer inherited.deinit(a);
        try std.testing.expectEqual(12288, inherited.max_thinking_tokens.?);
        try std.testing.expectEqualStrings(auto.prompt, inherited.prompt);
        const unspecified = try parseGenerationWithDefaults(a, body ++ ",\"max_thinking_tokens\":null}", 4096, 16384, .qwen4, ep, defaults);
        defer unspecified.deinit(a);
        try std.testing.expectEqual(inherited.max_thinking_tokens, unspecified.max_thinking_tokens);
        const overridden = try parseGenerationWithDefaults(a, body ++ ",\"max_thinking_tokens\":256}", 4096, 16384, .qwen4, ep, defaults);
        defer overridden.deinit(a);
        try std.testing.expectEqual(256, overridden.max_thinking_tokens.?);
        try std.testing.expectEqualStrings(auto.prompt, overridden.prompt);
        try std.testing.expect(overridden.thinking_disabled);
        try std.testing.expectEqual(auto.max_new_tokens, overridden.max_new_tokens);
        try std.testing.expectEqualDeep(auto.sampling, overridden.sampling);
        const raised = try parseGenerationWithDefaults(a, body ++ ",\"max_thinking_tokens\":16384}", 4096, 16384, .qwen4, ep, defaults);
        defer raised.deinit(a);
        try std.testing.expectEqual(16384, raised.max_thinking_tokens.?);
        inline for (.{ "0", "-1", "1.5", "true", "\"12K\"", "1048577", "4294967296" }) |bad| {
            try std.testing.expectError(error.InvalidThinkingLimit, parseGeneration(a, body ++ ",\"max_thinking_tokens\":" ++ bad ++ "}", 4096, 16384, .qwen4, ep));
        }
        try std.testing.expectError(error.ThinkingLimitRequiresQwen4, parseGeneration(a, body ++ ",\"max_thinking_tokens\":1}", 4096, 16384, .qwen35, ep));
    }
}

test "Qwen4 tool loop samples only the next reply on each API and leaves the prompt alone" {
    const a = std.testing.allocator;
    const chat =
        \\{"messages":[{"role":"user","content":"find it"},
        \\{"role":"assistant","tool_calls":[{"id":"c","function":{"name":"read","arguments":"{\"path\":\"x\"}"}}]},
        \\{"role":"tool","tool_call_id":"c","content":"ok"},
        \\{"role":"assistant","tool_calls":[{"id":"d","function":{"name":"read","arguments":{"path":"x"}}}]},
        \\{"role":"tool","tool_call_id":"d","content":"ok"}]
    ;
    const responses =
        \\{"input":[{"role":"user","content":"find it"},
        \\{"type":"function_call","call_id":"a","name":"read","arguments":"{\"path\":\"x\"}"},
        \\{"type":"function_call_output","call_id":"a","output":"ok"},
        \\{"type":"reasoning","summary":[{"type":"summary_text","text":"different thought"}]},
        \\{"type":"function_call","call_id":"b","name":"read","arguments":{"path":"x"}},
        \\{"type":"function_call_output","call_id":"b","output":"ok"}]
    ;
    const messages =
        \\{"messages":[{"role":"user","content":"find it"},
        \\{"role":"assistant","content":[{"type":"tool_use","id":"i","name":"read","input":{"path":"x"}}]},
        \\{"role":"user","content":[{"type":"tool_result","tool_use_id":"i","content":"ok"}]},
        \\{"role":"assistant","content":[{"type":"tool_use","id":"j","name":"read","input":{"path":"x"}}]},
        \\{"role":"user","content":[{"type":"tool_result","tool_use_id":"j","content":"ok"}]}]
    ;
    const defaults = GenerationDefaults{ .drop_reasoning_history = true, .tool_loop_threshold = 2 };
    inline for (.{ chat, responses, messages }, .{ Endpoint.chat, Endpoint.responses, Endpoint.messages }) |body, ep| {
        const off = try parseGeneration(a, body ++ "}", 32, 4096, .qwen4, ep);
        defer off.deinit(a);
        try std.testing.expect(!off.sampling.enabled() and off.tool_loop == null);
        const greedy = try parseGenerationWithDefaults(a, body ++ ",\"tool_loop_threshold\":0}", 32, 4096, .qwen4, ep, defaults);
        defer greedy.deinit(a);
        try std.testing.expect(!greedy.sampling.enabled() and greedy.tool_loop == null);
        const on = try parseGenerationWithDefaults(a, body ++ ",\"temperature\":0,\"do_sample\":false,\"repetition_guard\":false}", 32, 4096, .qwen4, ep, defaults);
        defer on.deinit(a);
        try std.testing.expectEqualStrings(greedy.prompt, on.prompt);
        try std.testing.expect(!on.repetition_guard);
        try std.testing.expectEqual(2, on.tool_loop.?.identical_turns);
        try std.testing.expectEqual(0, on.tool_loop.?.collapsed_turns);
        try std.testing.expectEqual(0, on.collapsed.len);
        try std.testing.expectEqualDeep(model_preset, on.samplerOptions(42));
        const seeded = try parseGeneration(a, body ++ ",\"tool_loop_threshold\":2,\"seed\":\"18446744073709551615\"}", 32, 4096, .qwen4, ep);
        defer seeded.deinit(a);
        try std.testing.expectEqualStrings(off.prompt, seeded.prompt);
        try std.testing.expectEqual(2, seeded.tool_loop.?.identical_turns);
        try std.testing.expectEqual(std.math.maxInt(u64), seeded.samplerOptions(42).seed.?);
        const higher = try parseGenerationWithDefaults(a, body ++ ",\"tool_loop_threshold\":3}", 32, 4096, .qwen4, ep, defaults);
        defer higher.deinit(a);
        try std.testing.expect(!higher.sampling.enabled() and higher.tool_loop == null);
    }
    const counted = try parseGenerationWithDefaults(a, responses ++ "}", 32, 4096, .qwen4, .response_tokens, defaults);
    defer counted.deinit(a);
    try std.testing.expect(counted.tool_loop == null);
    inline for (.{ "1", "-1", "2.5", "\"3\"", "true", "4294967296" }) |bad| {
        try std.testing.expectError(error.InvalidToolLoopThreshold, parseGeneration(a, chat ++ ",\"tool_loop_threshold\":" ++ bad ++ "}", 32, 4096, .qwen4, .chat));
    }
    try std.testing.expectError(error.ToolLoopRequiresQwen4, parseGeneration(a, chat ++ ",\"tool_loop_threshold\":2}", 32, 4096, .qwen35, .chat));
}

test "Qwen4 tool loop compares only complete consecutive turns with matching actions and evidence" {
    const a = std.testing.allocator;
    const first =
        \\{"role":"assistant","tool_calls":[{"id":"p","function":{"name":"read","arguments":{"path":"x","offsets":[1,2]}}},{"id":"q","function":{"name":"check","arguments":{}}}]},
        \\{"role":"tool","tool_call_id":"p","content":"abc"},
        \\{"role":"tool","tool_call_id":"q","content":"ok"}
    ;
    const next =
        \\{"role":"assistant","content":"check again","tool_calls":[{"id":"r","function":{"name":"read","arguments":{"offsets":[1,2],"path":"x"}}},{"id":"s","function":{"name":"check","arguments":{}}}]},
        \\{"role":"tool","tool_call_id":"s","content":"ok"},
        \\{"role":"tool","tool_call_id":"r","content":"abc"}
    ;
    const reversed =
        \\{"role":"assistant","tool_calls":[{"id":"s","function":{"name":"check","arguments":{}}},{"id":"r","function":{"name":"read","arguments":{"offsets":[1,2],"path":"x"}}}]},
        \\{"role":"tool","tool_call_id":"s","content":"ok"},
        \\{"role":"tool","tool_call_id":"r","content":"abc"}
    ;
    const prefix = "{\"tool_loop_threshold\":2,\"messages\":[{\"role\":\"user\",\"content\":\"check\"}," ++ first ++ ",";
    const cases = [_]struct { suffix: []const u8, n: u32 }{
        .{ .suffix = next ++ "," ++ first, .n = 3 },
        .{ .suffix = reversed, .n = 0 },
        .{ .suffix = "{\"role\":\"user\",\"content\":\"retry\"}," ++ next, .n = 0 },
        .{ .suffix = next ++ ",{\"role\":\"user\",\"content\":\"new\"}", .n = 0 },
        .{ .suffix = next ++ ",{\"role\":\"assistant\",\"content\":\"done\"}", .n = 0 },
        .{ .suffix = next ++ ",{\"role\":\"tool\",\"content\":\"extra\"}", .n = 0 },
    };
    for (cases) |case| {
        const body = try std.mem.concat(a, u8, &.{ prefix, case.suffix, "]}" });
        defer a.free(body);
        const p = try parseQwen4ChatParams(a, body, 32, 4096);
        defer p.deinit(a);
        try std.testing.expectEqual(case.n, if (p.tool_loop) |loop| loop.identical_turns else 0);
        // The matching three-turn run has differing visible commentary.
        try std.testing.expectEqual(0, p.collapsed.len);
    }
    for ([_][2][]const u8{
        .{ "abc", "abc " },
        .{ "read", "write" },
        .{ "[1,2]", "[2,1]" },
        .{ "[1,2]", "[1,\"2\"]" },
        .{ "\"tool_call_id\":\"r\"", "\"tool_call_id\":\"s\"" },
    }) |edit| {
        const changed = try std.mem.replaceOwned(u8, a, next, edit[0], edit[1]);
        defer a.free(changed);
        const body = try std.mem.concat(a, u8, &.{ prefix, changed, "]}" });
        defer a.free(body);
        const p = try parseQwen4ChatParams(a, body, 32, 4096);
        defer p.deinit(a);
        try std.testing.expect(p.tool_loop == null);
    }
}

test "Qwen4 tool loop reports the full suffix even deep in a run" {
    const a = std.testing.allocator;
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try body.appendSlice(a, "{\"input\":[{\"role\":\"user\",\"content\":\"check\"}");
    for (0..74) |i| {
        try body.print(a,
            \\,{{"type":"function_call","name":"check","call_id":"c{d}","arguments":{{}}}},
            \\{{"type":"function_call_output","call_id":"c{d}","output":"ready"}}
        , .{ i, i });
    }
    try body.appendSlice(a, "]}");
    for ([_]u32{ 0, 2, 74, 75 }, [_]u32{ 0, 74, 74, 0 }) |threshold, want| {
        const p = try parseGenerationWithDefaults(a, body.items, 32, 4096, .qwen4, .responses, .{ .tool_loop_threshold = threshold });
        defer p.deinit(a);
        try std.testing.expectEqual(want, if (p.tool_loop) |loop| loop.identical_turns else 0);
        const removed = want -| 2;
        try std.testing.expectEqual(removed, if (p.tool_loop) |loop| loop.collapsed_turns else 0);
        try std.testing.expectEqual(74 - removed, std.mem.count(u8, p.prompt, "<function=check>"));
        try std.testing.expectEqual(removed, std.mem.count(u8, p.collapsed, "<function=check>"));
        try std.testing.expectEqual(removed, std.mem.count(u8, p.collapsed, "ready"));
        try std.testing.expectEqual(want != 0, p.sampling.stochastic());
    }
}

test "Qwen4 tool loop keeps complete parallel turns and counts the original input" {
    const a = std.testing.allocator;
    const defaults: GenerationDefaults = .{ .tool_loop_threshold = 3, .drop_reasoning_history = true };
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"input\":[{\"role\":\"user\",\"content\":\"check\"}");
    var keep: usize = 0;
    for (0..5) |i| {
        // Call IDs change each turn. The two results arrive in reverse order.
        try buf.print(a,
            \\,{{"type":"function_call","name":"read","call_id":"a{0d}","arguments":{{"path":"x"}}}},
            \\{{"type":"function_call","name":"check","call_id":"b{0d}","arguments":{{}}}},
            \\{{"type":"function_call_output","call_id":"b{0d}","output":"β"}},
            \\{{"type":"function_call_output","call_id":"a{0d}","output":"🔎"}}
        , .{i});
        if (i == 1) keep = buf.items.len;
    }
    const two = try std.mem.concat(a, u8, &.{ buf.items[0..keep], "]}" });
    defer a.free(two);
    try buf.appendSlice(a, "]}");
    const input = buf.items;
    const short = try parseGeneration(a, two, 64, 4096, .qwen4, .responses);
    defer short.deinit(a);
    const guarded = try parseGenerationWithDefaults(a, input, 64, 4096, .qwen4, .responses, defaults);
    defer guarded.deinit(a);
    const count = try parseGenerationWithDefaults(a, input, 64, 4096, .qwen4, .response_tokens, defaults);
    defer count.deinit(a);
    const off = try parseGeneration(a, input, 64, 4096, .qwen4, .responses);
    defer off.deinit(a);
    try std.testing.expectEqual(5, guarded.tool_loop.?.identical_turns);
    try std.testing.expectEqual(3, guarded.tool_loop.?.collapsed_turns);
    try std.testing.expectEqualStrings(short.prompt, guarded.prompt);
    try std.testing.expectEqualStrings(off.prompt, count.prompt);
    try std.testing.expect(count.tool_loop == null and count.collapsed.len == 0);
    try std.testing.expectEqual(count.prompt.len, guarded.prompt.len + guarded.collapsed.len);
    const results = "<|im_start|>tool\n🔎\n<|im_end|>\n<|im_start|>tool\nβ\n<|im_end|>\n";
    try std.testing.expectEqual(2, std.mem.count(u8, guarded.prompt, results));
    try std.testing.expectEqual(3, std.mem.count(u8, guarded.collapsed, results));

    // A different result splits the run. Even a malformed result in a
    // would-be omitted turn has to pass the ordinary history validation.
    inline for (.{ "a1", "a2", "a4" }, .{ 3, 0, 0 }) |id, expected| {
        const key = "\"call_id\":\"" ++ id ++ "\",\"output\":";
        const changed = try std.mem.replaceOwned(u8, a, input, key ++ "\"🔎\"", key ++ "\"diff\"");
        defer a.free(changed);
        const p = try parseGenerationWithDefaults(a, changed, 64, 4096, .qwen4, .responses, defaults);
        defer p.deinit(a);
        try std.testing.expectEqual(expected, if (p.tool_loop) |loop| loop.identical_turns else 0);
        try std.testing.expectEqual(1, std.mem.count(u8, p.prompt, "diff"));
        try std.testing.expectEqual(@as(u32, expected) -| 2, std.mem.count(u8, p.collapsed, results));
    }
    const bad = try std.mem.replaceOwned(u8, a, input, "\"a4\",\"output\"", "\"unmatched\",\"output\"");
    defer a.free(bad);
    try std.testing.expectError(error.UnmatchedToolCall, parseGenerationWithDefaults(a, bad, 64, 4096, .qwen4, .responses, defaults));
    const dir = std.c.getenv("PEREGRINE_QWEN4_DIR") orelse return;
    var tok = try Tokenizer.load(a, std.testing.io, std.mem.span(dir));
    defer tok.deinit();
    const full_ids = try tok.encode(a, count.prompt);
    defer a.free(full_ids);
    const kept_ids = try tok.encode(a, guarded.prompt);
    defer a.free(kept_ids);
    try std.testing.expectEqual(full_ids.len, kept_ids.len + try guarded.collapsedTokens(a, &tok));
}

test "Qwen4 prior reasoning can be omitted without changing current thinking, tools or token counts" {
    const a = std.testing.allocator;
    const input =
        \\{"instructions":"Be helpful.","reasoning":{"effort":"xhigh"},"input":[
        \\{"role":"user","content":"find it"},
        \\{"type":"reasoning","summary":[{"type":"summary_text","text":"prior thought"}],"content":[{"type":"reasoning_text","text":"prior thought"}]},
        \\{"type":"function_call","call_id":"a","name":"read","arguments":"{\"path\":\"code.zig\"}"},
        \\{"type":"function_call_output","call_id":"a","output":"line 123"},
        \\{"type":"reasoning","summary":[{"type":"summary_text","text":"prior summary"}]},
        \\{"role":"assistant","content":"found it"},
        \\{"type":"function_call","call_id":"b","name":"read","arguments":"{\"path\":\"next.zig\"}"},
        \\{"type":"function_call_output","call_id":"b","output":"line 234"}]
    ;
    const without =
        \\{"instructions":"Be helpful.","reasoning":{"effort":"xhigh"},"input":[
        \\{"role":"user","content":"find it"},
        \\{"type":"function_call","call_id":"a","name":"read","arguments":"{\"path\":\"code.zig\"}"},
        \\{"type":"function_call_output","call_id":"a","output":"line 123"},
        \\{"role":"assistant","content":"found it"},
        \\{"type":"function_call","call_id":"b","name":"read","arguments":"{\"path\":\"next.zig\"}"},
        \\{"type":"function_call_output","call_id":"b","output":"line 234"}]}
    ;
    const normal = try parseGeneration(a, input ++ "}", 32, 4096, .qwen4, .responses);
    defer normal.deinit(a);
    const stripped = try parseGeneration(a, without, 32, 4096, .qwen4, .responses);
    defer stripped.deinit(a);
    try std.testing.expectEqual(1, std.mem.count(u8, normal.prompt, "prior thought"));
    try std.testing.expect(std.mem.indexOf(u8, normal.prompt, "prior summary") != null);
    for ([_]Endpoint{ .responses, .response_tokens }) |ep| {
        const server = try parseGenerationWithDefaults(a, input ++ "}", 32, 4096, .qwen4, ep, .{ .sample_thinking = true, .drop_reasoning_history = true });
        defer server.deinit(a);
        try std.testing.expectEqualStrings(stripped.prompt, server.prompt);
        try std.testing.expect(!server.thinking_disabled and server.sampling.stochastic());
        const on = try parseGeneration(a, input ++ ",\"drop_reasoning_history\":true}", 32, 4096, .qwen4, ep);
        defer on.deinit(a);
        try std.testing.expectEqualStrings(stripped.prompt, on.prompt);
        try std.testing.expect(!on.thinking_disabled and !on.sampling.enabled());
        const off = try parseGenerationWithDefaults(a, input ++ ",\"drop_reasoning_history\":false}", 32, 4096, .qwen4, ep, .{ .drop_reasoning_history = true });
        defer off.deinit(a);
        try std.testing.expectEqualStrings(normal.prompt, off.prompt);
    }
}

test "prior reasoning removal keeps user and assistant text and creates no phantom turn" {
    const a = std.testing.allocator;
    const input =
        \\{"input":[{"role":"user","content":"first"},{"type":"reasoning","summary":[{"type":"summary_text","text":"secret"}]},
        \\{"role":"user","content":"next"}],"drop_reasoning_history":true}
    ;
    const no_history =
        \\{"input":[{"role":"user","content":"first"},{"role":"user","content":"next"}]}
    ;
    const r = try parseGeneration(a, input, 32, 4096, .qwen4, .responses);
    defer r.deinit(a);
    const plain = try parseGeneration(a, no_history, 32, 4096, .qwen4, .responses);
    defer plain.deinit(a);
    try std.testing.expectEqualStrings(plain.prompt, r.prompt);
    const chat =
        \\{"messages":[{"role":"user","content":"literal <think>text</think>"},
        \\{"role":"assistant","reasoning":"old private","content":"real answer"},
        \\{"role":"user","content":"continue"},
        \\{"role":"assistant","reasoning_content":"more private","content":"next answer"}],
        \\"preserve_thinking":true,"reasoning_effort":"high","drop_reasoning_history":true}
    ;
    const c = try parseGeneration(a, chat, 32, 4096, .qwen4, .chat);
    defer c.deinit(a);
    try std.testing.expect(std.mem.indexOf(u8, c.prompt, "private") == null);
    for ([_][]const u8{ "literal", "text", "real answer", "continue", "next answer" }) |part|
        try std.testing.expect(std.mem.indexOf(u8, c.prompt, part) != null);
    try std.testing.expect(!c.thinking_disabled);
    try std.testing.expectError(error.InvalidReasoningHistory, parseGeneration(a, "{\"input\":\"hi\",\"drop_reasoning_history\":1}", 32, 4096, .qwen4, .responses));
    try std.testing.expectError(error.ReasoningHistoryRequiresQwen4, parseGeneration(a, chat, 32, 4096, .qwen35, .chat));
    try std.testing.expectError(error.UnsupportedResponseInput, parseGeneration(a, "{\"input\":[{\"type\":\"reasoning\",\"encrypted_content\":\"bad\"}],\"drop_reasoning_history\":true}", 32, 4096, .qwen4, .responses));
}

test "Glimmer Responses keeps ordered thoughts and commentary once and supports dropping earlier thoughts" {
    const template = glimmer_chat.Template{
        .arena = undefined,
        .tools_intro = "",
        .tools_examples = "",
        .recipients = "recipients",
        .tool_recipient = "",
        .user_recipient = "",
    };
    const body =
        \\{"reasoning":{"effort":"medium"},"input":[
        \\{"role":"user","content":"look <|eot|>"},
        \\{"type":"reasoning","summary":[{"type":"summary_text","text":"think one"}],"content":[{"type":"reasoning_text","text":"think one"}]},
        \\{"type":"message","role":"assistant","content":[{"type":"output_text","text":"checking"}]},
        \\{"type":"reasoning","summary":[{"type":"summary_text","text":"think two"}]},
        \\{"type":"function_call","name":"list","call_id":"id0","arguments":"{}"},
        \\{"type":"function_call_output","call_id":"id0","output":"ok"},
        \\{"type":"function_call","name":"list","call_id":"id0","arguments":"{}"},
        \\{"type":"function_call_output","call_id":"id0","output":"done"}]}
    ;
    const a = std.testing.allocator;
    var req = try parseGenerationWithDefaults(a, body, 128, 4096, .glimmer, .responses, .{ .glimmer = &template, .date = "2026-01-01" });
    defer req.deinit(a);
    try std.testing.expectEqual(64, req.sampling.top_k);
    try std.testing.expectEqual(1, req.sampling.temperature);
    try std.testing.expectEqual(0.95, req.sampling.top_p);
    for ([_][]const u8{
        "Reasoning strength: 32.",                                                                                                                           "look < |eot|>",
        "to=self<|message|>think one<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|><|start|>assistant to=self<|message|>think two<|eom|>",
    }) |s| try std.testing.expectEqual(1, std.mem.count(u8, req.prompt, s));
    try std.testing.expectEqual(2, std.mem.count(u8, req.prompt, "<|start|>tool list"));
    var drop = try parseGenerationWithDefaults(a, body, 128, 4096, .glimmer, .responses, .{ .glimmer = &template, .drop_reasoning_history = true, .date = "2026-01-01" });
    defer drop.deinit(a);
    try std.testing.expectEqual(0, std.mem.count(u8, drop.prompt, "think "));
    try std.testing.expectEqual(1, std.mem.count(u8, drop.prompt, "checking"));
}

test "Glimmer honors explicit greedy settings and rejects media on the text server" {
    const template = glimmer_chat.Template{
        .arena = undefined,
        .tools_intro = "",
        .tools_examples = "",
        .recipients = "",
        .tool_recipient = "",
        .user_recipient = "",
    };
    const defaults = GenerationDefaults{ .glimmer = &template, .date = "2026-01-01" };
    const a = std.testing.allocator;
    const text =
        \\{"messages":[{"role":"user","content":"hello"}],"temperature":0,"max_tokens":12,"enable_thinking":false}
    ;
    var req = try parseGenerationWithDefaults(a, text, 128, 4096, .glimmer, .chat, defaults);
    defer req.deinit(a);
    try std.testing.expect(!req.sampling.enabled());
    try std.testing.expectEqual(12, req.max_new_tokens);
    try std.testing.expect(std.mem.endsWith(u8, req.prompt, "<|start|>assistant to=user<|message|>"));
    const direct =
        \\{"messages":[{"role":"user","content":"hello"}],"thinking":{"type":"disabled"}}
    ;
    for ([_]Endpoint{ .messages, .message_tokens }) |ep| {
        var msg = try parseGenerationWithDefaults(a, direct, 128, 4096, .glimmer, ep, defaults);
        defer msg.deinit(a);
        try std.testing.expect(msg.thinking_disabled);
        try std.testing.expectEqualStrings(req.prompt, msg.prompt);
    }
    const media =
        \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]}
    ;
    try std.testing.expectError(error.UnsupportedMessageContent, parseGenerationWithDefaults(a, media, 128, 4096, .glimmer, .chat, defaults));
}

test "Glimmer keeps progress and private reasoning between two parallel calls" {
    const template = glimmer_chat.Template{
        .arena = undefined,
        .tools_intro = "",
        .tools_examples = "",
        .recipients = "",
        .tool_recipient = "",
        .user_recipient = "",
    };
    const body =
        \\{"input":[
        \\{"role":"user","content":"Look at both paths."},
        \\{"type":"function_call","call_id":"1","name":"read","arguments":{"path":"file-one"}},
        \\{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Now the second."}]},
        \\{"type":"reasoning","summary":[{"type":"summary_text","text":"Confirm it."}]},
        \\{"type":"function_call","call_id":"2","name":"read","arguments":{"path":"file-two"}},
        \\{"type":"function_call_output","call_id":"2","output":"second-result"},
        \\{"type":"function_call_output","call_id":"1","output":"first-result"}]}
    ;
    const gpa = std.testing.allocator;
    var result = try parseGenerationWithDefaults(gpa, body, 64, 4096, .glimmer, .responses, .{ .glimmer = &template, .date = "2026-12-22" });
    defer result.deinit(gpa);
    var from: usize = 0;
    for ([_][]const u8{
        "file-one", "to=commentary<|message|>Now the second.<|eom|>", "to=self<|message|>Confirm it.<|eom|>",
        "file-two", "first-result",                                   "second-result",
    }) |marker| {
        const i = std.mem.indexOfPos(u8, result.prompt, from, marker) orelse return error.MissingSegment;
        from = i + marker.len;
    }
}

test "Glimmer image parts use the same inline expansion for generation and counting on all APIs" {
    const a = std.testing.allocator;
    const template = glimmer_chat.Template{ .arena = undefined, .tools_intro = "", .tools_examples = "", .recipients = "", .tool_recipient = "", .user_recipient = "" };
    const probe = struct {
        fn grid(_: []const u8, _: image.Kind, budget: u32) !image.Grid {
            return .{ .width = 56, .height = 28, .cols = @min(2, budget), .rows = 1 };
        }
    }.grid;
    const defaults = GenerationDefaults{ .glimmer = &template, .date = "2026-01-01", .image_probe = probe };
    // PNG signature only. The injected metadata reader avoids a codec dependency.
    const chat =
        \\{"messages":[{"role":"user","content":[{"type":"text","text":"before"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},{"type":"text","text":"after"}]}]}
    ;
    const responses =
        \\{"input":[{"role":"user","content":[{"type":"input_text","text":"before"},{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo="},{"type":"input_text","text":"after"}]}]}
    ;
    const messages =
        \\{"messages":[{"role":"user","content":[{"type":"text","text":"before"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}},{"type":"text","text":"after"}]}]}
    ;
    var expected = try parseGenerationWithDefaults(a, chat, 64, 4096, .glimmer, .chat, defaults);
    defer expected.deinit(a);
    try std.testing.expect(std.mem.indexOf(u8, expected.prompt, "before<|image_start|><|patch|><|patch|><|image_end|>after") != null);
    try std.testing.expectEqual(1, expected.images.len);
    for ([_]Endpoint{ .responses, .response_tokens, .messages, .message_tokens }) |ep| {
        const p = try parseGenerationWithDefaults(a, if (ep.anthropic()) messages else responses, 64, 4096, .glimmer, ep, defaults);
        defer p.deinit(a);
        try std.testing.expectEqualStrings(expected.prompt, p.prompt);
        try std.testing.expectEqual(1, p.images.len);
        try std.testing.expectEqualDeep(expected.images[0], p.images[0]);
    }
    for ([_]Endpoint{ .chat, .responses, .response_tokens, .messages, .message_tokens }) |ep| {
        const full = if (ep == .chat) chat else if (ep.anthropic()) messages else responses;
        const body = try std.fmt.allocPrint(a, "{{\"max_image_tokens\":1,{s}", .{full[1..]});
        defer a.free(body);
        const small = try parseGenerationWithDefaults(a, body, 64, 4096, .glimmer, ep, defaults);
        defer small.deinit(a);
        try std.testing.expectEqual(1, small.images[0].key.grid.tokens());
        try std.testing.expectEqualDeep(expected.images[0].key.digest, small.images[0].key.digest);
        try std.testing.expect(std.mem.indexOf(u8, small.prompt, "before<|image_start|><|patch|><|image_end|>after") != null);
        var registry = image.Registry{};
        var full_ids = [_]u32{ image.start_id, image.patch_id, image.patch_id, image.end_id };
        var small_ids = [_]u32{ image.start_id, image.patch_id, image.end_id };
        var starts: [1]usize = undefined;
        try registry.bind(&full_ids, expected.images, &starts);
        try registry.bind(&small_ids, small.images, &starts);
        try std.testing.expect(full_ids[0] != small_ids[0]);
    }
    for ([_][]const u8{ "-1", "0", "4097", "true", "12.0", "\"64\"" }) |value| {
        const invalid = try std.fmt.allocPrint(a, "{{\"max_image_tokens\":{s},{s}", .{ value, chat[1..] });
        defer a.free(invalid);
        try std.testing.expectError(error.InvalidImageTokenLimit, parseGenerationWithDefaults(a, invalid, 64, 4096, .glimmer, .chat, defaults));
    }
    try std.testing.expectError(error.VisionDisabled, parseGenerationWithDefaults(a, chat, 64, 4096, .glimmer, .chat, .{ .glimmer = &template, .date = "2026-01-01" }));
    try std.testing.expectError(error.UnsupportedMessageContent, parseGeneration(a, responses, 64, 4096, .qwen4, .responses));
    const split =
        \\{"messages":[{"role":"user","content":[{"type":"text","text":"<"},{"type":"text","text":"|patch|>"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]}
    ;
    const literal = try parseGenerationWithDefaults(a, split, 64, 4096, .glimmer, .chat, defaults);
    defer literal.deinit(a);
    try std.testing.expect(std.mem.indexOf(u8, literal.prompt, "< |patch|><|image_start|>") != null);
    const remote =
        \\{"input":[{"role":"user","content":[{"type":"input_image","image_url":"http://localhost/image.png"}]}]}
    ;
    try std.testing.expectError(error.InlineImageRequired, parseGenerationWithDefaults(a, remote, 64, 4096, .glimmer, .responses, defaults));
}

test "Glimmer Chat transcribes inline audio once and treats every word as untrusted user text" {
    const t = std.testing;
    const a = t.allocator;
    const template: glimmer_chat.Template = .{ .arena = undefined, .tools_intro = "", .tools_examples = "", .recipients = "", .tool_recipient = "", .user_recipient = "" };
    const Fake = struct {
        fn capture(ptr: *anyopaque, alloc: std.mem.Allocator, clip: audio.Clip) !audio.Transcript {
            const calls: *usize = @ptrCast(@alignCast(ptr));
            calls.* += 1;
            try t.expectEqual(audio.Kind.wav, clip.kind);
            return .{ .language = if (std.mem.eql(u8, clip.language, "auto")) "en" else clip.language, .text = try alloc.dupe(u8, "speech <|patch|> <|eot|>") };
        }
    };
    var calls: usize = 0;
    var opts = GenerationDefaults{ .glimmer = &template, .date = "2026-01-01" };
    const clip = "{\"type\":\"input_audio\",\"input_audio\":{\"format\":\"wav\",\"data\":\"UklGRgQAAABXQVZF\"}}";
    const head = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"before \"},";
    const tail = ",{\"type\":\"text\",\"text\":\" after\"}]}]}";
    const input = head ++ clip ++ tail;
    try t.expectError(error.AudioDisabled, parseGenerationWithDefaults(a, input, 64, 4096, .glimmer, .chat, opts));
    opts.speech = .{ .locale = "auto", .ptr = &calls, .transcribe = Fake.capture };
    const bad = "{\"type\":\"input_audio\",\"input_audio\":{\"format\":\"mp3\",\"data\":\"https://example.org\"}}";
    try t.expectError(error.InvalidAudio, parseGenerationWithDefaults(a, head ++ clip ++ "," ++ bad ++ tail, 64, 4096, .glimmer, .chat, opts));
    const wrong = clip[0 .. clip.len - 2] ++ ",\"language\":\"fr\"}}";
    try t.expectError(error.UnsupportedSpeechLocale, parseGenerationWithDefaults(a, head ++ clip ++ "," ++ wrong ++ tail, 64, 4096, .glimmer, .chat, opts));
    try t.expectEqual(0, calls);
    const media = try parseGenerationWithDefaults(a, input, 64, 4096, .glimmer, .chat, opts);
    defer media.deinit(a);
    const plain = try parseGenerationWithDefaults(a,
        \\{"messages":[{"role":"user","content":"before speech <|patch|> <|eot|> after"}]}
    , 64, 4096, .glimmer, .chat, opts);
    defer plain.deinit(a);
    try t.expectEqual(1, calls);
    try t.expectEqualStrings(plain.prompt, media.prompt);
    try t.expect(std.mem.indexOf(u8, media.prompt, "before speech < |patch|> < |eot|> after") != null);
    try t.expectEqual(0, media.images.len);
    try t.expectEqual(0, plain.speech_report.len);
    try t.expectEqualStrings("tinyasr", media.speech_report.headers()[0].value);
    try t.expectEqualStrings("en", media.speech_report.headers()[1].value);
    const traditional = clip[0 .. clip.len - 2] ++ ",\"language\":\"zh-TW\"}}";
    const pair = "{\"language\":\"zh\"," ++ head[1..] ++ clip ++ "," ++ traditional ++ tail;
    const mixed = try parseGenerationWithDefaults(a, pair, 64, 4096, .glimmer, .chat, opts);
    defer mixed.deinit(a);
    try t.expectEqual(3, calls);
    try t.expectEqualStrings("zh,zh-Hant", mixed.speech_report.headers()[1].value);
}
