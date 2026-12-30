//! Peregrine server error mapping for OpenAI-compatible clients.

const std = @import("std");
const http = std.http;

const api_error = @import("../api/error.zig");
const Endpoint = @import("../api/agent_input.zig").Endpoint;

pub fn logConnectionError(err: anyerror) void {
    const log = std.log.scoped(.peregrine_serve);
    switch (err) {
        error.ConnectionResetByPeer, error.SocketUnconnected, error.Timeout => log.info("connection closed ({s})", .{@errorName(err)}),
        error.RequestReadTimeout => log.warn("connection timed out reading a request", .{}),
        error.ResponseWriteTimeout => log.warn("connection timed out writing a response", .{}),
        else => log.warn("connection error: {s}", .{@errorName(err)}),
    }
}

pub const TokenCaps = struct {
    default_new: u32,
    max_new_cap: u32,
    max_total: usize,
};

const Response = struct {
    status: http.Status,
    code: []const u8,
    message: []const u8,
};

fn messageError(gpa: std.mem.Allocator, request: *http.Server.Request, status: http.Status, message: []const u8) !void {
    const kind = switch (status) {
        .payload_too_large => "request_too_large",
        .not_found => "not_found_error",
        .internal_server_error, .not_implemented => "api_error",
        else => "invalid_request_error",
    };
    const body = try std.json.Stringify.valueAlloc(gpa, .{
        .type = "error",
        .@"error" = .{ .type = kind, .message = message },
    }, .{});
    defer gpa.free(body);
    try request.respond(body, .{
        .status = status,
        .keep_alive = status != .payload_too_large,
        .extra_headers = &api_error.json_ct,
    });
}

pub fn respondRequestError(
    gpa: std.mem.Allocator,
    request: *http.Server.Request,
    caps: TokenCaps,
    endpoint: Endpoint,
    err: anyerror,
) !void {
    var msg: [256]u8 = undefined;
    const response = requestErrorResponse(caps, err, &msg);
    if (endpoint == .chat) return api_error.respondJson(gpa, request, response.status, response.code, response.message);
    const limit = if (endpoint.anthropic()) "max_tokens" else "max_output_tokens";
    const message = switch (err) {
        error.MaxNewTokensTooLarge => try std.fmt.bufPrint(&msg, "Lower {s} to {d} or less, or restart with a larger --max-new-tokens.", .{ limit, caps.max_new_cap }),
        error.InvalidMaxTokens => try std.fmt.bufPrint(&msg, "Supply a positive integer for {s}.", .{limit}),
        else => if (endpoint.anthropic()) switch (err) {
            error.SyntaxError, error.UnexpectedEndOfInput, error.InvalidRequestJson, error.MalformedChatRequest => "Supply a valid Messages request with text or tool blocks.",
            error.UnsupportedMessageRole => "Use user and assistant roles. Supply system instructions in the top-level system field.",
            error.UnsupportedMessageContent => "Use text, tool_use and tool_result blocks. Only vision-enabled Glimmer accepts image blocks.",
            else => response.message,
        } else switch (err) {
            error.SyntaxError, error.UnexpectedEndOfInput, error.InvalidRequestJson, error.MalformedChatRequest, error.MissingPrompt => "Supply input as a string or a nonempty array of Responses items.",
            error.UnsupportedMessageContent => "Use input_text for input and output_text for assistant replies. Only vision-enabled Glimmer accepts input_image.",
            else => response.message,
        },
    };
    if (endpoint.anthropic()) return messageError(gpa, request, response.status, message);
    try api_error.respondJson(gpa, request, response.status, response.code, message);
}

pub fn respondGenError(
    gpa: std.mem.Allocator,
    request: *http.Server.Request,
    caps: TokenCaps,
    endpoint: Endpoint,
    err: anyerror,
) !void {
    var msg: [256]u8 = undefined;
    const response = generationErrorResponse(caps, err, &msg);
    if (endpoint.anthropic()) return messageError(gpa, request, response.status, response.message);
    try api_error.respondJson(gpa, request, response.status, response.code, response.message);
}

pub fn respondRequestBodyTooLarge(gpa: std.mem.Allocator, request: *http.Server.Request, endpoint: Endpoint) !void {
    if (endpoint.anthropic()) return messageError(gpa, request, .payload_too_large, "Request body exceeds the server request-body limit.");
    try api_error.respondJsonAndClose(gpa, request, .payload_too_large, "request_body_too_large", "request body exceeds the server request-body limit");
}

pub fn respondNotFound(gpa: std.mem.Allocator, request: *http.Server.Request) !void {
    try api_error.respondJson(gpa, request, .not_found, "not_found", "endpoint not found; see /health capabilities");
}

pub fn respondMethodNotAllowed(gpa: std.mem.Allocator, request: *http.Server.Request) !void {
    const path = std.mem.sliceTo(request.head.target, '?');
    if (Endpoint.fromPath(path)) |ep| {
        if (ep.anthropic()) return messageError(gpa, request, .method_not_allowed, "Use POST for Messages and token counts.");
    }
    try api_error.respondJson(gpa, request, .method_not_allowed, "method_not_allowed", "unsupported method for this endpoint; see /health capabilities");
}

pub fn respondModelNotFound(gpa: std.mem.Allocator, request: *http.Server.Request) !void {
    try api_error.respondJson(gpa, request, .not_found, "model_not_found", "requested model is not served by this Peregrine instance");
}

pub fn respondUnsupportedOpenAIEndpoint(gpa: std.mem.Allocator, request: *http.Server.Request) !void {
    if (std.mem.startsWith(u8, request.head.target, "/v1/responses/")) {
        return api_error.respondJson(gpa, request, .not_implemented, "unsupported_response_storage", "Responses are stateless. Replay earlier output items in input with POST /v1/responses.");
    }
    try api_error.respondJson(gpa, request, .not_implemented, "unsupported_endpoint", "Peregrine does not implement this endpoint. Use /v1/chat/completions for chat.");
}

pub fn isKnownUnsupportedOpenAIPath(path: []const u8) bool {
    if (Endpoint.fromPath(path) != null) return false;
    if (isChatCompletionStoragePath(path)) return true;

    const prefixes = [_][]const u8{
        "/v1/assistants",
        "/v1/audio",
        "/v1/batches",
        "/v1/chatkit",
        "/v1/containers",
        "/v1/conversations",
        "/v1/embeddings",
        "/v1/evals",
        "/v1/files",
        "/v1/images",
        "/v1/moderations",
        "/v1/organization",
        "/v1/projects",
        "/v1/realtime",
        "/v1/responses",
        "/v1/skills",
        "/v1/threads",
        "/v1/uploads",
        "/v1/vector_stores",
        "/v1/videos",
    };
    for (prefixes) |prefix| {
        if (std.mem.eql(u8, path, prefix)) return true;
        if (path.len > prefix.len and
            path[prefix.len] == '/' and
            std.mem.startsWith(u8, path, prefix))
        {
            return true;
        }
    }
    return false;
}

fn isChatCompletionStoragePath(path: []const u8) bool {
    const prefix = "/v1/chat/completions/";
    if (!std.mem.startsWith(u8, path, prefix)) return false;
    const suffix = path[prefix.len..];
    if (suffix.len == 0) return false;

    if (std.mem.endsWith(u8, suffix, "/messages")) {
        const id = suffix[0 .. suffix.len - "/messages".len];
        return id.len != 0 and std.mem.indexOfScalar(u8, id, '/') == null;
    }

    return std.mem.indexOfScalar(u8, suffix, '/') == null;
}

fn invalidSampling(message: []const u8) Response {
    return .{ .status = .bad_request, .code = "invalid_sampling_parameter", .message = message };
}

fn requestErrorResponse(caps: TokenCaps, err: anyerror, msg: []u8) Response {
    return switch (err) {
        error.GlimmerToolsRequireThinking => .{
            .status = .bad_request,
            .code = "unsupported_reasoning_effort",
            .message = "Glimmer direct responses cannot select a tool. Use low, medium, high or xhigh effort with tools.",
        },
        error.UnsupportedReasoningEffort => .{
            .status = .bad_request,
            .code = "unsupported_reasoning_effort",
            .message = "Use none, minimal, low, medium, high or xhigh for reasoning.effort.",
        },
        error.UnsupportedThinking => .{
            .status = .bad_request,
            .code = "unsupported_thinking",
            .message = "Signed thinking blocks are unavailable. Omit thinking or set its type to disabled.",
        },
        error.UnsupportedMessageFormat => .{
            .status = .bad_request,
            .code = "unsupported_message_format",
            .message = "Messages supports text and custom tools. Omit the structured output format.",
        },
        error.UnsupportedResponseStorage => .{
            .status = .bad_request,
            .code = "unsupported_response_storage",
            .message = "Peregrine is stateless. Send store=false and replay prior output items in input without previous_response_id, conversation or background mode.",
        },
        error.UnsupportedResponseInput => .{
            .status = .bad_request,
            .code = "unsupported_response_input",
            .message = "Use text messages, plain reasoning, function calls and function results. Hosted items, encrypted reasoning and structured output are unsupported.",
        },
        error.UnsupportedAgentTool => .{
            .status = .bad_request,
            .code = "unsupported_tool",
            .message = "Use custom functions with a name and a JSON object schema. Hosted tools and forced calls are unsupported.",
        },
        error.UnmatchedToolCall => .{
            .status = .bad_request,
            .code = "unmatched_tool_call",
            .message = "Each tool call needs a unique ID and exactly one matching result before the next turn.",
        },
        error.InvalidToolArguments => .{
            .status = .bad_request,
            .code = "invalid_tool_arguments",
            .message = "Tool arguments must be a JSON object.",
        },
        error.MaxNewTokensTooLarge => .{
            .status = .bad_request,
            .code = "max_new_tokens_too_large",
            .message = std.fmt.bufPrint(
                msg,
                "requested max_new_tokens exceeds server limit (default_new_tokens={d}, max_new_tokens={d})",
                .{ caps.default_new, caps.max_new_cap },
            ) catch "requested max_new_tokens exceeds the server limit",
        },
        error.InvalidMaxTokens => .{
            .status = .bad_request,
            .code = "invalid_max_tokens",
            .message = "max output tokens must be a positive integer",
        },
        error.InvalidModel => .{
            .status = .bad_request,
            .code = "invalid_model",
            .message = "model must be a string",
        },
        error.UnsupportedModel => .{
            .status = .bad_request,
            .code = "unsupported_model",
            .message = "requested model is not served by this Peregrine instance",
        },
        error.MissingPrompt => .{
            .status = .bad_request,
            .code = "missing_prompt",
            .message = "request body must include a single text prompt or input",
        },
        error.EmptyPrompt => .{
            .status = .bad_request,
            .code = "empty_prompt",
            .message = "prompt must be non-empty",
        },
        error.MissingMessages => .{
            .status = .bad_request,
            .code = "missing_messages",
            .message = "chat request body must include a messages array",
        },
        error.EmptyMessages => .{
            .status = .bad_request,
            .code = "empty_messages",
            .message = "messages must be non-empty",
        },
        error.EmptyChatContent => .{
            .status = .bad_request,
            .code = "empty_chat_content",
            .message = "messages contained no content",
        },
        error.MissingMessageRole => .{
            .status = .bad_request,
            .code = "missing_message_role",
            .message = "each chat message must include a role",
        },
        error.UnsupportedMessageRole => .{
            .status = .bad_request,
            .code = "unsupported_message_role",
            .message = "supported chat roles: system, developer, user, assistant",
        },
        error.MissingMessageContent => .{
            .status = .bad_request,
            .code = "missing_message_content",
            .message = "each chat message must include content",
        },
        error.AudioDisabled => .{ .status = .bad_request, .code = "audio_disabled", .message = "Start Glimmer with --glimmer-speech to enable local speech." },
        error.InvalidMultipart => .{ .status = .bad_request, .code = "invalid_multipart", .message = "Send a multipart form with one file and no duplicate fields." },
        error.InvalidAudio => .{ .status = .bad_request, .code = "invalid_audio", .message = "Send a valid WAV or MP3 clip with one or two channels at 8–96 kHz." },
        error.UnsupportedAudioFormat => .{ .status = .bad_request, .code = "unsupported_audio_format", .message = "Use PCM WAV or MP3. Chat requires base64 data with format wav or mp3." },
        error.AudioTooLarge => .{ .status = .payload_too_large, .code = "audio_too_large", .message = "Audio is limited to 60 seconds per clip and 8 MiB per request, with at most four clips in Chat." },
        error.UnsupportedSpeechModel => .{ .status = .bad_request, .code = "unsupported_speech_model", .message = "Omit model or use the configured recognizer (tinyasr or apple-speech)." },
        error.UnsupportedSpeechField => .{ .status = .bad_request, .code = "unsupported_speech_field", .message = "Supported fields are file, model, language and response_format (json or text). For live TinyASR use /v1/audio/transcriptions/stream." },
        error.UnsupportedSpeechLocale => .{ .status = .bad_request, .code = "speech_locale_mismatch", .message = "Omit language or use a language listed in /status under settings.glimmer_speech_languages." },
        error.NoSpeech => .{ .status = .unprocessable_entity, .code = "no_speech", .message = "No speech was recognized." },
        error.SpeechBusy => .{ .status = .too_many_requests, .code = "speech_busy", .message = "Local speech is busy. Retry after the current clip." },
        error.SpeechUnavailable, error.SpeechRecognitionFailed => .{ .status = .service_unavailable, .code = "speech_unavailable", .message = "Local speech transcription is unavailable. Check the configured engine and its local files." },
        error.InvalidImageTokenLimit => .{ .status = .bad_request, .code = "invalid_max_image_tokens", .message = "max_image_tokens must be an integer from 1 to 4096 per image." },
        error.InvalidImageWarmup => .{ .status = .bad_request, .code = "invalid_image_warmup", .message = "Prefix warmup requires at least one inline image in messages and stream set to false." },
        error.VisionDisabled => .{ .status = .bad_request, .code = "vision_disabled", .message = "Image input requires a Glimmer server started with --glimmer-vision." },
        error.InlineImageRequired => .{ .status = .bad_request, .code = "inline_image_required", .message = "Send an inline base64 PNG or JPEG. Remote images and file paths are not supported." },
        error.InvalidImage => .{ .status = .bad_request, .code = "invalid_image", .message = "Expected valid base64 and a single PNG or JPEG matching its declared type." },
        error.UnsupportedImageType => .{ .status = .bad_request, .code = "unsupported_image_type", .message = "Use image/png or image/jpeg." },
        error.TooManyImages => .{ .status = .bad_request, .code = "too_many_images", .message = "Send at most four images per request." },
        error.ImageTooLarge => .{ .status = .payload_too_large, .code = "image_too_large", .message = "Images are limited to 8 MiB, 16,777,216 pixels and 8,192 image tokens per request. Maximum side is 8,192 pixels." },
        error.UnsupportedMessageContent => .{
            .status = .bad_request,
            .code = "unsupported_message_content",
            .message = "Use text or supported content parts. Inline images require 8-bit Glimmer with --glimmer-vision.",
        },
        error.UnsupportedChatParameter => .{
            .status = .bad_request,
            .code = "unsupported_chat_parameter",
            .message = "Chat completions currently support text-only generation, post-validated non-streaming JSON response formatting, custom function tool definitions as prompt context, and no forced tool calls, audio, prediction, or non-empty logit bias",
        },
        error.InvalidTemperature => invalidSampling("Set temperature between 0 and 2."),
        error.InvalidTopP => invalidSampling("Set top_p above 0 and at most 1."),
        error.InvalidTopK => invalidSampling("Set top_k to a nonnegative integer. Zero includes the full vocabulary."),
        error.InvalidPenalty => invalidSampling("Set presence_penalty and frequency_penalty between -2 and 2."),
        error.InvalidRepetitionPenalty => invalidSampling("Set repetition_penalty to a finite positive number."),
        error.InvalidGenerationSeed => invalidSampling("Set seed to an unsigned 64-bit integer or its decimal string."),
        error.InvalidDoSample => invalidSampling("Set do_sample to true or false."),
        error.InvalidThinkingLimit => .{
            .status = .bad_request,
            .code = "invalid_max_thinking_tokens",
            .message = "Set max_thinking_tokens to an integer from 1 to 1048576.",
        },
        error.ThinkingLimitRequiresQwen4 => .{
            .status = .bad_request,
            .code = "unsupported_max_thinking_tokens",
            .message = "Use max_thinking_tokens with Glimmer, Qwen4 or yev3.",
        },
        error.InvalidThinkingTransition => .{
            .status = .bad_request,
            .code = "invalid_thinking_transition",
            .message = "Use up to 512 bytes of text without '<' or NUL for thinking_transition. Use an empty string to disable it.",
        },
        error.ThinkingTransitionRequiresQwen4 => .{
            .status = .bad_request,
            .code = "unsupported_thinking_transition",
            .message = "Use thinking_transition with Qwen4 or yev3.",
        },
        error.InvalidToolLoopThreshold => .{
            .status = .bad_request,
            .code = "invalid_tool_loop_threshold",
            .message = "Set tool_loop_threshold to 0 (off) or an integer from 2 to 4294967295.",
        },
        error.ToolLoopRequiresQwen4 => .{
            .status = .bad_request,
            .code = "unsupported_tool_loop_threshold",
            .message = "Use tool_loop_threshold with Qwen4 or yev3.",
        },
        error.InvalidReasoningHistory => .{
            .status = .bad_request,
            .code = "invalid_reasoning_history",
            .message = "Set drop_reasoning_history to true or false.",
        },
        error.ReasoningHistoryRequiresQwen4 => .{
            .status = .bad_request,
            .code = "unsupported_reasoning_history",
            .message = "Use drop_reasoning_history with Glimmer, Qwen4 or yev3.",
        },
        error.SamplingRequiresQwen4 => .{
            .status = .bad_request,
            .code = "unsupported_sampling_parameter",
            .message = "Qwen3.5 serves greedy requests. Use temperature 0 and top_p 1 without penalties, or use Glimmer or Qwen4 for sampling.",
        },
        error.UnsupportedSamplingParameter => .{
            .status = .bad_request,
            .code = "unsupported_sampling_parameter",
            .message = "Request one reply with at most four nonempty stop sequences. Omit logprobs and storage options.",
        },
        error.UnsafeChatContent => .{
            .status = .bad_request,
            .code = "unsafe_chat_content",
            .message = "chat content could not be rendered safely",
        },
        error.MissingDecisionState => .{
            .status = .bad_request,
            .code = "missing_state",
            .message = "decision request must include a non-null state",
        },
        error.MissingDecisionQuestions => .{
            .status = .bad_request,
            .code = "missing_questions",
            .message = "decision request must include a non-empty questions object",
        },
        error.TooManyDecisionQuestions => .{
            .status = .bad_request,
            .code = "too_many_questions",
            .message = "a decision request takes at most 16 questions",
        },
        error.InvalidDecisionQuestion => .{
            .status = .bad_request,
            .code = "invalid_question",
            .message = "questions must be an object of named questions, each an object with a string type",
        },
        error.UnsupportedDecisionType => .{
            .status = .bad_request,
            .code = "unsupported_question_type",
            .message = "supported question types: noul, choice, score",
        },
        error.InvalidDecisionCriteria => .{
            .status = .bad_request,
            .code = "invalid_criteria",
            .message = "choice and score criteria must be an object or array of non-null options with keys on one line; noul criteria an object with only true and false",
        },
        error.TooFewDecisionOptions, error.TooManyDecisionOptions => .{
            .status = .bad_request,
            .code = "invalid_option_count",
            .message = "a choice takes 2 to 52 options and a score 2 to 10 levels",
        },
        error.InvalidYevOptionCount => .{
            .status = .bad_request,
            .code = "invalid_option_count",
            .message = "this yev model takes 2 to 26 choice options and 1 to 26 score levels",
        },
        error.DuplicateDecisionOption => .{
            .status = .bad_request,
            .code = "duplicate_option",
            .message = "options of one question must have distinct keys",
        },
        error.InvalidRequestJson,
        error.MalformedChatRequest,
        error.MalformedRequest,
        error.SyntaxError,
        error.UnexpectedEndOfInput,
        => .{
            .status = .bad_request,
            .code = "invalid_json",
            .message = "request body must be valid JSON with supported OpenAI chat fields",
        },
        else => .{
            .status = .bad_request,
            .code = "invalid_request",
            .message = "invalid request",
        },
    };
}

fn generationErrorResponse(caps: TokenCaps, err: anyerror, msg: []u8) Response {
    return switch (err) {
        error.InvalidImage, error.ImageTooLarge => requestErrorResponse(caps, err, msg),
        error.ImageTokenMismatch => .{ .status = .bad_request, .code = "image_token_mismatch", .message = "Image placeholders do not match the supplied images." },
        error.ImageEncoderFailed => .{ .status = .internal_server_error, .code = "image_encoder_failed", .message = "The local image encoder could not process this image." },
        error.EmptyPrompt => .{
            .status = .bad_request,
            .code = "empty_prompt",
            .message = "prompt must be non-empty",
        },
        error.EmptyInput => .{
            .status = .bad_request,
            .code = "invalid_prompt",
            .message = "prompt produced no tokens",
        },
        error.SequenceTooLong => .{
            .status = .bad_request,
            .code = "context_too_long",
            .message = std.fmt.bufPrint(
                msg,
                "prompt plus max_new_tokens exceeds available sequence capacity (max_total_tokens={d}, max_new_tokens={d})",
                .{ caps.max_total, caps.max_new_cap },
            ) catch "prompt plus max_new_tokens exceeds available sequence capacity",
        },
        error.ContextTooLarge => .{
            .status = .bad_request,
            .code = "context_too_long",
            .message = "prompt plus max_new_tokens needs more GPU memory than this device has for the model",
        },
        error.AttentionRouteNotPorted, error.ProjectionRouteNotPorted, error.RouterRouteNotPorted, error.ExpertRouteNotPorted => .{
            .status = .not_implemented,
            .code = "unsupported_on_device",
            .message = "this prompt needs a kernel route not ported for this GPU; nothing was computed",
        },
        error.DecisionCapacity => .{
            .status = .service_unavailable,
            .code = "decision_capacity",
            .message = "Insufficient reserved memory for a private decision state. See /status settings.systemone_max_tokens. Shorten the state or reduce the chat memory reservation.",
        },
        error.DecisionTooLong => .{
            .status = .bad_request,
            .code = "context_too_long",
            .message = std.fmt.bufPrint(
                msg,
                "the state plus the longest question exceeds max_total_tokens={d} or the GPU memory this device has for the model",
                .{caps.max_total},
            ) catch "the state plus the longest question exceeds the available sequence capacity",
        },
        error.InvalidModelOutput, error.MalformedModelOutput, error.InvalidToolCall => .{
            .status = .unprocessable_entity,
            .code = "invalid_model_output",
            .message = "model output could not be converted to an OpenAI response",
        },
        else => .{
            .status = .internal_server_error,
            .code = "internal_error",
            .message = "request failed",
        },
    };
}

test "Glimmer decision capacity distinguishes an oversized input from unavailable private memory" {
    const caps = TokenCaps{ .default_new = 4096, .max_new_cap = 4096, .max_total = 32768 };
    var buf: [256]u8 = undefined;
    const full = generationErrorResponse(caps, error.DecisionCapacity, &buf);
    try std.testing.expectEqual(.service_unavailable, full.status);
    try std.testing.expectEqualStrings("decision_capacity", full.code);
    const long = generationErrorResponse(caps, error.DecisionTooLong, &buf);
    try std.testing.expectEqual(.bad_request, long.status);
    try std.testing.expectEqualStrings("context_too_long", long.code);
}
