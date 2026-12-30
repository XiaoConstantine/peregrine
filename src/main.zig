//! Serve Qwen3.5, Qwen4 and Muse Glimmer checkpoints.

const std = @import("std");
const Io = std.Io;
const peregrine = @import("peregrine");

pub const std_options: std.Options = .{ .log_level = .info, .logFn = cli.log };

const cli = @import("cli.zig");

const default_host = "127.0.0.1";
const default_port: u16 = 8080;
const agent_optimized_total_tokens: usize = peregrine.model.MAX_CONTEXT_TOKENS;
const agent_optimized_prefill_chunk_tokens: usize = peregrine.model.DEFAULT_BATCHED_PREFILL_CHUNK_TOKENS;
const agent_optimized_prefill_chunk_group_size: usize = peregrine.model.DEFAULT_BATCHED_PREFILL_CHUNK_GROUP_SIZE;

const ServeArgs = struct {
    model_dir: []const u8,
    verbose: bool = false,
    host: []const u8 = default_host,
    port: u16 = default_port,
    options: peregrine.server.Options = .{},
};

const MtpBenchArgs = struct {
    target_dir: []const u8,
    mtp_dir: []const u8,
    prompt: []const u8 = "The quick brown fox jumps over the lazy dog.",
    prompt_file: ?[]const u8 = null,
    tokens: u32 = 32,
};

const AgentOptimizedOverrides = struct {
    prefill_chunk_tokens: ?usize = null,
    prefill_chunk_group_size: ?usize = null,

    fn apply(self: AgentOptimizedOverrides, options: *peregrine.server.Options) void {
        options.qwen35_default_total_tokens = agent_optimized_total_tokens;
        options.qwen35_default_prefix_cache_tokens = 24 * 1024;
        if (self.prefill_chunk_tokens == null) options.prefill_chunk_tokens = agent_optimized_prefill_chunk_tokens;
        if (self.prefill_chunk_group_size == null) options.prefill_chunk_group_size = agent_optimized_prefill_chunk_group_size;
    }
};

fn nextArg(argv: []const []const u8, index: *usize, problem: *cli.Problem) error{Usage}![]const u8 {
    index.* += 1;
    if (index.* >= argv.len or std.mem.startsWith(u8, argv[index.*], "--")) {
        problem.reason = "missing value for";
        return error.Usage;
    }
    return argv[index.*];
}

fn nextInt(comptime T: type, argv: []const []const u8, index: *usize, problem: *cli.Problem) error{ Usage, BadNumber }!T {
    const raw = try nextArg(argv, index, problem);
    return cli.number(T, problem.flag, raw) catch {
        problem.reason = "invalid number for";
        problem.value = raw;
        return error.BadNumber;
    };
}

fn parseServe(argv: []const []const u8) error{ Usage, BadNumber }!ServeArgs {
    var problem: cli.Problem = .{};
    return parseServeArgs(argv, &problem);
}

fn parseServeArgs(argv: []const []const u8, problem: *cli.Problem) error{ Usage, BadNumber }!ServeArgs {
    var out = ServeArgs{ .model_dir = "" };
    var agent_optimized = false;
    var overrides = AgentOptimizedOverrides{};
    var i: usize = 2;
    while (i < argv.len) : (i += 1) {
        problem.* = .{ .flag = argv[i] };
        const named_path = cli.eq(argv[i], "--model-dir") or cli.eq(argv[i], "--repo");
        if (cli.eq(argv[i], "--model")) {
            return problem.fail("named models need the source launcher, e.g. ./peregrine serve --model qwen4. This binary accepts --model-dir DIR");
        } else if (named_path or !std.mem.startsWith(u8, argv[i], "-")) {
            if (out.model_dir.len != 0) return problem.fail("pass the model directory once, as DIR or --model-dir DIR");
            out.model_dir = if (named_path) try nextArg(argv, &i, problem) else argv[i];
        } else if (std.mem.eql(u8, argv[i], "--agent-optimized")) {
            agent_optimized = true;
        } else if (cli.eq(argv[i], "--verbose")) {
            out.verbose = true;
        } else if (cli.eq(argv[i], "--no-webui")) {
            out.options.webui = false;
        } else if (std.mem.eql(u8, argv[i], "--host")) {
            out.host = try nextArg(argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--port")) {
            out.port = try nextInt(u16, argv, &i, problem);
        } else if (cli.eq(argv[i], "--max-total-tokens") or cli.eq(argv[i], "--max-context")) {
            out.options.max_total_tokens = try nextInt(usize, argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--default-new-tokens")) {
            out.options.default_new_tokens = try nextInt(u32, argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--max-new-tokens")) {
            out.options.max_new_tokens = try nextInt(u32, argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--prefix-cache-tokens")) {
            out.options.prefix_cache_tokens = try nextInt(usize, argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--prefix-cache-dir")) {
            out.options.prefix_cache_dir = try nextArg(argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--prefix-cache-disk-gib")) {
            out.options.prefix_cache_disk_gib = try nextInt(u32, argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--prefill-chunk-tokens")) {
            out.options.prefill_chunk_tokens = try nextInt(usize, argv, &i, problem);
            overrides.prefill_chunk_tokens = out.options.prefill_chunk_tokens;
        } else if (std.mem.eql(u8, argv[i], "--prefill-chunk-group")) {
            out.options.prefill_chunk_group_size = try nextInt(usize, argv, &i, problem);
            overrides.prefill_chunk_group_size = out.options.prefill_chunk_group_size;
        } else if (std.mem.eql(u8, argv[i], "--max-active-connections")) {
            out.options.max_active_connections = try nextInt(usize, argv, &i, problem);
        } else if (cli.eq(argv[i], "--glimmer-decode")) {
            const raw = try nextArg(argv, &i, problem);
            out.options.glimmer_decode = std.meta.stringToEnum(@TypeOf(out.options.glimmer_decode.?), raw) orelse return problem.fail("--glimmer-decode expects auto, mlx or nax");
        } else if (cli.eq(argv[i], "--glimmer-kv-pool-tokens")) {
            out.options.glimmer_kv_pool_tokens = try nextInt(usize, argv, &i, problem);
        } else if (cli.eq(argv[i], "--glimmer-share-prefix")) {
            out.options.glimmer_share_prefix = true;
        } else if (cli.eq(argv[i], "--glimmer-pack-decisions")) {
            out.options.glimmer_pack_decisions = true;
        } else if (cli.eq(argv[i], "--glimmer-speech")) {
            out.options.glimmer_speech = if (i + 1 == argv.len or std.mem.startsWith(u8, argv[i + 1], "--"))
                "auto"
            else
                try nextArg(argv, &i, problem);
        } else if (cli.eq(argv[i], "--glimmer-speech-engine")) {
            const raw = try nextArg(argv, &i, problem);
            out.options.glimmer_speech_engine = std.meta.stringToEnum(@TypeOf(out.options.glimmer_speech_engine.?), raw) orelse
                return problem.fail("--glimmer-speech-engine expects tinyasr or apple");
        } else if (cli.eq(argv[i], "--glimmer-vision")) {
            out.options.glimmer_vision = true;
        } else if (cli.eq(argv[i], "--glimmer-cache-retries")) {
            out.options.glimmer_cache_retries = true;
        } else if (cli.eq(argv[i], "--glimmer-tiled")) {
            out.options.glimmer_tiled = true;
        } else if (cli.eq(argv[i], "--glimmer-combined-draft")) {
            out.options.glimmer_combined_draft = true;
        } else if (cli.eq(argv[i], "--glimmer-reject-dir")) {
            out.options.glimmer_reject_dir = try nextArg(argv, &i, problem);
        } else if (cli.eq(argv[i], "--glimmer-max-batch")) {
            out.options.glimmer_max_batch = try nextInt(usize, argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--qwen4-max-batch")) {
            out.options.qwen4_max_batch = try nextInt(usize, argv, &i, problem);
        } else if (cli.eq(argv[i], "--max-thinking-tokens")) {
            out.options.max_thinking_tokens = try nextInt(u32, argv, &i, problem);
        } else if (cli.eq(argv[i], "--thinking-transition")) {
            out.options.thinking_transition = try nextArg(argv, &i, problem);
        } else if (cli.eq(argv[i], "--sample-thinking")) {
            out.options.sample_thinking = true;
        } else if (cli.eq(argv[i], "--drop-reasoning-history")) {
            out.options.drop_reasoning_history = true;
        } else if (cli.eq(argv[i], "--tool-loop-threshold")) {
            out.options.tool_loop_threshold = try nextInt(u32, argv, &i, problem);
        } else if (cli.eq(argv[i], "--loop-log")) {
            out.options.loop_log = try nextArg(argv, &i, problem);
        } else if (cli.eq(argv[i], "--base-seed")) {
            out.options.base_seed = try nextInt(u64, argv, &i, problem);
        } else if (cli.eq(argv[i], "--keep-warm")) {
            out.options.keep_warm_seconds = try nextInt(u32, argv, &i, problem);
        } else if (cli.eq(argv[i], "--no-warm-on-type")) {
            out.options.warm_on_type = false;
        } else if (std.mem.eql(u8, argv[i], "--socket-timeout-s")) {
            out.options.socket_timeout_seconds = try nextInt(u32, argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--prewarm-prompt-file")) {
            out.options.prewarm_prompt_file = try nextArg(argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--prewarm-request-file")) {
            out.options.prewarm_request_file = try nextArg(argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--prefix-state-file")) {
            out.options.prefix_state_file = try nextArg(argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--no-prefix-state")) {
            out.options.persist_prefix_state = false;
        } else if (std.mem.eql(u8, argv[i], "--dflash-dir")) {
            out.options.dflash_dir = try nextArg(argv, &i, problem);
        } else if (cli.eq(argv[i], "--no-dflash")) {
            out.options.no_dflash = true;
        } else if (std.mem.eql(u8, argv[i], "--mtp-dir")) {
            out.options.mtp_dir = try nextArg(argv, &i, problem);
        } else return error.Usage;
    }
    if (out.model_dir.len == 0) return problem.fail("serve needs a model directory, e.g. peregrine serve ./my-model");
    if (agent_optimized) {
        overrides.apply(&out.options);
    }
    if (out.options.problem()) |msg| {
        const flag = std.mem.sliceTo(msg, ' ');
        problem.* = .{ .reason = msg };
        for (argv[2..], 2..) |arg, pos| {
            const alias = cli.eq(flag, "--max-total-tokens") and cli.eq(arg, "--max-context");
            if ((alias or cli.eq(arg, flag)) and pos + 1 < argv.len) problem.value = argv[pos + 1];
        }
        return error.Usage;
    }
    if (cli.eq(out.host, "localhost")) out.host = default_host;
    _ = Io.net.IpAddress.parse(out.host, out.port) catch return problem.fail("--host needs an IP address or localhost");
    return out;
}

fn parseMtpBench(argv: []const []const u8, problem: *cli.Problem) error{ Usage, BadNumber }!MtpBenchArgs {
    if (argv.len < 4) return problem.fail("mtp-bench needs a target directory and an MTP directory");
    var out = MtpBenchArgs{
        .target_dir = argv[2],
        .mtp_dir = argv[3],
    };
    var i: usize = 4;
    while (i < argv.len) : (i += 1) {
        problem.* = .{ .flag = argv[i] };
        if (std.mem.eql(u8, argv[i], "--prompt")) {
            out.prompt = try nextArg(argv, &i, problem);
            out.prompt_file = null;
        } else if (std.mem.eql(u8, argv[i], "--prompt-file")) {
            out.prompt_file = try nextArg(argv, &i, problem);
        } else if (std.mem.eql(u8, argv[i], "--tokens")) {
            out.tokens = try nextInt(u32, argv, &i, problem);
        } else return error.Usage;
    }
    if (out.tokens < 3) return problem.fail("--tokens must be at least 3");
    return out;
}

test "serve args parse agent optimized defaults" {
    const args = [_][]const u8{
        "peregrine",
        "serve",
        "/tmp/qwen3.5-9b-q4",
        "--agent-optimized",
    };
    const parsed = try parseServe(&args);

    try std.testing.expectEqualStrings("/tmp/qwen3.5-9b-q4", parsed.model_dir);
    try std.testing.expectEqual(peregrine.model.MAX_CONTEXT_TOKENS, parsed.options.contextTokens(.qwen35_9b));
    try std.testing.expectEqual(131_072, parsed.options.contextTokens(.qwen4_35b_a3b));
    const caps = parsed.options.tokenCaps(.qwen35_9b);
    try std.testing.expectEqual(4096, caps.default_new);
    try std.testing.expectEqual(4096, caps.max_new_cap);
    try std.testing.expectEqual(null, parsed.options.prefix_cache_tokens);
    try std.testing.expectEqual(24 * 1024, parsed.options.qwen35PrefixTokens());
    try std.testing.expectEqual(@as(usize, agent_optimized_prefill_chunk_tokens), parsed.options.prefill_chunk_tokens);
    try std.testing.expectEqual(@as(usize, agent_optimized_prefill_chunk_group_size), parsed.options.prefill_chunk_group_size);
}

test "serve follows the output cap unless a lower default is supplied" {
    const base = [_][]const u8{ "peregrine", "serve", "./model" };
    const plain = (try parseServe(&base)).options;
    const raised = (try parseServe(&(base ++ .{ "--max-new-tokens", "8K" }))).options;
    const small = (try parseServe(&(base ++ .{ "--max-context", "1K" }))).options;
    const custom = (try parseServe(&(base ++ .{ "--default-new-tokens", "256" }))).options;
    const lower = (try parseServe(&(base ++ .{ "--max-new-tokens", "2K", "--default-new-tokens", "32", "--agent-optimized" }))).options;
    for ([_]peregrine.config.ModelKind{ .qwen35_9b, .qwen4_35b_a3b }) |kind| {
        try std.testing.expectEqual(4096, plain.tokenCaps(kind).default_new);
        try std.testing.expectEqual(8192, raised.tokenCaps(kind).default_new);
        try std.testing.expectEqual(1024, small.tokenCaps(kind).max_new_cap);
        try std.testing.expectEqual(1024, small.tokenCaps(kind).default_new);
        try std.testing.expectEqual(4096, custom.tokenCaps(kind).max_new_cap);
        try std.testing.expectEqual(256, custom.tokenCaps(kind).default_new);
        try std.testing.expectEqual(2048, lower.tokenCaps(kind).max_new_cap);
        try std.testing.expectEqual(32, lower.tokenCaps(kind).default_new);
    }
    try std.testing.expectError(error.Usage, parseServe(&(base ++ .{ "--max-context", "1K", "--max-new-tokens", "2K" })));
    try std.testing.expectError(error.Usage, parseServe(&(base ++ .{ "--default-new-tokens", "33", "--max-new-tokens", "32" })));
    try std.testing.expectError(error.Usage, parseServe(&(base ++ .{ "--default-new-tokens", "0" })));
    try std.testing.expectError(error.Usage, parseServe(&(base ++ .{ "--max-new-tokens", "0" })));
}

test "serve validates the optional thinking transition before startup" {
    const base = [_][]const u8{ "peregrine", "serve", "/tmp/model" };
    try std.testing.expectEqualStrings("", (try parseServe(&base)).options.thinking_transition);
    const flag = base ++ .{"--thinking-transition"};
    try std.testing.expectEqualStrings("Take action.", (try parseServe(&(flag ++ .{"Take action."}))).options.thinking_transition);
    try std.testing.expectError(error.Usage, parseServe(&flag));
    inline for (.{ " ", "</think>", "<|im_end|>", "a" ** 513 }) |bad| {
        try std.testing.expectError(error.Usage, parseServe(&(flag ++ .{bad})));
    }
}

test "serve gives both Glimmer targets 272K unless context is explicit" {
    const args = [_][]const u8{ "peregrine", "serve", "/tmp/model" };
    const plain = (try parseServe(&args)).options;
    const agent = (try parseServe(&(args ++ .{"--agent-optimized"}))).options;
    const small = (try parseServe(&(args ++ .{ "--max-context", "128K" }))).options;
    const large = (try parseServe(&(args ++ .{ "--max-new-tokens", "192K" }))).options;
    for ([_]peregrine.config.ModelKind{ .glimmer_q4, .glimmer_q8 }) |kind| {
        try std.testing.expectEqual(278_528, plain.contextTokens(kind));
        try std.testing.expectEqual(278_528, agent.contextTokens(kind));
        try std.testing.expectEqual(4096, plain.tokenCaps(kind).max_new_cap);
        try std.testing.expectEqual(131_072, small.contextTokens(kind));
        try std.testing.expectEqual(192 * 1024, large.tokenCaps(kind).max_new_cap);
    }
    try std.testing.expectError(error.Usage, parseServe(&(args ++ .{ "--max-new-tokens", "278529" })));
}

test "serve resolves Qwen4 defaults by model and keeps explicit cache budgets" {
    const args = [_][]const u8{ "peregrine", "serve", "/tmp/model" };
    const plain = (try parseServe(&args)).options;
    try std.testing.expectEqual(131_072, plain.contextTokens(.qwen4_35b_a3b));
    try std.testing.expectEqual(null, plain.qwen4_max_batch);
    try std.testing.expectEqual(8192, plain.contextTokens(.qwen35_9b));
    try std.testing.expectEqual(8192, plain.qwen35PrefixTokens());
    try std.testing.expectEqual(null, plain.prefix_cache_tokens);
    const override = (try parseServe(&(args ++ .{ "--prefix-cache-tokens", "1", "--agent-optimized" }))).options;
    try std.testing.expectEqual(1, override.prefix_cache_tokens.?);
    try std.testing.expectEqual(1, override.qwen35PrefixTokens());
    const full = (try parseServe(&(args ++ .{ "--max-total-tokens", "1048576", "--agent-optimized" }))).options;
    try std.testing.expectEqual(1 << 20, full.contextTokens(.qwen4_35b_a3b));
    try std.testing.expectError(error.Usage, parseServe(&(args ++ .{ "--max-total-tokens", "1048577" })));
    try std.testing.expectError(error.Usage, parseServe(&(args ++ .{ "--prefix-cache-tokens", "0" })));
    const disk = (try parseServe(&(args ++ .{ "--prefix-cache-dir", "/tmp", "--prefix-cache-disk-gib", "32" }))).options;
    try std.testing.expectEqualStrings("/tmp", disk.prefix_cache_dir.?);
    try std.testing.expectEqual(32, disk.prefix_cache_disk_gib.?);
    try std.testing.expectError(error.Usage, parseServe(&(args ++ .{ "--prefix-cache-disk-gib", "8" })));
    try std.testing.expectError(error.Usage, parseServe(&(args ++ .{ "--prefix-cache-dir", "/tmp", "--prefix-cache-disk-gib", "0" })));
}

test "serve args keep explicit overrides and validate Qwen4 batch limits" {
    const args = [_][]const u8{
        "peregrine",
        "serve",
        "/tmp/qwen3.5-9b-q4",
        "--agent-optimized",
        "--max-total-tokens",
        "32768",
        "--default-new-tokens",
        "128",
        "--max-new-tokens",
        "1024",
        "--prefix-cache-tokens",
        "8192",
        "--prefill-chunk-tokens",
        "800",
        "--prefill-chunk-group",
        "4",
    };
    const parsed = try parseServe(&args);

    try std.testing.expectEqual(@as(usize, 32_768), parsed.options.max_total_tokens);
    const caps = parsed.options.tokenCaps(.qwen35_9b);
    try std.testing.expectEqual(128, caps.default_new);
    try std.testing.expectEqual(1024, caps.max_new_cap);
    try std.testing.expectEqual(@as(usize, 8_192), parsed.options.prefix_cache_tokens);
    try std.testing.expectEqual(@as(usize, 800), parsed.options.prefill_chunk_tokens);
    try std.testing.expectEqual(@as(usize, 4), parsed.options.prefill_chunk_group_size);
    try std.testing.expectEqual(null, parsed.options.qwen4_max_batch);
    try std.testing.expect(parsed.options.dflash_dir == null);
    try std.testing.expect(!parsed.options.no_dflash);
    try std.testing.expectEqual(null, parsed.options.max_thinking_tokens);
    const think = [_][]const u8{ "peregrine", "serve", "/tmp/qwen4", "--max-thinking-tokens" };
    try std.testing.expectEqual(12288, (try parseServe(&(think ++ .{"12K"}))).options.max_thinking_tokens.?);
    try std.testing.expectError(error.Usage, parseServe(&think));
    try std.testing.expectError(error.Usage, parseServe(&(think ++ .{"0"})));
    try std.testing.expectError(error.Usage, parseServe(&(think ++ .{"1048577"})));
    try std.testing.expect(!parsed.options.sample_thinking);
    try std.testing.expect(!parsed.options.drop_reasoning_history);
    try std.testing.expectEqual(0, parsed.options.tool_loop_threshold);
    try std.testing.expectEqual(3, (try parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--tool-loop-threshold", "3" })).options.tool_loop_threshold);
    try std.testing.expectError(error.Usage, parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--tool-loop-threshold", "1" }));
    try std.testing.expectEqual(null, parsed.options.loop_log);
    try std.testing.expectEqualStrings("loops.jsonl", (try parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--loop-log", "loops.jsonl" })).options.loop_log.?);
    try std.testing.expectError(error.Usage, parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--loop-log" }));
    try std.testing.expect((try parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--drop-reasoning-history" })).options.drop_reasoning_history);
    try std.testing.expectEqual(null, parsed.options.base_seed);
    try std.testing.expectEqual(0, (try parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--base-seed", "0" })).options.base_seed.?);
    try std.testing.expectEqual(std.math.maxInt(u64), (try parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--sample-thinking", "--base-seed", "18446744073709551615" })).options.base_seed.?);
    try std.testing.expectError(error.BadNumber, parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--base-seed", "18446744073709551616" }));
    try std.testing.expect((try parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--sample-thinking" })).options.sample_thinking);
    const draft = [_][]const u8{ "peregrine", "serve", "/tmp/qwen4", "--dflash-dir" };
    try std.testing.expectError(error.Usage, parseServe(&draft));
    try std.testing.expectEqualStrings("/tmp/draft", (try parseServe(&(draft ++ .{"/tmp/draft"}))).options.dflash_dir.?);
    try std.testing.expect((try parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--no-dflash" })).options.no_dflash);
    try std.testing.expectError(error.Usage, parseServe(&(draft ++ .{ "/tmp/draft", "--no-dflash" })));
    try std.testing.expectError(error.Usage, parseServe(&.{ "peregrine", "serve", "/tmp/qwen4", "--no-dflash", "--dflash-dir", "/tmp/draft" }));
    const decode = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-decode" };
    try std.testing.expect((try parseServe(&(decode ++ .{"mlx"}))).options.glimmer_decode == .mlx);
    try std.testing.expectError(error.Usage, parseServe(&(decode ++ .{"fastest"})));
    const reject = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-reject-dir" };
    try std.testing.expect((try parseServe(reject[0..3])).options.glimmer_reject_dir == null);
    try std.testing.expectError(error.Usage, parseServe(&reject));
    try std.testing.expectEqualStrings("private evidence", (try parseServe(&(reject ++ .{"private evidence"}))).options.glimmer_reject_dir.?);
    const pool = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-max-batch", "4", "--glimmer-kv-pool-tokens" };
    try std.testing.expectEqual(@as(usize, 278528), (try parseServe(&(pool ++ .{"272K"}))).options.glimmer_kv_pool_tokens);
    try std.testing.expect((try parseServe(pool[0..5])).options.glimmer_kv_pool_tokens == null);
    for ([_][]const u8{ "128K", "273K", "2M" }) |bad| try std.testing.expectError(error.Usage, parseServe(&(pool ++ .{bad})));
    const share = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-share-prefix" };
    try std.testing.expect(!(try parseServe(share[0..3])).options.glimmer_share_prefix);
    try std.testing.expectError(error.Usage, parseServe(&share));
    const fork = share ++ .{ "--glimmer-max-batch", "2" };
    try std.testing.expect((try parseServe(&(fork ++ .{"--no-dflash"}))).options.glimmer_share_prefix);
    try std.testing.expectError(error.Usage, parseServe(&(fork ++ .{ "--prefix-cache-tokens", "2047" })));
    try std.testing.expectError(error.Usage, parseServe(&(fork ++ .{ "--max-context", "2048", "--max-new-tokens", "1" })));
    const decisions = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-pack-decisions" };
    try std.testing.expect(!(try parseServe(decisions[0..3])).options.glimmer_pack_decisions);
    try std.testing.expect((try parseServe(&decisions)).options.glimmer_pack_decisions);
    try std.testing.expectError(error.Usage, parseServe(&(decisions ++ .{ "--glimmer-decode", "mlx" })));
    try std.testing.expectError(error.Usage, parseServe(&(decisions ++ .{ "--prefix-cache-tokens", "1" })));
    const speech = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-speech" };
    try std.testing.expect((try parseServe(speech[0..3])).options.glimmer_speech == null);
    try std.testing.expectEqualStrings("en-US", (try parseServe(&(speech ++ .{"en-US"}))).options.glimmer_speech.?);
    try std.testing.expectEqualStrings("auto", (try parseServe(&speech)).options.glimmer_speech.?);
    try std.testing.expect((try parseServe(&(speech ++ .{ "fr-FR", "--glimmer-speech-engine", "apple" }))).options.glimmer_speech_engine == .apple);
    try std.testing.expectError(error.Usage, parseServe(&(speech ++ .{"fr-FR"})));
    try std.testing.expectError(error.Usage, parseServe(&(speech ++ .{ "--glimmer-speech-engine", "apple" })));
    try std.testing.expectError(error.Usage, parseServe(&(speech ++ .{ "--glimmer-speech-engine", "cloud" })));
    const vision = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-vision" };
    try std.testing.expect(!(try parseServe(vision[0..3])).options.glimmer_vision);
    try std.testing.expect((try parseServe(&vision)).options.glimmer_vision);
    const retries = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-cache-retries" };
    try std.testing.expect(!(try parseServe(retries[0..3])).options.glimmer_cache_retries);
    try std.testing.expect((try parseServe(&retries)).options.glimmer_cache_retries);
    try std.testing.expectError(error.Usage, parseServe(&(retries ++ .{ "--prefix-cache-tokens", "1" })));
    const tiles = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-tiled" };
    try std.testing.expect(!(try parseServe(tiles[0..3])).options.glimmer_tiled);
    try std.testing.expect((try parseServe(&(tiles ++ .{"--no-dflash"}))).options.glimmer_tiled);
    try std.testing.expectError(error.Usage, parseServe(&(tiles ++ .{ "--glimmer-decode", "mlx" })));
    const combined = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-combined-draft" };
    try std.testing.expect(!(try parseServe(combined[0..3])).options.glimmer_combined_draft);
    try std.testing.expectError(error.Usage, parseServe(&combined));
    const pack = combined ++ .{ "--glimmer-max-batch", "4" };
    try std.testing.expect((try parseServe(&pack)).options.glimmer_combined_draft);
    try std.testing.expectError(error.Usage, parseServe(&(pack ++ .{"--no-dflash"})));
    try std.testing.expectError(error.Usage, parseServe(&(pack ++ .{ "--glimmer-decode", "mlx" })));
    const glimmer_batch = [_][]const u8{ "peregrine", "serve", "/tmp/glimmer", "--glimmer-max-batch" };
    try std.testing.expectEqual(@as(usize, 8), (try parseServe(&(glimmer_batch ++ .{"8"}))).options.glimmer_max_batch);
    const batch = [_][]const u8{ "peregrine", "serve", "/tmp/qwen4", "--qwen4-max-batch" };
    try std.testing.expectEqual(@as(usize, 128), (try parseServe(&(batch ++ .{"128"}))).options.qwen4_max_batch);
    const warm = [_][]const u8{ "peregrine", "serve", "/tmp/qwen4", "--keep-warm" };
    try std.testing.expectEqual(@as(u32, 60), (try parseServe(&(warm ++ .{"1m"}))).options.keep_warm_seconds.?);
    const off = (try parseServe(&(warm ++ .{ "0", "--no-warm-on-type" }))).options;
    try std.testing.expect(off.keep_warm_seconds == 0 and !off.warm_on_type);
    try std.testing.expectError(error.Usage, parseServe(&(warm ++ .{"61m"})));
    try std.testing.expectError(error.BadNumber, parseServe(&(warm ++ .{"5k"})));
    for ([_][]const u8{ "0", "129" }) |width|
        try std.testing.expectError(error.Usage, parseServe(&(batch ++ .{width})));
}

test "serve diagnoses the exact flag and keeps small output overrides" {
    const base = [_][]const u8{ "peregrine", "serve", "/tmp/checkpoint" };
    var problem: cli.Problem = .{};
    try std.testing.expectError(error.Usage, parseServeArgs(&(base ++ .{ "--poot", "8080" }), &problem));
    try std.testing.expectEqualStrings("--poot", problem.flag);
    try std.testing.expectError(error.Usage, parseServeArgs(&(base ++ .{ "--host", "--port", "8080" }), &problem));
    try std.testing.expectEqualStrings("--host", problem.flag);
    try std.testing.expectError(error.BadNumber, parseServeArgs(&(base ++ .{ "--port", "65536" }), &problem));
    try std.testing.expectEqualStrings("65536", problem.value.?);
    try std.testing.expectError(error.Usage, parseServeArgs(&(base ++ .{ "--prefix-cache-tokens", "0" }), &problem));
    try std.testing.expect(std.mem.startsWith(u8, problem.reason, "--prefix-cache-tokens"));
    const ok = try parseServe(&(base ++ .{ "--host", "localhost", "--max-total-tokens", "64K", "--max-new-tokens", "12" }));
    try std.testing.expectEqualStrings("127.0.0.1", ok.host);
    try std.testing.expectEqual(65536, ok.options.max_total_tokens.?);
    try std.testing.expectEqual(12, ok.options.tokenCaps(.qwen4_35b_a3b).default_new);
}

test "serve accepts a local model path in either CLI spelling" {
    const base = [_][]const u8{ "peregrine", "serve" };
    for ([_][]const u8{ "--model-dir", "--repo" }) |flag| {
        const args = base ++ .{ "--port", "0", flag, "./model" };
        const ok = try parseServe(&args);
        try std.testing.expectEqualStrings("./model", ok.model_dir);
        try std.testing.expectEqual(0, ok.port);
        try std.testing.expectError(error.Usage, parseServe(&(args ++ .{"./duplicate"})));
    }
    var problem: cli.Problem = .{};
    try std.testing.expectError(error.Usage, parseServeArgs(&(base ++ .{ "--model", "qwen4" }), &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem.reason, "./peregrine serve --model") != null);
    try std.testing.expectError(error.Usage, parseServeArgs(&(base ++ .{ "--max-context", "2M", "./model" }), &problem));
    try std.testing.expectEqualStrings("2M", problem.value.?);
    try std.testing.expectError(error.Usage, parseServeArgs(&(base ++ .{ "--model-dir", "--port" }), &problem));
    try std.testing.expectEqualStrings("--model-dir", problem.flag);
}

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("peregrine: " ++ fmt ++ "\n", args);
    std.process.exit(1);
}

fn directory(io: Io, arena: std.mem.Allocator, label: []const u8, path: []const u8) []const u8 {
    const absolute = Io.Dir.cwd().realPathFileAlloc(io, path, arena) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => fail("{s} directory '{s}' was not found. Check the path and try again.", .{ label, path }),
        else => fail("cannot open {s} directory '{s}' ({s})", .{ label, path, @errorName(err) }),
    };
    var dir = Io.Dir.openDirAbsolute(io, absolute, .{}) catch |err| fail("cannot open {s} directory '{s}' ({s})", .{ label, path, @errorName(err) });
    dir.close(io);
    return absolute;
}

fn serveError(sv: ServeArgs, err: anyerror) noreturn {
    switch (err) {
        error.RequiresM5Glimmer8Bit => fail("--glimmer-decode nax needs the 8-bit Glimmer checkpoint and M5 matrix support. Use --glimmer-decode auto.", .{}),
        error.AddressInUse => fail("port {d} is in use. Stop the other server or choose another --port.", .{sv.port}),
        error.AddressUnavailable => fail("cannot bind to {s}. Try --host 127.0.0.1.", .{sv.host}),
        error.MalformedIndex, error.NoShardsFound, error.MalformedHeader, error.TruncatedHeader => fail("incomplete or invalid weights in '{s}'. Check the safetensors index and all shards ({s}).", .{ sv.model_dir, @errorName(err) }),
        error.FileNotFound, error.NotDir => fail("missing checkpoint or setup file for '{s}'. Check config.json, tokenizer.json, the weight shards and any optional paths.", .{sv.model_dir}),
        error.UnsupportedArchitecture, error.InvalidConfig, error.UnsupportedQuantization, error.NotQwen35_9B, error.NotQwen4_35B_A3B, error.MissingField, error.Syntax => fail("unsupported checkpoint at '{s}'. Expected Glimmer 1.5 30B MLX (4/8-bit), Qwen4-35B-A3B, yev3 or Qwen3.5-9B MLX (4-bit) ({s}).", .{ sv.model_dir, @errorName(err) }),
        error.IncompatibleDraftModel => fail("use the matching --dflash-dir with Qwen4 or Glimmer, or --mtp-dir with Qwen3.5", .{}),
        error.IncompatibleDFlash2 => fail("invalid DFlash2 checkpoint at '{s}'. Use the supported draft or --no-dflash.", .{sv.options.dflash_dir orelse ""}),
        error.IncompatibleMtp => fail("invalid MTP checkpoint at '{s}'. Use the 4-bit Qwen3.5-9B sidecar. To disable MTP, pass --no-mtp to the launcher or omit --mtp-dir on the native binary.", .{sv.options.mtp_dir orelse ""}),
        error.UnsupportedGlimmerTemplate => fail("unsupported chat_template.jinja in '{s}'. Use a pinned Muse Glimmer 1.5 MLX snapshot.", .{sv.model_dir}),
        error.UnsupportedTokenizer => fail("unsupported tokenizer.json in '{s}'. Check the model and revision.", .{sv.model_dir}),
        error.InsufficientMemory, error.BufferCreateFailed, error.OutOfMemory => fail("insufficient memory for '{s}'. Try a shorter --max-total-tokens or fewer streams.", .{sv.model_dir}),
        else => fail("could not start '{s}' ({s})", .{ sv.model_dir, @errorName(err) }),
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const raw = try init.minimal.args.toSlice(arena);
    const argv = try arena.alloc([]const u8, raw.len);
    for (raw, argv) |src, *dst| dst.* = src;
    const out = Io.File.stdout();
    if (argv.len < 2 or cli.help(argv[1]) or cli.eq(argv[1], "help")) return out.writeStreamingAll(io, cli.overview);
    if (cli.eq(argv[1], "--version") or cli.eq(argv[1], "-V")) return out.writeStreamingAll(io, cli.version);

    if (cli.eq(argv[1], "device")) {
        if (argv.len > 2) {
            if (cli.help(argv[2])) return out.writeStreamingAll(io, "Usage  peregrine device\n\nPrint Metal device information as JSON without loading a model.\n");
            (cli.Problem{ .flag = argv[2] }).exit("device");
        }
        var device = peregrine.metal.Device.create() catch fail("cannot access the Metal GPU", .{});
        defer device.destroy();
        var arch: [64]u8 = undefined;
        const data = try std.json.Stringify.valueAlloc(arena, .{
            .architecture = device.architecture(&arch),
            .metal_budget_bytes = device.recommendedWorkingSet(),
            .qwen4_prefill = peregrine.Qwen4GpuFamily.of(&device).prefill(),
        }, .{});
        try out.writeStreamingAll(io, data);
        return out.writeStreamingAll(io, "\n");
    }

    var problem: cli.Problem = .{};
    if (cli.eq(argv[1], "serve")) {
        for (argv[2..]) |arg| if (cli.help(arg)) return out.writeStreamingAll(io, cli.serve);
        var sv = parseServeArgs(argv, &problem) catch problem.exit("serve");
        cli.verbose = sv.verbose;
        sv.model_dir = directory(io, arena, "model", sv.model_dir);
        if (sv.options.dflash_dir) |path| sv.options.dflash_dir = directory(io, arena, "DFlash2", path);
        if (sv.options.mtp_dir) |path| sv.options.mtp_dir = directory(io, arena, "MTP", path);
        peregrine.server.run(gpa, io, sv.model_dir, sv.host, sv.port, sv.options) catch |err| serveError(sv, err);
        return;
    }
    if (cli.eq(argv[1], "mtp-bench")) {
        for (argv[2..]) |arg| if (cli.help(arg)) return out.writeStreamingAll(io, cli.bench);
        var bench = parseMtpBench(argv, &problem) catch problem.exit("mtp-bench");
        bench.target_dir = directory(io, arena, "model", bench.target_dir);
        bench.mtp_dir = directory(io, arena, "MTP", bench.mtp_dir);
        return runMtpBench(gpa, arena, io, bench);
    }
    std.debug.print("peregrine: unknown command '{s}'. Try 'peregrine --help'.\n", .{argv[1]});
    std.process.exit(2);
}

fn runMtpBench(gpa: std.mem.Allocator, arena: std.mem.Allocator, io: Io, args: MtpBenchArgs) !void {
    if (try peregrine.config.detect(gpa, io, args.target_dir) != .qwen35_9b) return error.NotQwen35_9B;
    try peregrine.mtp.verifyFingerprint(gpa, io, args.mtp_dir);

    const prompt = if (args.prompt_file) |path|
        try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(4 * 1024 * 1024))
    else
        args.prompt;

    var target_repo = try peregrine.safetensors.Repository.open(gpa, io, args.target_dir);
    defer target_repo.deinit();
    var mtp_repo = try peregrine.safetensors.Repository.open(gpa, io, args.mtp_dir);
    defer mtp_repo.deinit();
    var device = try peregrine.metal.Device.create();
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();

    const target = try gpa.create(peregrine.model.DeviceModel);
    errdefer gpa.destroy(target);
    target.* = try peregrine.model.DeviceModel.upload(&device, &queue, &target_repo);
    defer {
        target.deinit();
        gpa.destroy(target);
    }

    var drafter = try peregrine.mtp.Drafter.upload(&device, &queue, target.library, &mtp_repo);
    defer drafter.deinit();

    var tok = try peregrine.tokenizer.Tokenizer.load(gpa, io, args.target_dir);
    defer tok.deinit();
    const prompt_ids = try tok.encode(gpa, prompt);
    defer gpa.free(prompt_ids);
    if (prompt_ids.len < 2) return error.EmptyInput;
    if (prompt_ids.len > peregrine.model.MAX_BATCHED_PREFILL_CHUNK_TOKENS) return error.PrefillChunkTooLarge;

    const one_hidden_bytes = try hiddenRowsBytes(1);
    const prompt_hidden_bytes = try hiddenRowsBytes(@intCast(prompt_ids.len));

    const max_seq = std.math.add(usize, prompt_ids.len, @as(usize, args.tokens) + 4) catch return error.SequenceTooLong;
    var baseline_state = try peregrine.model.ModelState.initBf16FullCaches(&device, max_seq);
    defer baseline_state.deinit();
    var spec_state = try peregrine.model.ModelState.initBf16FullCaches(&device, max_seq);
    defer spec_state.deinit();
    var mtp_state = try peregrine.mtp.State.initBf16(&device, max_seq);
    defer mtp_state.deinit();

    var baseline_next_token = try device.createSharedBuffer(@sizeOf(u32));
    defer baseline_next_token.destroy();
    var baseline_hidden = try device.createPrivateBuffer(one_hidden_bytes);
    defer baseline_hidden.destroy();
    var baseline_prompt_hidden = try device.createPrivateBuffer(prompt_hidden_bytes);
    defer baseline_prompt_hidden.destroy();

    try target.forwardPrefillBatchNextTokenAndHiddenWithPrefix(
        &device,
        &queue,
        prompt_ids,
        0,
        0,
        &baseline_state,
        null,
        baseline_next_token,
        baseline_prompt_hidden,
    );

    var baseline_gpu_ns_total: u128 = 0;
    var baseline_current = baseline_next_token.slice(u32)[0];
    var baseline_tokens: [2]u32 = undefined;
    for (&baseline_tokens, 0..) |*out_token, i| {
        const logical_pos = prompt_ids.len + i;
        const gpu_ns = try target.forwardNextTokenBf16WithPrefixAndHiddenProfiled(
            &device,
            &queue,
            baseline_current,
            @intCast(logical_pos),
            @intCast(logical_pos),
            @intCast(logical_pos + 1),
            &baseline_state,
            null,
            baseline_next_token,
            baseline_hidden,
        );
        baseline_gpu_ns_total += gpu_ns orelse 0;
        baseline_current = baseline_next_token.slice(u32)[0];
        out_token.* = baseline_current;
    }

    var spec_next_token = try device.createSharedBuffer(@sizeOf(u32));
    defer spec_next_token.destroy();
    var draft_token = try device.createSharedBuffer(@sizeOf(u32));
    defer draft_token.destroy();
    var verify_token = try device.createSharedBuffer(@sizeOf(u32));
    defer verify_token.destroy();
    var bonus_token = try device.createSharedBuffer(@sizeOf(u32));
    defer bonus_token.destroy();
    var spec_prompt_hidden = try device.createPrivateBuffer(prompt_hidden_bytes);
    defer spec_prompt_hidden.destroy();

    try target.forwardPrefillBatchNextTokenAndHiddenWithPrefix(
        &device,
        &queue,
        prompt_ids,
        0,
        0,
        &spec_state,
        null,
        spec_next_token,
        spec_prompt_hidden,
    );
    try drafter.forwardPrefill(
        &device,
        &queue,
        target,
        prompt_ids[1..],
        spec_prompt_hidden,
        &mtp_state,
        0,
        0,
    );

    const current_token = spec_next_token.slice(u32)[0];
    const logical_pos = prompt_ids.len;
    const mtp_cache_pos: u32 = @intCast(logical_pos - 1);
    const mtp_gpu_ns = try drafter.forwardDraftTokenProfiled(
        &device,
        &queue,
        target,
        current_token,
        spec_prompt_hidden,
        @intCast(prompt_ids.len - 1),
        &mtp_state,
        mtp_cache_pos,
        mtp_cache_pos,
        @intCast(mtp_cache_pos + 1),
        draft_token,
    );

    const drafted = draft_token.slice(u32)[0];
    const verify_gpu_ns = try target.forwardTwoTokenDecodeVerifierBf16WithPrefixProfiled(
        &device,
        &queue,
        .{ current_token, drafted },
        @intCast(logical_pos),
        @intCast(logical_pos),
        @intCast(logical_pos + 1),
        &spec_state,
        null,
        verify_token,
        bonus_token,
        null,
    );

    const verified = verify_token.slice(u32)[0];
    const bonus = bonus_token.slice(u32)[0];
    const first_draft_accepted = drafted == verified;
    const verify_token_matches_baseline = verified == baseline_tokens[0];
    const bonus_matches_baseline_if_accepted = first_draft_accepted and bonus == baseline_tokens[1];
    const mtp_ms = @as(f64, @floatFromInt(mtp_gpu_ns orelse 0)) / 1_000_000.0;
    const verify_ms = @as(f64, @floatFromInt(verify_gpu_ns orelse 0)) / 1_000_000.0;
    const spec_ms = mtp_ms + verify_ms;
    const baseline_ms = @as(f64, @floatFromInt(baseline_gpu_ns_total)) / 1_000_000.0;
    std.debug.print(
        \\mtp-bench
        \\  mode: two_token_verify_probe
        \\  prompt_tokens: {d}
        \\  requested_tokens: {d}
        \\  current_token: {d}
        \\  drafted_token: {d}
        \\  verifier_token: {d}
        \\  bonus_token: {d}
        \\  baseline_token_1: {d}
        \\  baseline_token_2: {d}
        \\  first_draft_accepted: {}
        \\  verify_token_matches_baseline: {}
        \\  bonus_matches_baseline_if_accepted: {}
        \\  baseline_two_decode_gpu_ms: {d:.3}
        \\  mtp_draft_gpu_ms: {d:.3}
        \\  two_token_decode_verifier_gpu_ms: {d:.3}
        \\  mtp_plus_two_token_verify_gpu_ms: {d:.3}
        \\  accepted_step_speedup_if_accepted: {d:.3}x
        \\
    , .{
        prompt_ids.len,
        args.tokens,
        current_token,
        drafted,
        verified,
        bonus,
        baseline_tokens[0],
        baseline_tokens[1],
        first_draft_accepted,
        verify_token_matches_baseline,
        bonus_matches_baseline_if_accepted,
        baseline_ms,
        mtp_ms,
        verify_ms,
        spec_ms,
        if (first_draft_accepted and spec_ms != 0) baseline_ms / spec_ms else 0,
    });
}

const hiddenRowsBytes = peregrine.model.dims.hiddenRowsBytes;
