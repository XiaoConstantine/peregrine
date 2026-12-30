//! Presentation and argument diagnostics for the native, local-checkpoint CLI.
const std = @import("std");
const build = @import("cli_options");

const release = if (std.mem.eql(u8, build.version, "0.0.0")) "dev" else build.version;
pub const version = "Peregrine " ++ release ++ (if (build.revision.len == 0) "" else " (" ++ build.revision ++ ")") ++ "\n";
pub const overview =
    \\Peregrine   Local inference on Apple Silicon
    \\
    \\  peregrine serve DIR [options]         Serve a local MLX checkpoint
    \\  peregrine device                      Show Metal and Qwen4 support as JSON
    \\  peregrine mtp-bench DIR MTP_DIR      Benchmark Qwen3.5 speculative decode
    \\
    \\Quick start
    \\  peregrine serve /path/to/checkpoint
    \\  peregrine serve --help
    \\
    \\Use ./peregrine in the source checkout for automatic setup and model downloads.
    \\Use --version for the build ID.
    \\
;

pub const serve =
    \\Usage  peregrine serve DIR [options]
    \\
    \\Serve a local Muse Glimmer, Qwen4, yev3 or Qwen3.5 MLX checkpoint in the foreground.
    \\Pass DIR directly or with --model-dir DIR. For named models and downloads
    \\use the source launcher, e.g. ./peregrine serve --model qwen4.
    \\After Ready, open the printed URL. Press Ctrl+C to stop the server.
    \\
    \\Network
    \\  --verbose                     Include detailed startup diagnostics (off)
    \\  --no-webui                    Disable browser pages (normally enabled)
    \\  --host IP                     Bind address (127.0.0.1)
    \\  --port N                      HTTP port (8080, 0 chooses a free port)
    \\  --max-active-connections N    Connection limit (32)
    \\  --socket-timeout-s N          Timeout, e.g. 30s or 2m (30s, max 1h)
    \\
    \\Generation
    \\  --max-total-tokens N          Prompt plus output (Glimmer 272K, Qwen4 128K, Qwen3.5 8K)
    \\  --max-new-tokens N            Output cap, subject to remaining context (4096)
    \\  --default-new-tokens N        Limit if omitted (defaults to --max-new-tokens)
    \\  --prefix-cache-tokens N       Reuse prompt prefixes (Glimmer/Qwen4 auto, Qwen3.5 8K)
    \\
    \\Glimmer
    \\  --glimmer-decode MODE         auto (M5 8-bit uses nax), mlx (single-row reference), nax
    \\  --glimmer-max-batch N         Concurrent streams with independent KV (1 to 8, default 1)
    \\  --glimmer-kv-pool-tokens N    Shared 8-bit BF16 global KV budget (off, multiples of 2048)
    \\  --glimmer-share-prefix        Copy matching Q8 prompt tiles between slots (off, M5)
    \\  --glimmer-pack-decisions     Pack up to 16 questions (off, experimental 8-bit M5)
    \\  --glimmer-speech [LOCALE]    Local speech (off). TinyASR auto-detects English or Chinese
    \\  --glimmer-speech-engine NAME tinyasr (default, run ./peregrine setup --tinyasr) or apple (installed locale)
    \\  --glimmer-vision             Accept inline PNG/JPEG images (8-bit Glimmer, off)
    \\  --glimmer-cache-retries      Reuse unsampled logits on identical prompts (off, 8-bit M5)
    \\  --glimmer-tiled               Experimental Q8 tiles and wider prompt copies on M5 (off)
    \\  --glimmer-combined-draft      Share Q8 DFlash2 projections (off, nax with 2 to 8 streams)
    \\  --glimmer-reject-dir DIR      Save invalid model replies privately (off, 64 files / 64 MiB)
    \\
    \\Glimmer, Qwen4 and yev3
    \\  --max-thinking-tokens N       Close thinking early to leave room for the answer (auto)
    \\  --drop-reasoning-history      Omit prior reasoning from agent prompts (off)
    \\  --base-seed N                 Derive sampling seeds per prompt (default random)
    \\  --keep-warm N                 M5 Ultra idle window (15s, 0 to 60m)
    \\  --no-warm-on-type             Disable chat typing hints
    \\  --no-dflash                   Disable the cached DFlash2 draft
    \\  --dflash-dir DIR              Use a specific DFlash2 snapshot (yev3 opts in)
    \\  --prefix-cache-dir DIR        SSD cache (off, only Glimmer persists on restart)
    \\  --prefix-cache-disk-gib N     SSD quota when enabled (32G)
    \\
    \\Qwen4 and yev3
    \\  --thinking-transition TEXT    End capped or looping thoughts with this text (off)
    \\  --sample-thinking             Use the model sampling preset for thinking requests (off)
    \\  --tool-loop-threshold N       Keep two copies and sample after N identical tool turns (0 off, N >= 2)
    \\  --loop-log FILE               Save sensitive replies on guard hits to a new file (off)
    \\  --qwen4-max-batch N           Stream limit, 1 to 128 (auto, up to 8)
    \\
    \\Qwen3.5
    \\  --agent-optimized             64K context, 24K cache
    \\  --mtp-dir DIR                 Enable a matching MTP draft (off)
    \\  --prefill-chunk-tokens N      Tokens per chunk (1600)
    \\  --prefill-chunk-group N       Chunks per group (10)
    \\  --prewarm-prompt-file FILE   Prewarm a text prompt at startup (off)
    \\  --prewarm-request-file FILE  Prewarm a chat request at startup (off)
    \\  --prefix-state-file FILE     Saved warmup state (in ~/.cache/peregrine)
    \\  --no-prefix-state            Disable warmup persistence
    \\
    \\Token counts accept K (1024) and M (1048576). Glimmer and Qwen4 support up to 1M
    \\tokens when memory allows. --max-context is an alias for --max-total-tokens.
    \\Set --prefix-cache-tokens 1 to disable Glimmer or Qwen4 prefix reuse.
    \\
    \\  peregrine serve ./my-model --port 8081 --max-total-tokens 64K
    \\
;

pub const bench =
    \\Usage  peregrine mtp-bench TARGET_DIR MTP_DIR [options]
    \\
    \\  --prompt TEXT        Benchmark a text prompt
    \\  --prompt-file FILE   Read the prompt from a file
    \\  --tokens N           Tokens to generate (32, minimum 3)
    \\
;

pub fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

pub fn help(arg: []const u8) bool {
    return eq(arg, "-h") or eq(arg, "--help");
}

pub const Problem = struct {
    reason: []const u8 = "unknown option",
    flag: []const u8 = "",
    value: ?[]const u8 = null,

    pub fn fail(self: *Problem, reason: []const u8) error{Usage} {
        self.* = .{ .reason = reason };
        return error.Usage;
    }

    pub fn exit(self: Problem, command: []const u8) noreturn {
        std.debug.print("peregrine: {s}", .{self.reason});
        if (self.flag.len > 0) std.debug.print(" {s}", .{self.flag});
        if (self.value) |v| std.debug.print(" (got '{s}')", .{v});
        std.debug.print("\nTry 'peregrine {s} --help'.\n", .{command});
        std.process.exit(2);
    }
};

/// Checked multiplication keeps a large input from wrapping to a small budget.
/// Units are specific to the option: e.g. a port cannot take a token suffix.
pub fn number(comptime T: type, flag: []const u8, raw: []const u8) error{BadNumber}!T {
    if (raw.len == 0) return error.BadNumber;
    var text = raw;
    var factor: u64 = 1;
    const unit = std.ascii.toLower(raw[raw.len - 1]);
    if (std.mem.endsWith(u8, flag, "-tokens") or eq(flag, "--max-context")) {
        if (unit == 'k' or unit == 'm') {
            factor = if (unit == 'k') 1024 else 1024 * 1024;
            text = text[0 .. text.len - 1];
        }
    } else if ((eq(flag, "--socket-timeout-s") or eq(flag, "--keep-warm")) and (unit == 's' or unit == 'm')) {
        factor = if (unit == 's') 1 else 60;
        text = text[0 .. text.len - 1];
    } else if (eq(flag, "--prefix-cache-disk-gib") and unit == 'g') {
        text = text[0 .. text.len - 1];
    }
    const n = std.fmt.parseInt(u64, text, 10) catch return error.BadNumber;
    const scaled = std.math.mul(u64, n, factor) catch return error.BadNumber;
    return std.math.cast(T, scaled) orelse error.BadNumber;
}

test "units apply to their options and overflow is never truncated" {
    const expect = std.testing.expect;
    try expect(try number(u32, "--max-total-tokens", "128K") == 131072);
    try expect(try number(u32, "--max-context", "1m") == 1048576);
    try expect(try number(u32, "--socket-timeout-s", "2m") == 120);
    try expect(try number(u32, "--prefix-cache-disk-gib", "32G") == 32);
    try std.testing.expectError(error.BadNumber, number(u16, "--port", "8k"));
    try std.testing.expectError(error.BadNumber, number(u32, "--max-new-tokens", "4096M"));
    try std.testing.expectError(error.BadNumber, number(usize, "--max-total-tokens", "18446744073709551615k"));
}

pub var verbose = false;

pub fn log(comptime level: std.log.Level, comptime scope: @EnumLiteral(), comptime format: []const u8, args: anytype) void {
    if (verbose or scope != .peregrine_serve) return std.log.defaultLog(level, scope, format, args);
    switch (level) {
        .warn => std.debug.print("Warning: " ++ format ++ "\n", args),
        .err => std.debug.print("peregrine: " ++ format ++ "\n", args),
        .info => if (comptime std.mem.startsWith(u8, format, "prewarm") or std.mem.startsWith(u8, format, "trace:")) std.debug.print(format ++ "\n", args),
        .debug => {},
    }
}
