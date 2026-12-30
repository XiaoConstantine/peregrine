const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Compile every Metal shader into peregrine.metallib and install it.
    const install_metallib = addMetallib(b);
    b.getInstallStep().dependOn(&install_metallib.step);

    // The installed metallib path, baked into the binary so the runtime can
    // load its default library without a CLI flag.
    const options = b.addOptions();
    const metallib_path = b.allocator.dupeZ(u8, b.getInstallPath(.lib, "peregrine.metallib")) catch @panic("oom");
    options.addOption([:0]const u8, "metallib_path", metallib_path);
    options.addOption(bool, "metal_tests", b.option(bool, "metal-tests", "Allow unit tests to open a Metal device (default true)") orelse true);
    const speech = b.option(bool, "speech", "Build the local audio codec and Apple speech helper for Glimmer") orelse false;
    const speech_helper = if (speech) blk: {
        const swift = b.addSystemCommand(&.{ "xcrun", "--sdk", "macosx", "swiftc", "-swift-version", "6", "-O", "-parse-as-library", "-module-name", "PeregrineSpeech" });
        swift.addFileArg(b.path("src/server/glimmer_speech.swift"));
        swift.addArg("-o");
        const helper = swift.addOutputFileArg("peregrine-speech");
        b.getInstallStep().dependOn(&b.addInstallBinFile(helper, "peregrine-speech").step);
        break :blk helper;
    } else null;
    options.addOption([]const u8, "speech_helper", if (speech) b.getInstallPath(.bin, "peregrine-speech") else "");
    // Text-only builds have no Python dependency. Vision builds use one
    // explicitly supplied interpreter and its package directory at runtime.
    const py = if (b.option([]const u8, "vision-python", "Absolute Python executable with MLX, NumPy and Pillow")) |bin|
        VisionPython.detect(b, bin)
    else
        null;
    options.addOption(bool, "glimmer_vision", py != null);
    options.addOption([:0]const u8, "vision_home", b.allocator.dupeZ(u8, if (py) |p| p.home else "") catch @panic("oom"));
    options.addOption([:0]const u8, "vision_packages", b.allocator.dupeZ(u8, if (py) |p| p.packages else "") catch @panic("oom"));
    // Library module (the package surface). It owns the Objective-C Metal
    // bridge and links the Apple frameworks; consumers get them transitively.
    const mod = b.addModule("peregrine", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMetalRuntime(b, mod, options);
    if (py) |p| p.link(b, mod);

    // The CLI executable.
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "peregrine", .module = mod },
        },
    });
    // Keep the revision on the CLI module so changing HEAD does not rebuild
    // the Metal runtime or make a Git checkout necessary for source archives.
    const cli = b.addOptions();
    var git_status: u8 = 0;
    const rev = b.runAllowFail(&.{ "git", "--git-dir", b.pathFromRoot(".git"), "rev-parse", "--short=7", "HEAD" }, &git_status, .ignore) catch "";
    cli.addOption([]const u8, "revision", std.mem.trim(u8, rev, " \r\n"));
    cli.addOption([]const u8, "version", @import("build.zig.zon").version);
    exe_mod.addOptions("cli_options", cli);
    const exe = b.addExecutable(.{
        .name = "peregrine",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    // `zig build run`
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    const run_step = b.step("run", "Run the peregrine CLI");
    run_step.dependOn(&run_cmd.step);

    // Time uncached prefill and greedy decode separately, without HTTP.
    const gl_bench_mod = b.createModule(.{
        .root_source_file = b.path("src/glimmer_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMetalRuntime(b, gl_bench_mod, options);
    const gl_bench = b.addExecutable(.{ .name = "glimmer-bench", .root_module = gl_bench_mod });
    const gl_run_bench = b.addRunArtifact(gl_bench);
    const gl_install_bench = b.addInstallArtifact(gl_bench, .{});
    gl_install_bench.step.dependOn(&install_metallib.step);
    const guard_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    guard_mod.addCSourceFile(.{ .file = b.path("src/guard_memory.c"), .flags = &.{ "-Wall", "-Wextra" } });
    const guard = b.addExecutable(.{ .name = "guard-memory", .root_module = guard_mod });
    const install_glimmer = b.step("install-bench-glimmer", "Install the Glimmer benchmark and memory guard");
    install_glimmer.dependOn(&gl_install_bench.step);
    install_glimmer.dependOn(&b.addInstallArtifact(guard, .{}).step);
    gl_run_bench.step.dependOn(&install_metallib.step);
    if (b.args) |args| gl_run_bench.addArgs(args);
    b.step("bench-glimmer", "Benchmark uncached Glimmer prefill and greedy decode").dependOn(&gl_run_bench.step);

    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/qwen4_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMetalRuntime(b, bench_mod, options);
    const bench = b.addExecutable(.{ .name = "qwen4-bench", .root_module = bench_mod });
    const run_bench = b.addRunArtifact(bench);
    const install_bench = b.addInstallArtifact(bench, .{});
    install_bench.step.dependOn(&install_metallib.step);
    b.step("install-bench-qwen4", "Install the Qwen4 benchmark").dependOn(&install_bench.step);
    run_bench.step.dependOn(&install_metallib.step);
    if (b.args) |args| run_bench.addArgs(args);
    b.step("bench-qwen4", "Benchmark uncached Qwen4 prefill and greedy decode").dependOn(&run_bench.step);

    const chain_mod = b.createModule(.{
        .root_source_file = b.path("src/chain_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMetalRuntime(b, chain_mod, options);
    const chain_bench = b.addExecutable(.{ .name = "qwen4-chain", .root_module = chain_mod });
    const install_chain = b.addInstallArtifact(chain_bench, .{});
    install_chain.step.dependOn(&install_metallib.step);
    b.step("bench-chain", "Build the isolated oracle verifier").dependOn(&install_chain.step);

    const draft_mod = b.createModule(.{
        .root_source_file = b.path("src/draft_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMetalRuntime(b, draft_mod, options);
    const draft_bench = b.addExecutable(.{ .name = "qwen4-draft", .root_module = draft_mod });
    const install_draft = b.addInstallArtifact(draft_bench, .{});
    install_draft.step.dependOn(&install_metallib.step);
    b.step("bench-draft", "Build the DFlash2 benchmark").dependOn(&install_draft.step);

    const spec_mod = b.createModule(.{
        .root_source_file = b.path("src/spec_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addMetalRuntime(b, spec_mod, options);
    const spec_bench = b.addExecutable(.{ .name = "qwen4-spec", .root_module = spec_mod });
    const install_spec = b.addInstallArtifact(spec_bench, .{});
    install_spec.step.dependOn(&install_metallib.step);
    b.step("bench-spec", "Build the live Qwen4 speculation benchmark").dependOn(&install_spec.step);

    // `zig build fmt-check`
    const fmt = b.addFmt(.{ .paths = &.{ "src", "build.zig" }, .check = true });
    const fmt_step = b.step("fmt-check", "Check Zig formatting");
    fmt_step.dependOn(&fmt.step);

    // `zig build check` (compile only, no install)
    const check_step = b.step("check", "Compile-check without installing");
    check_step.dependOn(&exe.step);
    check_step.dependOn(&bench.step);
    check_step.dependOn(&gl_bench.step);
    check_step.dependOn(&guard.step);
    check_step.dependOn(&chain_bench.step);
    check_step.dependOn(&draft_bench.step);
    check_step.dependOn(&spec_bench.step);

    // `zig build test`
    const unit_tests = b.addTest(.{
        .root_module = mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const cli_tests = b.addTest(.{
        .root_module = exe_mod,
    });
    const run_cli_tests = b.addRunArtifact(cli_tests);
    const test_step = b.step("test", "Run Zig unit tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_cli_tests.step);
    // Request-local proposal tests have no runtime, model or GPU dependency.
    const spec_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/model/qwen4/prompt_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const spec_step = b.step("test-spec", "Check speculative prompt lookup and edit learning");
    spec_step.dependOn(&b.addRunArtifact(spec_tests).step);
    const runtime_context_test_files = [_][]const u8{
        "src/model_unit_tests.zig",
    };
    for (runtime_context_test_files) |file| {
        const runtime_test_mod = b.createModule(.{
            .root_source_file = b.path(file),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        addMetalRuntime(b, runtime_test_mod, options);
        if (py) |p| p.link(b, runtime_test_mod);
        const runtime_tests = b.addTest(.{
            .root_module = runtime_test_mod,
        });
        const run_runtime_tests = b.addRunArtifact(runtime_tests);
        // GPU kernel tests load the installed metallib.
        run_runtime_tests.step.dependOn(&install_metallib.step);
        test_step.dependOn(&run_runtime_tests.step);
    }

    // `zig build script-check`
    const script_check_step = b.step("script-check", "Test the launcher and syntax-check helper scripts");
    for ([_][]const u8{ "scripts/run-qwen35", "scripts/run-qwen4", "scripts/run-yev3" }) |path| {
        const check = b.addSystemCommand(&.{ "bash", "-n" });
        check.addFileArg(b.path(path));
        script_check_step.dependOn(&check.step);
    }
    const launcher = b.addSystemCommand(&.{ "python3", "-IB" });
    launcher.addFileArg(b.path("scripts/check-launcher"));
    script_check_step.dependOn(&launcher.step);
    const single_check = b.addSystemCommand(&.{ "python3", "-IB" });
    single_check.addFileArg(b.path("scripts/check-glimmer-single"));
    single_check.addArg("selftest");
    script_check_step.dependOn(&single_check.step);
    if (py) |p| {
        const images = b.addSystemCommand(&.{ p.executable, "-IB" });
        images.addFileArg(b.path("scripts/check-glimmer-vision"));
        images.addArg("selftest");
        script_check_step.dependOn(&images.step);
    }
    if (speech_helper) |helper| {
        const audio = b.addSystemCommand(&.{ "python3", "-IB" });
        audio.addFileArg(b.path("scripts/check-glimmer-speech"));
        audio.addArg("selftest");
        audio.addFileArg(helper);
        script_check_step.dependOn(&audio.step);

        // Optional integration test, neither installs nor serves Glimmer.
        // CI above must also run on hosts without a TinyASR cache.
        const probe_opts = b.addOptions();
        probe_opts.addOptionPath("speech_helper", helper);
        probe_opts.addOption(bool, "glimmer_vision", false);
        probe_opts.addOption(bool, "metal_tests", false);
        const probe = b.createModule(.{
            .root_source_file = b.path("src/check_dictation.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .link_libc = true,
        });
        probe.addOptions("build_options", probe_opts);
        probe.addCSourceFile(.{ .file = b.path("src/model/tokenizer.m"), .flags = &.{} });
        probe.linkFramework("Foundation", .{});
        const dictation = b.addSystemCommand(&.{ "python3", "-IB" });
        dictation.addFileArg(b.path("scripts/check-tinyasr"));
        dictation.addArtifactArg(b.addExecutable(.{ .name = "check-dictation", .root_module = probe }));
        if (b.args) |args| dictation.addArgs(args);
        b.step("check-dictation", "Test installed TinyASR with synthetic speech on loopback").dependOn(&dictation.step);
    }
    const guard_test = b.addSystemCommand(&.{ "python3", "-IB" });
    guard_test.addFileArg(b.path("scripts/check-guard-memory"));
    guard_test.addArtifactArg(guard);
    script_check_step.dependOn(&guard_test.step);
    for ([_][]const u8{
        "scripts/bench-glimmer-code",
        "scripts/bench-glimmer-screen",
        "scripts/check-glimmer",
        "scripts/check-glimmer-ssd",
        "scripts/check-glimmer-pool",
        "scripts/check-glimmer-inputs",
        "scripts/check-glimmer-systemone",
        "scripts/check-glimmer-vision",
        "scripts/check-glimmer-speech",
        "scripts/check-tinyasr",
        "scripts/tinyasr_setup.py",
        "src/model/glimmer/vision.py",
        "src/model/glimmer/testdata/assistant.py",
        "src/model/glimmer/testdata/golden.py",
        "scripts/check-qwen4-spec",
        "scripts/check-qwen4-batching",
        "scripts/check-qwen4-generation",
        "scripts/check-qwen4-wide",
        "scripts/check-systemone",
        "scripts/check-server",
        "scripts/yev3_to_mlx4.py",
    }) |path| {
        const check = b.addSystemCommand(&.{ "python3", "-IB", "-c", "import ast,sys; ast.parse(open(sys.argv[1]).read())" });
        check.addFileArg(b.path(path));
        script_check_step.dependOn(&check.step);
    }

    // `zig build ci` = fmt-check + tests + compile + script checks + metallib
    const ci_step = b.step("ci", "fmt-check, test, compile, script-check, and build metallib");
    ci_step.dependOn(fmt_step);
    ci_step.dependOn(test_step);
    ci_step.dependOn(spec_step);
    ci_step.dependOn(check_step);
    ci_step.dependOn(script_check_step);
    ci_step.dependOn(&install_metallib.step);
}

const VisionPython = struct {
    executable: []const u8,
    home: []const u8,
    packages: []const u8,
    include: []const u8,
    libdir: []const u8,
    library: []const u8,

    fn detect(b: *std.Build, bin: []const u8) VisionPython {
        if (!std.fs.path.isAbsolute(bin)) @panic("-Dvision-python needs an absolute path");
        const info = b.run(&.{
            bin, "-IB", "-c",
            \\import sys, sysconfig as c
            \\assert sys.version_info >= (3, 11), "vision requires Python 3.11 or newer"
            \\print(sys.base_prefix)
            \\print(c.get_path('purelib'))
            \\print(c.get_path('include'))
            \\print(c.get_config_var('LIBDIR'))
            \\print('python' + c.get_config_var('VERSION') + sys.abiflags)
        });
        var it = std.mem.tokenizeScalar(u8, info, '\n');
        return .{ .executable = bin, .home = it.next().?, .packages = it.next().?, .include = it.next().?, .libdir = it.next().?, .library = it.next().? };
    }

    fn link(py: VisionPython, b: *std.Build, mod: *std.Build.Module) void {
        mod.addSystemIncludePath(.{ .cwd_relative = py.include });
        mod.addLibraryPath(.{ .cwd_relative = py.libdir });
        mod.addRPath(.{ .cwd_relative = py.libdir });
        mod.linkSystemLibrary(py.library, .{ .use_pkg_config = .no });
        mod.addCSourceFile(.{ .file = b.path("src/model/glimmer/vision.c"), .flags = &.{ "-Wall", "-Wextra" } });
    }
};

fn addMetalRuntime(b: *std.Build, mod: *std.Build.Module, options: *std.Build.Step.Options) void {
    mod.addIncludePath(b.path("src/runtime"));
    mod.addCSourceFile(.{ .file = b.path("src/runtime/bridge.m"), .flags = &.{} });
    mod.addCSourceFile(.{ .file = b.path("src/runtime/sparse.m"), .flags = &.{} });
    mod.addCSourceFile(.{ .file = b.path("src/model/tokenizer.m"), .flags = &.{} });
    mod.linkFramework("Foundation", .{});
    mod.linkFramework("Metal", .{});
    mod.addOptions("build_options", options);
}

/// Compile every `shaders/*.metal` to AIR and link them into
/// `peregrine.metallib`, returning the install step for the linked library.
fn addMetallib(b: *std.Build) *std.Build.Step.InstallFile {
    const shaders = [_][]const u8{
        "fill",
        "linear",
        "linear_decode",
        "rmsnorm",
        "embedding",
        "rope",
        "attention",
        "attention_decode",
        "gated_delta",
        "conv1d",
        "gated_norm",
        "elementwise",
        "layout",
        "argmax",
        "mlx_gemm",
        "glimmer",
        "glimmer_dflash",
        "glimmer_linear",
        "glimmer_nax",
        "glimmer_prefill",
        "glimmer_prefill_nax",
        "glimmer_attention",
        "qwen4_linear",
        "qwen4_hyper",
        "qwen4_moe",
        "qwen4_gdn",
        "qwen4_dflash",
        "qwen4_attn",
        "qwen4_ple",
        "qwen4_head",
        "qwen4_prefill",
        "qwen4_prefill_nax",
        "qwen4_nax_gemm",
        "qwen4_verify_nax",
        "qwen4_prefill_nax_attn",
        "qwen4_prefill_attn",
        "qwen4_prefill_fused_attn",
        "qwen4_sparse_attn",
    };

    // Command Line Tools can be selected even when full Xcode has Metal; the
    // shader build then uses Xcode, as scripts/run-qwen4 does.
    const xcode: ?[]const u8 = if (@import("builtin").os.tag == .macos and
        b.graph.environ_map.get("DEVELOPER_DIR") == null and
        std.mem.startsWith(u8, b.run(&.{ "xcode-select", "-p" }), "/Library/Developer/CommandLineTools"))
        "/Applications/Xcode.app/Contents/Developer"
    else
        null;
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib" });
    if (xcode) |dir| link.setEnvironmentVariable("DEVELOPER_DIR", dir);
    for (shaders) |name| {
        // No -ffast-math: correctness first. IEEE compliance keeps kernel
        // outputs faithful enough to match the MLX baseline token-for-token.
        const compile = b.addSystemCommand(&.{
            "xcrun", "-sdk", "macosx", "metal", "-c", "-O3", "-I", "shaders",
        });
        if (xcode) |dir| compile.setEnvironmentVariable("DEVELOPER_DIR", dir);
        compile.addFileArg(b.path(b.fmt("shaders/{s}.metal", .{name})));
        // The cache sees only file arguments: the compiler's depfile names
        // every included header, so editing one rebuilds the shader.
        compile.addArgs(&.{ "-MMD", "-MF" });
        _ = compile.addDepFileOutputArg(b.fmt("{s}.d", .{name}));
        if (std.mem.startsWith(u8, name, "qwen4") or std.mem.startsWith(u8, name, "glimmer")) {
            // Metal defaults to fast math; MLX builds its kernels without it,
            // so our ports keep its rounding and summation order.
            compile.addArg("-fno-fast-math");
        }
        const air = compile.addPrefixedOutputFileArg("-o", b.fmt("{s}.air", .{name}));
        link.addFileArg(air);
    }
    const metallib = link.addPrefixedOutputFileArg("-o", "peregrine.metallib");
    return b.addInstallLibFile(metallib, "peregrine.metallib");
}
