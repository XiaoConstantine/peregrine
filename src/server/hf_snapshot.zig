//! Resolve an already downloaded Hugging Face snapshot. Never accesses the network.
const std = @import("std");

fn env(comptime key: [:0]const u8) ?[]const u8 {
    const value = std.mem.span(std.c.getenv(key) orelse return null);
    return if (value.len == 0) null else value;
}

pub fn path(gpa: std.mem.Allocator, io: std.Io, snapshot: []const u8) ![]u8 {
    // Same precedence as scripts/peregrine_setup.py. Resolve relative
    // cache roots once, before handing the directory to the weight loader.
    const bases = .{
        .{ "HF_HUB_CACHE", "" },
        .{ "HUGGINGFACE_HUB_CACHE", "" },
        .{ "HF_HOME", "hub" },
        .{ "XDG_CACHE_HOME", "huggingface/hub" },
        .{ "HOME", ".cache/huggingface/hub" },
    };
    inline for (bases) |base| {
        if (env(base[0])) |root| {
            const cwd = if (std.fs.path.isAbsolute(root)) null else try std.process.currentPathAlloc(io, gpa);
            defer if (cwd) |buf| gpa.free(buf);
            return std.fs.path.join(gpa, &.{ cwd orelse "", root, base[1], snapshot });
        }
    }
    return error.NoCacheDirectory;
}
