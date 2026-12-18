//! A fixed set of embedded assets, independent of the launch directory.
const std = @import("std");
const http = std.http;
const eql = std.mem.eql;

fn acceptsHtml(accept: []const u8) bool {
    var types = std.mem.tokenizeScalar(u8, accept, ',');
    while (types.next()) |entry| {
        var parts = std.mem.tokenizeScalar(u8, entry, ';');
        const mime = parts.next() orelse continue;
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, mime, " \t"), "text/html")) continue;
        while (parts.next()) |p| {
            const param = std.mem.trim(u8, p, " \t");
            if (std.ascii.startsWithIgnoreCase(param, "q=")) {
                return (std.fmt.parseFloat(f32, param[2..]) catch 0) > 0;
            }
        }
        return true;
    }
    return false;
}

// Assemble the shared header controls at compile time.
fn page(comptime source: []const u8) []const u8 {
    const slot = "<!-- server controls -->";
    const i = comptime std.mem.indexOf(u8, source, slot) orelse @compileError("missing server controls");
    return source[0..i] ++ @embedFile("ui/server.html") ++ source[i + slot.len ..];
}

pub fn serve(req: *http.Server.Request, path: []const u8, dashboard: bool) !bool {
    if (dashboard) {
        if (eql(u8, path, "/dashboard") or eql(u8, path, "/dashboard/")) {
            return send(req, "text/html", page(@embedFile("dashboard/index.html")));
        }
        if (eql(u8, path, "/dashboard/style.css")) return send(req, "text/css", @embedFile("dashboard/style.css"));
        if (eql(u8, path, "/dashboard/app.js")) return send(req, "text/javascript", @embedFile("dashboard/app.js"));
    }
    if (eql(u8, path, "/ui/base.css")) return send(req, "text/css", @embedFile("ui/base.css"));
    if (eql(u8, path, "/ui/base.js")) return send(req, "text/javascript", @embedFile("ui/base.js"));
    if (eql(u8, path, "/")) {
        // The root doubles as a plain health probe. A wildcard Accept (curl)
        // must not opt existing clients into the browser application.
        var it = req.iterateHeaders();
        while (it.next()) |header| {
            if (std.ascii.eqlIgnoreCase(header.name, "accept") and acceptsHtml(header.value)) break;
        } else return false;
    } else if (eql(u8, path, "/chat/style.css")) {
        return send(req, "text/css", @embedFile("chat/style.css"));
    } else if (eql(u8, path, "/chat/app.js")) {
        return send(req, "text/javascript", @embedFile("chat/app.js"));
    } else if (eql(u8, path, "/chat/falcon.svg")) {
        return send(req, "image/svg+xml", @embedFile("chat/falcon.svg"));
    } else if (!eql(u8, path, "/chat") and !eql(u8, path, "/chat/")) return false;
    return send(req, "text/html", page(@embedFile("chat/index.html")));
}

fn send(req: *http.Server.Request, comptime mime: []const u8, content: []const u8) !bool {
    const headers = [_]http.Header{
        .{ .name = "content-type", .value = mime ++ "; charset=utf-8" },
        .{ .name = "content-security-policy", .value = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'" },
        .{ .name = "x-content-type-options", .value = "nosniff" },
        .{ .name = "referrer-policy", .value = "no-referrer" },
        .{ .name = "cache-control", .value = "no-store" },
        .{ .name = "vary", .value = "Accept" },
    };
    // Do not leave a browser's idle asset sockets in the inference slot pool.
    try req.respond(content, .{ .keep_alive = false, .extra_headers = &headers });
    return true;
}

test "the root requires an explicit browser Accept header" {
    try std.testing.expect(acceptsHtml("text/html,application/xhtml+xml,*/*;q=0.8"));
    try std.testing.expect(acceptsHtml("text/plain;q=0.2, Text/HTML; q=0.7"));
    try std.testing.expect(!acceptsHtml("application/json, */*"));
    try std.testing.expect(!acceptsHtml("text/html; q=0.0"));
    try std.testing.expect(!acceptsHtml("application/text/html"));
}
