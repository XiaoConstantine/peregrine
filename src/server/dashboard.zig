//! Shared dashboard routes. Polling never holds an engine lock while
//! aggregating, serializing, or writing to a socket.
const std = @import("std");
const api = @import("../api/error.zig");
const metrics = @import("metrics.zig");
const http = std.http;

const no_store = [_]http.Header{.{ .name = "cache-control", .value = "no-store" }};
const json_headers = api.json_ct ++ no_store;
const html_headers = api.cors_headers ++ no_store ++ [_]http.Header{
    .{ .name = "content-type", .value = "text/html; charset=utf-8" },
};

pub fn serveGet(req: *http.Server.Request, path: []const u8, gpa: std.mem.Allocator, ctx: anytype) !bool {
    // An idle browser socket must not hold the server's last connection slot.
    if (ctx.status.settings.dashboard and std.mem.eql(u8, path, "/dashboard")) {
        try req.respond(@embedFile("dashboard.html"), .{ .keep_alive = false, .extra_headers = &html_headers });
        return true;
    }
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    if (std.mem.eql(u8, path, "/v1/metrics")) {
        const live = ctx.dashboardSnapshot();
        try metrics.renderMetricsSnapshot(&out, gpa, ctx.metrics.totals(), ctx.metrics.recent(), live);
    } else if (std.mem.eql(u8, path, "/v1/metrics/history")) {
        var buf: [metrics.HISTORY_CAPACITY]metrics.RequestMetricsRecord = undefined;
        const n = ctx.metrics.snapshotHistory(&buf);
        try metrics.renderMetricsHistory(&out, gpa, buf[0..n]);
    } else return false;
    try req.respond(out.items, .{ .keep_alive = false, .extra_headers = &json_headers });
    return true;
}
