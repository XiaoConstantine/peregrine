//! Shared dashboard data. Polling never holds an engine lock while
//! aggregating, serializing, or writing to a socket.
const std = @import("std");
const api = @import("../api/error.zig");
const metrics = @import("metrics.zig");
const http = std.http;

const no_store = [_]http.Header{.{ .name = "cache-control", .value = "no-store" }};
const json_headers = api.json_ct ++ no_store;

pub fn serveGet(req: *http.Server.Request, path: []const u8, gpa: std.mem.Allocator, ctx: anytype) !bool {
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
