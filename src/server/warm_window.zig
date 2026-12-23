// The M5 Ultra starts dropping idle allocations after about a second.
// Space refreshes well inside that interval, even on a coalesced timer.
// Neither a timer tick nor an early wakeup extends the window.
const std = @import("std");

pub const WarmWindow = struct {
    pub const interval = 700 * std.time.ns_per_ms;
    const typing = 6 * std.time.ns_per_s;

    until: u64 = 0,
    next: u64 = 0,

    pub fn afterWork(self: *WarmWindow, t: u64, seconds: u32) void {
        self.until = @max(self.until, t + std.time.ns_per_s * @as(u64, seconds));
        self.next = t + interval;
    }

    pub fn hint(self: *WarmWindow, t: u64) void {
        self.until = @max(self.until, t + typing);
    }

    // Null means sleep indefinitely. Zero means refresh now, including
    // on the first keystroke after the model has gone cold.
    pub fn delay(self: WarmWindow, t: u64) ?u64 {
        if (t >= self.until or self.next >= self.until) return null;
        return self.next -| t;
    }
};
