//! Runtime serving optimizations for lane_host_run and lane_host_fill (B4 arrival coalescing, B5 burst drafting).
const std = @import("std");
const lanes = @import("lanes");
const LaneHost = @import("lane_host.zig").LaneHost;
const fill = @import("lane_host_fill.zig");

/// Maximum rows filled during an idle-entry burst of multiple queued long prompts before decoding.
pub const long_burst_max_rows: u64 = 16384;

/// Maximum nanoseconds an idle engine waits for concurrent in-flight HTTP requests to finish tokenizing.
pub const coalesce_max_ns: i96 = 4 * std.time.ns_per_ms;

/// Streams whose prompt last row was absorbed during a burst and whose initial draft hold will run in one batch.
pub const DeferredDrafts = struct {
    streams: [lanes.Engine.max_together]*lanes.Stream = undefined,
    len: usize = 0,

    pub fn push(d: *DeferredDrafts, h: *LaneHost, s: *lanes.Stream) void {
        if (d.len == d.streams.len) d.flush(h);
        d.streams[d.len] = s;
        d.len += 1;
    }

    pub fn flush(d: *DeferredDrafts, h: *LaneHost) void {
        if (d.len == 0) return;
        h.core.draftOpened(d.streams[0..d.len]);
        d.len = 0;
    }
};

/// Count of admitted filling jobs whose remaining/total prompt exceeds `Share.short_rows`.
pub fn longCount(h: *const LaneHost) usize {
    var n: usize = 0;
    for (h.filling.items) |j| if (!fill.short(j)) {
        n += 1;
    };
    return n;
}

/// Waits briefly on an idle engine while peer HTTP workers are actively preparing requests; 0 ns for solo 1u.
pub fn coalesceArrivals(h: *LaneHost) void {
    if (!h.runtime_opt) return;
    const arriving = h.arriving orelse return;
    if (h.core.activeCount() != 0 or h.filling.items.len != 0) return;
    if (arriving.load(.acquire) <= 0) return;
    h.lock();
    defer h.unlock();
    const lanes_now = @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
    if (h.queued.items.len == 0 or h.queued.items.len + h.admitted.items.len >= lanes_now) return;
    if (h.closing.load(.acquire) or h.cancels.items.len > 0) return;
    const deadline = std.Io.Clock.awake.now(h.io).toNanoseconds() + coalesce_max_ns;
    while (arriving.load(.acquire) > 0 and h.queued.items.len + h.admitted.items.len < lanes_now and
        !h.closing.load(.acquire) and h.cancels.items.len == 0)
    {
        const left = deadline - std.Io.Clock.awake.now(h.io).toNanoseconds();
        if (left <= 0) break;
        const slice: i64 = @intCast(@min(left, 250 * std.time.ns_per_us));
        h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .fromNanoseconds(slice), .clock = .awake } }) catch {};
    }
}
