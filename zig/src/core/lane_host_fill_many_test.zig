//! Batched prefill calls (lane_host_fill_many.zig): exact reply parity, size-class isolation, and failure handling.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const gpa = std.testing.allocator;

const max_users = 6;

/// What a run saw: each request's tokens in order, its end, and the order the prompts went in.
const Seen = struct {
    mutex: std.Io.Mutex = .init,
    tokens: [max_users]std.ArrayList(u32) = @splat(.empty),
    finished: [max_users]?api.Reason = @splat(null),
    prefilled: [max_users]Id = @splat(0),
    prefilled_n: usize = 0,
    done: usize = 0,

    fn event(ctx: *anyopaque, id: Id, e: *const Event) void {
        const s: *Seen = @ptrCast(@alignCast(ctx));
        s.mutex.lockUncancelable(std.testing.io);
        defer s.mutex.unlock(std.testing.io);
        const at: usize = @intCast(id - 1);
        switch (e.*) {
            .tokens => |t| s.tokens[at].appendSlice(gpa, t) catch @panic("oom"),
            .prefilled => {
                s.prefilled[s.prefilled_n] = id;
                s.prefilled_n += 1;
            },
            .finished => |f| {
                s.finished[at] = f.reason;
                s.done += 1;
            },
            else => {},
        }
    }

    fn deinit(s: *Seen) void {
        for (&s.tokens) |*t| t.deinit(gpa);
    }

    fn count(s: *Seen) usize {
        s.mutex.lockUncancelable(std.testing.io);
        defer s.mutex.unlock(std.testing.io);
        return s.done;
    }
};

const Setup = struct {
    together: bool = true,
    chunks: usize = 3,
    rows_cap: u32 = 0, // the fake call's rows in all (0: every stream steps)
    fail_first: ?anyerror = null, // the first shared call fails with it
    class_rows: u64 = 0, // count the shared calls that mix prompts of up to this many rows with longer ones
    lanes: usize = 4,
};

const Stats = struct { calls: usize = 0, streams: usize = 0, mixed: usize = 0 };

/// `prompts` served from one host (all waiting before the engine thread starts), to the end of every request.
fn serve(setup: Setup, texts: []const []const u32, seen: *Seen, stats: *Stats) !void {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = setup.chunks, .steps_rows_cap = setup.rows_cap, .steps_fail = setup.fail_first, .steps_class_rows = setup.class_rows };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.sharedSteps(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = @intCast(setup.lanes) });
    host.share.together = setup.together;
    var requests: [max_users]Request = undefined;
    const e = host.engine();
    for (texts, 0..) |p, i| {
        requests[i] = .{ .prompt = p, .max_tokens = 6, .drafts = false };
        try e.submit(@intCast(i + 1), &requests[i], .{ .ctx = seen, .event = Seen.event });
    }
    try host.start();
    defer host.stop();
    while (seen.count() < texts.len) std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    stats.* = .{ .calls = target.steps_calls, .streams = target.steps_streams, .mixed = target.steps_mixed };
}

fn sameReplies(a: *Seen, b: *Seen, n: usize) bool {
    var compared: usize = 0;
    for (0..n) |i| {
        if (a.tokens[i].items.len == 0 or !std.mem.eql(u32, a.tokens[i].items, b.tokens[i].items)) return false;
        if (a.finished[i] == null or a.finished[i] != b.finished[i]) return false;
        compared += 1;
    }
    return compared == n and n > 0; // nothing compared is no match
}

const prompts = [_][]const u32{
    &.{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8 },
    &.{ 2, 7, 1, 8, 2, 8, 1, 8 },
    &.{ 1, 4, 1, 4, 2, 1, 3, 5, 6, 2, 3, 7, 3, 0, 9, 5 },
    &.{ 1, 6, 1, 8, 0, 3, 3, 9, 8, 8 },
};

test "prefill service: together: prompts filled together reply as they do one at a time, and the shared call took several streams" {
    var alone: Seen = .{};
    defer alone.deinit();
    var alone_stats: Stats = .{};
    try serve(.{ .together = false }, &prompts, &alone, &alone_stats);
    var shared: Seen = .{};
    defer shared.deinit();
    var shared_stats: Stats = .{};
    try serve(.{ .together = true }, &prompts, &shared, &shared_stats);
    try std.testing.expectEqual(@as(usize, 0), alone_stats.calls);
    try std.testing.expect(shared_stats.calls > 0);
    try std.testing.expect(shared_stats.streams > shared_stats.calls);
    try std.testing.expect(sameReplies(&alone, &shared, prompts.len));
    // planted fault: one altered token must fail comparison
    shared.tokens[2].items[0] +%= 1;
    try std.testing.expect(!sameReplies(&alone, &shared, prompts.len));
    shared.tokens[2].items[0] -%= 1;
    try std.testing.expect(!sameReplies(&alone, &shared, 0));
}

test "prefill service: together: a call whose rows run out steps the first streams; the others wait their turn and every request still ends" {
    var seen: Seen = .{};
    defer seen.deinit();
    var stats: Stats = .{};
    try serve(.{ .rows_cap = 1, .chunks = 2 }, &prompts, &seen, &stats);
    try std.testing.expect(stats.calls > 0);
    for (seen.finished[0..prompts.len]) |f| try std.testing.expect(f != null and f.? != .failed);
    var alone: Seen = .{};
    defer alone.deinit();
    var alone_stats: Stats = .{};
    try serve(.{ .together = false, .chunks = 2 }, &prompts, &alone, &alone_stats);
    try std.testing.expect(sameReplies(&alone, &seen, prompts.len));
}

test "prefill service: together: a shared call that fails fails the streams in it; the requests after it are served" {
    var seen: Seen = .{};
    defer seen.deinit();
    var stats: Stats = .{};
    try serve(.{ .fail_first = error.Unbound, .lanes = 4 }, &prompts, &seen, &stats);
    try std.testing.expectEqual(@as(usize, 1), stats.calls);
    for (seen.finished[0..prompts.len]) |f| try std.testing.expectEqual(@as(?api.Reason, .failed), f);
}

const long_prompt: [600]u32 = @splat(7);

test "prefill service: together: short prompts and a long one are never in one call" {
    const mix = [_][]const u32{ prompts[0], &long_prompt, prompts[1], &long_prompt, prompts[3] };
    var seen: Seen = .{};
    defer seen.deinit();
    var stats: Stats = .{};
    try serve(.{ .class_rows = 512, .chunks = 3 }, &mix, &seen, &stats);
    try std.testing.expect(stats.calls > 0 and stats.streams > stats.calls);
    try std.testing.expectEqual(@as(usize, 0), stats.mixed);
    var seen2: Seen = .{};
    defer seen2.deinit();
    var stats2: Stats = .{};
    try serve(.{ .class_rows = 10, .chunks = 3 }, &mix, &seen2, &stats2);
    try std.testing.expect(stats2.mixed > 0);
    var alone: Seen = .{};
    defer alone.deinit();
    var alone_stats: Stats = .{};
    try serve(.{ .together = false, .chunks = 3 }, &mix, &alone, &alone_stats);
    try std.testing.expect(sameReplies(&alone, &seen, mix.len));
}
