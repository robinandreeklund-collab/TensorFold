//! Unit proofs for B4 (arrival coalescing + long prefill bursts), B5 (batched open drafting), and B6 (hoisted publish).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const fill = @import("lane_host_fill.zig");
const fill_opt = @import("lane_host_fill_opt.zig");
const ends = @import("lane_host_end.zig");

fn noopEvent(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

test "B4: idle-entry burst of multiple long prompts prefills all before decoding when runtime_opt is on" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |opt| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 1 };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4, .default_decode_share = 0.25 });
        host.runtime_opt = opt;
        host.share.together = false; // isolate multi-step long burst loop
        defer {
            ends.closeAll(&host);
            host.stop();
        }
        const prompt: [1024]u32 = @splat(3);
        var reqs: [4]api.Request = undefined;
        for (&reqs, 0..) |*r, i| {
            r.* = .{ .prompt = &prompt, .max_tokens = 8, .drafts = false };
            try host.engine().submit(@intCast(i + 1), r, .{ .ctx = &host, .event = noopEvent });
            try std.testing.expect(host.admitOne());
        }
        try std.testing.expectEqual(@as(usize, 4), host.filling.items.len);
        fill.run(&host);
        if (opt) {
            try std.testing.expectEqual(@as(usize, 0), host.filling.items.len);
            try std.testing.expectEqual(@as(usize, 4), core.activeCount());
        } else {
            try std.testing.expectEqual(@as(usize, 3), host.filling.items.len);
            try std.testing.expectEqual(@as(usize, 1), core.activeCount());
        }
    }
}

test "B4: coalesceArrivals returns immediately for solo 1u (arriving == 0) and waits only while peers arrive" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
    host.runtime_opt = true;
    defer {
        ends.closeAll(&host);
        host.stop();
    }
    var arriving = std.atomic.Value(i64).init(0);
    host.engine().attachArriving(&arriving);
    const req: api.Request = .{ .prompt = &.{ 3, 1, 4 }, .max_tokens = 2, .drafts = false };
    try host.engine().submit(1, &req, .{ .ctx = &host, .event = noopEvent });
    const t0 = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
    fill_opt.coalesceArrivals(&host);
    const elapsed_ns = std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - t0;
    try std.testing.expect(elapsed_ns < 500 * std.time.ns_per_us); // zero wait for solo 1u
}

test "B5: fillStreamsCommitted batches initial draftIn into 1 call for N finished streams" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true, .mtp = true, .speculate = true, .drafts = 4, .draft_streams = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 1 };
    defer target.deinit();
    const Spy = struct {
        inner: lanes.backend.Backend,
        calls: usize = 0,
        last_len: usize = 0,
        fn draft(ptr: *anyopaque, reqs: []const lanes.backend.DraftRequest) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            s.calls += 1;
            s.last_len = reqs.len;
            return s.inner.vtable.draft(s.inner.ptr, reqs);
        }
        fn prefill(ptr: *anyopaque, st: *lanes.Stream) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            return s.inner.vtable.prefill(s.inner.ptr, st);
        }
        fn prefillStep(ptr: *anyopaque, st: *lanes.Stream, max_rows: u32) anyerror!bool {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            return s.inner.vtable.prefill_step.?(s.inner.ptr, st, max_rows);
        }
        fn prefillSteps(ptr: *anyopaque, ss: []const *lanes.Stream, max_rows: u32, rows: []u32, done: []bool, errs: []?anyerror) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            return s.inner.vtable.prefill_steps.?(s.inner.ptr, ss, max_rows, rows, done, errs);
        }
        fn first(ptr: *anyopaque, st: *lanes.Stream, pos: u64) anyerror!u64 {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            return s.inner.vtable.first(s.inner.ptr, st, pos);
        }
        fn queue(ptr: *anyopaque, st: *lanes.Stream, feed: lanes.backend.Feed, pos: u64) anyerror!u64 {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            return s.inner.vtable.queue(s.inner.ptr, st, feed, pos);
        }
        fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            return s.inner.vtable.read(s.inner.ptr, h);
        }
        fn verify(ptr: *anyopaque, ws: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            return s.inner.vtable.verify(s.inner.ptr, ws, out);
        }
        fn keep(ptr: *anyopaque, ws: []const lanes.backend.Window, paths: []const []const u32) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            return s.inner.vtable.keep(s.inner.ptr, ws, paths);
        }
        fn release(ptr: *anyopaque, st: *lanes.Stream) void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            s.inner.vtable.release(s.inner.ptr, st);
        }
    };
    const vt: lanes.backend.Backend.VTable = .{ .prefill = Spy.prefill, .prefill_step = Spy.prefillStep, .prefill_steps = Spy.prefillSteps, .first = Spy.first, .queue = Spy.queue, .read = Spy.read, .verify = Spy.verify, .keep = Spy.keep, .draft = Spy.draft, .release = Spy.release, .reports_fill = true };
    for ([_]bool{ false, true }) |first_before| {
        var spy: Spy = .{ .inner = target.sharedSteps() };
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, .{ .ptr = &spy, .vtable = &vt, .first_before_draft = first_before }, clock.clock());
        core.runtime_opt = true;
        defer core.deinit();
        var s_arr: [4]lanes.Stream = undefined;
        var ptrs: [4]*lanes.Stream = undefined;
        const prompt = [_]u32{ 3, 1, 4, 1 };
        for (&s_arr, 0..) |*s, i| {
            s.* = try lanes.Stream.init(gpa, .{ .id = "s", .prompt = &prompt, .max_new = 8, .eos = &.{96} });
            ptrs[i] = s;
        }
        defer for (&s_arr) |*s| {
            core.discard(s);
            s.deinit(gpa);
        };
        const firsts = [_]bool{ true, true, true, true };
        const hooks = [_]?lanes.backend.Committed{ null, null, null, null };
        var res: [4]lanes.Engine.FillResult = undefined;
        core.fillStreamsCommitted(&ptrs, &firsts, &hooks, 0, &res);
        for (res) |r| try std.testing.expect(r.done and r.err == null);
        try std.testing.expectEqual(@as(usize, 1), spy.calls);
        try std.testing.expectEqual(@as(usize, 4), spy.last_len);
    }
}

test "B6: deliverPending hoists status.publish to 1x per round across 8 streams" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true, .copy_drafts = false, .batch_rows = 64, .max_streams = 8 }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 1 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 8 });
    host.runtime_opt = true;
    defer {
        ends.closeAll(&host);
        host.stop();
    }
    const prompt = [_]u32{ 3, 1, 4, 1 };
    var reqs: [8]api.Request = undefined;
    for (&reqs, 0..) |*r, i| {
        r.* = .{ .prompt = &prompt, .max_tokens = 16, .drafts = false };
        try host.engine().submit(@intCast(i + 1), r, .{ .ctx = &host, .event = noopEvent });
        try std.testing.expect(host.admitOne());
    }
    fill.run(&host);
    ends.deliverPending(&host);
    try core.step(); // land initial pipelined tokens
    ends.deliverPending(&host);
    try core.step();
    const seq_before = host.st.seq.load(.acquire);
    const marks_before = host.decoded.items.len;
    ends.deliverPending(&host);
    const seq_after = host.st.seq.load(.acquire);
    // One publish increments seqlock by 2 (odd -> even) and appends one aggregated Mark.
    try std.testing.expectEqual(seq_before + 2, seq_after);
    try std.testing.expectEqual(marks_before + 1, host.decoded.items.len);
    try std.testing.expectEqual(@as(u64, 8), host.decoded.items[host.decoded.items.len - 1].tokens);
}
