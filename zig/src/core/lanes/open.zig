//! A stream's way into the rounds: its prompt pass whole or a chunk a round, then its first token and drafts.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const be = @import("backend.zig");
const ev = @import("events.zig");
const win = @import("windows.zig");
const trail = @import("trail.zig");
const Stream = sm.Stream;
const Feed = be.Feed;
const LogRow = @import("logprob.zig").Row;
const f = ev.f;
const str = trail.str;
const int = trail.int;

/// Prefill a stream, draw its first token and ask for its first drafts; it takes part from the next round.
pub fn add(e: *Engine, s: *Stream) !void {
    return addCommitted(e, s, null);
}

pub fn addCommitted(e: *Engine, s: *Stream, hook: ?be.Committed) !void {
    return addNoted(e, s, hook, null);
}

/// `addCommitted`, with `done` set once the prompt pass completes, before the first token can fail.
fn addNoted(e: *Engine, s: *Stream, hook: ?be.Committed, done: ?*bool) !void {
    _ = e.arena.reset(.retain_capacity);
    try trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) });
    e.backend.prefill(s) catch |err| {
        if (err == error.Cancelled) e.backend.release(s); // the host finishes a cancelled stream without the core
        return err;
    };
    if (done) |d| d.* = true;
    try openedCommitted(e, s, .rule, hook);
}

/// How a stream's first drafts are sized: the depth rule, or the head's whole reach under node probabilities.
pub const Reach = enum { rule, head };

/// Streams a backend prefills in one pass at most.
pub const max_together = 16;

/// `add` for several streams, in one pass when the backend takes them; `errs[i]`: its error; `done[i]`: its prompt ran.
pub fn addStreams(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool) void {
    for (errs) |*x| x.* = null;
    for (done) |*d| d.* = false;
    const many = e.backend.vtable.prefill_many orelse return addEach(e, ss, errs, done);
    if (ss.len < 2 or ss.len > max_together) return addEach(e, ss, errs, done);
    _ = e.arena.reset(.retain_capacity);
    for (ss) |s| trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) }) catch {};
    const together = many(e.backend.ptr, ss) catch |err| blk: { // one stream's refusal is its own: each goes alone
        std.log.warn("{d} prompts together: {s}; each goes alone", .{ ss.len, @errorName(err) });
        break :blk false;
    };
    if (!together) return addEach(e, ss, errs, done);
    for (done) |*d| d.* = true;
    if (e.runtime_opt and e.cfg.family_mtp and batchDraftCount(ss, done, errs) >= 2) {
        if (e.backend.first_before_draft) {
            @import("open_first.zig").openedBatch(e, ss, null, done, errs, null);
        } else {
            openedBatchRegular(e, ss, done, errs, null);
        }
        return;
    }
    for (ss, errs) |s, *x| opened(e, s) catch |err| { // a stream cancelled in the pass gets no first token
        x.* = err;
    };
}

/// Whether `s` may join a batched prompt pass beside chunked fills: short, text only, nothing kept to resume from.
pub fn batchable(e: *const Engine, s: *const Stream) bool {
    const n = e.backend.vtable.many_rows;
    return n > 0 and s.prompt_len <= n and s.images.len == 0 and s.reuse.saved == null;
}

fn addEach(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool) void {
    for (ss, errs, done) |s, *x, *d| addNoted(e, s, null, d) catch |err| {
        x.* = err;
    };
}

/// After the prompt pass: the first token drawn and committed, the first drafts asked; rounds from the next.
pub fn opened(e: *Engine, s: *Stream) !void {
    return openedWith(e, s, .rule);
}

/// `opened` with its first drafts sized by `reach` (a family planner's prompts in pieces: `.head`).
pub fn openedWith(e: *Engine, s: *Stream, reach: Reach) !void {
    return openedCommitted(e, s, reach, null);
}

pub fn openedCommitted(e: *Engine, s: *Stream, reach: Reach, hook: ?be.Committed) !void {
    if (s.promptOnly()) {
        if (s.isCancelled()) {
            e.backend.release(s);
            return error.Cancelled;
        }
        s.cache_len = s.prompt_len;
        s.pending = null;
        return;
    }
    if (e.backend.first_before_draft and e.cfg.family_mtp and s.drafts) return @import("open_first.zig").opened(e, s, reach, hook);
    if (s.isCancelled()) { // cancelled in its last chunk: no first token
        e.backend.release(s);
        return error.Cancelled;
    }
    s.context.shrinkRetainingCapacity(s.prompt_len);
    s.rows.clearRetainingCapacity();
    s.pending = null;
    s.cache_len = s.prompt_len;
    const position: u64 = s.prompt_len;
    const drawn = try e.drawFirst(s, position);
    var feed: Feed = .{ .handle = drawn };
    if (try e.forcedNext(s)) |t| feed = .{ .value = t };
    var asked: ?u32 = null;
    if (e.cfg.family_mtp and s.drafts) {
        // the head reads the prompt's last row and the first token, and drafts the one after it
        const wanted = try firstDepth(e, s, reach);
        const requests = try @import("root_copy.zig").prepare(e, &.{.{ .stream = s, .follow = &.{}, .first = feed, .rows = null, .start = s.prompt_len, .position = position + 1, .depth = wanted }});
        var d = requests[0].depth;
        asked = d;
        try e.backend.draftIn(e.arena.allocator(), requests);
        if (e.backend.proposals()) d = requests[0].heldDepth(e.backend);
        s.dropHeld(e.gpa);
        s.next = .{ .count = d };
        if (d > 0) if (e.backend.vtable.tree) |tree| if (try tree(e.backend.ptr, s, e.gpa)) |held| {
            s.next = held; // a tree head's first drafts as host tokens, as every later round's
        };
    } else if (e.cfg.pipelined and s.logprobs == null and s.grammar == null) {
        try e.queueNext(s, feed);
    }
    const value = try e.readFeed(feed);
    if (asked) |d| try trail.event(e, &.{ f("ev", str("draft")), f("stream", str(s.id)), f("depth", int(d)), f("position", int(position + 1)), f("follow", .{ .u32s = &.{value} }), f("rows", .null) });
    if (e.log != null) {
        const first = if (feed == .handle) value else try e.backend.read(drawn);
        try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(first)), f("token", int(value)) });
    }
    var first_row: [1]LogRow = undefined;
    if (s.logprobs != null) first_row[0] = (try e.backend.firstRow(s)).forToken(value);
    _ = try s.commit(e.gpa, &.{value}, if (s.logprobs != null) &first_row else &.{});
    s.pending = value;
    if (s.finished) {
        // The host will not discard a finished stream if tracing fails.
        defer e.release(s);
        try trail.resolve(e);
        try trail.finish(e, s);
        return;
    }
    try trail.resolve(e);
    try e.live.append(e.gpa, s);
}

/// The first drafts' depth for `reach`.
pub fn firstDepth(e: *Engine, s: *Stream, reach: Reach) !u32 {
    return firstDepthFor(e, s, reach, e.live.items.len);
}

/// `firstDepth` using `live_count` for streams joining a shared batch together.
pub fn firstDepthFor(e: *Engine, s: *Stream, reach: Reach, live_count: usize) !u32 {
    var who = win.who(s);
    const d = if (reach == .head and e.cfg.node_probabilities) try e.rule.headDepth(&who, null, win.probe(e)) else try e.rule.depth(who);
    return @intCast(if (e.cfg.shared_mtp_cap > 0 and live_count > 0) @min(d, e.cfg.shared_mtp_cap) else d); // joins a shared round
}

/// Whether the backend can run a prompt pass a chunk at a time between rounds (`fillStream`).
pub fn fills(e: *const Engine) bool {
    return e.backend.vtable.prefill_step != null;
}

/// One chunk of a stream's prompt pass; true once the stream is opened and joins the next round.
pub fn fillStream(e: *Engine, s: *Stream, first: bool) !bool {
    return fillStreamCommitted(e, s, first, null, 0);
}

/// What one stream got of a shared fill call (`fillStreamsCommitted`).
pub const FillResult = struct { rows: u32 = 0, done: bool = false, err: ?anyerror = null };

/// One chunk of several streams' prompt passes in one backend call, capped by `max_rows` (0: engine cut).
pub fn fillStreamsCommitted(e: *Engine, ss: []const *Stream, firsts: []const bool, hooks: []const ?be.Committed, max_rows: u32, res: []FillResult) void {
    _ = e.arena.reset(.retain_capacity);
    for (res) |*r| r.* = .{};
    const many = e.backend.vtable.prefill_steps orelse {
        for (res) |*r| r.err = error.NoPrefillSteps;
        return;
    };
    if (ss.len > max_together) {
        for (res) |*r| r.err = error.TooManyStreams;
        return;
    }
    for (ss, firsts) |s, first| if (first) trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) }) catch {};
    var rows: [max_together]u32 = undefined;
    var done: [max_together]bool = undefined;
    var errs: [max_together]?anyerror = undefined;
    many(e.backend.ptr, ss, max_rows, rows[0..ss.len], done[0..ss.len], errs[0..ss.len]) catch |err| {
        for (res) |*r| r.err = err;
        return;
    };
    for (ss, res, 0..) |s, *r, i| {
        r.rows = rows[i];
        if (errs[i]) |err| {
            if (err == error.Cancelled) e.backend.release(s);
            r.err = err;
        }
    }
    if (e.runtime_opt and e.cfg.family_mtp and batchDraftCount(ss, done[0..ss.len], errs[0..ss.len]) >= 2) {
        var open_done: [max_together]bool = @splat(false);
        if (e.backend.first_before_draft) {
            @import("open_first.zig").openedBatch(e, ss, hooks, done[0..ss.len], errs[0..ss.len], open_done[0..ss.len]);
        } else {
            openedBatchRegular(e, ss, done[0..ss.len], errs[0..ss.len], open_done[0..ss.len]);
        }
        for (res, 0..) |*r, i| {
            if (r.err == null and errs[i] != null) r.err = errs[i];
            if (open_done[i]) r.done = true;
        }
        return;
    }
    for (ss, hooks, res, 0..) |s, hook, *r, i| {
        if (r.err != null or !done[i]) continue;
        openedCommitted(e, s, .rule, hook) catch |err| {
            r.err = err;
            continue;
        };
        r.done = true;
    }
}

/// One chunk of a stream's prompt pass, at most `max_rows` rows (0: the engine's own cut); true once opened.
pub fn fillStreamCommitted(e: *Engine, s: *Stream, first: bool, hook: ?be.Committed, max_rows: u32) !bool {
    _ = e.arena.reset(.retain_capacity);
    if (first) try trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) });
    const chunk = e.backend.vtable.prefill_step orelse return error.NoPrefillSteps;
    const done = chunk(e.backend.ptr, s, max_rows) catch |err| {
        if (err == error.Cancelled) e.backend.release(s); // the host finishes a cancelled stream without the core
        return err;
    };
    if (!done) return false;
    try openedCommitted(e, s, .rule, hook);
    return true;
}

/// `fillStreamCommitted` deferring initial draft hold when `defer_draft` is true; sets `needs_draft` if deferred.
pub fn fillStreamCommittedDeferred(e: *Engine, s: *Stream, first: bool, hook: ?be.Committed, max_rows: u32, defer_draft: bool, needs_draft: *bool) !bool {
    needs_draft.* = false;
    if (!defer_draft or !e.backend.defer_initial_draft or !e.cfg.family_mtp or !s.drafts or s.promptOnly()) {
        return fillStreamCommitted(e, s, first, hook, max_rows);
    }
    _ = e.arena.reset(.retain_capacity);
    if (first) try trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) });
    const chunk = e.backend.vtable.prefill_step orelse return error.NoPrefillSteps;
    const done = chunk(e.backend.ptr, s, max_rows) catch |err| {
        if (err == error.Cancelled) e.backend.release(s);
        return err;
    };
    if (!done) return false;
    needs_draft.* = try openedDeferred(e, s, .rule, hook);
    return true;
}

/// Runs one batched `draftIn` for streams opened via `fillStreamCommittedDeferred` in a prefill burst.
pub fn draftOpened(e: *Engine, streams: []const *Stream) void {
    _ = e.arena.reset(.retain_capacity);
    var reqs: [max_together]be.DraftRequest = undefined;
    var vals: [max_together]u32 = undefined;
    var dn: usize = 0;
    for (streams) |s| {
        if (dn == max_together) break;
        // Streams cancelled between fillStreamCommittedDeferred and flush are discarded from `e.live`
        // and may already be freed by the host; verify live membership by pointer identity before dereferencing.
        if (std.mem.indexOfScalar(*Stream, e.live.items, s) == null) continue;
        var seen = false;
        for (reqs[0..dn]) |prev| {
            if (prev.stream == s) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        if (s.finished or s.isCancelled() or !s.drafts) continue;
        if (s.next) |h| if (h.count > 0) continue;
        const val = s.pending orelse continue;
        const wanted = firstDepthFor(e, s, .rule, e.live.items.len) catch continue;
        reqs[dn] = .{ .stream = s, .follow = &.{}, .first = .{ .value = val }, .rows = null, .start = s.prompt_len, .position = s.prompt_len + 1, .depth = wanted };
        vals[dn] = val;
        dn += 1;
    }
    if (dn == 0) return;
    const prepared = @import("root_copy.zig").prepare(e, reqs[0..dn]) catch return;
    e.backend.draftIn(e.arena.allocator(), prepared) catch return;
    for (prepared, vals[0..dn]) |r, val| {
        const s = r.stream;
        const hd = r.heldDepth(e.backend);
        s.dropHeld(e.gpa);
        s.next = .{ .count = hd };
        if (hd > 0) if (e.backend.vtable.tree) |tree| {
            if (tree(e.backend.ptr, s, e.gpa) catch null) |held| s.next = held;
        };
        trail.event(e, &.{ f("ev", str("draft")), f("stream", str(s.id)), f("depth", int(r.depth)), f("position", int(r.position)), f("follow", .{ .u32s = &.{val} }), f("rows", .null) }) catch {};
    }
    trail.resolve(e) catch {};
}

fn openedDeferred(e: *Engine, s: *Stream, reach: Reach, hook: ?be.Committed) !bool {
    if (e.backend.first_before_draft) return @import("open_first.zig").openedDeferred(e, s, reach, hook);
    if (s.isCancelled()) {
        e.backend.release(s);
        return error.Cancelled;
    }
    try e.live.ensureUnusedCapacity(e.gpa, 1);
    s.context.shrinkRetainingCapacity(s.prompt_len);
    s.rows.clearRetainingCapacity();
    s.pending = null;
    s.cache_len = s.prompt_len;
    const position: u64 = s.prompt_len;
    const drawn = try e.drawFirst(s, position);
    var feed: Feed = .{ .handle = drawn };
    if (try e.forcedNext(s)) |t| feed = .{ .value = t };
    const req = [_]be.DraftRequest{.{ .stream = s, .follow = &.{}, .first = feed, .rows = null, .start = s.prompt_len, .position = position + 1, .depth = 0, .defer_hold = true }};
    try e.backend.draftIn(e.arena.allocator(), &req);
    const value = try e.readFeed(feed);
    if (e.log != null) {
        const first_t = if (feed == .handle) value else try e.backend.read(drawn);
        try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(first_t)), f("token", int(value)) });
    }
    var first_row: [1]LogRow = undefined;
    if (s.logprobs != null) first_row[0] = (try e.backend.firstRow(s)).forToken(value);
    _ = try s.commit(e.gpa, &.{value}, if (s.logprobs != null) &first_row else &.{});
    s.pending = value;
    s.dropHeld(e.gpa);
    s.next = .{ .count = 0 };
    if (s.finished) {
        defer e.release(s);
        try trail.resolve(e);
        try trail.finish(e, s);
        return false;
    }
    try trail.resolve(e);
    e.live.appendAssumeCapacity(s);
    return true;
}

fn batchDraftCount(ss: []const *Stream, ready: []const bool, errs: []const ?anyerror) usize {
    var n: usize = 0;
    for (ss, ready, errs) |s, r, e| if (r and e == null and !s.promptOnly() and s.drafts) {
        n += 1;
    };
    return n;
}

/// Batched `opened` for regular (non-`first_before_draft`) backends: draws first tokens, then one batched `draftIn`.
fn openedBatchRegular(e: *Engine, ss: []const *Stream, ready: []const bool, errs: []?anyerror, done_out: ?[]bool) void {
    var reqs: [max_together]be.DraftRequest = undefined;
    var draws: [max_together]u64 = undefined;
    var feeds: [max_together]Feed = undefined;
    var idxs: [max_together]usize = undefined;
    var dn: usize = 0;
    const base_live = e.live.items.len;
    for (ss, 0..) |s, i| {
        if (!ready[i] or errs[i] != null) continue;
        if (s.promptOnly() or !s.drafts) {
            openedCommitted(e, s, .rule, null) catch |err| {
                errs[i] = err;
                continue;
            };
            if (done_out) |d| d[i] = true;
            continue;
        }
        if (s.isCancelled()) {
            e.backend.release(s);
            errs[i] = error.Cancelled;
            continue;
        }
        s.context.shrinkRetainingCapacity(s.prompt_len);
        s.rows.clearRetainingCapacity();
        s.pending = null;
        s.cache_len = s.prompt_len;
        const position: u64 = s.prompt_len;
        const drawn = e.drawFirst(s, position) catch |err| {
            errs[i] = err;
            continue;
        };
        var feed: Feed = .{ .handle = drawn };
        if (e.forcedNext(s) catch |err| {
            errs[i] = err;
            continue;
        }) |t| feed = .{ .value = t };
        const wanted = firstDepthFor(e, s, .rule, base_live + dn) catch |err| {
            errs[i] = err;
            continue;
        };
        reqs[dn] = .{ .stream = s, .follow = &.{}, .first = feed, .rows = null, .start = s.prompt_len, .position = position + 1, .depth = wanted };
        draws[dn] = drawn;
        feeds[dn] = feed;
        idxs[dn] = i;
        dn += 1;
    }
    if (dn == 0) return;
    const prepared = @import("root_copy.zig").prepare(e, reqs[0..dn]) catch |err| {
        for (idxs[0..dn]) |i| errs[i] = err;
        return;
    };
    if (e.backend.draftIn(e.arena.allocator(), prepared)) |_| {
        for (prepared, draws[0..dn], feeds[0..dn], idxs[0..dn]) |r, drawn, feed, i| {
            finishRegular(e, r, drawn, feed) catch |err| {
                errs[i] = err;
                continue;
            };
            if (done_out) |d| d[i] = true;
        }
    } else |batch_err| {
        if (dn == 1) {
            errs[idxs[0]] = batch_err;
            return;
        }
        for (prepared, draws[0..dn], feeds[0..dn], idxs[0..dn]) |r, drawn, feed, i| {
            e.backend.draftIn(e.arena.allocator(), &.{r}) catch |err| {
                errs[i] = err;
                continue;
            };
            finishRegular(e, r, drawn, feed) catch |err| {
                errs[i] = err;
                continue;
            };
            if (done_out) |d| d[i] = true;
        }
    }
}

fn finishRegular(e: *Engine, r: be.DraftRequest, drawn: u64, feed: Feed) !void {
    const s = r.stream;
    const position: u64 = s.prompt_len;
    const hd = r.heldDepth(e.backend);
    s.dropHeld(e.gpa);
    s.next = .{ .count = hd };
    if (hd > 0) if (e.backend.vtable.tree) |tree| if (try tree(e.backend.ptr, s, e.gpa)) |held| {
        s.next = held;
    };
    const value = try e.readFeed(feed);
    try trail.event(e, &.{ f("ev", str("draft")), f("stream", str(s.id)), f("depth", int(r.depth)), f("position", int(position + 1)), f("follow", .{ .u32s = &.{value} }), f("rows", .null) });
    if (e.log != null) {
        const first_t = if (feed == .handle) value else try e.backend.read(drawn);
        try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(first_t)), f("token", int(value)) });
    }
    var first_row: [1]LogRow = undefined;
    if (s.logprobs != null) first_row[0] = (try e.backend.firstRow(s)).forToken(value);
    _ = try s.commit(e.gpa, &.{value}, if (s.logprobs != null) &first_row else &.{});
    s.pending = value;
    if (s.finished) {
        defer e.release(s);
        try trail.resolve(e);
        try trail.finish(e, s);
        return;
    }
    try trail.resolve(e);
    try e.live.append(e.gpa, s);
}

test "draftOpened skips streams discarded and freed before flush without dereferencing them" {
    const a = std.testing.allocator;
    const Config = @import("config.zig").Config;
    const fake = @import("fake.zig");
    var target: fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var cfg = try Config.init(a, .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .speculate = true, .drafts = 7 }, 8, 7);
    defer cfg.deinit(a);
    var clock: fake.FixedClock = .{};
    var b = target.stepped();
    b.defer_initial_draft = true;
    var e = Engine.init(a, &cfg, b, clock.clock());
    defer e.deinit();

    const prompt = [_]u32{ 3, 1, 4 };
    const dead = try a.create(Stream);
    dead.* = try Stream.init(a, .{ .id = "dead", .prompt = &prompt, .max_new = 8 });
    const alive = try a.create(Stream);
    alive.* = try Stream.init(a, .{ .id = "alive", .prompt = &prompt, .max_new = 8 });
    defer {
        e.discard(alive);
        alive.deinit(a);
        a.destroy(alive);
    }

    var needs_dead = false;
    var needs_alive = false;
    try std.testing.expect(try fillStreamCommittedDeferred(&e, dead, true, null, 0, true, &needs_dead));
    try std.testing.expect(try fillStreamCommittedDeferred(&e, alive, true, null, 0, true, &needs_alive));
    try std.testing.expect(needs_dead and needs_alive);

    // Simulate cancellation + host job free between prefill and deferred.flush(h):
    // poison + unmap-equivalent / freed pointer (DebugAllocator fills freed bytes with 0xaa).
    const deferred = [_]*Stream{ dead, alive, alive };
    e.discard(dead);
    dead.deinit(a);
    a.destroy(dead);

    // Must skip freed `dead`, deduplicate `alive`, and draft `alive` cleanly.
    draftOpened(&e, &deferred);
    try std.testing.expect(alive.next != null);
    try std.testing.expect(alive.next.?.count > 0);
}
