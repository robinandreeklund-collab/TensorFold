//! Opt-in drafted admission commits and hands off its first token before preparing initial drafts.
const Engine = @import("engine.zig").Engine;
const be = @import("backend.zig");
const Stream = @import("stream.zig").Stream;
const open = @import("open.zig");
const ev = @import("events.zig");
const trail = @import("trail.zig");
const LogRow = @import("logprob.zig").Row;
const f = ev.f;
const str = trail.str;
const int = trail.int;

pub fn opened(e: *Engine, s: *Stream, reach: open.Reach, hook: ?be.Committed) !void {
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
    var feed: be.Feed = .{ .handle = drawn };
    if (try e.forcedNext(s)) |t| feed = .{ .value = t };
    const depth = try open.firstDepth(e, s, reach);
    const value = try e.readFeed(feed);
    if (e.log != null) {
        const actual = if (feed == .handle) value else try e.backend.read(drawn);
        try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(actual)), f("token", int(value)) });
    }
    var row: [1]LogRow = undefined;
    if (s.logprobs != null) row[0] = (try e.backend.firstRow(s)).forToken(value);
    _ = try s.commit(e.gpa, &.{value}, if (s.logprobs != null) &row else &.{});
    s.pending = value;
    if (s.finished) {
        {
            // The host will not discard a finished stream if tracing fails.
            defer e.release(s);
            try trail.resolve(e);
            try trail.finish(e, s);
        }
        if (hook) |h| h.call(h.ptr);
        return;
    }
    try trail.resolve(e);
    if (hook) |h| h.call(h.ptr);
    if (s.isCancelled()) {
        e.release(s);
        return error.Cancelled;
    }
    const requests = try @import("root_copy.zig").prepare(e, &.{.{ .stream = s, .follow = &.{}, .first = .{ .value = value }, .rows = null, .start = s.prompt_len, .position = position + 1, .depth = depth }});
    e.backend.draftIn(e.arena.allocator(), requests) catch |err| {
        if (err == error.Cancelled) e.release(s);
        return err;
    };
    s.dropHeld(e.gpa);
    s.next = .{ .count = requests[0].heldDepth(e.backend) };
    if (requests[0].heldDepth(e.backend) > 0) if (e.backend.vtable.tree) |tree| if (try tree(e.backend.ptr, s, e.gpa)) |held| {
        s.next = held;
    };
    try trail.event(e, &.{ f("ev", str("draft")), f("stream", str(s.id)), f("depth", int(requests[0].depth)), f("position", int(position + 1)), f("follow", .{ .u32s = &.{value} }), f("rows", .null) });
    e.live.appendAssumeCapacity(s);
}

/// First token committed and last prompt row absorbed; initial hold is batched via `open.draftOpened`.
pub fn openedDeferred(e: *Engine, s: *Stream, reach: open.Reach, hook: ?be.Committed) !bool {
    _ = reach;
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
    var feed: be.Feed = .{ .handle = drawn };
    if (try e.forcedNext(s)) |t| feed = .{ .value = t };
    const value = try e.readFeed(feed);
    if (e.log != null) {
        const actual = if (feed == .handle) value else try e.backend.read(drawn);
        try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(actual)), f("token", int(value)) });
    }
    var row: [1]LogRow = undefined;
    if (s.logprobs != null) row[0] = (try e.backend.firstRow(s)).forToken(value);
    _ = try s.commit(e.gpa, &.{value}, if (s.logprobs != null) &row else &.{});
    s.pending = value;
    if (s.finished) {
        {
            defer e.release(s);
            try trail.resolve(e);
            try trail.finish(e, s);
        }
        if (hook) |h| h.call(h.ptr);
        return false;
    }
    try trail.resolve(e);
    if (hook) |h| h.call(h.ptr);
    if (s.isCancelled()) {
        e.release(s);
        return error.Cancelled;
    }
    const req = [_]be.DraftRequest{.{ .stream = s, .follow = &.{}, .first = .{ .value = value }, .rows = null, .start = s.prompt_len, .position = position + 1, .depth = 0, .defer_hold = true }};
    e.backend.draftIn(e.arena.allocator(), &req) catch |err| {
        if (err == error.Cancelled) e.release(s);
        return err;
    };
    s.dropHeld(e.gpa);
    s.next = .{ .count = 0 };
    e.live.appendAssumeCapacity(s);
    return true;
}

/// Batched `opened` for `first_before_draft` backends: commits each first token, then runs one batched `draftIn`.
pub fn openedBatch(e: *Engine, ss: []const *Stream, hooks: ?[]const ?be.Committed, ready: []const bool, errs: []?anyerror, done_out: ?[]bool) void {
    var reqs: [open.max_together]be.DraftRequest = undefined;
    var vals: [open.max_together]u32 = undefined;
    var idxs: [open.max_together]usize = undefined;
    var dn: usize = 0;
    const base_live = e.live.items.len;
    for (ss, 0..) |s, i| {
        if (!ready[i] or errs[i] != null) continue;
        const hook = if (hooks) |hs| hs[i] else null;
        if (s.promptOnly() or !s.drafts) {
            open.openedCommitted(e, s, .rule, hook) catch |err| {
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
        e.live.ensureUnusedCapacity(e.gpa, dn + 1) catch |err| {
            errs[i] = err;
            continue;
        };
        s.context.shrinkRetainingCapacity(s.prompt_len);
        s.rows.clearRetainingCapacity();
        s.pending = null;
        s.cache_len = s.prompt_len;
        const position: u64 = s.prompt_len;
        const drawn = e.drawFirst(s, position) catch |err| {
            errs[i] = err;
            continue;
        };
        var feed: be.Feed = .{ .handle = drawn };
        if (e.forcedNext(s) catch |err| {
            errs[i] = err;
            continue;
        }) |t| feed = .{ .value = t };
        const depth = open.firstDepthFor(e, s, .rule, base_live + dn) catch |err| {
            errs[i] = err;
            continue;
        };
        const value = e.readFeed(feed) catch |err| {
            errs[i] = err;
            continue;
        };
        if (e.log != null) {
            const actual = if (feed == .handle) value else e.backend.read(drawn) catch |err| {
                errs[i] = err;
                continue;
            };
            trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(actual)), f("token", int(value)) }) catch |err| {
                errs[i] = err;
                continue;
            };
        }
        var row: [1]LogRow = undefined;
        if (s.logprobs != null) {
            row[0] = (e.backend.firstRow(s) catch |err| {
                errs[i] = err;
                continue;
            }).forToken(value);
        }
        _ = s.commit(e.gpa, &.{value}, if (s.logprobs != null) &row else &.{}) catch |err| {
            errs[i] = err;
            continue;
        };
        s.pending = value;
        if (s.finished) {
            {
                defer e.release(s);
                trail.resolve(e) catch {};
                trail.finish(e, s) catch {};
            }
            if (hook) |h| h.call(h.ptr);
            if (done_out) |d| d[i] = true;
            continue;
        }
        trail.resolve(e) catch |err| {
            errs[i] = err;
            continue;
        };
        if (hook) |h| h.call(h.ptr);
        if (s.isCancelled()) {
            e.release(s);
            errs[i] = error.Cancelled;
            continue;
        }
        reqs[dn] = .{ .stream = s, .follow = &.{}, .first = .{ .value = value }, .rows = null, .start = s.prompt_len, .position = position + 1, .depth = depth };
        vals[dn] = value;
        idxs[dn] = i;
        dn += 1;
    }
    if (dn == 0) return;
    const prepared = @import("root_copy.zig").prepare(e, reqs[0..dn]) catch |err| {
        for (idxs[0..dn]) |i| errs[i] = err;
        return;
    };
    if (e.backend.draftIn(e.arena.allocator(), prepared)) |_| {
        for (prepared, vals[0..dn], idxs[0..dn]) |r, value, i| finishDraft(e, r, value, &errs[i], done_out, i);
    } else |batch_err| {
        if (dn == 1) {
            if (batch_err == error.Cancelled) e.release(prepared[0].stream);
            errs[idxs[0]] = batch_err;
            return;
        }
        for (prepared, vals[0..dn], idxs[0..dn]) |r, value, i| {
            if (r.stream.isCancelled()) {
                e.release(r.stream);
                errs[i] = error.Cancelled;
                continue;
            }
            e.backend.draftIn(e.arena.allocator(), &.{r}) catch |err| {
                if (err == error.Cancelled) e.release(r.stream);
                errs[i] = err;
                continue;
            };
            finishDraft(e, r, value, &errs[i], done_out, i);
        }
    }
}

fn finishDraft(e: *Engine, r: be.DraftRequest, value: u32, err_out: *?anyerror, done_out: ?[]bool, i: usize) void {
    const s = r.stream;
    s.dropHeld(e.gpa);
    const hd = r.heldDepth(e.backend);
    s.next = .{ .count = hd };
    if (hd > 0) if (e.backend.vtable.tree) |tree| {
        if (tree(e.backend.ptr, s, e.gpa) catch |err| {
            err_out.* = err;
            return;
        }) |held| s.next = held;
    };
    trail.event(e, &.{ f("ev", str("draft")), f("stream", str(s.id)), f("depth", int(r.depth)), f("position", int(r.position)), f("follow", .{ .u32s = &.{value} }), f("rows", .null) }) catch |err| {
        err_out.* = err;
        return;
    };
    e.live.appendAssumeCapacity(s);
    if (done_out) |d| d[i] = true;
}
