//! A family's passes as CUDA graphs keyed on their host values: the same key replays, new values update in place.
const std = @import("std");
const graph = @import("graph.zig");
const Stream = @import("stream.zig").Stream;

/// A key's two hashes: `shape` decides which kernels launch (the graph's slot), `moving` holds every other host value.
pub const Hash = struct {
    shape: std.hash.Wyhash = .init(0),
    moving: std.hash.Wyhash = .init(0),

    pub fn fixed(h: *Hash, v: u64) void {
        h.shape.update(std.mem.asBytes(&v));
    }

    /// Values a held graph takes in place (buffers, lengths); whether each is 0 stays a shape.
    pub fn values(h: *Hash, vs: []const u64) void {
        for (vs) |v| {
            h.moving.update(std.mem.asBytes(&v));
            h.fixed(@intFromBool(v != 0));
        }
    }
};

/// A key without what moves between runs of one held graph (`moving`): the graph's slot.
pub fn slotOf(key: anytype) @TypeOf(key) {
    var slot = key;
    slot.moving = 0;
    return slot;
}

/// Held graphs, each under its slot; `K` has a `moving: u64` field and compares with std.meta.eql.
/// Uses true LRU eviction when at capacity (`max_graphs`) instead of flushing all cached graphs.
pub fn Cache(comptime K: type, comptime max_graphs: usize) type {
    return struct {
        const Self = @This();
        /// A held graph, the whole key it was last recorded for, and its LRU timestamp.
        const Held = struct { key: K, exec: graph.Exec, last_used: u64 = 0 };
        map: std.AutoHashMapUnmanaged(K, Held) = .empty,
        /// Slots run once eagerly and are captured the second time (a one-off pass would never pay its capture back).
        seen: std.AutoHashMapUnmanaged(K, void) = .empty,
        captures: u64 = 0,
        replays: u64 = 0,
        /// Held graphs recorded again with new values and updated in place.
        updates: u64 = 0,
        /// Single-entry LRU evictions performed when `map.count() >= max_graphs`.
        evictions: u64 = 0,
        clock: u64 = 0,
        /// A capture failed: every later pass runs eagerly (logged once).
        off: bool = false,

        pub fn clear(c: *Self, gpa: std.mem.Allocator) void {
            var it = c.map.valueIterator();
            while (it.next()) |h| h.exec.deinit();
            c.map.clearAndFree(gpa);
            c.seen.clearAndFree(gpa);
        }

        pub fn logStats(c: *const Self) void {
            if (c.captures > 0 or c.replays > 0 or c.updates > 0) {
                std.log.info("{s} graphs final: {d} captured, {d} updated, {d} replayed, {d} held, {d} evicted", .{
                    @typeName(K), c.captures, c.updates, c.replays, c.map.count(), c.evictions,
                });
            }
        }

        fn evictLru(c: *Self) void {
            var victim: ?K = null;
            var oldest: u64 = std.math.maxInt(u64);
            var it = c.map.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.last_used < oldest) {
                    oldest = entry.value_ptr.last_used;
                    victim = entry.key_ptr.*;
                }
            }
            if (victim) |vk| {
                if (c.map.fetchRemove(vk)) |kv| {
                    var gone = kv.value.exec;
                    gone.deinit();
                    c.evictions += 1;
                }
            }
        }

        /// Like `run`, but captures on first sight without an eager warmup pass (for fixed-bucket pre-staged passes).
        pub fn runImmediate(c: *Self, gpa: std.mem.Allocator, stream: Stream, key: K, pass: anytype) !void {
            return c.runInner(gpa, stream, key, pass, false);
        }

        /// `pass.run()` (launches only: its uploads already queued) as `key`'s graph, captured first when new.
        pub fn run(c: *Self, gpa: std.mem.Allocator, stream: Stream, key: K, pass: anytype) !void {
            return c.runInner(gpa, stream, key, pass, true);
        }

        fn runInner(c: *Self, gpa: std.mem.Allocator, stream: Stream, key: K, pass: anytype, comptime warmup_eager: bool) !void {
            if (c.off) return pass.run();
            const slot = slotOf(key);
            if (c.map.getPtr(slot)) |h| {
                c.clock += 1;
                h.last_used = c.clock;
                if (std.meta.eql(h.key, key)) {
                    c.replays += 1;
                    return h.exec.launchOn(stream);
                }
                refresh(stream, pass, &h.exec) catch |err| return c.fail(err, pass);
                h.key = key;
                c.updates += 1;
                return h.exec.launchOn(stream);
            }
            if (comptime warmup_eager) {
                if (c.seen.count() >= 4 * max_graphs) c.seen.clearRetainingCapacity();
                if (!c.seen.contains(slot)) {
                    try c.seen.put(gpa, slot, {});
                    return pass.run();
                }
            }
            if (c.map.count() >= max_graphs) c.evictLru();
            var exec = capture(stream, pass) catch |err| return c.fail(err, pass);
            c.clock += 1;
            {
                errdefer exec.deinit();
                try c.map.put(gpa, slot, .{ .key = key, .exec = exec, .last_used = c.clock });
            }
            // The map owns exec: a failed first launch removes its entry, so no destroyed handle stays held.
            c.captures += 1;
            if (c.captures == 1 or (c.captures <= 64 and (c.captures & (c.captures - 1)) == 0) or c.captures % 64 == 0) {
                std.log.info("{s} graphs: {d} captured, {d} updated, {d} replayed, {d} held, {d} evicted", .{
                    @typeName(K), c.captures, c.updates, c.replays, c.map.count(), c.evictions,
                });
            }
            exec.launchOn(stream) catch |err| {
                if (c.map.fetchRemove(slot)) |kv| {
                    var gone = kv.value.exec;
                    gone.deinit();
                }
                return err;
            };
        }

        /// The stream is out of capture again: this pass eagerly, and the ones after it.
        fn fail(c: *Self, err: anyerror, pass: anytype) !void {
            std.log.warn("{s} graphs off: capture failed ({s}), eager from here", .{ @typeName(K), @errorName(err) });
            c.off = true;
            return pass.run();
        }
    };
}

/// The pass's launches recorded into a graph, nothing launched; the stream left uncaptured.
fn record(stream: Stream, pass: anytype) !graph.Graph {
    try graph.beginCapture(stream, .thread_local);
    pass.run() catch |err| {
        if (graph.endCapture(stream)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return graph.endCapture(stream);
}

/// The pass's launches captured and instantiated (uploaded to the device), nothing launched.
fn capture(stream: Stream, pass: anytype) !graph.Exec {
    var g = try record(stream, pass);
    defer g.deinit();
    var exec = try g.instantiate();
    errdefer exec.deinit();
    try exec.upload(stream);
    return exec;
}

/// `exec` with the pass's values recorded now; a pass of other launches (another topology) gets a new executable.
fn refresh(stream: Stream, pass: anytype, exec: *graph.Exec) !void {
    var g = try record(stream, pass);
    defer g.deinit();
    if (try exec.update(g) == .success) return;
    var fresh = try g.instantiate();
    errdefer fresh.deinit();
    try fresh.upload(stream);
    exec.deinit();
    exec.* = fresh;
}
