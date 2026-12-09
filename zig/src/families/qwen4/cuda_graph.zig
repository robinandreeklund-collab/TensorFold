//! Keyed CUDA Graph capture, in-place update, and zero-overhead replay for Qwen4 decode and DFlash2 verify steps.
//!
//! Dynamic per-step inputs (`token_ids`, `pos`, `slot_indices`, `seq_lens`, `row_offsets`) are packed into a
//! single contiguous fixed device staging buffer via one async HtoD copy BEFORE `cuGraphLaunch`, so captured
//! graphs replay with zero re-capture and zero `cuGraphExecUpdate` as long as QSA chunk/sparse topology is unchanged.
const std = @import("std");

pub const Mode = enum(u8) { base, verify };
pub const default_max_graphs: usize = 128;
pub const default_qsa_budget: u32 = 2048;
pub const default_qsa_ratio: u32 = 4;

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

/// Per-stream metadata hashed into the graph key's `shape` (topology seams) and `moving` (in-place updatable ptrs).
pub const SeqMeta = struct {
    slot_index: u32,
    pos: u32,
    rows: u16,
    state_ptr: u64 = 0,
    kv_ptr: u64 = 0,
};

/// Pass-wide invariants for a Qwen4 decode/verify step.
pub const PassMeta = struct {
    scratch_ptr: u64 = 0,
    logits_ptr: u64 = 0,
    taps_ptr: u64 = 0,
    qmmf_part_ptr: u64 = 0,
    replay_ptr: u64 = 0,
    qsa_budget: u32 = default_qsa_budget,
    qsa_ratio: u32 = default_qsa_ratio,
};

/// Batched multi-lane topology invariants where per-stream `rows`/`pos`/buffer pointers
/// live in fixed device descriptor tables uploaded before `cuGraphLaunch`.
pub const BatchedTopology = struct {
    max_item_rows: u16,
    max_end: u32,
    compact: bool = false,
    has_replay: bool = false,
};

/// Key compatible with `cuda.keyed_graph.Cache(Key, max_graphs)`:
/// `slotOf(key)` zeroes `moving` so same-topology buffer switches update in-place via `cuGraphExecUpdate_v2`,
/// while unchanged keys replay directly via `cuGraphLaunch`.
pub const Key = struct {
    mode: Mode,
    kv_int8: bool,
    has_taps: bool,
    streams: u16,
    rows: u16,
    shape: u64 = 0,
    moving: u64 = 0,

    pub fn qsaChunks(pos: u32, rows: u16, budget: u32) u32 {
        const end: u32 = pos + @as(u32, rows);
        return (@min(end, budget + 3) + 511) / 512;
    }

    pub fn qsaScoreTiles(pos: u32, rows: u16, budget: u32, ratio: u32) u32 {
        const end: u32 = pos + @as(u32, rows);
        if (end <= budget) return 0;
        const r = @max(ratio, 1);
        const pooled = (end + r - 1) / r;
        return (pooled + 63) / 64;
    }

    pub fn init(mode: Mode, streams: u16, rows: u16, kv_int8: bool, has_taps: bool, seqs: []const SeqMeta, pass_meta: PassMeta) Key {
        var shape_h = std.hash.Wyhash.init(0);
        var moving_h = std.hash.Wyhash.init(0);

        const hashFixed = struct {
            fn f(h: *std.hash.Wyhash, v: u64) void {
                h.update(std.mem.asBytes(&v));
            }
        }.f;
        const hashMoving = struct {
            fn f(sh: *std.hash.Wyhash, mh: *std.hash.Wyhash, v: u64) void {
                mh.update(std.mem.asBytes(&v));
                const nz: u64 = @intFromBool(v != 0);
                sh.update(std.mem.asBytes(&nz));
            }
        }.f;

        hashMoving(&shape_h, &moving_h, pass_meta.scratch_ptr);
        hashMoving(&shape_h, &moving_h, pass_meta.logits_ptr);
        hashMoving(&shape_h, &moving_h, pass_meta.taps_ptr);
        hashMoving(&shape_h, &moving_h, pass_meta.qmmf_part_ptr);
        hashMoving(&shape_h, &moving_h, pass_meta.replay_ptr);
        hashFixed(&shape_h, pass_meta.qsa_budget);
        hashFixed(&shape_h, pass_meta.qsa_ratio);

        for (seqs) |seq| {
            hashFixed(&shape_h, seq.slot_index);
            hashFixed(&shape_h, seq.rows);
            const is_sparse: u64 = @intFromBool(seq.pos + @as(u32, seq.rows) > pass_meta.qsa_budget);
            hashFixed(&shape_h, is_sparse);
            hashFixed(&shape_h, qsaChunks(seq.pos, seq.rows, pass_meta.qsa_budget));
            hashFixed(&shape_h, qsaScoreTiles(seq.pos, seq.rows, pass_meta.qsa_budget, pass_meta.qsa_ratio));
            hashMoving(&shape_h, &moving_h, seq.state_ptr);
            hashMoving(&shape_h, &moving_h, seq.kv_ptr);
        }

        return .{
            .mode = mode,
            .kv_int8 = kv_int8,
            .has_taps = has_taps,
            .streams = streams,
            .rows = rows,
            .shape = shape_h.final(),
            .moving = moving_h.final(),
        };
    }

    /// Key for batched CUDA lane kernels (GDN/QSA/PLE) whose per-stream metadata is read from
    /// device descriptors staged before `cuGraphLaunch`. Independent of per-stream draft lengths
    /// so variable multi-stream DFlash2 verify batches hit the same bucketed graph slot.
    pub fn initBatched(
        mode: Mode,
        streams: u16,
        rows: u16,
        kv_int8: bool,
        has_taps: bool,
        topo: BatchedTopology,
        pass_meta: PassMeta,
    ) Key {
        var shape_h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
        var moving_h = std.hash.Wyhash.init(0);

        const hashFixed = struct {
            fn f(h: *std.hash.Wyhash, v: u64) void {
                h.update(std.mem.asBytes(&v));
            }
        }.f;
        const hashMoving = struct {
            fn f(sh: *std.hash.Wyhash, mh: *std.hash.Wyhash, v: u64) void {
                mh.update(std.mem.asBytes(&v));
                const nz: u64 = @intFromBool(v != 0);
                sh.update(std.mem.asBytes(&nz));
            }
        }.f;

        hashMoving(&shape_h, &moving_h, pass_meta.scratch_ptr);
        hashMoving(&shape_h, &moving_h, pass_meta.logits_ptr);
        hashMoving(&shape_h, &moving_h, pass_meta.taps_ptr);
        hashMoving(&shape_h, &moving_h, pass_meta.qmmf_part_ptr);
        hashMoving(&shape_h, &moving_h, pass_meta.replay_ptr);
        hashFixed(&shape_h, pass_meta.qsa_budget);
        hashFixed(&shape_h, pass_meta.qsa_ratio);
        hashFixed(&shape_h, topo.max_item_rows);

        const ratio = @max(pass_meta.qsa_ratio, 1);
        const qsa_top: u32 = pass_meta.qsa_budget / ratio;
        const max_complete: u32 = topo.max_end / ratio;
        const score_tiles: u64 = if (max_complete > qsa_top) (max_complete + 63) / 64 else 0;
        const limit: u32 = pass_meta.qsa_budget + ratio - 1;
        const active_chunks: u64 = @max(@as(u32, 1), (@min(topo.max_end, limit) + 511) / 512);
        hashFixed(&shape_h, score_tiles);
        hashFixed(&shape_h, active_chunks);
        hashFixed(&shape_h, @intFromBool(topo.compact));
        hashFixed(&shape_h, @intFromBool(topo.has_replay));

        return .{
            .mode = mode,
            .kv_int8 = kv_int8,
            .has_taps = has_taps,
            .streams = streams,
            .rows = rows,
            .shape = shape_h.final(),
            .moving = moving_h.final(),
        };
    }
};

/// 64-byte-aligned byte offsets inside the single contiguous device staging buffer.
pub const StageLayout = struct {
    max_streams: u16,
    max_rows: u16,
    token_ids_off: usize,
    pos_off: usize,
    slot_indices_off: usize,
    seq_lens_off: usize,
    row_offsets_off: usize,
    total_bytes: usize,

    pub fn init(max_streams: u16, max_rows: u16) !StageLayout {
        if (max_streams == 0 or max_rows == 0 or max_rows < max_streams) return error.GraphStageShape;
        const s_bytes = @as(usize, max_streams) * @sizeOf(u32);
        const r_bytes = @as(usize, max_rows) * @sizeOf(u32);
        const token_ids_off: usize = 0;
        const pos_off = alignUp(token_ids_off + r_bytes, 64);
        const slot_indices_off = alignUp(pos_off + s_bytes, 64);
        const seq_lens_off = alignUp(slot_indices_off + s_bytes, 64);
        const row_offsets_off = alignUp(seq_lens_off + s_bytes, 64);
        const total_bytes = alignUp(row_offsets_off + s_bytes, 64);
        return .{
            .max_streams = max_streams,
            .max_rows = max_rows,
            .token_ids_off = token_ids_off,
            .pos_off = pos_off,
            .slot_indices_off = slot_indices_off,
            .seq_lens_off = seq_lens_off,
            .row_offsets_off = row_offsets_off,
            .total_bytes = total_bytes,
        };
    }
};

/// Per-step host metadata uploaded into fixed device slots before launching the captured graph.
pub const StageInput = struct {
    token_ids: []const u32,
    pos: []const i32,
    slot_indices: []const u32,
    /// Optional per-stream row counts. If empty, rows are split evenly across `pos.len` streams.
    seq_lens: []const u32 = &.{},
    /// Optional per-stream row offsets. If empty, computed as prefix sums of `seq_lens`.
    row_offsets: []const u32 = &.{},
};

/// Fixed device argument slots backed by one contiguous DeviceBuffer and one async upload per step.
pub fn Staging(comptime C: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        layout: StageLayout,
        device: C.DeviceBuffer,
        host: []u8,
        token_ids_dev: u64,
        pos_dev: u64,
        slot_indices_dev: u64,
        seq_lens_dev: u64,
        row_offsets_dev: u64,
        uploads: u64 = 0,

        pub fn init(a: std.mem.Allocator, driver: *const C.Driver, max_streams: u16, max_rows: u16) !Self {
            const layout = try StageLayout.init(max_streams, max_rows);
            const host = try a.alloc(u8, layout.total_bytes);
            errdefer a.free(host);
            @memset(host, 0);
            var device = try C.DeviceBuffer.alloc(driver, layout.total_bytes);
            errdefer device.free();
            const base = device.ptr;
            return .{
                .a = a,
                .layout = layout,
                .device = device,
                .host = host,
                .token_ids_dev = base + layout.token_ids_off,
                .pos_dev = base + layout.pos_off,
                .slot_indices_dev = base + layout.slot_indices_off,
                .seq_lens_dev = base + layout.seq_lens_off,
                .row_offsets_dev = base + layout.row_offsets_off,
            };
        }

        pub fn deinit(self: *Self) void {
            self.device.free();
            self.a.free(self.host);
            self.* = undefined;
        }

        /// Packs all dynamic step metadata into `self.host` and issues ONE async HtoD copy on `stream`.
        pub fn stageAsync(self: *Self, stream: C.Stream, input: StageInput) !void {
            const n_rows = input.token_ids.len;
            const n_streams = input.pos.len;
            if (n_rows == 0 or n_streams == 0) return error.GraphStageEmpty;
            if (n_rows > self.layout.max_rows or n_streams > self.layout.max_streams) return error.GraphStageOverflow;
            if (input.slot_indices.len != n_streams) return error.GraphStageMismatch;
            if (input.seq_lens.len != 0 and input.seq_lens.len != n_streams) return error.GraphStageMismatch;
            if (input.row_offsets.len != 0 and input.row_offsets.len != n_streams) return error.GraphStageMismatch;

            const dst_tokens: []u32 = @alignCast(std.mem.bytesAsSlice(u32, self.host[self.layout.token_ids_off .. self.layout.token_ids_off + n_rows * 4]));
            const dst_pos: []i32 = @alignCast(std.mem.bytesAsSlice(i32, self.host[self.layout.pos_off .. self.layout.pos_off + n_streams * 4]));
            const dst_slots: []u32 = @alignCast(std.mem.bytesAsSlice(u32, self.host[self.layout.slot_indices_off .. self.layout.slot_indices_off + n_streams * 4]));
            const dst_lens: []u32 = @alignCast(std.mem.bytesAsSlice(u32, self.host[self.layout.seq_lens_off .. self.layout.seq_lens_off + n_streams * 4]));
            const dst_offs: []u32 = @alignCast(std.mem.bytesAsSlice(u32, self.host[self.layout.row_offsets_off .. self.layout.row_offsets_off + n_streams * 4]));

            @memcpy(dst_tokens, input.token_ids);
            @memcpy(dst_pos, input.pos);
            @memcpy(dst_slots, input.slot_indices);

            if (input.seq_lens.len > 0) {
                var total: usize = 0;
                for (input.seq_lens, 0..) |len, i| {
                    if (len == 0) return error.GraphStageMismatch;
                    dst_lens[i] = len;
                    if (input.row_offsets.len == 0) dst_offs[i] = @intCast(total);
                    total += len;
                }
                if (total != n_rows) return error.GraphStageMismatch;
            } else {
                if (n_rows % n_streams != 0) return error.GraphStageMismatch;
                const per: u32 = @intCast(n_rows / n_streams);
                for (0..n_streams) |i| {
                    dst_lens[i] = per;
                    if (input.row_offsets.len == 0) dst_offs[i] = @as(u32, @intCast(i)) * per;
                }
            }
            if (input.row_offsets.len > 0) @memcpy(dst_offs, input.row_offsets);

            try self.device.uploadAsync(0, self.host, stream.handle);
            self.uploads += 1;
        }
    };
}

/// Complete keyed CUDA Graph manager for Qwen4 decode and verify passes.
pub fn Runner(comptime C: type, comptime max_graphs: usize) type {
    return struct {
        const Self = @This();
        pub const Stats = struct {
            captures: u64,
            updates: u64,
            replays: u64,
            held: usize,
            evictions: u64,
            uploads: u64,
            off: bool,
        };

        cache: C.keyed_graph.Cache(Key, max_graphs) = .{},
        staging: Staging(C),
        enabled: bool,

        pub fn init(a: std.mem.Allocator, driver: *const C.Driver, max_streams: u16, max_rows: u16, enabled: bool) !Self {
            return .{
                .staging = try Staging(C).init(a, driver, max_streams, max_rows),
                .enabled = enabled,
            };
        }

        pub fn clear(self: *Self, gpa: std.mem.Allocator) void {
            self.cache.clear(gpa);
        }

        pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
            self.cache.clear(gpa);
            self.staging.deinit();
        }

        pub fn logStats(self: *const Self) void {
            if (@hasDecl(@TypeOf(self.cache), "logStats")) {
                self.cache.logStats();
            }
        }

        pub fn stats(self: *const Self) Stats {
            return .{
                .captures = self.cache.captures,
                .updates = self.cache.updates,
                .replays = self.cache.replays,
                .held = self.cache.map.count(),
                .evictions = if (@hasField(@TypeOf(self.cache), "evictions")) self.cache.evictions else 0,
                .uploads = self.staging.uploads,
                .off = self.cache.off,
            };
        }

        /// Executes `pass.run()` via keyed graph when the caller has already staged all dynamic inputs
        /// into fixed device descriptor buffers (eliminating redundant unused staging HtoD copies).
        pub fn runPrestaged(self: *Self, gpa: std.mem.Allocator, stream: C.Stream, key: Key, pass: anytype) !void {
            if (key.rows == 0 or key.streams == 0) return error.GraphStageEmpty;
            if (!self.enabled) return pass.run();
            try self.cache.run(gpa, stream, key, pass);
        }

        /// Stages dynamic inputs asynchronously into fixed device slots, then executes `pass.run()` via keyed graph
        /// (warmup eager on first sight of a slot, captured on second, replayed on identical keys, updated in-place on `moving` changes).
        pub fn run(self: *Self, gpa: std.mem.Allocator, stream: C.Stream, key: Key, input: StageInput, pass: anytype) !void {
            if (key.rows == 0 or key.streams == 0) return error.GraphStageEmpty;
            if (input.token_ids.len != key.rows or input.pos.len != key.streams) return error.GraphStageMismatch;
            try self.staging.stageAsync(stream, input);
            if (!self.enabled) return pass.run();
            try self.cache.run(gpa, stream, key, pass);
        }
    };
}

test "Qwen4 CUDA graph Key separates mode, rows, streams, kv_int8, has_taps, QSA seams, and moving pointers" {
    const s0 = [_]SeqMeta{.{ .slot_index = 0, .pos = 100, .rows = 1, .state_ptr = 0x1000, .kv_ptr = 0x2000 }};
    const p0: PassMeta = .{ .scratch_ptr = 0x3000, .logits_ptr = 0x4000 };

    const k_base = Key.init(.base, 1, 1, true, false, &s0, p0);
    // Changing pos within the same 512-token dense QSA chunk produces the EXACT same key (zero-update replay!)
    const s0_next = [_]SeqMeta{.{ .slot_index = 0, .pos = 101, .rows = 1, .state_ptr = 0x1000, .kv_ptr = 0x2000 }};
    try std.testing.expectEqual(k_base, Key.init(.base, 1, 1, true, false, &s0_next, p0));

    // Crossing the 512-token QSA chunk seam changes `shape`
    const s_chunk = [_]SeqMeta{.{ .slot_index = 0, .pos = 512, .rows = 1, .state_ptr = 0x1000, .kv_ptr = 0x2000 }};
    const k_chunk = Key.init(.base, 1, 1, true, false, &s_chunk, p0);
    try std.testing.expect(k_base.shape != k_chunk.shape);

    // Crossing dense -> sparse QSA transition (budget = 2048) changes `shape`
    const s_dense_edge = [_]SeqMeta{.{ .slot_index = 0, .pos = 2047, .rows = 1, .state_ptr = 0x1000, .kv_ptr = 0x2000 }};
    const s_sparse_edge = [_]SeqMeta{.{ .slot_index = 0, .pos = 2048, .rows = 1, .state_ptr = 0x1000, .kv_ptr = 0x2000 }};
    try std.testing.expect(Key.init(.base, 1, 1, true, false, &s_dense_edge, p0).shape != Key.init(.base, 1, 1, true, false, &s_sparse_edge, p0).shape);

    // Crossing QSA sparse score-tile boundary (64 * ratio = 256 tokens: 2304 -> 2305) changes `shape`
    const s_tile_a = [_]SeqMeta{.{ .slot_index = 0, .pos = 2303, .rows = 1, .state_ptr = 0x1000, .kv_ptr = 0x2000 }};
    const s_tile_b = [_]SeqMeta{.{ .slot_index = 0, .pos = 2304, .rows = 1, .state_ptr = 0x1000, .kv_ptr = 0x2000 }};
    try std.testing.expect(Key.init(.base, 1, 1, true, false, &s_tile_a, p0).shape != Key.init(.base, 1, 1, true, false, &s_tile_b, p0).shape);

    // Changing only state_ptr preserves `shape` (same graph slot) while changing `moving` (triggers in-place update!)
    const s_moved = [_]SeqMeta{.{ .slot_index = 0, .pos = 100, .rows = 1, .state_ptr = 0x9000, .kv_ptr = 0x2000 }};
    const k_moved = Key.init(.base, 1, 1, true, false, &s_moved, p0);
    try std.testing.expectEqual(k_base.shape, k_moved.shape);
    try std.testing.expect(k_base.moving != k_moved.moving);

    // Mode, kv_int8, has_taps, streams, rows all differentiate keys
    try std.testing.expect(!std.meta.eql(k_base, Key.init(.verify, 1, 1, true, false, &s0, p0)));
    try std.testing.expect(!std.meta.eql(k_base, Key.init(.base, 1, 1, false, false, &s0, p0)));
    try std.testing.expect(!std.meta.eql(k_base, Key.init(.base, 1, 1, true, true, &s0, p0)));
}

test "Qwen4 CUDA graph Staging and Runner manage fixed device slots, single async upload, capture, replay, and update" {
    const MockCuda = struct {
        pub const Driver = struct { id: u32 = 1 };
        pub const Stream = struct { d: *const Driver, handle: usize = 1 };
        pub var uploaded_bytes: usize = 0;
        pub var last_token0: u32 = 0;
        pub var last_pos0: i32 = 0;
        pub var last_slot0: u32 = 0;
        pub var last_len0: u32 = 0;
        pub var last_off1: u32 = 0;
        pub var fail_next_capture: bool = false;

        pub const DeviceBuffer = struct {
            ptr: u64,
            len: usize,
            pub fn alloc(_: *const Driver, len: usize) !@This() {
                return .{ .ptr = 0x50000000, .len = len };
            }
            pub fn free(_: *@This()) void {}
            pub fn uploadAsync(self: @This(), offset: usize, bytes: []const u8, _: usize) !void {
                std.debug.assert(offset == 0 and bytes.len == self.len);
                uploaded_bytes = bytes.len;
                const layout = StageLayout.init(16, 128) catch unreachable;
                last_token0 = std.mem.readInt(u32, bytes[layout.token_ids_off..][0..4], .little);
                last_pos0 = std.mem.readInt(i32, bytes[layout.pos_off..][0..4], .little);
                last_slot0 = std.mem.readInt(u32, bytes[layout.slot_indices_off..][0..4], .little);
                last_len0 = std.mem.readInt(u32, bytes[layout.seq_lens_off..][0..4], .little);
                last_off1 = std.mem.readInt(u32, bytes[layout.row_offsets_off + 4 ..][0..4], .little);
            }
        };

        pub const keyed_graph = struct {
            pub fn slotOf(k: anytype) @TypeOf(k) {
                var slot = k;
                slot.moving = 0;
                return slot;
            }
            pub fn Cache(comptime K: type, comptime max_graphs: usize) type {
                return struct {
                    const Self = @This();
                    map: std.AutoHashMapUnmanaged(K, K) = .empty,
                    seen: std.AutoHashMapUnmanaged(K, void) = .empty,
                    captures: u64 = 0,
                    replays: u64 = 0,
                    updates: u64 = 0,
                    off: bool = false,
                    pub fn clear(c: *Self, gpa: std.mem.Allocator) void {
                        c.map.clearAndFree(gpa);
                        c.seen.clearAndFree(gpa);
                    }
                    pub fn run(c: *Self, gpa: std.mem.Allocator, _: Stream, key: K, pass: anytype) !void {
                        if (c.off) return pass.run();
                        const slot = slotOf(key);
                        if (c.map.getPtr(slot)) |held| {
                            if (std.meta.eql(held.*, key)) {
                                c.replays += 1;
                                return;
                            }
                            held.* = key;
                            c.updates += 1;
                            return;
                        }
                        if (c.map.count() >= max_graphs) c.clear(gpa);
                        if (!c.seen.contains(slot)) {
                            try c.seen.put(gpa, slot, {});
                            return pass.run();
                        }
                        if (fail_next_capture) {
                            fail_next_capture = false;
                            c.off = true;
                            return pass.run();
                        }
                        try pass.run();
                        try c.map.put(gpa, slot, key);
                        c.captures += 1;
                    }
                };
            }
        };
    };

    const a = std.testing.allocator;
    const d: MockCuda.Driver = .{};
    const s: MockCuda.Stream = .{ .d = &d };
    var runner = try Runner(MockCuda, 16).init(a, &d, 16, 128, true);
    defer runner.deinit(a);

    // Verify 64-byte alignment of all fixed device argument slots
    try std.testing.expectEqual(@as(u64, 0), runner.staging.token_ids_dev & 63);
    try std.testing.expectEqual(@as(u64, 0), runner.staging.pos_dev & 63);
    try std.testing.expectEqual(@as(u64, 0), runner.staging.slot_indices_dev & 63);
    try std.testing.expectEqual(@as(u64, 0), runner.staging.seq_lens_dev & 63);
    try std.testing.expectEqual(@as(u64, 0), runner.staging.row_offsets_dev & 63);

    const Pass = struct {
        eager_runs: *usize,
        pub fn run(self: @This()) !void {
            self.eager_runs.* += 1;
        }
    };
    var runs: usize = 0;
    const pass: Pass = .{ .eager_runs = &runs };

    // 2-stream DFlash2 verify step (16 rows = 8 rows/stream)
    const seqs_a = [_]SeqMeta{
        .{ .slot_index = 0, .pos = 120, .rows = 8, .state_ptr = 0x1000, .kv_ptr = 0x2000 },
        .{ .slot_index = 1, .pos = 240, .rows = 8, .state_ptr = 0x3000, .kv_ptr = 0x4000 },
    };
    const pmeta: PassMeta = .{ .scratch_ptr = 0xA000, .logits_ptr = 0xB000, .taps_ptr = 0xC000 };
    const k1 = Key.init(.verify, 2, 16, true, true, &seqs_a, pmeta);
    var tokens: [16]u32 = .{ 42, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const pos1 = [_]i32{ 120, 240 };
    const slots1 = [_]u32{ 0, 1 };

    // 1st run: eager warmup + 1 async upload
    try runner.run(a, s, k1, .{ .token_ids = &tokens, .pos = &pos1, .slot_indices = &slots1 }, pass);
    try std.testing.expectEqual(@as(usize, 1), runs);
    try std.testing.expectEqual(@as(u32, 42), MockCuda.last_token0);
    try std.testing.expectEqual(@as(i32, 120), MockCuda.last_pos0);
    try std.testing.expectEqual(@as(u32, 0), MockCuda.last_slot0);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last_len0);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last_off1);

    // 2nd run: capture
    try runner.run(a, s, k1, .{ .token_ids = &tokens, .pos = &pos1, .slot_indices = &slots1 }, pass);
    try std.testing.expectEqual(@as(u64, 1), runner.stats().captures);

    // 3rd run: new tokens + advanced pos inside same 512-token QSA chunk -> REPLAY (0 updates, 0 new captures!)
    tokens[0] = 999;
    const pos2 = [_]i32{ 128, 248 };
    const seqs_b = [_]SeqMeta{
        .{ .slot_index = 0, .pos = 128, .rows = 8, .state_ptr = 0x1000, .kv_ptr = 0x2000 },
        .{ .slot_index = 1, .pos = 248, .rows = 8, .state_ptr = 0x3000, .kv_ptr = 0x4000 },
    };
    const k2 = Key.init(.verify, 2, 16, true, true, &seqs_b, pmeta);
    try runner.run(a, s, k2, .{ .token_ids = &tokens, .pos = &pos2, .slot_indices = &slots1 }, pass);
    try std.testing.expectEqual(@as(u64, 1), runner.stats().replays);
    try std.testing.expectEqual(@as(u64, 0), runner.stats().updates);
    try std.testing.expectEqual(@as(u32, 999), MockCuda.last_token0);
    try std.testing.expectEqual(@as(i32, 128), MockCuda.last_pos0);

    // 4th run: moving pointer changes -> in-place UPDATE (no new capture!)
    const seqs_c = [_]SeqMeta{
        .{ .slot_index = 0, .pos = 128, .rows = 8, .state_ptr = 0x5555, .kv_ptr = 0x2000 },
        .{ .slot_index = 1, .pos = 248, .rows = 8, .state_ptr = 0x3000, .kv_ptr = 0x4000 },
    };
    const k3 = Key.init(.verify, 2, 16, true, true, &seqs_c, pmeta);
    try runner.run(a, s, k3, .{ .token_ids = &tokens, .pos = &pos2, .slot_indices = &slots1 }, pass);
    try std.testing.expectEqual(@as(u64, 1), runner.stats().updates);
    try std.testing.expectEqual(@as(u64, 1), runner.stats().captures);

    // Mismatched stage input is rejected cleanly
    try std.testing.expectError(error.GraphStageMismatch, runner.run(a, s, k3, .{ .token_ids = tokens[0..8], .pos = &pos2, .slot_indices = &slots1 }, pass));

    // Capture failure degrades cleanly to eager
    const k_new = Key.init(.base, 1, 1, true, false, seqs_a[0..1], pmeta);
    try runner.run(a, s, k_new, .{ .token_ids = tokens[0..1], .pos = pos1[0..1], .slot_indices = slots1[0..1] }, pass);
    MockCuda.fail_next_capture = true;
    try runner.run(a, s, k_new, .{ .token_ids = tokens[0..1], .pos = pos1[0..1], .slot_indices = slots1[0..1] }, pass);
    try std.testing.expect(runner.stats().off);
}

test "Qwen4 CUDA graph Key.initBatched tracks qmmf_part/replay pointers, replay flag, and batched QSA seams" {
    const p0: PassMeta = .{
        .scratch_ptr = 0x3000,
        .logits_ptr = 0x4000,
        .taps_ptr = 0x5000,
        .qmmf_part_ptr = 0x6000,
        .replay_ptr = 0x7000,
    };
    const t0: BatchedTopology = .{ .max_item_rows = 8, .max_end = 120, .compact = true, .has_replay = true };
    const k0 = Key.initBatched(.verify, 16, 112, true, true, t0, p0);

    // Same 512-token QSA chunk -> identical key (zero-update replay!)
    const t1: BatchedTopology = .{ .max_item_rows = 8, .max_end = 400, .compact = true, .has_replay = true };
    try std.testing.expectEqual(k0, Key.initBatched(.verify, 16, 112, true, true, t1, p0));

    // Crossing 512-token QSA chunk seam changes shape
    const t_chunk: BatchedTopology = .{ .max_item_rows = 8, .max_end = 520, .compact = true, .has_replay = true };
    try std.testing.expect(k0.shape != Key.initBatched(.verify, 16, 112, true, true, t_chunk, p0).shape);

    // Moving qmmf_part_ptr preserves shape while changing moving (prevents Xid 31 stale pointer!)
    var p_moved = p0;
    p_moved.qmmf_part_ptr = 0x99990000;
    const k_moved = Key.initBatched(.verify, 16, 112, true, true, t0, p_moved);
    try std.testing.expectEqual(k0.shape, k_moved.shape);
    try std.testing.expect(k0.moving != k_moved.moving);

    // Moving replay_ptr preserves shape while changing moving
    var p_rmoved = p0;
    p_rmoved.replay_ptr = 0xAAAA0000;
    const k_rmoved = Key.initBatched(.verify, 16, 112, true, true, t0, p_rmoved);
    try std.testing.expectEqual(k0.shape, k_rmoved.shape);
    try std.testing.expect(k0.moving != k_rmoved.moving);

    // Toggling has_replay changes shape
    var t_norep = t0;
    t_norep.has_replay = false;
    try std.testing.expect(k0.shape != Key.initBatched(.verify, 16, 112, true, true, t_norep, p0).shape);
}

test "Qwen4 CUDA graph Runner.runPrestaged holds multiple bucket keys with zero thrashing and zero redundant staging uploads" {
    const MockCuda2 = struct {
        pub const Driver = struct {};
        pub const Stream = struct { d: *const Driver, handle: usize = 1 };
        pub const DeviceBuffer = struct {
            ptr: u64 = 0x100000,
            len: usize = 0,
            pub fn alloc(_: *const Driver, bytes: usize) !@This() {
                return .{ .ptr = 0x100000, .len = bytes };
            }
            pub fn free(_: *@This()) void {}
            pub fn uploadAsync(_: @This(), _: usize, _: []const u8, _: usize) !void {}
        };
        pub const keyed_graph = struct {
            pub fn slotOf(k: anytype) @TypeOf(k) {
                var slot = k;
                slot.moving = 0;
                return slot;
            }
            pub fn Cache(comptime K: type, comptime max_graphs: usize) type {
                return struct {
                    const Self = @This();
                    const Entry = struct { key: K, last_used: u64 };
                    map: std.AutoHashMapUnmanaged(K, Entry) = .empty,
                    seen: std.AutoHashMapUnmanaged(K, void) = .empty,
                    captures: u64 = 0,
                    replays: u64 = 0,
                    updates: u64 = 0,
                    evictions: u64 = 0,
                    clock: u64 = 0,
                    off: bool = false,
                    pub fn clear(c: *Self, gpa: std.mem.Allocator) void {
                        c.map.clearAndFree(gpa);
                        c.seen.clearAndFree(gpa);
                    }
                    pub fn logStats(_: *const Self) void {}
                    pub fn run(c: *Self, gpa: std.mem.Allocator, _: Stream, key: K, pass: anytype) !void {
                        if (c.off) return pass.run();
                        const slot = slotOf(key);
                        if (c.map.getPtr(slot)) |h| {
                            c.clock += 1;
                            h.last_used = c.clock;
                            if (std.meta.eql(h.key, key)) {
                                c.replays += 1;
                                return;
                            }
                            h.key = key;
                            c.updates += 1;
                            return;
                        }
                        if (!c.seen.contains(slot)) {
                            try c.seen.put(gpa, slot, {});
                            return pass.run();
                        }
                        if (c.map.count() >= max_graphs) {
                            var victim: ?K = null;
                            var oldest: u64 = std.math.maxInt(u64);
                            var it = c.map.iterator();
                            while (it.next()) |e| {
                                if (e.value_ptr.last_used < oldest) {
                                    oldest = e.value_ptr.last_used;
                                    victim = e.key_ptr.*;
                                }
                            }
                            if (victim) |vk| {
                                _ = c.map.remove(vk);
                                c.evictions += 1;
                            }
                        }
                        try pass.run();
                        c.clock += 1;
                        try c.map.put(gpa, slot, .{ .key = key, .last_used = c.clock });
                        c.captures += 1;
                    }
                };
            }
        };
    };

    const a = std.testing.allocator;
    const d: MockCuda2.Driver = .{};
    const s: MockCuda2.Stream = .{ .d = &d };
    var runner = try Runner(MockCuda2, 8).init(a, &d, 16, 128, true);
    defer runner.deinit(a);

    const Pass = struct {
        runs: *usize,
        pub fn run(self: @This()) !void {
            self.runs.* += 1;
        }
    };
    var runs: usize = 0;
    const pass: Pass = .{ .runs = &runs };
    const pmeta: PassMeta = .{ .scratch_ptr = 0x3000, .logits_ptr = 0x4000, .taps_ptr = 0x5000 };
    const buckets = [_]u16{ 4, 8, 16, 32, 48, 64, 96, 128 };

    // Warmup + capture all 8 buckets
    for (buckets) |rows| {
        const k = Key.initBatched(.verify, if (rows <= 8) 1 else 16, rows, true, true, .{ .max_item_rows = @min(rows, 8), .max_end = 200, .compact = true, .has_replay = true }, pmeta);
        try runner.runPrestaged(a, s, k, pass);
        try runner.runPrestaged(a, s, k, pass);
    }
    try std.testing.expectEqual(@as(u64, 8), runner.stats().captures);
    try std.testing.expectEqual(@as(usize, 8), runner.stats().held);
    try std.testing.expectEqual(@as(u64, 0), runner.stats().evictions);
    try std.testing.expectEqual(@as(u64, 0), runner.stats().uploads);

    // Steady-state alternating across all 8 buckets -> 100% replays, 0 evictions, 0 new captures!
    for (0..4) |_| {
        for (buckets) |rows| {
            const k = Key.initBatched(.verify, if (rows <= 8) 1 else 16, rows, true, true, .{ .max_item_rows = @min(rows, 8), .max_end = 250, .compact = true, .has_replay = true }, pmeta);
            try runner.runPrestaged(a, s, k, pass);
        }
    }
    try std.testing.expectEqual(@as(u64, 8), runner.stats().captures);
    try std.testing.expectEqual(@as(u64, 32), runner.stats().replays);
    try std.testing.expectEqual(@as(u64, 0), runner.stats().evictions);
    try std.testing.expectEqual(@as(usize, 8), runner.stats().held);
}
