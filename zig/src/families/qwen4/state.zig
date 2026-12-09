//! One stream owns its KV prefix and recurrent frames; zero-copy frame swaps eliminate redundant begin/keep copies.
const std = @import("std");
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
pub fn State(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: B.Buffer, offset: usize, len: usize };
        const Phase = enum { empty, ready, working, verified, poisoned };
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        layout: layout_.Layout,
        buffer: B.Buffer,
        has_buffer: bool = true,
        tokens: []u32,
        window: usize,
        bytes: usize,
        /// Optional shared engine frame pool (non-owning); when null, frames live in `buffer` after `kv_bytes`.
        pool: ?B.Buffer = null,
        pool_frames: usize = 0,
        live_slot: usize = 0,
        backup_slot: ?usize = null,
        row_base: usize = 1,
        /// Compact single-layer scratch mode (used for chunked prefill and low-VRAM batched verify).
        compact: bool = false,
        compact_buf: ?B.Buffer = null,
        compact_off: usize = 0,
        compact_stride: usize = 0,
        compact_end_frame: usize = 0,
        compact_verified: bool = false,
        final_only: bool = false,
        direct_end_frame: bool = false,
        saved_state_bytes: usize = 0,
        pending_tokens: [16]u32 = @splat(0),
        pos: usize = 0,
        base_pos: usize = 0,
        /// The stream's image positions (engine.setMedia): its block's device address, and its 1-based slot; 0: text.
        media_ptr: u64 = 0,
        media: u32 = 0,
        media_n: usize = 0,
        media_delta: i32 = 0,
        rows: usize = 0,
        phase: Phase = .empty,
        base_valid: bool = false,
        recorded: [cfg.max_layers]bool = @splat(false),
        /// Allocation alone queues no writes; reset initializes the frame after ownership has transferred.
        pub fn open(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64) !Self {
            return openWithFormat(a, backend, c, capacity, window, budget, .bf16);
        }
        pub fn openWithFormat(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64, kv_format: layout_.KvFormat) !Self {
            const layout = try layout_.Layout.ofFormat(c, capacity, kv_format);
            const n = try layout.deviceBytes(window);
            if (try B.allocationBytes(n) > budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, capacity);
            errdefer a.free(tokens);
            return .{ .a = a, .backend = backend, .c = c, .layout = layout, .buffer = try backend.allocate(n), .tokens = tokens, .window = window, .bytes = n };
        }
        /// Engine-pooled stream: owns only its KV prefix and references one live frame inside the shared frame pool.
        pub fn openPooled(
            a: std.mem.Allocator,
            backend: *B,
            c: *const cfg.Config,
            capacity: usize,
            window: usize,
            kv_budget: u64,
            kv_format: layout_.KvFormat,
            pool: ?B.Buffer,
            pool_frames: usize,
            initial_live: usize,
        ) !Self {
            const layout = try layout_.Layout.ofFormat(c, capacity, kv_format);
            if (window == 0 or window > 512) return error.Qwen4Window;
            if (layout.state_bytes > 0 and (pool == null or initial_live >= pool_frames)) return error.Qwen4StateRange;
            const n = layout.kv_bytes;
            if (n > 0 and try B.allocationBytes(n) > kv_budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, capacity);
            errdefer a.free(tokens);
            const buf: B.Buffer = if (n > 0) try backend.allocate(n) else undefined;
            return .{
                .a = a,
                .backend = backend,
                .c = c,
                .layout = layout,
                .buffer = buf,
                .has_buffer = n > 0,
                .tokens = tokens,
                .window = window,
                .bytes = n,
                .pool = pool,
                .pool_frames = pool_frames,
                .live_slot = initial_live,
            };
        }
        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }
        /// The engine may drain all its slots once; a failed drain must retain every slot instead.
        pub fn deinitDrained(s: *Self) void {
            if (s.has_buffer) s.backend.release(s.buffer);
            s.a.free(s.tokens);
            s.* = undefined;
        }
        pub fn realStateBytes(s: *const Self) usize {
            return if (s.saved_state_bytes != 0) s.saved_state_bytes else s.layout.state_bytes;
        }
        pub fn restoreLayout(s: *Self) void {
            if (s.saved_state_bytes != 0) {
                s.layout.state_bytes = s.saved_state_bytes;
                s.saved_state_bytes = 0;
            }
            s.compact = false;
            s.compact_buf = null;
            s.compact_off = 0;
            s.compact_stride = 0;
            s.final_only = false;
            s.direct_end_frame = false;
        }
        /// A failed queued write poisons this stream, while retaining every resource until a successful drain.
        pub fn poison(s: *Self) void {
            s.restoreLayout();
            s.phase = .poisoned;
        }
        pub fn reset(s: *Self) !void {
            s.poison();
            const sb = s.realStateBytes();
            if (s.pool) |pool| {
                if (s.has_buffer and s.bytes > 0) try s.backend.zero(s.buffer, 0, s.bytes);
                if (sb > 0) try s.backend.zero(pool, s.live_slot * sb, sb);
            } else {
                if (s.bytes > 0) try s.backend.zero(s.buffer, 0, s.bytes);
                s.live_slot = 0;
            }
            s.pos = 0;
            s.base_pos = 0;
            s.media_ptr = 0;
            s.media = 0;
            s.media_n = 0;
            s.media_delta = 0;
            s.rows = 0;
            s.base_valid = false;
            s.backup_slot = null;
            s.compact_verified = false;
            s.phase = .ready;
        }
        pub fn layers(s: *const Self) usize {
            return s.layout.count;
        }
        pub fn history(s: *const Self) []const u32 {
            return s.tokens[0..s.pos];
        }
        fn frame(s: *const Self, slot: usize, range: layout_.Range) !View {
            const sb = s.realStateBytes();
            if (range.offset > sb or range.bytes > sb - range.offset) return error.Qwen4StateRange;
            if (s.pool) |pool| {
                if (slot >= s.pool_frames) return error.Qwen4StateRange;
                return .{ .buffer = pool, .offset = slot * sb + range.offset, .len = range.bytes };
            }
            if (slot > s.window) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = s.layout.kv_bytes + slot * sb + range.offset, .len = range.bytes };
        }
        pub fn current(s: *const Self, range: layout_.Range) !View {
            return s.frame(s.live_slot, range);
        }
        pub fn base(s: *const Self, range: layout_.Range) !View {
            return s.frame(s.backup_slot orelse s.live_slot, range);
        }
        fn compactSubOffset(s: *const Self, range: layout_.Range) !usize {
            for (s.layout.layers[0..s.layout.count]) |layer| {
                if (layer.conv.bytes != 0 and layer.conv.offset == range.offset and layer.conv.bytes == range.bytes) return s.layout.conv_sub;
                if (layer.recurrent.bytes != 0 and layer.recurrent.offset == range.offset and layer.recurrent.bytes == range.bytes) return s.layout.recurrent_sub;
                if (layer.ple.bytes != 0 and layer.ple.offset == range.offset and layer.ple.bytes == range.bytes) return s.layout.ple_sub;
            }
            return error.Qwen4StateRange;
        }
        pub fn row(s: *const Self, index: usize, range: layout_.Range) !View {
            if ((s.phase != .working and s.phase != .verified) or index >= s.rows) return error.Qwen4StateRow;
            if (s.compact) {
                if (s.direct_end_frame) return s.frame(s.compact_end_frame, range);
                const sub = try s.compactSubOffset(range);
                const slot_idx: usize = if (s.final_only) 0 else index;
                return .{ .buffer = s.compact_buf.?, .offset = s.compact_off + slot_idx * s.compact_stride + sub, .len = range.bytes };
            }
            return s.frame(s.row_base + index, range);
        }
        /// One layer's outputs occupy the same range in each complete kept frame, separated by the frame stride.
        pub fn rowSpan(s: *const Self, range: layout_.Range) !View {
            if (s.compact and (s.final_only or s.direct_end_frame)) {
                return s.row(s.rows - 1, range);
            }
            var out = try s.row(0, range);
            const stride = if (s.compact) s.compact_stride else s.realStateBytes();
            out.len = try std.math.add(usize, try std.math.mul(usize, s.rows - 1, stride), range.bytes);
            if (!s.compact and s.pool == null) {
                if (out.offset > s.bytes or out.len > s.bytes - out.offset) return error.Qwen4StateRange;
            }
            return out;
        }
        pub fn kv(s: *const Self, range: layout_.Range) !View {
            if (!s.has_buffer or range.offset > s.layout.kv_bytes or range.bytes > s.layout.kv_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = range.offset, .len = range.bytes };
        }
        pub fn canBegin(s: *const Self, rows: usize) !void {
            if (s.phase != .ready) return error.Qwen4StatePhase;
            if (rows == 0 or rows > s.window or rows > s.layout.capacity - s.pos) return error.Qwen4StateCapacity;
        }
        pub fn canBeginPrefill(s: *const Self, rows: usize) !void {
            if (s.phase != .ready) return error.Qwen4StatePhase;
            if (rows == 0 or rows > s.layout.capacity - s.pos) return error.Qwen4StateCapacity;
        }
        /// Standalone begin: `current` is read-only during forward, so no base DtoD copy is needed.
        pub fn begin(s: *Self, rows: usize) !void {
            try s.canBegin(rows);
            s.row_base = if (s.live_slot == 0) 1 else 0;
            s.backup_slot = null;
            s.base_pos = s.pos;
            s.rows = rows;
            s.base_valid = true;
            s.compact_verified = false;
            s.recorded = @splat(false);
            s.phase = .working;
        }
        /// Engine-pooled full-row begin: assigns `rows` contiguous frames in `pool`; only copies if caller needs a backup.
        pub fn beginPooled(s: *Self, rows: usize, row_base: usize, backup_slot: ?usize) !void {
            try s.canBegin(rows);
            const sb = s.realStateBytes();
            if (sb > 0) {
                if (s.pool == null or row_base + rows > s.pool_frames) return error.Qwen4StateRange;
                if (backup_slot) |bk| {
                    if (bk >= s.pool_frames) return error.Qwen4StateRange;
                    s.base_valid = false;
                    s.poison();
                    try s.backend.copy(s.pool.?, bk * sb, s.pool.?, s.live_slot * sb, sb);
                }
            }
            s.row_base = row_base;
            s.backup_slot = backup_slot;
            s.base_pos = s.pos;
            s.rows = rows;
            s.base_valid = true;
            s.compact_verified = false;
            s.recorded = @splat(false);
            s.phase = .working;
        }
        /// Compact single-layer begin: prefill (`is_prefill = true`) or low-VRAM batched verify (`is_prefill = false`).
        pub fn beginCompact(
            s: *Self,
            tokens: []const u32,
            compact_buf: ?B.Buffer,
            compact_off: usize,
            end_frame: usize,
            is_prefill: bool,
            backup_slot: ?usize,
        ) !void {
            if (is_prefill) try s.canBeginPrefill(tokens.len) else try s.canBegin(tokens.len);
            const sb = s.realStateBytes();
            if (sb > 0) {
                if (s.pool == null or end_frame >= s.pool_frames) return error.Qwen4StateRange;
                if (s.layout.layer_stride > 0 and compact_buf == null) return error.Qwen4StateRange;
                if (backup_slot) |bk| {
                    if (bk >= s.pool_frames) return error.Qwen4StateRange;
                    s.base_valid = false;
                    s.poison();
                    try s.backend.copy(s.pool.?, bk * sb, s.pool.?, s.live_slot * sb, sb);
                }
            }
            if (!is_prefill) {
                if (tokens.len > s.pending_tokens.len) return error.Qwen4StateCapacity;
                @memcpy(s.pending_tokens[0..tokens.len], tokens);
            }
            s.saved_state_bytes = s.layout.state_bytes;
            if (s.layout.layer_stride > 0) s.layout.state_bytes = s.layout.layer_stride;
            s.compact = true;
            s.compact_buf = compact_buf;
            s.compact_off = compact_off;
            s.compact_stride = s.layout.layer_stride;
            s.compact_end_frame = end_frame;
            s.backup_slot = backup_slot;
            s.base_pos = s.pos;
            s.rows = tokens.len;
            s.base_valid = !is_prefill;
            s.compact_verified = false;
            s.recorded = @splat(false);
            s.phase = .working;
        }
        pub fn admit(s: *const Self, rows: usize) !void {
            if (s.phase != .working or rows != s.rows or rows > s.layout.capacity - s.base_pos) return error.Qwen4StatePhase;
        }
        /// The forward calls this only after its layer's convolution, recurrence and lexical row writes were queued.
        pub fn captured(s: *Self, layer: usize) !void {
            if (s.phase != .working or layer >= s.layout.count or s.recorded[layer]) return error.Qwen4StatePhase;
            s.recorded[layer] = true;
            if (s.compact and s.direct_end_frame) return;
            if (s.compact and s.layout.layer_stride > 0) {
                const l = s.layout.layers[layer];
                const last = s.rows - 1;
                const sb = s.realStateBytes();
                const dst_buf = s.pool.?;
                const dst_base = s.compact_end_frame * sb;
                inline for (.{ l.conv, l.recurrent, l.ple }) |range| {
                    if (range.bytes != 0) {
                        const src = try s.row(last, range);
                        try s.backend.copy(dst_buf, dst_base + range.offset, src.buffer, src.offset, range.bytes);
                    }
                }
            }
        }
        pub fn advanced(s: *Self, tokens: []const u32) !void {
            try s.admit(tokens.len);
            for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
                if ((layer.conv.bytes != 0 or layer.ple.bytes != 0) and !s.recorded[i]) return error.Qwen4StateMissingRow;
            }
            for (tokens) |token| if (token >= s.c.vocab) return error.TokenOutOfRange;
            @memcpy(s.tokens[s.base_pos..][0..tokens.len], tokens);
            s.pos = s.base_pos + tokens.len;
            if (s.compact) {
                const in_place_commit = s.compact_end_frame == s.live_slot and !s.base_valid;
                s.restoreLayout();
                if (in_place_commit) {
                    s.rows = 0;
                    s.base_valid = false;
                    s.backup_slot = null;
                    s.compact_verified = false;
                    s.phase = .ready;
                } else {
                    s.compact_verified = true;
                    s.phase = .verified;
                }
            } else {
                s.phase = .verified;
            }
        }
        /// Standalone keep: zero-copy on count == 0 or edge-slot swap; at most one copy on interior partial keep.
        pub fn keep(s: *Self, count: usize) !void {
            if (s.phase != .verified or count > s.rows) return error.Qwen4StatePhase;
            const sb = s.realStateBytes();
            if (s.pool) |pool| {
                if (count == 0) {
                    if (s.backup_slot) |bk| {
                        if (sb > 0) {
                            s.poison();
                            try s.backend.copy(pool, s.live_slot * sb, pool, bk * sb, sb);
                        }
                    }
                } else {
                    const target = s.row_base + count - 1;
                    if (sb > 0 and target != s.live_slot) {
                        s.poison();
                        try s.backend.copy(pool, s.live_slot * sb, pool, target * sb, sb);
                    }
                }
            } else if (count > 0) {
                const target = s.row_base + count - 1;
                if (target == 0 or target == s.window) {
                    s.live_slot = target;
                } else if (sb > 0) {
                    s.poison();
                    try s.backend.copy(s.buffer, s.layout.kv_bytes + s.live_slot * sb, s.buffer, s.layout.kv_bytes + target * sb, sb);
                }
            }
            s.pos = s.base_pos + count;
            s.rows = 0;
            s.base_valid = false;
            s.backup_slot = null;
            s.compact_verified = false;
            s.phase = .ready;
        }
        /// Pooled zero-copy commit: switches `live_slot` to `new_live` without any device copy.
        pub fn commitPooledSwap(s: *Self, count: usize, new_live: usize) !void {
            if (s.phase != .verified or count > s.rows) return error.Qwen4StatePhase;
            if (s.realStateBytes() > 0 and new_live >= s.pool_frames) return error.Qwen4StateRange;
            s.live_slot = new_live;
            s.pos = s.base_pos + count;
            s.rows = 0;
            s.base_valid = false;
            s.backup_slot = null;
            s.compact_verified = false;
            s.phase = .ready;
        }
        /// An interrupted forward rolls back to its untouched base; zero-copy when `current` was read-only.
        pub fn abort(s: *Self) !void {
            if (!s.base_valid) return error.Qwen4StateMissingBase;
            s.restoreLayout();
            if (s.backup_slot) |bk| {
                const sb = s.realStateBytes();
                if (s.pool) |pool| {
                    if (sb > 0) {
                        s.poison();
                        try s.backend.copy(pool, s.live_slot * sb, pool, bk * sb, sb);
                    }
                }
            }
            s.pos = s.base_pos;
            s.rows = 0;
            s.base_valid = false;
            s.backup_slot = null;
            s.compact_verified = false;
            s.phase = .ready;
        }
    };
}
