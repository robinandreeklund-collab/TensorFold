//! Geometry-aware launches reuse Flash Next's maintained QSA kernels and add high-occupancy int8 + batched lanes.
const std = @import("std");
const cfg = @import("config.zig");
const wo = @import("core").weight_only;
pub const max_rows: usize = 2048;
pub const max_lanes: usize = 32;
/// LI's per-lane words before its per-row lane ids: shift, pos0, rows, row0, media.
pub const li_header: usize = 5 * max_lanes;
pub const Geometry = struct {
    heads: usize,
    kv: usize,
    index_heads: usize,
    index_dim: usize,
    rotary: usize,
    ratio: usize,
    top: usize,
    pub fn of(c: *const cfg.Config, p: *cfg.Problem) !Geometry {
        if (c.head_dim != 256) return p.reject("head_dim");
        if (c.heads / c.kv_heads > 16) return p.reject("num_key_value_heads");
        if (c.index_dim != 128) return p.reject("indexer_head_dim");
        if (c.index_heads > 8) return p.reject("indexer_n_heads");
        if (c.index_ratio > 1024) return p.reject("indexer_compress_ratio");
        const out: Geometry = .{ .heads = c.heads, .kv = c.kv_heads, .index_heads = c.index_heads, .index_dim = c.index_dim, .rotary = c.rotary, .ratio = c.index_ratio, .top = c.index_budget / c.index_ratio };
        try out.validate();
        return out;
    }
    pub fn validate(g: Geometry) !void {
        if (g.heads == 0 or g.kv == 0 or g.heads % g.kv != 0 or g.heads / g.kv > 16 or g.index_heads == 0 or g.index_heads > 8 or g.index_dim != 128 or g.rotary > 128 or g.rotary % 2 != 0 or g.ratio == 0 or g.ratio > 1024 or g.top == 0) return error.Qwen4AttentionShape;
        if (g.heads > std.math.maxInt(c_int) / 512 or g.kv > std.math.maxInt(c_int) / 256) return error.Qwen4AttentionShape;
        _ = try std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio);
    }
    pub fn projectionWidth(g: Geometry) usize {
        return 2 * (g.heads + g.kv) * 256 + (g.index_heads + 1) * g.index_dim;
    }
    pub fn ids(g: Geometry) !usize {
        return std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio);
    }
};
/// `media`: the stream's image-position block on the device ({n, delta, t[n], h[n], w[n]} i32s), 0 for text positions.
pub const Call = struct { rows: usize, start: usize, capacity: usize, eps: f32, gate: bool = true, media: u64 = 0, media_n: usize = 0, media_delta: i32 = 0 };
pub const LaneMeta = struct {
    kc: u64,
    vc: u64,
    ikc: u64,
    pooled: u64,
    ks: u64,
    vs: u64,
    pos0: usize,
    rows: usize,
    /// The stream's image-position block, 1-based in the engine's media buffer; 0: text positions.
    media: u32 = 0,
};
pub const BatchInfo = struct {
    total_rows: usize,
    max_rows: usize,
    max_end: usize,
};
/// Populate LP6 (`6 * lanes.len` u64s) and LI (`4 * max_lanes + total_rows` i32s) for batched multi-stream QSA attention.
pub fn fillLaneTables(lanes: []const LaneMeta, lp6_out: []u64, li_out: []i32) !BatchInfo {
    if (lanes.len == 0 or lanes.len > max_lanes) return error.Qwen4AttentionShape;
    if (lp6_out.len < lanes.len * 6) return error.Qwen4AttentionBuffer;
    var total_rows: usize = 0;
    var max_lane_rows: usize = 0;
    var max_end: usize = 0;
    for (lanes) |l| {
        if (l.rows == 0) return error.Qwen4AttentionShape;
        total_rows = try std.math.add(usize, total_rows, l.rows);
        max_lane_rows = @max(max_lane_rows, l.rows);
        max_end = @max(max_end, try std.math.add(usize, l.pos0, l.rows));
    }
    if (total_rows > 4096) return error.Qwen4AttentionShape;
    if (li_out.len < li_header + total_rows) return error.Qwen4AttentionBuffer;
    @memset(li_out[0..li_header], 0);
    var r0: usize = 0;
    for (lanes, 0..) |l, idx| {
        lp6_out[6 * idx + 0] = l.kc;
        lp6_out[6 * idx + 1] = l.vc;
        lp6_out[6 * idx + 2] = l.ikc;
        lp6_out[6 * idx + 3] = l.pooled;
        lp6_out[6 * idx + 4] = l.ks;
        lp6_out[6 * idx + 5] = l.vs;
        li_out[idx] = @intCast(@as(isize, @intCast(l.pos0)) - @as(isize, @intCast(r0)));
        li_out[max_lanes + idx] = @intCast(l.pos0);
        li_out[2 * max_lanes + idx] = @intCast(l.rows);
        li_out[3 * max_lanes + idx] = @intCast(r0);
        li_out[4 * max_lanes + idx] = @intCast(l.media);
        for (0..l.rows) |dr| li_out[li_header + r0 + dr] = @intCast(idx);
        r0 += l.rows;
    }
    return .{ .total_rows = total_rows, .max_rows = max_lane_rows, .max_end = max_end };
}
const shared: u32 = (16 + 32) * (256 + 8) * 2 + 16 * (32 + 8) * 2;
const shared_i8: u32 = shared + 32 * 256;
const shared_quad: u32 = (32 + 32) * (256 + 8) * 2 + 32 * (32 + 8) * 2;
const shared_oct: u32 = 64 * (256 + 8) * 2 + 64 * (128 + 8) * 2 + 64 * (64 + 8) * 2 + 64 * 256;
const shared_union_max: u32 = 65536;
const shared_qsa16: u32 = (64 + 2 * 64) * (128 + 8) * 2;
fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}
pub const Sizes = struct { bytes: [23]usize, score_stride: usize, chunks: usize };
fn mul(values: []const usize) !usize {
    var n: usize = 1;
    for (values) |v| n = try std.math.mul(usize, n, v);
    return n;
}
pub fn sizes(g: Geometry, p: Call) !Sizes {
    try g.validate();
    if (p.rows == 0 or p.rows > 4096 or p.capacity == 0 or p.start > p.capacity or p.rows > p.capacity - p.start or p.capacity > std.math.maxInt(c_int) or !std.math.isFinite(p.eps) or p.eps <= 0) return error.Qwen4AttentionShape;
    const stride = @max(@as(usize, 1), p.capacity / g.ratio);
    if (try mul(&.{ p.rows, g.projectionWidth() }) > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    if (try mul(&.{ p.rows, g.heads, 256 }) > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    const limit = try std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio - 1);
    const chunks = (try std.math.add(usize, @min(p.capacity, limit), 511)) / 512;
    const idw = try g.ids();
    if (idw > std.math.maxInt(c_int) or g.projectionWidth() > std.math.maxInt(c_int) or g.top > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    const query = try mul(&.{ p.rows, g.heads, 256, 2 });
    const key = try mul(&.{ p.capacity, g.kv, 256, 2 });
    const part = try mul(&.{ p.rows, g.heads, chunks, 4 });
    return .{ .score_stride = stride, .chunks = chunks, .bytes = .{
        try mul(&.{ p.rows, g.projectionWidth(), 2 }), 4,                                    1024,       1024,                                                 g.index_dim * 4,                           g.index_dim * 4,                                                          @max(@as(usize, 4), g.rotary * 2),
        query,                                         key,                                  key,        try mul(&.{ p.rows, g.index_heads, g.index_dim, 2 }), try mul(&.{ p.capacity, g.index_dim, 2 }), @max(@as(usize, 2), try mul(&.{ p.capacity / g.ratio, g.index_dim, 2 })), try mul(&.{ p.rows, stride, 4 }),
        try mul(&.{ p.rows, idw, 4 }),                 p.rows * 4,                           p.rows * 4, try std.math.mul(usize, part, 256),                   part,                                      part,                                                                     query,
        query,                                         try mul(&.{ p.rows, g.heads, 8, 4 }),
    } };
}
pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: *const cuda.DeviceBuffer, offset: usize = 0, len: usize };
        pub const names = [_][:0]const u8{ "fn_attn_prep", "fn_qsa_pool", "fn_qsa_scores", "fn_qsa_select", "fn_attn_chunks_one", "fn_attn_merge", "fn_attn_gate" };
        attention: cuda.Module,
        batch: cuda.Module,
        kv8: ?cuda.Module = null,
        f: [names.len]cuda.Function = undefined,
        prep_i8: ?cuda.Function = null,
        prep_i8_pos: ?cuda.Function = null,
        prep_i8_lanes: ?cuda.Function = null,
        pool_pos: ?cuda.Function = null,
        pool_lanes: ?cuda.Function = null,
        scores_tc: ?cuda.Function = null,
        scores_tc_pos: ?cuda.Function = null,
        scores_tc_pos_16: ?cuda.Function = null,
        scores_tc_lanes: ?cuda.Function = null,
        select_lanes: ?cuda.Function = null,
        chunks_i8: ?cuda.Function = null,
        chunks_i8_pos: ?cuda.Function = null,
        chunks_i8_pair: ?cuda.Function = null,
        chunks_i8_quad: ?cuda.Function = null,
        chunks_i8_pair_pos: ?cuda.Function = null,
        chunks_i8_quad_pos: ?cuda.Function = null,
        union_oct: ?cuda.Function = null,
        chunks_i8_oct: ?cuda.Function = null,
        chunks_i8_oct_pos: ?cuda.Function = null,
        chunks_i8_oct_pos_out: ?cuda.Function = null,
        chunks_i8_oct_sparse_pos: ?cuda.Function = null,
        chunks_i8_oct_sparse_pos_out: ?cuda.Function = null,
        chunks_i8_lanes: ?cuda.Function = null,
        merge_pos: ?cuda.Function = null,
        merge_lanes: ?cuda.Function = null,
        /// fn_attn_prep_media and fn_qsa_pool_media: the bf16 cache's rows at an image stream's three positions.
        prep_media: ?cuda.Function = null,
        pool_media: ?cuda.Function = null,
        sms: usize = 74,
        split_ws: ?cuda.DeviceBuffer = null,
        pub fn load(d: *const cuda.Driver, attention: []const u8, batch: []const u8) !Self {
            return loadWithKv8(d, attention, batch, &.{});
        }
        pub fn loadWithKv8(d: *const cuda.Driver, attention: []const u8, batch: []const u8, kv8_img: []const u8) !Self {
            var a = try cuda.Module.load(d, attention);
            errdefer a.unload();
            var b = try cuda.Module.load(d, batch);
            errdefer b.unload();
            var out: Self = .{ .attention = a, .batch = b };
            const threads = [_]usize{ 256, 128, 256, 1024, 128, 256, 256 };
            for (names, threads, 0..) |name, n, i| {
                out.f[i] = try (if (i == 3) b else a).function(name);
                if (try out.f[i].attribute(.max_threads_per_block) < n) return error.Qwen4AttentionThreads;
            }
            try out.f[4].allowDynamicShared(shared);
            out.prep_media = a.function("fn_attn_prep_media") catch null;
            out.pool_media = a.function("fn_qsa_pool_media") catch null;
            if (kv8_img.len > 0) {
                var k8 = try cuda.Module.load(d, kv8_img);
                errdefer k8.unload();
                var dev: cuda.abi.Device = 0;
                var sms_i: c_int = 74;
                if (d.api.cuCtxGetDevice(&dev) == cuda.abi.success and
                    d.api.cuDeviceGetAttribute(&sms_i, .multiprocessor_count, dev) == cuda.abi.success and
                    sms_i > 0)
                {
                    out.sms = @intCast(sms_i);
                }
                const prep = try k8.function("qwen4_attn_prep_i8");
                const chunks = try k8.function("qwen4_attn_chunks_i8");
                if (try prep.attribute(.max_threads_per_block) < 256) return error.Qwen4AttentionThreads;
                if (try chunks.attribute(.max_threads_per_block) < 128) return error.Qwen4AttentionThreads;
                try chunks.allowDynamicShared(shared_i8);
                const prep_pos = try k8.function("qwen4_attn_prep_i8_pos");
                const prep_lanes = try k8.function("qwen4_attn_prep_i8_lanes");
                const pool_pos = try k8.function("qwen4_qsa_pool_pos");
                const pool_lanes = try k8.function("qwen4_qsa_pool_lanes");
                const scores_tc = try k8.function("qwen4_qsa_scores_tc");
                const scores_tc_pos = try k8.function("qwen4_qsa_scores_tc_pos");
                const scores_tc_pos_16 = k8.function("qwen4_qsa_scores_tc_pos_16") catch null;
                const scores_tc_lanes = try k8.function("qwen4_qsa_scores_tc_lanes");
                const chunks_pos = try k8.function("qwen4_attn_chunks_i8_pos");
                const chunks_pair = try k8.function("qwen4_attn_chunks_i8_pair");
                const chunks_quad = try k8.function("qwen4_attn_chunks_i8_quad");
                const chunks_pair_pos = try k8.function("qwen4_attn_chunks_i8_pair_pos");
                const chunks_quad_pos = try k8.function("qwen4_attn_chunks_i8_quad_pos");
                const union_oct = try k8.function("qwen4_qsa_union_oct");
                const chunks_oct = try k8.function("qwen4_attn_chunks_i8_oct");
                const chunks_oct_pos = try k8.function("qwen4_attn_chunks_i8_oct_pos");
                const chunks_oct_pos_out = k8.function("qwen4_attn_chunks_i8_oct_pos_out") catch null;
                const chunks_oct_sparse_pos = try k8.function("qwen4_attn_chunks_i8_oct_sparse_pos");
                const chunks_oct_sparse_pos_out = k8.function("qwen4_attn_chunks_i8_oct_sparse_pos_out") catch null;
                const chunks_lanes = try k8.function("qwen4_attn_chunks_i8_lanes");
                const merge_pos = try k8.function("qwen4_attn_merge_pos");
                try chunks_pos.allowDynamicShared(shared_i8);
                try chunks_pair.allowDynamicShared(shared);
                try chunks_pair_pos.allowDynamicShared(shared);
                try chunks_lanes.allowDynamicShared(shared_i8);
                try chunks_quad.allowDynamicShared(shared_quad);
                try chunks_quad_pos.allowDynamicShared(shared_quad);
                try union_oct.allowDynamicShared(shared_union_max);
                try chunks_oct.allowDynamicShared(shared_oct);
                try chunks_oct_pos.allowDynamicShared(shared_oct);
                if (chunks_oct_pos_out) |f| try f.allowDynamicShared(shared_oct);
                try chunks_oct_sparse_pos.allowDynamicShared(shared_oct);
                if (chunks_oct_sparse_pos_out) |f| try f.allowDynamicShared(shared_oct);
                if (scores_tc_pos_16) |f| try f.allowDynamicShared(shared_qsa16);
                const max_row_splits = @max(@as(usize, 1152), out.sms * 16);
                const split_ws_bytes = max_row_splits * 16 * (256 + 2) * 4 + 512;
                out.split_ws = cuda.DeviceBuffer.alloc(d, split_ws_bytes) catch null;
                out.kv8 = k8;
                out.prep_i8 = prep;
                out.prep_i8_pos = prep_pos;
                out.prep_i8_lanes = prep_lanes;
                out.pool_pos = pool_pos;
                out.pool_lanes = pool_lanes;
                out.scores_tc = scores_tc;
                out.scores_tc_pos = scores_tc_pos;
                out.scores_tc_pos_16 = scores_tc_pos_16;
                out.scores_tc_lanes = scores_tc_lanes;
                out.select_lanes = b.function("fn_qsa_select_lanes") catch null;
                out.chunks_i8 = chunks;
                out.chunks_i8_pos = chunks_pos;
                out.chunks_i8_pair = chunks_pair;
                out.chunks_i8_quad = chunks_quad;
                out.chunks_i8_pair_pos = chunks_pair_pos;
                out.chunks_i8_quad_pos = chunks_quad_pos;
                out.union_oct = union_oct;
                out.chunks_i8_oct = chunks_oct;
                out.chunks_i8_oct_pos = chunks_oct_pos;
                out.chunks_i8_oct_pos_out = chunks_oct_pos_out;
                out.chunks_i8_oct_sparse_pos = chunks_oct_sparse_pos;
                out.chunks_i8_oct_sparse_pos_out = chunks_oct_sparse_pos_out;
                out.chunks_i8_lanes = chunks_lanes;
                out.merge_pos = merge_pos;
                out.merge_lanes = a.function("fn_attn_merge_lanes") catch null;
            }
            return out;
        }
        pub fn close(k: *Self, s: cuda.Stream) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            try s.synchronize();
            if (k.split_ws) |*ws| ws.free();
            if (k.kv8) |*k8| k8.unload();
            k.batch.unload();
            k.attention.unload();
            k.* = undefined;
        }
        fn go(k: *const Self, s: cuda.Stream, index: usize, grid: [3]usize, threads: u32, args: *cuda.Args) !void {
            try cuda.launch.launch(k.f[index], .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = if (index == 4) shared else 0 }, s, args);
        }
        fn ints(a: *cuda.Args, values: []const usize) void {
            for (values) |v| a.add(@as(c_int, @intCast(v)));
        }
        fn ptrs(a: *cuda.Args, pointers: []const u64) void {
            for (pointers) |v| a.add(v);
        }
        pub fn encode(k: *const Self, s: cuda.Stream, g: Geometry, p: Call, views: [23]View) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            const z = try sizes(g, p);
            var pointers: [23]u64 = undefined;
            var ranges: [23]wo.Range = undefined;
            for (views, z.bytes, 0..) |v, need, i| {
                if (v.buffer.d != s.d) return error.Qwen4AttentionContext;
                if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset or v.len < need) return error.Qwen4AttentionBuffer;
                const ptr = try std.math.add(usize, @intCast(v.buffer.ptr), v.offset);
                const align_to: usize = if (i >= 7 and i <= 12) 16 else if (i == 17) 8 else if (i == 0 or i == 20 or i == 21) 2 else 4;
                if (ptr == 0 or ptr % align_to != 0) return error.Qwen4AttentionAlignment;
                _ = try std.math.add(usize, ptr, v.len);
                ranges[i] = .{ .address = ptr, .len = v.len };
                pointers[i] = ptr;
            }
            for (7..23) |i| for (0..i) |j| {
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4AttentionAlias;
            };
            var a: cuda.Args = .{};
            ptrs(&a, &.{ pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], pointers[6], pointers[7], pointers[8], pointers[9], pointers[10], pointers[11] });
            a.add(p.eps);
            ints(&a, &.{ g.projectionWidth(), g.heads, g.kv, g.index_heads, g.index_dim, g.rotary / 2 });
            const with_media = p.media != 0 and k.prep_media != null and k.pool_media != null;
            if (with_media) {
                a.add(p.media + 8); // past the block's {n, delta}
                ints(&a, &.{p.media_n});
                a.add(@as(c_int, p.media_delta));
                try cuda.launch.launch(k.prep_media.?, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast(g.heads + g.kv + g.index_heads + 1), .z = 1 }, .block = .{ .x = 256 } }, s, &a);
            } else try k.go(s, 0, .{ p.rows, g.heads + g.kv + g.index_heads + 1, 1 }, 256, &a);
            a = .{};
            ptrs(&a, &.{ pointers[11], pointers[12], pointers[1], pointers[5], pointers[6] });
            a.add(p.eps);
            ints(&a, &.{ p.rows, g.index_dim, g.rotary / 2, g.ratio });
            if (with_media) {
                a.add(p.media + 8);
                ints(&a, &.{p.media_n});
                a.add(@as(c_int, p.media_delta));
                try cuda.launch.launch(k.pool_media.?, .{ .grid = .{ .x = @intCast(p.rows / g.ratio + 2), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
            } else try k.go(s, 1, .{ p.rows / g.ratio + 2, 1, 1 }, 128, &a);
            a = .{};
            ptrs(&a, &.{ pointers[10], pointers[12], pointers[1], pointers[13] });
            ints(&a, &.{ z.score_stride, g.index_heads, g.ratio, g.top });
            try k.go(s, 2, .{ p.rows, (z.score_stride + 63) / 64, 1 }, 256, &a);
            a = .{};
            ptrs(&a, &.{ pointers[13], pointers[1], pointers[14], pointers[15], pointers[16] });
            ints(&a, &.{ z.score_stride, try g.ids(), g.top, g.ratio });
            try k.go(s, 3, .{ p.rows, 1, 1 }, 1024, &a);
            a = .{};
            ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], pointers[1], pointers[17], pointers[18], pointers[19], pointers[14], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, 512, z.chunks });
            a.add(@as(f32, 0.0625));
            ints(&a, &.{ try g.ids(), 1 });
            try k.go(s, 4, .{ p.rows, g.kv, z.chunks }, 128, &a);
            a = .{};
            ptrs(&a, &.{ pointers[17], pointers[18], pointers[19], pointers[1], pointers[20], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, 512, z.chunks, 1 });
            try k.go(s, 5, .{ p.rows, g.heads, 1 }, 256, &a);
            if (!p.gate) return;
            a = .{};
            ptrs(&a, &.{ pointers[20], pointers[0], pointers[21], pointers[22] });
            ints(&a, &.{ g.projectionWidth(), g.heads });
            try k.go(s, 6, .{ p.rows, (g.heads * 256 + 255) / 256, 1 }, 256, &a);
        }
        fn validateInt8(s: cuda.Stream, g: Geometry, p: Call, views: [23]View, key_scale: View, value_scale: View) !struct { z: Sizes, pointers: [23]u64, scale_ptrs: [2]u64 } {
            var z = try sizes(g, p);
            z.bytes[8] = try mul(&.{ p.capacity, g.kv, 256, 1 });
            z.bytes[9] = try mul(&.{ p.capacity, g.kv, 256, 1 });
            const scale_need = try mul(&.{ p.capacity, g.kv, 4 });
            var pointers: [23]u64 = undefined;
            var ranges: [25]wo.Range = undefined;
            for (views, z.bytes, 0..) |v, need, i| {
                if (v.buffer.d != s.d) return error.Qwen4AttentionContext;
                if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset or v.len < need) return error.Qwen4AttentionBuffer;
                const ptr = try std.math.add(usize, @intCast(v.buffer.ptr), v.offset);
                const align_to: usize = if (i >= 7 and i <= 12) 16 else if (i == 17) 8 else if (i == 0 or i == 20 or i == 21) 2 else 4;
                if (ptr == 0 or ptr % align_to != 0) return error.Qwen4AttentionAlignment;
                _ = try std.math.add(usize, ptr, v.len);
                ranges[i] = .{ .address = ptr, .len = v.len };
                pointers[i] = ptr;
            }
            var scale_ptrs: [2]u64 = undefined;
            for ([_]View{ key_scale, value_scale }, 0..) |sv, si| {
                if (sv.buffer.d != s.d) return error.Qwen4AttentionContext;
                if (sv.offset > sv.buffer.len or sv.len > sv.buffer.len - sv.offset or sv.len < scale_need) return error.Qwen4AttentionBuffer;
                const ptr = try std.math.add(usize, @intCast(sv.buffer.ptr), sv.offset);
                if (ptr == 0 or ptr % 16 != 0) return error.Qwen4AttentionAlignment;
                _ = try std.math.add(usize, ptr, sv.len);
                ranges[23 + si] = .{ .address = ptr, .len = sv.len };
                scale_ptrs[si] = ptr;
            }
            for (7..25) |i| for (0..i) |j| {
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4AttentionAlias;
            };
            return .{ .z = z, .pointers = pointers, .scale_ptrs = scale_ptrs };
        }
        pub fn encodeInt8(k: *const Self, s: cuda.Stream, g: Geometry, p: Call, views: [23]View, key_scale: View, value_scale: View) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            const prep_fn = k.prep_i8 orelse return error.Qwen4AttentionContext;
            const chunks_fn = k.chunks_i8 orelse return error.Qwen4AttentionContext;
            const v = try validateInt8(s, g, p, views, key_scale, value_scale);
            const z = v.z;
            const pointers = v.pointers;
            const scale_ptrs = v.scale_ptrs;

            var a: cuda.Args = .{};
            ptrs(&a, &.{ pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], pointers[6], pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1], pointers[10], pointers[11] });
            a.add(p.eps);
            ints(&a, &.{ g.projectionWidth(), g.heads, g.kv, g.index_heads, g.index_dim, g.rotary / 2 });
            try cuda.launch.launch(prep_fn, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast(g.heads + g.kv + g.index_heads + 1), .z = 1 }, .block = .{ .x = 256 }, .shared = 0 }, s, &a);

            a = .{};
            ptrs(&a, &.{ pointers[11], pointers[12], pointers[1], pointers[5], pointers[6] });
            a.add(p.eps);
            ints(&a, &.{ p.rows, g.index_dim, g.rotary / 2, g.ratio });
            try k.go(s, 1, .{ p.rows / g.ratio + 2, 1, 1 }, 128, &a);

            const max_complete = (p.start + p.rows) / g.ratio;
            const is_dense = max_complete <= g.top;
            if (!is_dense) {
                if (g.index_heads == 4 and g.index_dim == 128 and k.scores_tc != null) {
                    a = .{};
                    ptrs(&a, &.{ pointers[10], pointers[12], pointers[1], pointers[13] });
                    ints(&a, &.{ z.score_stride, g.ratio, g.top, p.rows });
                    try cuda.launch.launch(k.scores_tc.?, .{
                        .grid = .{ .x = @intCast((p.rows + 3) / 4), .y = @intCast((max_complete + 63) / 64), .z = 1 },
                        .block = .{ .x = 128 },
                    }, s, &a);
                } else {
                    a = .{};
                    ptrs(&a, &.{ pointers[10], pointers[12], pointers[1], pointers[13] });
                    ints(&a, &.{ z.score_stride, g.index_heads, g.ratio, g.top });
                    try k.go(s, 2, .{ p.rows, (max_complete + 63) / 64, 1 }, 256, &a);
                }
            }

            a = .{};
            ptrs(&a, &.{ pointers[13], pointers[1], pointers[14], pointers[15], pointers[16] });
            ints(&a, &.{ z.score_stride, try g.ids(), g.top, g.ratio });
            try k.go(s, 3, .{ p.rows, 1, 1 }, 1024, &a);

            const limit = g.top * g.ratio + g.ratio - 1;
            const active_n = @min(p.start + p.rows, limit);
            const active_chunks = @max(@as(usize, 1), @min(z.chunks, (active_n + 511) / 512));
            const group = g.heads / g.kv;

            if (is_dense and group <= 8 and p.rows >= 64 and k.chunks_i8_oct != null) {
                a = .{};
                ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1], pointers[1] });
                ints(&a, &.{p.rows});
                ptrs(&a, &.{ pointers[17], pointers[18], pointers[19] });
                ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks });
                a.add(@as(f32, 0.0625));
                try cuda.launch.launch(k.chunks_i8_oct.?, .{ .grid = .{ .x = @intCast((p.rows + 7) / 8), .y = @intCast(g.kv), .z = @intCast(active_chunks) }, .block = .{ .x = 256 }, .shared = shared_oct }, s, &a);
            } else if (is_dense and group <= 8 and p.rows >= 32 and k.chunks_i8_quad != null) {
                a = .{};
                ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1], pointers[1] });
                ints(&a, &.{p.rows});
                ptrs(&a, &.{ pointers[17], pointers[18], pointers[19] });
                ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks });
                a.add(@as(f32, 0.0625));
                try cuda.launch.launch(k.chunks_i8_quad.?, .{ .grid = .{ .x = @intCast((p.rows + 3) / 4), .y = @intCast(g.kv), .z = @intCast(active_chunks) }, .block = .{ .x = 128 }, .shared = shared_quad }, s, &a);
            } else if (is_dense and group <= 8 and p.rows >= 16 and k.chunks_i8_pair != null) {
                a = .{};
                ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1], pointers[1] });
                ints(&a, &.{p.rows});
                ptrs(&a, &.{ pointers[17], pointers[18], pointers[19] });
                ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks });
                a.add(@as(f32, 0.0625));
                try cuda.launch.launch(k.chunks_i8_pair.?, .{ .grid = .{ .x = @intCast((p.rows + 1) / 2), .y = @intCast(g.kv), .z = @intCast(active_chunks) }, .block = .{ .x = 128 }, .shared = shared }, s, &a);
            } else {
                a = .{};
                ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1], pointers[1], pointers[17], pointers[18], pointers[19], pointers[14], pointers[15], pointers[16] });
                ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks });
                a.add(@as(f32, 0.0625));
                ints(&a, &.{ try g.ids(), 1 });
                try cuda.launch.launch(chunks_fn, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast(g.kv), .z = @intCast(active_chunks) }, .block = .{ .x = 128 }, .shared = shared_i8 }, s, &a);
            }

            a = .{};
            ptrs(&a, &.{ pointers[17], pointers[18], pointers[19], pointers[1], pointers[20], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks, 1 });
            try k.go(s, 5, .{ p.rows, g.heads, 1 }, 256, &a);
            if (!p.gate) return;
            a = .{};
            ptrs(&a, &.{ pointers[20], pointers[0], pointers[21], pointers[22] });
            ints(&a, &.{ g.projectionWidth(), g.heads });
            try k.go(s, 6, .{ p.rows, (g.heads * 256 + 255) / 256, 1 }, 256, &a);
        }
        /// Single-stream int8 QSA attention taking `p.start` directly as a scalar kernel arg (eliminates host write(POS0) when dense).
        pub fn encodeInt8Pos(k: *const Self, s: cuda.Stream, g: Geometry, p: Call, views: [23]View, key_scale: View, value_scale: View) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            const prep_fn = k.prep_i8_pos orelse return error.Qwen4AttentionContext;
            const pool_fn = k.pool_pos orelse return error.Qwen4AttentionContext;
            const chunks_fn = k.chunks_i8_pos orelse return error.Qwen4AttentionContext;
            const merge_fn = k.merge_pos orelse return error.Qwen4AttentionContext;
            const v = try validateInt8(s, g, p, views, key_scale, value_scale);
            const z = v.z;
            const pointers = v.pointers;
            const scale_ptrs = v.scale_ptrs;
            const pos0_i: c_int = @intCast(p.start);

            var a: cuda.Args = .{};
            a.add(pointers[0]);
            a.add(pos0_i);
            ptrs(&a, &.{ pointers[2], pointers[3], pointers[4], pointers[6], pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1], pointers[10], pointers[11] });
            a.add(p.eps);
            ints(&a, &.{ g.projectionWidth(), g.heads, g.kv, g.index_heads, g.index_dim, g.rotary / 2 });
            a.add(p.media);
            try cuda.launch.launch(prep_fn, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast(g.heads + g.kv + g.index_heads + 1), .z = 1 }, .block = .{ .x = 256 } }, s, &a);

            a = .{};
            ptrs(&a, &.{ pointers[11], pointers[12] });
            a.add(pos0_i);
            ptrs(&a, &.{ pointers[5], pointers[6] });
            a.add(p.eps);
            ints(&a, &.{ p.rows, g.index_dim, g.rotary / 2, g.ratio });
            a.add(p.media);
            try cuda.launch.launch(pool_fn, .{ .grid = .{ .x = @intCast(p.rows / g.ratio + 2), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);

            const max_complete = (p.start + p.rows) / g.ratio;
            const is_dense = max_complete <= g.top;
            const limit = g.top * g.ratio + g.ratio - 1;
            const active_n = @min(p.start + p.rows, limit);
            const active_chunks = @max(@as(usize, 1), @min(z.chunks, (active_n + 511) / 512));
            const group = g.heads / g.kv;

            if (!is_dense) {
                if (g.index_heads == 4 and g.index_dim == 128 and p.rows >= 16 and k.scores_tc_pos_16 != null) {
                    a = .{};
                    ptrs(&a, &.{ pointers[10], pointers[12] });
                    a.add(pos0_i);
                    a.add(pointers[13]);
                    ints(&a, &.{ z.score_stride, g.ratio, g.top, p.rows });
                    try cuda.launch.launch(k.scores_tc_pos_16.?, .{
                        .grid = .{ .x = @intCast((p.rows + 15) / 16), .y = @intCast((max_complete + 255) / 256), .z = 1 },
                        .block = .{ .x = 256 },
                        .shared = shared_qsa16,
                    }, s, &a);
                } else if (g.index_heads == 4 and g.index_dim == 128 and k.scores_tc_pos != null) {
                    a = .{};
                    ptrs(&a, &.{ pointers[10], pointers[12] });
                    a.add(pos0_i);
                    a.add(pointers[13]);
                    ints(&a, &.{ z.score_stride, g.ratio, g.top, p.rows });
                    try cuda.launch.launch(k.scores_tc_pos.?, .{
                        .grid = .{ .x = @intCast((p.rows + 3) / 4), .y = @intCast((max_complete + 63) / 64), .z = 1 },
                        .block = .{ .x = 128 },
                    }, s, &a);
                } else {
                    a = .{};
                    ptrs(&a, &.{ pointers[10], pointers[12], pointers[1], pointers[13] });
                    ints(&a, &.{ z.score_stride, g.index_heads, g.ratio, g.top });
                    try k.go(s, 2, .{ p.rows, (max_complete + 63) / 64, 1 }, 256, &a);
                }
                a = .{};
                ptrs(&a, &.{ pointers[13], pointers[1], pointers[14], pointers[15], pointers[16] });
                ints(&a, &.{ z.score_stride, try g.ids(), g.top, g.ratio });
                try k.go(s, 3, .{ p.rows, 1, 1 }, 1024, &a);
            }

            var merge_qsa: usize = if (is_dense) 0 else 1;
            var merge_ch: usize = 512;
            var merge_nch: usize = z.chunks;
            var skip_merge: bool = false;
            if (is_dense and group <= 8 and p.rows >= 64 and k.chunks_i8_oct_pos != null) {
                const num_octs = (p.rows + 7) / 8;
                const oct_blocks = num_octs * g.kv;
                const target_ctas = k.sms * 2;
                const oct_nch: usize = if (oct_blocks >= target_ctas)
                    1
                else
                    @min(active_chunks, @max(@as(usize, 1), (target_ctas + oct_blocks - 1) / oct_blocks));
                const oct_ch: usize = if (oct_nch == 1)
                    active_n
                else
                    (((active_n + oct_nch - 1) / oct_nch) + 63) & ~@as(usize, 63);
                const oct_grid_z: usize = @max(@as(usize, 1), @min(oct_nch, (active_n + oct_ch - 1) / oct_ch));
                if (oct_grid_z == 1 and k.chunks_i8_oct_pos_out != null) {
                    a = .{};
                    ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1] });
                    a.add(pos0_i);
                    ints(&a, &.{p.rows});
                    a.add(pointers[20]);
                    ints(&a, &.{ g.heads, g.kv, group, oct_ch });
                    a.add(@as(f32, 0.0625));
                    try cuda.launch.launch(k.chunks_i8_oct_pos_out.?, .{ .grid = .{ .x = @intCast(num_octs), .y = @intCast(g.kv), .z = 1 }, .block = .{ .x = 256 }, .shared = shared_oct }, s, &a);
                    skip_merge = true;
                } else {
                    a = .{};
                    ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1] });
                    a.add(pos0_i);
                    ints(&a, &.{p.rows});
                    ptrs(&a, &.{ pointers[17], pointers[18], pointers[19] });
                    ints(&a, &.{ g.heads, g.kv, group, oct_ch, oct_grid_z });
                    a.add(@as(f32, 0.0625));
                    try cuda.launch.launch(k.chunks_i8_oct_pos.?, .{ .grid = .{ .x = @intCast(num_octs), .y = @intCast(g.kv), .z = @intCast(oct_grid_z) }, .block = .{ .x = 256 }, .shared = shared_oct }, s, &a);
                    merge_ch = oct_ch;
                    merge_nch = oct_grid_z;
                }
            } else if (is_dense and group <= 8 and p.rows >= 32 and k.chunks_i8_quad_pos != null) {
                a = .{};
                ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1] });
                a.add(pos0_i);
                ints(&a, &.{p.rows});
                ptrs(&a, &.{ pointers[17], pointers[18], pointers[19] });
                ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks });
                a.add(@as(f32, 0.0625));
                try cuda.launch.launch(k.chunks_i8_quad_pos.?, .{ .grid = .{ .x = @intCast((p.rows + 3) / 4), .y = @intCast(g.kv), .z = @intCast(active_chunks) }, .block = .{ .x = 128 }, .shared = shared_quad }, s, &a);
            } else if (is_dense and group <= 8 and p.rows >= 16 and k.chunks_i8_pair_pos != null) {
                a = .{};
                ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1] });
                a.add(pos0_i);
                ints(&a, &.{p.rows});
                ptrs(&a, &.{ pointers[17], pointers[18], pointers[19] });
                ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks });
                a.add(@as(f32, 0.0625));
                try cuda.launch.launch(k.chunks_i8_pair_pos.?, .{ .grid = .{ .x = @intCast((p.rows + 1) / 2), .y = @intCast(g.kv), .z = @intCast(active_chunks) }, .block = .{ .x = 128 }, .shared = shared }, s, &a);
            } else if (!is_dense and group <= 8 and g.ratio == 4 and p.rows >= 32 and k.union_oct != null and k.chunks_i8_oct_sparse_pos != null) {
                const num_octs = (p.rows + 7) / 8;
                const stride_u = 8 * (g.top + 1);
                const blks_bytes = alignUp(num_octs * stride_u * 4, 256);
                const masks_bytes = alignUp(num_octs * stride_u, 256);
                const cnt_bytes = alignUp(num_octs * 4, 256);
                const union_need = blks_bytes + masks_bytes + cnt_bytes;
                const union_smem = 2 * stride_u * 4;
                if (views[13].len >= union_need and union_smem <= shared_union_max) {
                    const u_blks = pointers[13];
                    const u_masks = u_blks + blks_bytes;
                    const u_cnt = u_masks + masks_bytes;
                    a = .{};
                    ptrs(&a, &.{ pointers[14], pointers[16] });
                    a.add(pos0_i);
                    ints(&a, &.{ p.rows, try g.ids(), g.top, g.ratio, stride_u });
                    ptrs(&a, &.{ u_blks, u_masks, u_cnt });
                    try cuda.launch.launch(k.union_oct.?, .{ .grid = .{ .x = @intCast(num_octs), .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = @intCast(union_smem) }, s, &a);

                    const oct_blocks = num_octs * g.kv;
                    const target_ctas = k.sms * 2;
                    const oct_nch: usize = if (oct_blocks >= target_ctas)
                        1
                    else
                        @min(z.chunks, @max(@as(usize, 1), (target_ctas + oct_blocks - 1) / oct_blocks));
                    if (oct_nch == 1 and k.chunks_i8_oct_sparse_pos_out != null) {
                        a = .{};
                        ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1] });
                        a.add(pos0_i);
                        ints(&a, &.{p.rows});
                        ptrs(&a, &.{ pointers[20], u_blks, u_masks, u_cnt });
                        ints(&a, &.{ stride_u, g.heads, g.kv, group, 512 });
                        a.add(@as(f32, 0.0625));
                        try cuda.launch.launch(k.chunks_i8_oct_sparse_pos_out.?, .{ .grid = .{ .x = @intCast(num_octs), .y = @intCast(g.kv), .z = 1 }, .block = .{ .x = 256 }, .shared = shared_oct }, s, &a);
                        skip_merge = true;
                    } else {
                        a = .{};
                        ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1] });
                        a.add(pos0_i);
                        ints(&a, &.{p.rows});
                        ptrs(&a, &.{ pointers[17], pointers[18], pointers[19], u_blks, u_masks, u_cnt });
                        ints(&a, &.{ stride_u, g.heads, g.kv, group, 512, oct_nch });
                        a.add(@as(f32, 0.0625));
                        try cuda.launch.launch(k.chunks_i8_oct_sparse_pos.?, .{ .grid = .{ .x = @intCast(num_octs), .y = @intCast(g.kv), .z = @intCast(oct_nch) }, .block = .{ .x = 256 }, .shared = shared_oct }, s, &a);
                        merge_qsa = 2;
                        merge_nch = oct_nch;
                    }
                } else {
                    a = .{};
                    ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1] });
                    a.add(pos0_i);
                    ptrs(&a, &.{ pointers[17], pointers[18], pointers[19], pointers[14], pointers[15], pointers[16] });
                    ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks });
                    a.add(@as(f32, 0.0625));
                    ints(&a, &.{ try g.ids(), 1 });
                    try cuda.launch.launch(chunks_fn, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast(g.kv), .z = @intCast(active_chunks) }, .block = .{ .x = 128 }, .shared = shared_i8 }, s, &a);
                }
            } else {
                a = .{};
                ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], scale_ptrs[0], scale_ptrs[1] });
                a.add(pos0_i);
                ptrs(&a, &.{ pointers[17], pointers[18], pointers[19], pointers[14], pointers[15], pointers[16] });
                ints(&a, &.{ g.heads, g.kv, group, 512, z.chunks });
                a.add(@as(f32, 0.0625));
                ints(&a, &.{ try g.ids(), if (is_dense) @as(usize, 0) else 1 });
                try cuda.launch.launch(chunks_fn, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast(g.kv), .z = @intCast(active_chunks) }, .block = .{ .x = 128 }, .shared = shared_i8 }, s, &a);
            }

            if (!skip_merge) {
                a = .{};
                ptrs(&a, &.{ pointers[17], pointers[18], pointers[19] });
                a.add(pos0_i);
                ptrs(&a, &.{ pointers[20], pointers[15], pointers[16] });
                ints(&a, &.{ g.heads, merge_ch, merge_nch, merge_qsa });
                try cuda.launch.launch(merge_fn, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast(g.heads), .z = 1 }, .block = .{ .x = 256 } }, s, &a);
            }

            if (!p.gate) return;
            a = .{};
            ptrs(&a, &.{ pointers[20], pointers[0], pointers[21], pointers[22] });
            ints(&a, &.{ g.projectionWidth(), g.heads });
            try k.go(s, 6, .{ p.rows, (g.heads * 256 + 255) / 256, 1 }, 256, &a);
        }
        /// Batched multi-stream int8 QSA attention across all `num_lanes` streams in 1 suite of launches (zero per-layer POS0 writes).
        pub fn encodeInt8Batched(
            k: *const Self,
            s: cuda.Stream,
            g: Geometry,
            batch: BatchInfo,
            capacity: usize,
            eps: f32,
            gate: bool,
            lp6_ptr: u64,
            li_ptr: u64,
            num_lanes: usize,
            views: [23]View,
            media_base: u64,
            media_stride: usize,
        ) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            if (num_lanes == 0 or num_lanes > max_lanes or batch.total_rows == 0 or batch.total_rows > 4096) return error.Qwen4AttentionShape;
            const prep_fn = k.prep_i8_lanes orelse return error.Qwen4AttentionContext;
            const pool_fn = k.pool_lanes orelse return error.Qwen4AttentionContext;
            const scores_fn = k.scores_tc_lanes orelse return error.Qwen4AttentionContext;
            const select_fn = k.select_lanes orelse return error.Qwen4AttentionContext;
            const chunks_fn = k.chunks_i8_lanes orelse return error.Qwen4AttentionContext;
            const merge_fn = k.merge_lanes orelse return error.Qwen4AttentionContext;

            const p_batch: Call = .{ .rows = batch.total_rows, .start = 0, .capacity = capacity, .eps = eps, .gate = gate };
            const z = try sizes(g, p_batch);
            var pointers: [23]u64 = undefined;
            for (views, 0..) |vw, i| {
                if (i == 1 or i == 8 or i == 9 or i == 11 or i == 12) {
                    pointers[i] = 0;
                    continue;
                }
                if (vw.buffer.d != s.d) return error.Qwen4AttentionContext;
                if (vw.offset > vw.buffer.len or vw.len > vw.buffer.len - vw.offset or vw.len < z.bytes[i]) return error.Qwen4AttentionBuffer;
                pointers[i] = try std.math.add(usize, @intCast(vw.buffer.ptr), vw.offset);
            }

            var a: cuda.Args = .{};
            ptrs(&a, &.{ pointers[0], lp6_ptr, li_ptr, pointers[2], pointers[3], pointers[4], pointers[6], pointers[7], pointers[10] });
            a.add(eps);
            ints(&a, &.{ g.projectionWidth(), g.heads, g.kv, g.index_heads, g.index_dim, g.rotary / 2 });
            a.add(media_base);
            ints(&a, &.{media_stride});
            try cuda.launch.launch(prep_fn, .{ .grid = .{ .x = @intCast(batch.total_rows), .y = @intCast(g.heads + g.kv + g.index_heads + 1), .z = 1 }, .block = .{ .x = 256 } }, s, &a);

            a = .{};
            ptrs(&a, &.{ lp6_ptr, li_ptr, pointers[5], pointers[6] });
            a.add(eps);
            ints(&a, &.{ g.index_dim, g.rotary / 2, g.ratio });
            a.add(media_base);
            ints(&a, &.{media_stride});
            try cuda.launch.launch(pool_fn, .{ .grid = .{ .x = @intCast(batch.max_rows / g.ratio + 2), .y = @intCast(num_lanes), .z = 1 }, .block = .{ .x = 128 } }, s, &a);

            const max_complete = batch.max_end / g.ratio;
            const is_dense = max_complete <= g.top;
            if (!is_dense) {
                a = .{};
                ptrs(&a, &.{ pointers[10], lp6_ptr, li_ptr, pointers[13] });
                ints(&a, &.{ z.score_stride, g.ratio, g.top });
                try cuda.launch.launch(scores_fn, .{
                    .grid = .{ .x = @intCast((batch.max_rows + 3) / 4), .y = @intCast((max_complete + 63) / 64), .z = @intCast(num_lanes) },
                    .block = .{ .x = 128 },
                }, s, &a);

                a = .{};
                ptrs(&a, &.{ pointers[13], li_ptr, pointers[14], pointers[15], pointers[16] });
                ints(&a, &.{ z.score_stride, try g.ids(), g.top, g.ratio });
                try cuda.launch.launch(select_fn, .{ .grid = .{ .x = @intCast(batch.total_rows), .y = 1, .z = 1 }, .block = .{ .x = 1024 } }, s, &a);
            }

            const limit = g.top * g.ratio + g.ratio - 1;
            const active_n = @min(batch.max_end, limit);
            const active_chunks = @max(@as(usize, 1), @min(z.chunks, (active_n + 511) / 512));
            // Dynamic SM-aware split-KV: depends only on (num_lanes, kv, heads, active_chunks, limit, sms),
            // NEVER on batch.total_rows — so Base and DFlash2 verify (varying draft rows) always share the
            // exact same chunk boundaries (100% deterministic & bit-identical) and stay CUDA GraphKey invariant!
            const cap_n = @min(active_chunks * 512, limit);
            const lane_ctas = num_lanes * g.kv;
            const target_ctas = k.sms;
            var split_ch: usize = 512;
            var split_nch: usize = active_chunks;
            var nch_stride: usize = z.chunks;
            var po_ptr: u64 = pointers[17];
            var pm_ptr: u64 = pointers[18];
            var pl_ptr: u64 = pointers[19];
            if (lane_ctas * active_chunks < target_ctas) {
                const ws_rows_cap = @max(num_lanes * 16, batch.total_rows);
                const candidates = [_]usize{ 256, 128, 64, 32 };
                for (candidates) |cand_ch| {
                    const cand_nch = @max(@as(usize, 1), (cap_n + cand_ch - 1) / cand_ch);
                    if (cand_nch <= z.chunks) {
                        split_ch = cand_ch;
                        split_nch = cand_nch;
                        nch_stride = z.chunks;
                        po_ptr = pointers[17];
                        pm_ptr = pointers[18];
                        pl_ptr = pointers[19];
                    } else if (k.split_ws) |ws| {
                        const part_f_cap = ws_rows_cap * g.heads * cand_nch * 4;
                        const po_b_cap = alignUp(part_f_cap * 256, 128);
                        const pm_b_cap = alignUp(part_f_cap, 128);
                        const pl_b_cap = alignUp(part_f_cap, 128);
                        if (po_b_cap + pm_b_cap + pl_b_cap <= ws.len) {
                            const part_f = batch.total_rows * g.heads * cand_nch * 4;
                            const po_b = alignUp(part_f * 256, 128);
                            const pm_b = alignUp(part_f, 128);
                            split_ch = cand_ch;
                            split_nch = cand_nch;
                            nch_stride = cand_nch;
                            po_ptr = ws.ptr;
                            pm_ptr = ws.ptr + po_b;
                            pl_ptr = ws.ptr + po_b + pm_b;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                    if (lane_ctas * split_nch >= target_ctas) break;
                }
            } else if (active_chunks == 1 and z.chunks >= 4) {
                split_ch = 128;
                split_nch = 4;
                nch_stride = z.chunks;
            }
            const qsa_flag: usize = if (is_dense) 0 else 1;

            a = .{};
            ptrs(&a, &.{ pointers[7], lp6_ptr, li_ptr, po_ptr, pm_ptr, pl_ptr, pointers[14], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, split_ch, nch_stride });
            a.add(@as(f32, 0.0625));
            ints(&a, &.{ try g.ids(), qsa_flag });
            try cuda.launch.launch(chunks_fn, .{ .grid = .{ .x = @intCast(batch.total_rows), .y = @intCast(g.kv), .z = @intCast(split_nch) }, .block = .{ .x = 128 }, .shared = shared_i8 }, s, &a);

            a = .{};
            ptrs(&a, &.{ po_ptr, pm_ptr, pl_ptr, li_ptr, pointers[20], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, split_ch, nch_stride, qsa_flag });
            try cuda.launch.launch(merge_fn, .{ .grid = .{ .x = @intCast(batch.total_rows), .y = @intCast(g.heads), .z = 1 }, .block = .{ .x = 256 } }, s, &a);

            if (!gate) return;
            a = .{};
            ptrs(&a, &.{ pointers[20], pointers[0], pointers[21], pointers[22] });
            ints(&a, &.{ g.projectionWidth(), g.heads });
            try k.go(s, 6, .{ batch.total_rows, (g.heads * 256 + 255) / 256, 1 }, 256, &a);
        }
    };
}
