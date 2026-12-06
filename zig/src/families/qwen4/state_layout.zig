//! Checked per-stream device layout: shared KV prefixes and independent recurrent, convolution and lexical frames.
const std = @import("std");
const cfg = @import("config.zig");
pub const KvFormat = enum { bf16, int8 };
pub const Range = struct { offset: usize = 0, bytes: usize = 0 };
pub const Layer = struct {
    conv: Range = .{},
    recurrent: Range = .{},
    ple: Range = .{},
    key: Range = .{},
    value: Range = .{},
    key_scale: Range = .{},
    value_scale: Range = .{},
    index: Range = .{},
    pooled: Range = .{},
    history: Range = .{},
};
fn align16(n: usize) !usize {
    return (try std.math.add(usize, n, 15)) & ~@as(usize, 15);
}
fn reserve(end: *usize, count: usize, elem: usize) !Range {
    const bytes = try std.math.mul(usize, count, elem);
    const start = try align16(end.*);
    end.* = try std.math.add(usize, start, bytes);
    return .{ .offset = start, .bytes = bytes };
}
fn product(values: []const usize) !usize {
    var out: usize = 1;
    for (values) |value| out = try std.math.mul(usize, out, value);
    return out;
}
pub const Layout = struct {
    layers: [cfg.max_layers]Layer = @splat(.{}),
    count: usize,
    capacity: usize,
    state_bytes: usize = 0,
    kv_bytes: usize = 0,
    history_bytes: usize = 0,
    /// Single-layer scratch row stride for compact prefill / batched verify (16B-aligned, disjoint conv/recurrent/ple).
    layer_stride: usize = 0,
    conv_sub: usize = 0,
    recurrent_sub: usize = 0,
    ple_sub: usize = 0,
    ratio: usize,
    kv_format: KvFormat = .bf16,
    pub fn of(c: *const cfg.Config, capacity: usize) !Layout {
        return ofFormat(c, capacity, .bf16);
    }
    pub fn ofFormat(c: *const cfg.Config, capacity: usize, kv_format: KvFormat) !Layout {
        if (capacity == 0 or capacity > c.context) return error.Qwen4StateCapacity;
        var out: Layout = .{ .count = c.layers, .capacity = capacity, .ratio = c.index_ratio, .kv_format = kv_format };
        const kv_elem: usize = switch (kv_format) {
            .bf16 => 2,
            .int8 => 1,
        };
        var max_conv: usize = 0;
        var max_recurrent: usize = 0;
        var max_ple: usize = 0;
        for (out.layers[0..c.layers], 0..) |*layer, i| {
            switch (c.kinds[i]) {
                .linear_attention => {
                    layer.conv = try reserve(&out.state_bytes, try product(&.{ c.conv - 1, c.convWidth() }), 2);
                    layer.recurrent = try reserve(&out.state_bytes, try product(&.{ c.value_heads, c.value_dim, c.key_dim }), 4);
                    max_conv = @max(max_conv, layer.conv.bytes);
                    max_recurrent = @max(max_recurrent, layer.recurrent.bytes);
                },
                .indexed_attention => {
                    layer.key = try reserve(&out.kv_bytes, try product(&.{ capacity, c.kv_heads, c.head_dim }), kv_elem);
                    layer.value = try reserve(&out.kv_bytes, try product(&.{ capacity, c.kv_heads, c.head_dim }), kv_elem);
                    if (kv_format == .int8) {
                        layer.key_scale = try reserve(&out.kv_bytes, try product(&.{ capacity, c.kv_heads }), 4);
                        layer.value_scale = try reserve(&out.kv_bytes, try product(&.{ capacity, c.kv_heads }), 4);
                    }
                    layer.index = try reserve(&out.kv_bytes, try product(&.{ capacity, c.index_dim }), 2);
                    layer.pooled = try reserve(&out.kv_bytes, try product(&.{ @max(@as(usize, 1), capacity / c.index_ratio), c.index_dim }), 2);
                },
            }
            if (c.ple[i]) {
                layer.ple = try reserve(&out.state_bytes, try product(&.{ c.ple_conv - 1, c.ngram, c.wide() }), 2);
                layer.history = try reserve(&out.history_bytes, c.ngram - 1, 4);
                max_ple = @max(max_ple, layer.ple.bytes);
            }
        }
        out.state_bytes = try align16(out.state_bytes);
        if (max_conv > 0 or max_recurrent > 0 or max_ple > 0) {
            out.conv_sub = 0;
            out.recurrent_sub = try align16(max_conv);
            out.ple_sub = try std.math.add(usize, out.recurrent_sub, try align16(max_recurrent));
            out.layer_stride = try align16(try std.math.add(usize, out.ple_sub, max_ple));
        }
        return out;
    }
    /// KV beyond the prefix and an incomplete pooled block never become part of a kept prompt state.
    pub fn savedBytes(l: Layout, c: *const cfg.Config, at: usize) !usize {
        if (at > l.capacity or c.layers != l.count) return error.Qwen4StateCapacity;
        var bytes = try std.math.add(usize, l.state_bytes, l.history_bytes);
        const kv_pair_elem: usize = switch (l.kv_format) {
            .bf16 => 4,
            .int8 => 2,
        };
        for (l.layers[0..l.count], 0..) |layer, i| {
            _ = i;
            if (layer.key.bytes == 0) continue;
            var keys = try product(&.{ at, c.kv_heads, c.head_dim, kv_pair_elem });
            if (l.kv_format == .int8) {
                keys = try std.math.add(usize, keys, try product(&.{ at, c.kv_heads, 8 }));
            }
            const raw = try product(&.{ at, c.index_dim, 2 });
            const pool = try product(&.{ at / l.ratio, c.index_dim, 2 });
            bytes = try std.math.add(usize, bytes, try std.math.add(usize, keys, try std.math.add(usize, raw, pool)));
        }
        return bytes;
    }
    /// Standalone per-stream bytes: KV plus one live frame and `window` speculative row frames (no redundant base copy).
    pub fn deviceBytes(l: Layout, window: usize) !usize {
        if (window == 0 or window > 512) return error.Qwen4Window;
        return std.math.add(usize, l.kv_bytes, try std.math.mul(usize, window + 1, l.state_bytes));
    }
    /// Shared frame-pool bytes across all live and working full-state frames.
    pub fn poolBytes(l: Layout, frames: usize) !usize {
        if (l.state_bytes == 0 or frames == 0) return 0;
        return std.math.mul(usize, frames, l.state_bytes);
    }
    /// Shared single-layer scratch bytes for chunked prefill and compact batched verify.
    pub fn layerScratchBytes(l: Layout, rows: usize) !usize {
        if (l.layer_stride == 0 or rows == 0) return 0;
        return std.math.mul(usize, rows, l.layer_stride);
    }
};
