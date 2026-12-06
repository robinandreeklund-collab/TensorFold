//! Prefix plans keep only complete pooled blocks and count every linear and lexical frame before allocation.
const std = @import("std");
const cfg = @import("config.zig");
const layout = @import("state_layout.zig");
test "Qwen4 state layout: every persistent component and speculative row is counted without overlap" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    const l = try layout.Layout.of(&c, 32);
    try std.testing.expectEqual(@as(usize, 96), l.layers[0].conv.bytes);
    try std.testing.expectEqual(@as(usize, 128), l.layers[0].recurrent.bytes);
    try std.testing.expect(l.layers[0].ple.bytes > 0);
    try std.testing.expectEqual(@as(usize, 0), l.layers[0].key.bytes);
    try std.testing.expectEqual(@as(usize, 0), l.layers[1].conv.bytes);
    try std.testing.expectEqual(@as(usize, 512), l.layers[1].key.bytes);
    try std.testing.expectEqual(l.kv_bytes + 5 * l.state_bytes, try l.deviceBytes(4));
    try std.testing.expectEqual(l.kv_bytes + 2 * l.state_bytes, try l.deviceBytes(1));
    try std.testing.expect(l.layer_stride >= @max(l.layers[0].conv.bytes, l.layers[0].recurrent.bytes));
    try std.testing.expectEqual(@as(usize, 0), l.layer_stride % 16);
    try std.testing.expectEqual(l.conv_sub + ((l.layers[0].conv.bytes + 15) & ~@as(usize, 15)), l.recurrent_sub);
    try std.testing.expect(l.ple_sub >= l.recurrent_sub + l.layers[0].recurrent.bytes);
    try std.testing.expectEqual(16 * l.state_bytes, try l.poolBytes(16));
    try std.testing.expectEqual(128 * l.layer_stride, try l.layerScratchBytes(128));
    for (0..32) |at| {
        const before = try l.savedBytes(&c, at);
        const after = try l.savedBytes(&c, at + 1);
        const ordinary = (2 * c.kv_heads * c.head_dim + c.index_dim) * 2;
        try std.testing.expectEqual(ordinary + (if ((at + 1) % c.index_ratio == 0) c.index_dim * 2 else 0), after - before);
    }
    try std.testing.expectError(error.Qwen4StateCapacity, layout.Layout.of(&c, 65));
    try std.testing.expectError(error.Qwen4Window, l.deviceBytes(0));
    try std.testing.expectError(error.Qwen4StateCapacity, l.savedBytes(&c, 33));
    for (l.layers[0..c.layers]) |layer| {
        const state = [_]layout.Range{ layer.conv, layer.recurrent, layer.ple };
        const kv = [_]layout.Range{ layer.key, layer.value, layer.index, layer.pooled };
        for ([_][]const layout.Range{ &state, &kv }) |ranges| for (ranges, 0..) |x, i| for (ranges[i + 1 ..]) |y| {
            if (x.bytes == 0 or y.bytes == 0) continue;
            try std.testing.expect(x.offset + x.bytes <= y.offset or y.offset + y.bytes <= x.offset);
        };
    }
}

test "Qwen4 state layout: int8 KV cache cuts KV bytes cleanly with scales and no overlap" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    const bf = try layout.Layout.ofFormat(&c, 32, .bf16);
    const i8l = try layout.Layout.ofFormat(&c, 32, .int8);
    try std.testing.expectEqual(@as(usize, 512), bf.layers[1].key.bytes);
    try std.testing.expectEqual(@as(usize, 256), i8l.layers[1].key.bytes);
    try std.testing.expectEqual(@as(usize, 256), i8l.layers[1].value.bytes);
    try std.testing.expectEqual(32 * c.kv_heads * 4, i8l.layers[1].key_scale.bytes);
    try std.testing.expectEqual(32 * c.kv_heads * 4, i8l.layers[1].value_scale.bytes);
    try std.testing.expect(i8l.kv_bytes < bf.kv_bytes);
    for (0..32) |at| {
        const before = try i8l.savedBytes(&c, at);
        const after = try i8l.savedBytes(&c, at + 1);
        const ordinary = 2 * c.kv_heads * c.head_dim + 2 * c.kv_heads * 4 + c.index_dim * 2;
        try std.testing.expectEqual(ordinary + (if ((at + 1) % c.index_ratio == 0) c.index_dim * 2 else 0), after - before);
    }
    for (i8l.layers[0..c.layers]) |layer| {
        const kv = [_]layout.Range{ layer.key, layer.value, layer.key_scale, layer.value_scale, layer.index, layer.pooled };
        for (kv, 0..) |x, i| for (kv[i + 1 ..]) |y| {
            if (x.bytes == 0 or y.bytes == 0) continue;
            try std.testing.expect(x.offset + x.bytes <= y.offset or y.offset + y.bytes <= x.offset);
        };
    }
    // Symmetric per-head int8 quant/dequant accuracy check over 256-dim head
    var head: [256]f32 = undefined;
    var amax: f32 = 0;
    for (&head, 0..) |*v, idx| {
        v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.13) * 3.5;
        amax = @max(amax, @abs(v.*));
    }
    const scale = amax / 127.0;
    const inv = 127.0 / amax;
    var max_err: f32 = 0;
    for (head) |v| {
        const q_f = @round(v * inv);
        const q: i8 = @intFromFloat(std.math.clamp(q_f, -127.0, 127.0));
        const deq = @as(f32, @floatFromInt(q)) * scale;
        max_err = @max(max_err, @abs(deq - v));
    }
    try std.testing.expect(max_err <= scale * 0.51);
}
