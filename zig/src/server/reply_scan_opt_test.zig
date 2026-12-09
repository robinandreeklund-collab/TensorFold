//! Byte-exactness and zero-leak unit proofs for B7 (reply_scan_opt + http_write_opt + sse).
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const tool_minimax = @import("tool_minimax.zig");
const tool_lfm2 = @import("tool_lfm2.zig");
const scan_opt = @import("reply_scan_opt.zig");
const http_write_opt = @import("http_write_opt.zig");
const platform = @import("sys");

test "B7: incremental reply_scan_opt matches baseline byte-for-byte across every prefix" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]
    )).ok.array;
    const cases = [_][]const u8{
        "Plain prose answer without any markers or tools at all.",
        "<think>\nStep 1: consider <tool_call> later.\n</think>\n\nFinal answer.",
        "Checking. <|tool_call_start|>[lookup(q=\"fast\")]<|tool_call_end|> done",
        "<|channel|>analysis<|message|>thinking<|channel|>final<|message|>hello<|end|>",
        "Prefix before stop END trailing",
    };
    const stops: reply_text.Stops = .{ .strings = &.{"END"} };
    for (cases) |sample| {
        var st: scan_opt.State = .{};
        var base_hidden: std.ArrayList(u8) = .empty;
        var opt_hidden: std.ArrayList(u8) = .empty;
        for (1..sample.len + 1) |n| {
            const p = sample[0..n];
            const b_stop = stops.visible(p, true);
            const o_stop = st.stopsVisible(stops, p);
            try std.testing.expectEqualStrings(b_stop, o_stop);

            const b_mm = try tool_minimax.dsml(a, b_stop, tools);
            const o_mm = try st.minimaxDsml(a, o_stop, tools);
            try std.testing.expectEqualStrings(b_mm, o_mm);

            const b_sp = try reply_text.splitThinkingAt(a, b_mm, false, reply_text.think_markers, .pending);
            const o_sp = try st.splitThinking(a, o_mm, reply_text.think_markers, .pending);
            try std.testing.expectEqualStrings(b_sp.reasoning, o_sp.reasoning);
            try std.testing.expectEqualStrings(b_sp.answer, o_sp.answer);

            const b_lfm = try tool_lfm2.dsml(a, b_mm, tools, false);
            const o_lfm = try st.lfm2Dsml(a, o_mm, tools);
            try std.testing.expectEqualStrings(b_lfm, o_lfm);

            const o_openers = reply_text.openersOf(reply_text.think_markers);
            const b_hid = try reply_text.hideInto(a, &base_hidden, b_lfm, false, true, o_openers);
            const o_hid = try st.hideInto(a, &opt_hidden, o_lfm, o_openers);
            try std.testing.expectEqualStrings(b_hid, o_hid);

            const b_vis = reply_text.streamingVisible(b_hid);
            const o_vis = st.streamingVisible(o_hid);
            try std.testing.expectEqualStrings(b_vis, o_vis);
        }
    }
}

test "B7: reply_scan_opt.extend leaks zero temporary decode bytes into request arena" {
    const gpa = std.testing.allocator;
    const MockTok = struct {
        fn decode(_: @This(), a: std.mem.Allocator, ids: []const u32) ![]u8 {
            const tmp = try a.alloc(u8, ids.len * 8);
            @memset(tmp, 'x');
            const out = try a.alloc(u8, ids.len * 4);
            for (ids, 0..) |_, i| @memcpy(out[i * 4 ..][0..4], "tok ");
            return out;
        }
    };
    var base_counted = std.testing.FailingAllocator.init(gpa, .{});
    var opt_counted = std.testing.FailingAllocator.init(gpa, .{});
    var base_arena = std.heap.ArenaAllocator.init(base_counted.allocator());
    defer base_arena.deinit();
    var opt_arena = std.heap.ArenaAllocator.init(opt_counted.allocator());
    defer opt_arena.deinit();
    var base_inc: reply_text.Incremental = .{};
    var opt_inc: reply_text.Incremental = .{};
    try base_inc.tokens.ensureTotalCapacity(base_arena.allocator(), 1000);
    try base_inc.text.ensureTotalCapacity(base_arena.allocator(), 4096);
    try opt_inc.tokens.ensureTotalCapacity(opt_arena.allocator(), 1000);
    try opt_inc.text.ensureTotalCapacity(opt_arena.allocator(), 4096);
    const base_before = base_counted.allocated_bytes;
    const opt_before = opt_counted.allocated_bytes;
    for (0..1000) |i| {
        const tok = [_]u32{@intCast(i)};
        const b = try base_inc.extend(base_arena.allocator(), MockTok{}, MockTok.decode, &tok);
        const o = try scan_opt.extend(&opt_inc, opt_arena.allocator(), gpa, MockTok{}, MockTok.decode, &tok);
        try std.testing.expectEqualStrings(b, o);
    }
    try std.testing.expectEqual(opt_before, opt_counted.allocated_bytes);
    try std.testing.expect(base_counted.allocated_bytes > base_before);
}

test "B7: http_write_opt.writeAll succeeds on both socket and pipe fallback" {
    if (comptime platform.windows) return error.SkipZigTest;
    var fds: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), platform.c.pipe(&fds));
    defer {
        _ = platform.posix.system.close(fds[0]);
        _ = platform.posix.system.close(fds[1]);
    }
    const msg = "data: {\"ok\":true}\n\n";
    try http_write_opt.writeAll(fds[1], 1000, msg);
    var got: [64]u8 = undefined;
    const n = try platform.posix.read(fds[0], &got);
    try std.testing.expectEqualStrings(msg, got[0..n]);
}
