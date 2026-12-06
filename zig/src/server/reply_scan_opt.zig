//! Incremental O(1)-per-token streaming text scanners and zero-leak scratch decode (B7).
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const tool_minimax = @import("tool_minimax.zig");
const tool_lfm2 = @import("tool_lfm2.zig");
const Allocator = std.mem.Allocator;
const Value = json.Value;

const max_call_open: usize = blk: {
    var m: usize = tool_minimax.open.len;
    for (reply_text.calls) |c| m = @max(m, c[0].len);
    break :blk m;
};

/// Decodes new tokens using a stack-backed scratch allocator so temporary decode strings never leak into `a`.
pub fn extend(inc: *reply_text.Incremental, a: Allocator, gpa: Allocator, ctx: anytype, decode: anytype, more: []const u32) ![]const u8 {
    try inc.tokens.appendSlice(a, more);
    var buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&buf, gpa);
    var scratch = std.heap.ArenaAllocator.init(bfa.allocator());
    defer scratch.deinit();
    const sa = scratch.allocator();
    const before = try decode(ctx, sa, inc.tokens.items[inc.prefix..inc.read]);
    const after = try decode(ctx, sa, inc.tokens.items[inc.prefix..]);
    const nb = reply_text.charCount(before);
    if (reply_text.charCount(after) > nb and !std.mem.endsWith(u8, after, "\u{fffd}")) {
        try inc.text.appendSlice(a, reply_text.afterChars(after, nb));
        inc.prefix = inc.read;
        inc.read = inc.tokens.items.len;
    }
    return inc.text.items;
}

/// Decodes the stop-check tail window on stack scratch instead of leaking into the request arena.
pub fn stopHitFast(gpa: Allocator, text_mod: anytype, tail: []const u32, strings: []const []const u8) Allocator.Error!bool {
    var buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&buf, gpa);
    var scratch = std.heap.ArenaAllocator.init(bfa.allocator());
    defer scratch.deinit();
    const decoded = try text_mod.decode(scratch.allocator(), tail);
    for (strings) |s| if (std.mem.indexOf(u8, decoded, s) != null) return true;
    return false;
}

/// Per-generation incremental scan cursors eliminating O(L^2) full-prefix rescans on every streamed token.
pub const State = struct {
    close_scanned: usize = 0,
    stops_ptr: ?[*]const u8 = null,
    stops_scanned: usize = 0,
    stops_hit: ?usize = null,
    minimax_ptr: ?[*]const u8 = null,
    minimax_scanned: usize = 0,
    minimax_found: bool = false,
    think_ptr: ?[*]const u8 = null,
    think_scanned: usize = 0,
    think_call: ?usize = null,
    lfm2_ptr: ?[*]const u8 = null,
    lfm2_scanned: usize = 0,
    lfm2_found: bool = false,
    hide_ptr: ?[*]const u8 = null,
    hide_scanned: usize = 0,
    hide_found: bool = false,
    harmony_ptr: ?[*]const u8 = null,
    harmony_scanned: usize = 0,
    harmony_found: bool = false,

    /// Incremental `Incremental.closeOf`: scans only newly arrived tokens and decodes close offset on scratch.
    pub fn closeOf(st: *State, inc: *reply_text.Incremental, gpa: Allocator, decode: anytype, ctx: anytype, close_id: ?u32) !reply_text.Close {
        if (inc.close) |c| return c;
        const id = close_id orelse {
            inc.close = .spelled;
            return .spelled;
        };
        const tokens = inc.tokens.items;
        const start = @min(st.close_scanned, tokens.len);
        const rel = std.mem.indexOfScalar(u32, tokens[start..], id) orelse {
            st.close_scanned = tokens.len;
            return .pending;
        };
        const at = start + rel;
        const c: reply_text.Close = if (at == 0) .{ .token = 0 } else blk: {
            var buf: [4096]u8 = undefined;
            var bfa: std.heap.BufferFirstAllocator = .init(&buf, gpa);
            var scratch = std.heap.ArenaAllocator.init(bfa.allocator());
            defer scratch.deinit();
            const sa = scratch.allocator();
            const through = try decode(ctx, sa, tokens[0 .. at + 1]);
            const marker = try decode(ctx, sa, tokens[at .. at + 1]);
            break :blk .{ .token = through.len -| marker.len };
        };
        inc.close = c;
        return c;
    }

    /// Incremental `Stops.visible(text, true)`: O(1) when no stops or only scanning newly appended suffix.
    pub fn stopsVisible(st: *State, stops: reply_text.Stops, text: []const u8) []const u8 {
        if (stops.strings.len == 0) return text;
        if (st.stops_ptr != text.ptr or text.len < st.stops_scanned) {
            st.stops_ptr = text.ptr;
            st.stops_scanned = 0;
            st.stops_hit = null;
        }
        if (st.stops_hit == null) {
            var longest: usize = 0;
            for (stops.strings) |stop| longest = @max(longest, stop.len);
            const from = st.stops_scanned -| (longest -| 1);
            var first: ?usize = null;
            for (stops.strings) |stop| if (std.mem.indexOfPos(u8, text, from, stop)) |at| {
                if (first == null or at < first.?) first = at;
            };
            st.stops_hit = first;
            st.stops_scanned = text.len;
        }
        if (st.stops_hit) |at| return text[0..@min(at, text.len)];
        var held: usize = 0;
        for (stops.strings) |stop| {
            var size: usize = 1;
            while (size < stop.len and size <= text.len) : (size += 1) {
                if (std.mem.endsWith(u8, text, stop[0..size])) held = @max(held, size);
            }
        }
        return text[0 .. text.len - held];
    }

    /// Incremental `tool_minimax.dsml`: skips full-prefix scan once absent from previously scanned bytes.
    pub fn minimaxDsml(st: *State, a: Allocator, raw: []const u8, tools: []const Value) Allocator.Error![]const u8 {
        if (tools.len == 0) return raw;
        if (st.minimax_found) return tool_minimax.dsml(a, raw, tools);
        if (st.minimax_ptr != raw.ptr or raw.len < st.minimax_scanned) {
            st.minimax_ptr = raw.ptr;
            st.minimax_scanned = 0;
        }
        const from = st.minimax_scanned -| (tool_minimax.open.len - 1);
        if (std.mem.indexOfPos(u8, raw, from, tool_minimax.open) != null) {
            st.minimax_found = true;
            return tool_minimax.dsml(a, raw, tools);
        }
        st.minimax_scanned = raw.len;
        return raw;
    }

    /// Incremental `tool_minimax.closeAfterRewrite`: no-op when no MiniMax block has appeared.
    pub fn minimaxClose(st: *const State, a: Allocator, raw: []const u8, tools: []const Value, where: reply_text.Close) Allocator.Error!reply_text.Close {
        if (tools.len == 0 or !st.minimax_found) return where;
        return tool_minimax.closeAfterRewrite(a, raw, tools, where);
    }

    /// Incremental `reply_text.splitThinkingAt` for streaming (`finished = false`), avoiding 6x O(L) call scans.
    pub fn splitThinking(st: *State, a: Allocator, full: []const u8, m: reply_text.Markers, close: reply_text.Close) Allocator.Error!reply_text.Split {
        if (m.open.len > 0 or close != .pending) return reply_text.splitThinkingAt(a, full, false, m, close);
        const o = reply_text.openersOf(m);
        const open_tag = if (std.mem.eql(u8, m.close, reply_text.mm_markers.close)) "<mm:think>" else "<think>";
        var text = full;
        if (std.mem.startsWith(u8, text, open_tag)) {
            text = std.mem.trimStart(u8, text[open_tag.len..], "\n");
        } else if (std.mem.startsWith(u8, open_tag, text)) {
            return .{ .reasoning = "", .answer = "" };
        } else if (m.optional) {
            var held: usize = 0;
            for (o.calls) |c| held = @max(held, reply_text.partialTag(text, c[0]));
            return .{ .reasoning = "", .answer = text[0 .. text.len - held] };
        }
        if (st.think_ptr != text.ptr or text.len < st.think_scanned) {
            st.think_ptr = text.ptr;
            st.think_scanned = 0;
            st.think_call = null;
        }
        if (st.think_call == null) {
            const from = st.think_scanned -| (max_call_open - 1);
            for (o.calls) |c| if (reply_text.findTag(text, from, c[0])) |at_call| {
                if (st.think_call == null or at_call < st.think_call.?) st.think_call = at_call;
            };
            st.think_scanned = text.len;
        }
        if (st.think_call) |at_call| return .{ .reasoning = text[0..at_call], .answer = "" };
        var held = reply_text.partialTag(text, m.close);
        for (o.calls) |c| held = @max(held, reply_text.partialTag(text, c[0]));
        return .{ .reasoning = text[0 .. text.len - held], .answer = "" };
    }

    /// Incremental `tool_lfm2.dsml(..., false)`: skips full-prefix scan until an LFM2 opener appears.
    pub fn lfm2Dsml(st: *State, a: Allocator, answer: []const u8, tools: []const Value) Allocator.Error![]const u8 {
        if (tools.len == 0) return answer;
        if (st.lfm2_found) return tool_lfm2.dsml(a, answer, tools, false);
        if (st.lfm2_ptr != answer.ptr or answer.len < st.lfm2_scanned) {
            st.lfm2_ptr = answer.ptr;
            st.lfm2_scanned = 0;
        }
        const from = st.lfm2_scanned -| (tool_lfm2.open.len - 1);
        if (reply_text.findTag(answer, from, tool_lfm2.open) != null) {
            st.lfm2_found = true;
            return tool_lfm2.dsml(a, answer, tools, false);
        }
        st.lfm2_scanned = answer.len;
        return answer;
    }

    /// Incremental `reply_text.hideInto` for streaming: O(1) while no call opener has appeared in `answer`.
    pub fn hideInto(st: *State, a: Allocator, out: *std.ArrayList(u8), answer: []const u8, o: reply_text.Openers) Allocator.Error![]const u8 {
        if (st.hide_found) return reply_text.hideInto(a, out, answer, false, true, o);
        if (st.hide_ptr != answer.ptr or answer.len < st.hide_scanned) {
            st.hide_ptr = answer.ptr;
            st.hide_scanned = 0;
        }
        const from = st.hide_scanned -| (max_call_open - 1);
        for (o.calls) |c| if (reply_text.findTag(answer, from, c[0]) != null) {
            st.hide_found = true;
            return reply_text.hideInto(a, out, answer, false, true, o);
        };
        st.hide_scanned = answer.len;
        var held: usize = 0;
        for (o.calls) |c| held = @max(held, reply_text.partialTag(answer, c[0]));
        return answer[0 .. answer.len - held];
    }

    /// Incremental `reply_text.streamingVisible`: O(1) scan for Harmony `<|channel|>` marker on newly appended bytes.
    pub fn streamingVisible(st: *State, shown: []const u8) []const u8 {
        if (st.harmony_found) return reply_text.parseHarmony(shown).content;
        if (st.harmony_ptr != shown.ptr or shown.len < st.harmony_scanned) {
            st.harmony_ptr = shown.ptr;
            st.harmony_scanned = 0;
        }
        const tag = "<|channel|>";
        const from = st.harmony_scanned -| (tag.len - 1);
        if (reply_text.findTag(shown, from, tag) != null) {
            st.harmony_found = true;
            return reply_text.parseHarmony(shown).content;
        }
        st.harmony_scanned = shown.len;
        return shown;
    }
};
