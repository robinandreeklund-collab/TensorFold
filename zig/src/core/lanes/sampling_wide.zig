//! A bf16 row's draw where `sampling.choose` sorts every candidate: the same order by counting its 65,536 keys.
const std = @import("std");
const sampling = @import("sampling.zig");
const Candidate = sampling.Candidate;

/// A bf16 word as the f64 the keyed sampler reads.
fn value(word: u16) f64 {
    return @as(f32, @bitCast(@as(u32, word) << 16));
}

/// A non-NaN bf16 word's order as an unsigned key: larger values give larger keys, -0 and +0 the same.
fn key(word: u16) u16 {
    const w = if (word == 0x8000) 0 else word;
    return if (w & 0x8000 != 0) ~w else w | 0x8000;
}

fn isNan(word: u16) bool {
    return word & 0x7fff > 0x7f80;
}

/// Every column in byValueThenId's order, id ids[col] (or col); null for a NaN or ids not strictly rising.
pub fn ordered(gpa: std.mem.Allocator, words: []const u16, ids: ?[]const u32) !?[]Candidate {
    if (ids) |m| {
        if (m.len != words.len) return error.MismatchedSamplingInputs;
        // rising ids keep column order within a key; the sort's order is then the unique one
        if (m.len > 1) for (m[1..], m[0 .. m.len - 1]) |b, a| if (b <= a) return null;
    }
    const starts = try gpa.alloc(u32, 1 << 16);
    defer gpa.free(starts);
    @memset(starts, 0);
    for (words) |w| {
        if (isNan(w)) return null; // NaN breaks the sort's order: the caller keeps the sort
        starts[0xffff - @as(usize, key(w))] += 1; // larger keys first
    }
    var at: u32 = 0;
    for (starts) |*c| {
        const n = c.*;
        c.* = at;
        at += n;
    }
    const order = try gpa.alloc(Candidate, words.len);
    for (words, 0..) |w, col| {
        const b = 0xffff - @as(usize, key(w));
        order[starts[b]] = .{ .value = value(w), .id = if (ids) |m| m[col] else col };
        starts[b] += 1;
    }
    return order;
}

/// `sampling.choose` over value(words[col]) and ids[col] (or col) when it would sort them all; else null.
pub fn choose(gpa: std.mem.Allocator, words: []const u16, ids: ?[]const u32, position: u64, s: sampling.Sampling) !?u64 {
    const n = words.len;
    // choose sorts every candidate only past its greedy and top_k paths, and a top_p cut keeps the race out
    if (n == 0 or s.temperature <= 0 or (s.top_k > 0 and s.top_k <= n / 2) or !(s.top_p > 0.0 and s.top_p < 1.0)) return null;
    const order = try ordered(gpa, words, ids) orelse return null;
    defer gpa.free(order);
    return try sampling.chooseOrdered(gpa, order, position, s);
}

test "bf16 keys keep the f64 order of every non-NaN word, and NaN words are found" {
    for (0..65536) |bits| {
        const a: u16 = @intCast(bits);
        try std.testing.expectEqual(std.math.isNan(value(a)), isNan(a));
        if (isNan(a)) continue;
        for ([_]u16{ a ^ 0x8000, a +% 1, a -% 1, 0, 0x8000, 0x7f80, 0xff80 }) |b| {
            if (isNan(b)) continue;
            try std.testing.expectEqual(value(a) < value(b), key(a) < key(b));
            try std.testing.expectEqual(value(a) == value(b), key(a) == key(b));
        }
    }
}
