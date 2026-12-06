//! Qwen4-35B-A3B DFlash2 drafter config parser and `.fitq` checkpoint resolver.
const std = @import("std");
const cfg = @import("config.zig");

pub const layers_n: usize = 5;
pub const q_heads: usize = 16;
pub const kv_heads: usize = 2;
pub const head_dim: usize = 128;
pub const query_width: usize = q_heads * head_dim; // 2048
pub const kv_width: usize = kv_heads * head_dim; // 256
pub const hidden_dim: usize = 2048;
pub const intermediate_dim: usize = 6144;
pub const conv_group_size: usize = 16;
pub const conv_groups: usize = hidden_dim / conv_group_size; // 128
pub const dyn_width: usize = 2 * conv_groups * 2; // 512
pub const block_size: usize = 8;
pub const max_depth: usize = block_size - 1; // 7
pub const rank: usize = 256;
pub const top_k: usize = 16;
pub const taps_n: usize = 5;
pub const default_window: usize = 2048;
pub const ring_size: usize = std.mem.alignForward(usize, default_window + block_size, 128); // 2176

/// Maximum concurrent streams batched into one DFlash2 draft/absorb pass (16 × 8 = 128 rows).
pub const max_batch_streams: usize = 16;
/// Native absorb row capacity: covers c=16 × block=8 = 128 verify rows in one pass.
pub const max_absorb_rows: usize = max_batch_streams * block_size; // 128
pub const max_draft_rows: usize = max_batch_streams * block_size; // 128
pub const max_draft_slots: usize = max_batch_streams * max_depth; // 112
pub const attend_chunk_size: usize = 128;
pub const max_attend_chunks: usize = (default_window + block_size + attend_chunk_size - 1) / attend_chunk_size; // 17
/// Maximum partial blocks across split-vocab top-16 stage (`max_draft_slots * 32 = 3584`, ~448 KiB scratch).
pub const max_topk_splits: u32 = 32;
pub const max_topk_parts: usize = max_draft_slots * max_topk_splits; // 3584

/// Per-stream device descriptor for batched DFlash2 draft forward + cross-attention + walk.
/// Layout must match `HoldStreamDesc` in `zig/kernels/cuda/qwen4_dflash2.cu`.
pub const HoldStreamDesc = extern struct {
    k_ring: [layers_n]u64,
    v_ring: [layers_n]u64,
    anchor_pos: u32,
    from: u32,
    lo: u32,
    retained: u32,
    keys: u32,
    chunks: u32,
    anchor_tok: u32,
    pad: u32 = 0,
};

/// Per-stream KV ring pointers for batched DFlash2 context absorption.
/// Layout must match `CtxStreamDesc` in `zig/kernels/cuda/qwen4_dflash2.cu`.
pub const CtxStreamDesc = extern struct {
    k_ring: [layers_n]u64,
    v_ring: [layers_n]u64,
};

/// Per-row target mapping for batched DFlash2 context absorption.
/// Layout must match `CtxRowDesc` in `zig/kernels/cuda/qwen4_dflash2.cu`.
pub const CtxRowDesc = extern struct {
    stream_idx: u32,
    pos: u32,
};

comptime {
    if (@sizeOf(HoldStreamDesc) != 112) @compileError("HoldStreamDesc ABI size mismatch");
    if (@offsetOf(HoldStreamDesc, "v_ring") != 40) @compileError("HoldStreamDesc.v_ring offset mismatch");
    if (@offsetOf(HoldStreamDesc, "anchor_pos") != 80) @compileError("HoldStreamDesc.anchor_pos offset mismatch");
    if (@offsetOf(HoldStreamDesc, "anchor_tok") != 104) @compileError("HoldStreamDesc.anchor_tok offset mismatch");
    if (@sizeOf(CtxStreamDesc) != 80) @compileError("CtxStreamDesc ABI size mismatch");
    if (@sizeOf(CtxRowDesc) != 8) @compileError("CtxRowDesc ABI size mismatch");
}

/// Dynamic Split-KV chunk length for `q4_df2_attend_batched`:
/// uses finer chunks at low concurrency (`c<=4`) to saturate all SMs without increasing `part` VRAM
/// (since `streams * block_size * max_chunks_for(streams) <= max_draft_rows * max_attend_chunks = 2176`).
pub fn attendChunkLen(streams: u32) u32 {
    if (streams <= 1) return 32;
    if (streams <= 4) return 64;
    return attend_chunk_size; // 128
}

/// Bucket attention chunk counts into 3 compact graph buckets for the given concurrency.
pub fn chunkBucketFor(streams: u32, chunks: u32) u32 {
    const cl = attendChunkLen(streams);
    const max_c: u32 = @intCast((default_window + block_size + cl - 1) / cl);
    if (cl == 32) {
        if (chunks <= 4) return 4;
        if (chunks <= 16) return 16;
        if (chunks <= max_c) return max_c;
        return chunks;
    }
    if (cl == 64) {
        if (chunks <= 2) return 2;
        if (chunks <= 8) return 8;
        if (chunks <= max_c) return max_c;
        return chunks;
    }
    if (chunks <= 1) return 1;
    if (chunks <= 4) return 4;
    if (chunks <= max_attend_chunks) return max_attend_chunks;
    return chunks;
}

/// Bucket attention chunk counts into {1, 4, max_attend_chunks} (legacy c>=5 helper).
pub fn chunkBucket(chunks: u32) u32 {
    return chunkBucketFor(16, chunks);
}

/// Coarse row bucketing for graphed `flushAbsorbBatch` (10 buckets covering 1..128 rows).
pub fn absorbRowBucket(rows: usize) usize {
    if (rows <= 4) return 4;
    if (rows <= 8) return 8;
    if (rows <= 16) return 16;
    return @min((rows + 15) & ~@as(usize, 15), max_absorb_rows);
}

/// Choose vocab split factor dynamically scaled to `sm_count` (`74/82/108/124/188`)
/// so `q4_df2_topk16_part` saturates HBM bandwidth with >= 4 SM waves and <= 32 splits.
pub fn topkSplitsFor(rows: u32, sm_count: u32) u32 {
    if (rows == 0) return 1;
    const sms: u32 = @max(sm_count, 32);
    var sp: u32 = if (rows <= 16) 32 else if (rows <= 48) 16 else 8;
    while (sp < max_topk_splits and rows * sp < sms * 4) {
        sp <<= 1;
    }
    while (sp > 1 and @as(usize, rows) * @as(usize, sp) > max_topk_parts) {
        sp >>= 1;
    }
    return @max(sp, 1);
}

/// Default vocab split factor for 108-SM cards.
pub fn topkSplits(rows: u32) u32 {
    return topkSplitsFor(rows, 108);
}

pub const WindowCostPoint = struct { width: u32, ms: f64 };

/// Calibrated Wave 5/6/7 verify window costs covering c=1..16 (1..128 rows).
/// Matches measured flat per-row slope (~0.30 ms/row on w=1..8, ~0.12-0.17 ms/row on w=8..128)
/// so c=1, c=8 structured, c=16, and 64K-256K long-context stay at optimal draft depth.
pub const default_window_costs = [_]WindowCostPoint{
    .{ .width = 1, .ms = 7.5 },
    .{ .width = 2, .ms = 7.8 },
    .{ .width = 3, .ms = 8.1 },
    .{ .width = 4, .ms = 8.4 },
    .{ .width = 5, .ms = 8.7 },
    .{ .width = 6, .ms = 9.0 },
    .{ .width = 7, .ms = 9.3 },
    .{ .width = 8, .ms = 9.6 },
    .{ .width = 16, .ms = 11.5 },
    .{ .width = 32, .ms = 14.5 },
    .{ .width = 64, .ms = 19.0 },
    .{ .width = 96, .ms = 23.0 },
    .{ .width = 128, .ms = 26.5 },
};

/// Parallel-block DFlash2 initial acceptance prior so positions 5-6 are sampled instead of frozen at 0.30-0.38.
pub const default_draft_prior = [_]f64{ 0.88, 0.82, 0.76, 0.72, 0.68, 0.64, 0.60 };

/// Materialize `default_window_costs` into a target `L.config.Cost` array at comptime.
pub fn windowCosts(comptime Cost: type) [default_window_costs.len]Cost {
    var out: [default_window_costs.len]Cost = undefined;
    for (default_window_costs, 0..) |pt, i| {
        out[i] = .{ .width = pt.width, .ms = pt.ms };
    }
    return out;
}

/// Map active stream count S (1..16) to the 4 live hold-cost calibration buckets (1, 4, 8, 16).
pub fn holdBucket(streams: usize) usize {
    if (streams <= 1) return 0;
    if (streams <= 4) return 1;
    if (streams <= 8) return 2;
    return 3;
}

/// Finite-guarded EMA update for live hold-pass latency calibration.
pub fn emaUpdate(cur: f64, obs: f64, alpha: f64) f64 {
    if (!std.math.isFinite(obs) or obs <= 0.0) return cur;
    if (!std.math.isFinite(cur) or cur <= 0.0) return obs;
    return cur * (1.0 - alpha) + obs * alpha;
}

pub const Config = struct {
    layers: u32 = layers_n,
    heads: u32 = q_heads,
    kv_heads: u32 = kv_heads,
    head_dim: u32 = head_dim,
    hidden: u32 = hidden_dim,
    ffn: u32 = intermediate_dim,
    vocab: u32 = 248320,
    window: u32 = default_window,
    block: u32 = block_size,
    mask: u32 = 248077,
    rank: u32 = rank,
    top_k: u32 = top_k,
    conv_group_size: u32 = conv_group_size,
    conv_kernel_size: u32 = 2,
    taps: [taps_n]u32 = .{ 19, 23, 27, 31, 35 },
    is_causal: bool = true,
    theta: f32 = 10000000.0,
    eps: f32 = 1e-6,
    softcap: f32 = 0.0,
    output_multiplier: f32 = 1.0,

    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }

    pub fn streamBytes(c: *const Config) usize {
        return @as(usize, c.layers) * 2 * @as(usize, c.ring()) * @as(usize, c.kv_heads) * @as(usize, c.head_dim) * 2;
    }

    pub fn parseValue(root_val: std.json.Value, target: *const cfg.Config) !Config {
        if (root_val != .object) return error.BadDFlash2Config;
        const root = root_val.object;
        const arch = root.get("architectures") orelse return error.NotDFlash2Config;
        if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string or
            !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.NotDFlash2Config;

        const dc_val = root.get("dflash_config") orelse return error.BadDFlash2Config;
        if (dc_val != .object) return error.BadDFlash2Config;
        const dc = dc_val.object;

        const read = struct {
            fn int(o: std.json.ObjectMap, key: []const u8) !u32 {
                const v = o.get(key) orelse return error.BadDFlash2Config;
                if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.BadDFlash2Config;
                return @intCast(v.integer);
            }
            fn optInt(o: std.json.ObjectMap, key: []const u8, fallback: u32) !u32 {
                const v = o.get(key) orelse return fallback;
                if (v == .null) return fallback;
                if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.BadDFlash2Config;
                return @intCast(v.integer);
            }
            fn float(o: std.json.ObjectMap, key: []const u8) !f32 {
                const v = o.get(key) orelse return error.BadDFlash2Config;
                return switch (v) {
                    .integer => |i| @floatFromInt(i),
                    .float => |f| @floatCast(f),
                    else => error.BadDFlash2Config,
                };
            }
            fn optFloat(o: std.json.ObjectMap, key: []const u8, fallback: f32) !f32 {
                const v = o.get(key) orelse return fallback;
                return switch (v) {
                    .null => fallback,
                    .integer => |i| @floatFromInt(i),
                    .float => |f| @floatCast(f),
                    else => error.BadDFlash2Config,
                };
            }
        };

        const theta: f32 = if (root.get("rope_parameters")) |rp| blk: {
            if (rp != .object) return error.BadDFlash2Config;
            break :blk try read.float(rp.object, "rope_theta");
        } else try read.float(root, "rope_theta");

        const is_causal: bool = if (root.get("is_causal")) |cv| switch (cv) {
            .bool => |b| b,
            else => return error.BadDFlash2Config,
        } else true;

        var c: Config = .{
            .layers = try read.int(root, "num_hidden_layers"),
            .heads = try read.int(root, "num_attention_heads"),
            .kv_heads = try read.int(root, "num_key_value_heads"),
            .head_dim = try read.optInt(root, "head_dim", head_dim),
            .hidden = try read.int(root, "hidden_size"),
            .ffn = try read.int(root, "intermediate_size"),
            .vocab = try read.int(root, "vocab_size"),
            .window = try read.optInt(root, "sliding_window", default_window),
            .block = try read.optInt(dc, "block_size", try read.optInt(root, "block_size", block_size)),
            .mask = try read.int(dc, "mask_token_id"),
            .rank = try read.int(dc, "selector_rank"),
            .top_k = try read.int(dc, "selector_top_k"),
            .conv_group_size = try read.int(dc, "conv_group_size"),
            .conv_kernel_size = try read.optInt(dc, "conv_kernel_size", 2),
            .is_causal = is_causal,
            .theta = theta,
            .eps = try read.float(root, "rms_norm_eps"),
            .softcap = try read.optFloat(dc, "final_logit_softcapping", 0.0),
            .output_multiplier = try read.optFloat(dc, "output_multiplier", 1.0),
        };

        const ids = dc.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (ids != .array or ids.array.items.len != taps_n) return error.UnsupportedDFlash2Config;
        for (ids.array.items, 0..) |v, i| {
            if (v != .integer or v.integer < 0 or v.integer >= target.layers) return error.UnsupportedDFlash2Config;
            c.taps[i] = @intCast(v.integer);
            if (i > 0 and c.taps[i] <= c.taps[i - 1]) return error.UnsupportedDFlash2Config;
        }

        if (c.layers != layers_n or c.heads != q_heads or c.kv_heads != kv_heads or c.head_dim != head_dim)
            return error.UnsupportedDFlash2Config;
        if (c.hidden != hidden_dim or c.hidden != target.hidden or c.ffn != intermediate_dim)
            return error.UnsupportedDFlash2Config;
        if (c.vocab != target.vocab or c.mask >= c.vocab) return error.UnsupportedDFlash2Config;
        if (c.block != block_size or c.rank != rank or c.top_k != top_k) return error.UnsupportedDFlash2Config;
        if (c.conv_group_size != conv_group_size or c.conv_kernel_size != 2) return error.UnsupportedDFlash2Config;
        if (c.window == 0 or c.window > default_window) return error.UnsupportedDFlash2Config;
        if (c.output_multiplier != 1.0) return error.UnsupportedDFlash2Config;
        return c;
    }

    /// Parse config from a raw `config.json` document.
    pub fn parse(gpa: std.mem.Allocator, text: []const u8, target: *const cfg.Config) !Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer doc.deinit();
        return parseValue(doc.value, target);
    }

    /// Parse config from a FITQ header JSON (`meta.drafter.source.config`).
    pub fn parseFitqHeader(gpa: std.mem.Allocator, header_text: []const u8, target: *const cfg.Config) !?Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, header_text, .{});
        defer doc.deinit();
        if (doc.value != .object) return null;
        const meta = doc.value.object.get("meta") orelse return null;
        if (meta != .object) return null;
        const dr = meta.object.get("drafter") orelse return null;
        if (dr != .object) return null;
        const src = dr.object.get("source") orelse return null;
        if (src != .object) return null;
        const cfg_val = src.object.get("config") orelse return null;
        return try parseValue(cfg_val, target);
    }
};

/// Resolve `--drafter <path>` to a single `.fitq` file path:
/// accepts a direct `.fitq` file, `drafter.fitq`, `model.fitq`, or a unique `*.fitq` inside a directory.
pub fn resolveFitqPath(gpa: std.mem.Allocator, io: std.Io, dir_or_file: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, dir_or_file, ".fitq")) {
        std.Io.Dir.cwd().access(io, dir_or_file, .{}) catch return error.DrafterNotFound;
        return gpa.dupe(u8, dir_or_file);
    }
    var d = std.Io.Dir.cwd().openDir(io, dir_or_file, .{ .iterate = true }) catch return error.DrafterNotFound;
    defer d.close(io);
    for ([_][]const u8{ "drafter.fitq", "model.fitq" }) |name| {
        const exists = blk: {
            d.access(io, name, .{}) catch |err| switch (err) {
                error.FileNotFound => break :blk false,
                else => return err,
            };
            break :blk true;
        };
        if (exists) return std.fs.path.join(gpa, &.{ dir_or_file, name });
    }
    var found: ?[]u8 = null;
    errdefer if (found) |f| gpa.free(f);
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".fitq")) continue;
        if (found != null) return error.DrafterFolderAmbiguous;
        found = try std.fs.path.join(gpa, &.{ dir_or_file, entry.name });
    }
    return found orelse error.DrafterNotFound;
}

test "Qwen4 DFlash2 config: parses embedded FITQ drafter config and rejects mismatches" {
    const t = std.testing;
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var target = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer target.deinit();
    target.layers = 40;
    target.hidden = 2048;
    target.vocab = 248320;

    const sample_header =
        \\{
        \\  "meta": {
        \\    "drafter": {
        \\      "source": {
        \\        "config": {
        \\          "architectures": ["DFlash2DraftModel"],
        \\          "block_size": 8,
        \\          "head_dim": 128,
        \\          "hidden_size": 2048,
        \\          "intermediate_size": 6144,
        \\          "is_causal": true,
        \\          "num_attention_heads": 16,
        \\          "num_hidden_layers": 5,
        \\          "num_key_value_heads": 2,
        \\          "rms_norm_eps": 1e-6,
        \\          "rope_theta": 10000000,
        \\          "sliding_window": 2048,
        \\          "vocab_size": 248320,
        \\          "dflash_config": {
        \\            "block_size": 8,
        \\            "conv_group_size": 16,
        \\            "conv_kernel_size": 2,
        \\            "final_logit_softcapping": null,
        \\            "mask_token_id": 248077,
        \\            "output_multiplier": 1.0,
        \\            "selector_rank": 256,
        \\            "selector_top_k": 16,
        \\            "target_layer_ids": [19, 23, 27, 31, 35]
        \\          }
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
    ;
    const parsed = (try Config.parseFitqHeader(a, sample_header, &target)).?;
    try t.expectEqual(@as(u32, 5), parsed.layers);
    try t.expectEqual(@as(u32, 16), parsed.heads);
    try t.expectEqual(@as(u32, 2), parsed.kv_heads);
    try t.expectEqual(@as(u32, 248077), parsed.mask);
    try t.expect(parsed.is_causal);
    try t.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, &parsed.taps);
    try t.expectEqual(@as(u32, 2176), parsed.ring());
    try t.expectEqual(@as(usize, 5 * 2 * 2176 * 2 * 128 * 2), parsed.streamBytes());

    var bad_target = target;
    bad_target.hidden = 4096;
    try t.expectError(error.UnsupportedDFlash2Config, Config.parseFitqHeader(a, sample_header, &bad_target));
}

test "Qwen4 DFlash2 batched layout, split-vocab top-16, graph chunk bucketing, and live EMA calibration" {
    const t = std.testing;
    try t.expect(max_absorb_rows >= 128);
    try t.expectEqual(@as(usize, 16), max_batch_streams);
    try t.expectEqual(@as(usize, 128), max_draft_rows);
    try t.expectEqual(@as(usize, 112), max_draft_slots);
    try t.expectEqual(@as(usize, 17), max_attend_chunks);

    try t.expectEqual(@as(u32, 1), chunkBucket(0));
    try t.expectEqual(@as(u32, 1), chunkBucket(1));
    try t.expectEqual(@as(u32, 4), chunkBucket(2));
    try t.expectEqual(@as(u32, 4), chunkBucket(4));
    try t.expectEqual(@as(u32, 17), chunkBucket(5));
    try t.expectEqual(@as(u32, 17), chunkBucket(17));

    // Verify topkSplitsFor stays within max_topk_parts across all c = 1..16 and sm_counts 74..188.
    for ([_]u32{ 74, 82, 108, 124, 188 }) |sms| {
        for (1..max_batch_streams + 1) |s| {
            const rows: u32 = @intCast(s * max_depth);
            const sp = topkSplitsFor(rows, sms);
            try t.expect(sp >= 1 and sp <= max_topk_splits);
            try t.expect(@as(usize, rows) * @as(usize, sp) <= max_topk_parts);
        }
    }

    // Verify dynamic Split-KV chunking fits inside fixed `sc.part` capacity (2176 row-chunks) for c=1..16.
    for (1..max_batch_streams + 1) |s| {
        const su: u32 = @intCast(s);
        const cl = attendChunkLen(su);
        const max_ch: u32 = @intCast((default_window + block_size + cl - 1) / cl);
        const b = chunkBucketFor(su, max_ch);
        try t.expect(b >= max_ch);
        try t.expect(@as(usize, s * block_size) * @as(usize, b) <= max_draft_rows * max_attend_chunks);
    }

    // Verify coarse absorb row buckets cover 1..128 in at most 10 slots.
    try t.expectEqual(@as(usize, 4), absorbRowBucket(1));
    try t.expectEqual(@as(usize, 4), absorbRowBucket(4));
    try t.expectEqual(@as(usize, 8), absorbRowBucket(5));
    try t.expectEqual(@as(usize, 16), absorbRowBucket(12));
    try t.expectEqual(@as(usize, 32), absorbRowBucket(17));
    try t.expectEqual(@as(usize, 128), absorbRowBucket(128));

    try t.expectEqual(@as(usize, 0), holdBucket(1));
    try t.expectEqual(@as(usize, 1), holdBucket(2));
    try t.expectEqual(@as(usize, 1), holdBucket(4));
    try t.expectEqual(@as(usize, 2), holdBucket(5));
    try t.expectEqual(@as(usize, 2), holdBucket(8));
    try t.expectEqual(@as(usize, 3), holdBucket(9));
    try t.expectEqual(@as(usize, 3), holdBucket(16));

    // Live EMA updates converge smoothly and reject non-finite or non-positive samples.
    try t.expectApproxEqAbs(@as(f64, 1.04), emaUpdate(0.80, 2.00, 0.20), 1e-12);
    try t.expectEqual(@as(f64, 0.80), emaUpdate(0.80, std.math.nan(f64), 0.20));
    try t.expectEqual(@as(f64, 0.80), emaUpdate(0.80, std.math.inf(f64), 0.20));
    try t.expectEqual(@as(f64, 0.80), emaUpdate(0.80, -1.0, 0.20));
    try t.expectEqual(@as(f64, 0.80), emaUpdate(0.80, 0.0, 0.20));
    try t.expectEqual(@as(f64, 1.25), emaUpdate(0.0, 1.25, 0.20));

    // ABI check against qwen4_dflash2.cu structs.
    try t.expectEqual(@as(usize, 112), @sizeOf(HoldStreamDesc));
    try t.expectEqual(@as(usize, 80), @sizeOf(CtxStreamDesc));
    try t.expectEqual(@as(usize, 8), @sizeOf(CtxRowDesc));
}

test "Qwen4 DFlash2 recalibrated default_window_costs are monotonic and match Wave 5/6 curve" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 13), default_window_costs.len);
    try t.expectApproxEqAbs(@as(f64, 7.5), default_window_costs[0].ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 9.6), default_window_costs[7].ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 19.0), default_window_costs[10].ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 26.5), default_window_costs[12].ms, 1e-9);
    for (1..default_window_costs.len) |i| {
        try t.expect(default_window_costs[i].width > default_window_costs[i - 1].width);
        try t.expect(default_window_costs[i].ms > default_window_costs[i - 1].ms);
    }
    const TestCost = struct { width: u32, ms: f64 };
    const mat = windowCosts(TestCost);
    try t.expectEqual(@as(u32, 128), mat[mat.len - 1].width);
    try t.expectApproxEqAbs(@as(f64, 26.5), mat[mat.len - 1].ms, 1e-9);
}
