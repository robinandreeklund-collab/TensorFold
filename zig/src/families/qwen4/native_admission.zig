//! Native geometry and a conservative whole-path budget are proved before a device allocation or kernel load.
const std = @import("std");
const cfg = @import("config.zig");
const qsa = @import("cuda_attention.zig");
pub const Backend = enum { metal, cuda, vulkan };
pub const max_rows: usize = 2048;
pub fn check(c: *const cfg.Config, backend: Backend, p: *cfg.Problem) !qsa.Geometry {
    if (c.streams < 2 or c.streams > 8) return p.reject("hc_count");
    if (c.hidden == 0 or c.hidden % 256 != 0 or c.hidden > std.math.maxInt(i32) / (128 * c.streams)) return p.reject("hidden_size");
    if (c.key_dim != 128) return p.reject("linear_key_head_dim");
    if (c.value_dim != 128) return p.reject("linear_value_head_dim");
    if (c.conv != 4) return p.reject("linear_conv_kernel_dim");
    if (c.experts != 0) try @import("moe_quant.zig").geometry(c);
    const g = try qsa.Geometry.of(c, p);
    if (backend != .cuda and g.top > 512) return p.reject("indexer_budget");
    if (backend == .vulkan) {
        if (c.layers != 40 or c.hidden != 2048 or c.streams != 4 or c.lowrank != 256 or c.vocab != 248320 or c.experts != 256 or c.top_k != 8 or c.intermediate != 512)
            return p.reject("Vulkan Qwen4 Ultra layer geometry");
        if (g.heads != 16 or g.kv != 2 or g.index_heads != 4 or g.rotary != 64 or g.ratio != 4 or g.top != 512 or c.key_heads != 16 or c.value_heads != 32)
            return p.reject("Vulkan Qwen4 Ultra attention geometry");
        if (c.ple_count != 1 or !c.ple[1] or c.ple_dim != 2048 or c.ple_conv != 4 or c.ngram != 3 or c.ngram_parts != 128 or c.quant.mode != .bf16)
            return p.reject("Vulkan Qwen4 Ultra lexical and BF16 storage geometry");
    }
    if (g.top > std.math.maxInt(i32) / (2 * 1024)) return p.reject("indexer_budget");
    if (c.ple_count > 0) {
        const tail = std.math.mul(usize, c.ple_conv - 1, c.ngram) catch return p.reject("ple_conv_kernel_size");
        if (tail > std.math.maxInt(i32) / c.wide()) return p.reject("ple_conv_kernel_size");
    }
    return g;
}
pub const Options = struct {
    capacity: usize,
    window: usize = 16,
    prefill_step: usize = 0,
    streams: usize = 1,
    budget: u64,
    config_digest: ?[32]u8 = null,
    kv_int8: bool = false,
    pub fn effectivePrefillStep(o: Options) usize {
        return if (o.prefill_step == 0) o.window else o.prefill_step;
    }
};
pub fn maxBatchRows(o: Options) !usize {
    const verify_rows = try std.math.mul(usize, o.window, o.streams);
    return @min(max_rows, @max(o.effectivePrefillStep(), verify_rows));
}
pub fn workFrames(o: Options, rows: usize) usize {
    const min_work = @max(o.window, o.streams);
    var want = @min(rows, min_work);
    if (std.c.getenv("TF_QWEN4_WORK_FRAMES")) |ev| {
        const sv = std.mem.span(ev);
        if (std.mem.eql(u8, sv, "full")) {
            want = rows;
        } else if (std.fmt.parseInt(usize, sv, 10)) |parsed| {
            want = std.math.clamp(parsed, @min(rows, min_work), rows);
        } else |_| {}
    }
    return want;
}
pub const Plan = struct {
    rows: usize,
    work_frames: usize,
    pool_bytes: usize,
    layer_scratch: usize,
    scratch: usize,
    state: usize,
    last_logits: usize,
    auxiliary: usize,
    weights: u64,
    device: u64,
    pub fn make(c: *const cfg.Config, backend: Backend, weights: u64, o: Options, p: *cfg.Problem) !Plan {
        const g = try check(c, backend, p);
        if (o.capacity == 0 or o.capacity > c.context or o.capacity > std.math.maxInt(i32)) return p.reject("--context");
        if (o.window == 0 or o.window > 16) return p.reject("--window");
        if (o.prefill_step > max_rows) return p.reject("--prefill-step");
        if (o.streams == 0 or o.streams > 128) return p.reject("--parallel");
        const rows = try maxBatchRows(o);
        const verify_rows = @min(max_rows, try std.math.mul(usize, o.window, o.streams));
        const logits_rows = if (backend == .cuda) @max(@as(usize, 1), verify_rows) else rows;
        const layer_rows = if (backend == .cuda) @max(@as(usize, 1), verify_rows) else rows;
        // Temporary tensors are bounded for one layer; finishLayer reuses them only after its residual write.
        // On CUDA, GDN and QSA never run in the same layer, so charge max(GDN, QSA) instead of summing both x8.
        var columns = try std.math.mul(usize, c.wide(), 12);
        if (backend == .cuda) {
            const mixer_w = @max(try std.math.add(usize, c.convWidth(), c.valueWidth()), g.projectionWidth());
            columns = try std.math.add(usize, columns, try std.math.mul(usize, c.intermediate, 4));
            columns = try std.math.add(usize, columns, try std.math.mul(usize, c.lowrank, 5));
            columns = try std.math.add(usize, columns, try std.math.mul(usize, c.ple_dim, 4));
            columns = try std.math.add(usize, columns, try std.math.mul(usize, mixer_w, 3));
        } else {
            for ([_]usize{ c.intermediate, c.lowrank, c.ple_dim, c.valueWidth(), c.convWidth(), g.projectionWidth() }) |n| columns = try std.math.add(usize, columns, try std.math.mul(usize, n, 8));
        }
        var scratch = try std.math.mul(usize, try std.math.mul(usize, rows, columns), 2);
        scratch = try std.math.add(usize, scratch, try std.math.mul(usize, try std.math.mul(usize, logits_rows, c.vocab), 2));
        if (c.experts > 0) {
            const slots = try std.math.mul(usize, rows, c.top_k);
            const expert_width = try std.math.add(usize, c.hidden, c.intermediate);
            // Each slot has an i32 ID, BF16 weight, BF16 SwiGLU intermediate and BF16 expert output.
            const slot_bytes = try std.math.add(usize, 6, try std.math.mul(usize, expert_width, 2));
            // Dense FFN storage covers the shared expert. Add router logits, shared gate and mixed output y.
            const route_columns = try std.math.add(usize, c.experts + 1, c.hidden);
            const route_bytes = try std.math.mul(usize, rows, try std.math.mul(usize, route_columns, 2));
            scratch = try std.math.add(usize, scratch, try std.math.mul(usize, slots, slot_bytes));
            scratch = try std.math.add(usize, scratch, try std.math.add(usize, route_bytes, 7 * 15));
        }
        if (c.ple_count > 0) {
            const tail = try std.math.mul(usize, c.ple_conv - 1, c.ngram);
            const count = try std.math.mul(usize, try std.math.mul(usize, @min(o.streams, rows), tail), c.wide());
            scratch = try std.math.add(usize, scratch, try std.math.mul(usize, count, 2));
        }
        const qsa_cap: usize = if (backend == .cuda) max_rows else if (@hasDecl(qsa, "max_rows")) qsa.max_rows else 128;
        const qsa_rows = @min(@min(rows, o.capacity), qsa_cap);
        const call: qsa.Call = .{ .rows = qsa_rows, .start = 0, .capacity = o.capacity, .eps = c.eps };
        if (backend != .cuda) {
            const z = try @import("metal_attention.zig").sizes(g, call);
            for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| scratch = try std.math.add(usize, scratch, try std.math.add(usize, z.bytes[i], 15));
        } else {
            const z = try qsa.sizes(g, call);
            for ([_]usize{ 1, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 }) |i| scratch = try std.math.add(usize, scratch, try std.math.add(usize, z.bytes[i], 15));
        }
        const layout = try @import("state_layout.zig").Layout.ofFormat(c, o.capacity, if (o.kv_int8) .int8 else .bf16);
        const wf = workFrames(o, rows);
        const pool_bytes = try layout.poolBytes(try std.math.add(usize, o.streams, wf));
        const layer_scratch = try layout.layerScratchBytes(layer_rows);
        const state = layout.kv_bytes;
        const logits = try std.math.mul(usize, c.vocab, 2);
        const slots = try std.math.mul(u64, o.streams, try std.math.add(usize, state, logits));
        const indexed = for (c.kinds[0..c.layers]) |kind| {
            if (kind == .indexed_attention) break true;
        } else false;
        const auxiliary: usize = if (indexed) try std.math.mul(usize, 3 + c.rotary / 2, 4) else 0;
        const shared_state = try std.math.add(u64, pool_bytes, layer_scratch);
        const total = try std.math.add(u64, auxiliary, try std.math.add(u64, weights, try std.math.add(u64, scratch, try std.math.add(u64, shared_state, slots))));
        if (total > o.budget) return error.Qwen4PathDoesNotFit;
        return .{
            .rows = rows,
            .work_frames = wf,
            .pool_bytes = pool_bytes,
            .layer_scratch = layer_scratch,
            .scratch = scratch,
            .state = state,
            .last_logits = logits,
            .auxiliary = auxiliary,
            .weights = weights,
            .device = total,
        };
    }
};

test "Qwen4 native admission: named geometry refusals and the complete device path precede allocation" {
    const t = std.testing;
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    try t.expectError(error.UnsupportedQwen4, check(&c, .cuda, &p));
    try t.expectEqualStrings("hidden_size", p.name());
    c.hidden = 256;
    c.key_dim = 128;
    c.value_dim = 128;
    c.head_dim = 256;
    c.index_dim = 128;
    c.rotary = 64;
    _ = try check(&c, .cuda, &p);
    _ = try check(&c, .metal, &p);
    const options: Options = .{ .capacity = 32, .streams = 3, .budget = std.math.maxInt(u64) };
    const plan = try Plan.make(&c, .metal, 12345, options, &p);
    try t.expectEqual(@as(usize, 48), plan.rows);
    try t.expect(plan.device > plan.weights + plan.scratch + plan.state);
    var short = options;
    short.budget = plan.device - 1;
    try t.expectError(error.Qwen4PathDoesNotFit, Plan.make(&c, .metal, 12345, short, &p));
    short.budget = plan.device;
    try t.expectEqual(plan, try Plan.make(&c, .metal, 12345, short, &p));
    for ([_]Backend{ .metal, .cuda }) |backend| {
        const dense = try Plan.make(&c, backend, 0, options, &p);
        c.experts = 256;
        c.top_k = 8;
        const routed = try Plan.make(&c, backend, 0, options, &p);
        const Mock = struct {
            pub const Buffer = void;
        };
        var mock: Mock = .{};
        const charged = routed.scratch - dense.scratch;
        var arena: @import("arena.zig").Arena(Mock) = .{ .backend = &mock, .buffer = {}, .capacity = charged };
        _ = try arena.take(routed.rows, c.experts, .bf16); // logits
        _ = try arena.take(routed.rows, 1, .bf16); // shared gate
        _ = try arena.take(routed.rows, c.hidden, .bf16); // mixed output y
        _ = try arena.take(routed.rows, c.top_k, .i32); // picks
        _ = try arena.take(routed.rows, c.top_k, .bf16); // weights
        _ = try arena.take(routed.rows, c.top_k * c.hidden, .bf16); // expert output
        _ = try arena.take(routed.rows, c.top_k * c.intermediate, .bf16); // expert activations
        try t.expect(charged - arena.used <= 7 * 15);
        try t.expectEqual(dense.auxiliary, routed.auxiliary);
        c.top_k = 9;
        try t.expectError(error.Qwen4RouterGeometry, Plan.make(&c, backend, 0, options, &p));
        c.experts = 0;
        c.top_k = 0;
    }
    short.window = 17;
    try t.expectError(error.UnsupportedQwen4, Plan.make(&c, .metal, 0, short, &p));
    try t.expectEqualStrings("--window", p.name());
    // Decoupled prefill_step lifts plan.rows above window while keeping minimal pooled state frames.
    const decoupled: Options = .{ .capacity = 32, .window = 8, .prefill_step = 128, .streams = 16, .budget = std.math.maxInt(u64) };
    const dp = try Plan.make(&c, .cuda, 0, decoupled, &p);
    try t.expectEqual(@as(usize, 128), dp.rows);
    try t.expectEqual(@as(usize, 16), dp.work_frames);
    c.lowrank = 1 << 20;
    const large = try Plan.make(&c, .metal, 0, options, &p);
    try t.expect(large.scratch > large.rows * c.lowrank * 8);
}
