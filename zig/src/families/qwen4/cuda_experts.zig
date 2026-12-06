const std = @import("std");
const moe_quant = @import("moe_quant.zig");
const arena = @import("arena.zig");

pub const Binding = struct { addr: u64, elements: u32 };
pub const mix_f32_symbol: [:0]const u8 = "q4_mix_f32";

pub fn bind(t: anytype, rows: usize, width: usize, kind: arena.Kind) !Binding {
    try moe_quant.shape(t, rows, width, kind);
    const elements = try t.allocatedElements(t.buffer.len);
    return .{ .addr = try t.buffer.at(t.offset), .elements = elements };
}

pub fn dispatchRoute(comptime C: type, f: C.Function, stream: C.Stream, scores: Binding, ids: Binding, weights: Binding, rows: usize) !void {
    if (rows == 0) return error.Qwen4RouterShape;
    var args: C.Args = .{};
    inline for (.{ scores, ids, weights }) |t| args.add(t.addr);
    // Multi-warp 256-thread router (1 thread per expert): 8 warps bitonic-reduce top-8 in registers + 1-barrier merge.
    try C.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &args);
}

pub fn dispatchMix(comptime C: type, f: C.Function, stream: C.Stream, experts: Binding, weights: Binding, shared: Binding, gate: Binding, out: Binding, rows: usize, width: usize) !void {
    if (rows == 0 or width == 0) return error.Qwen4RouterShape;
    var args: C.Args = .{};
    inline for (.{ experts, weights, shared, gate, out }) |t| args.add(t.addr);
    args.add(@as(u32, @intCast(width)));
    const aligned16 = ((experts.addr | shared.addr | out.addr) & 15) == 0;
    const grid_x: u32 = if (width > 128 and (width & 7) == 0 and aligned16)
        @intCast((width / 8 + 127) / 128)
    else
        @intCast((width + 127) / 128);
    try C.launch.launch(f, .{ .grid = .{ .x = grid_x, .y = @intCast(rows) }, .block = .{ .x = 128 } }, stream, &args);
}

/// Fused FP32-expert-outputs -> BF16 routed mix + sigmoid-gated shared residual (eliminates f32ToBf16 launch & traffic).
pub fn mixF32(comptime C: type, f: C.Function, stream: C.Stream, experts_f32_ptr: u64, weights: Binding, shared: Binding, gate: Binding, out: Binding, rows: usize, width: usize) !void {
    if (rows == 0 or width == 0 or experts_f32_ptr == 0) return error.Qwen4RouterShape;
    var args: C.Args = .{};
    args.add(experts_f32_ptr);
    inline for (.{ weights, shared, gate, out }) |t| args.add(t.addr);
    args.add(@as(u32, @intCast(width)));
    const aligned = ((experts_f32_ptr & 15) == 0) and (((shared.addr | out.addr) & 7) == 0);
    const grid_x: u32 = if (width > 256 and (width & 3) == 0 and aligned)
        @intCast((width / 4 + 255) / 256)
    else
        @intCast((width + 255) / 256);
    try C.launch.launch(f, .{ .grid = .{ .x = grid_x, .y = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &args);
}

pub fn dispatchMixF32(comptime C: type, f: C.Function, stream: C.Stream, experts_f32: Binding, weights: Binding, shared: Binding, gate: Binding, out: Binding, rows: usize, width: usize) !void {
    return mixF32(C, f, stream, experts_f32.addr, weights, shared, gate, out, rows, width);
}

pub fn Experts(comptime C: type) type {
    const T = C.tfq5;
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        tables: T.UploadedTables,
        kernels: T.Kernels,
        route: C.Function,
        mix: C.Function,
        mix_f32: ?C.Function = null,
        layers: std.ArrayList(T.OwnedMoeLayer) = .empty,
        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, g: anytype, _: usize, problem: *@import("config.zig").Problem) !Self {
            try moe_quant.geometry(g.c);
            const d = g.backend.driver;
            var tables = T.uploadTables(a, io, d, dir) catch |err| return moe_quant.fileError(problem, "pw_v5_tables.bin", err);
            errdefer tables.deinit();
            var kernels = try T.Kernels.load(d);
            errdefer kernels.unload();
            var out: Self = .{
                .a = a,
                .tables = tables,
                .kernels = kernels,
                .route = try g.activation.?.module.function("q4_route"),
                .mix = try g.activation.?.module.function("q4_mix"),
                .mix_f32 = g.activation.?.module.function(mix_f32_symbol) catch null,
            };
            errdefer out.dropLayers();
            try out.layers.ensureTotalCapacity(a, g.c.layers);
            for (0..g.c.layers) |i| {
                var buf: [48]u8 = undefined;
                const name = try moe_quant.shardName(&buf, i);
                out.layers.appendAssumeCapacity(T.uploadMoeLayerSlice(a, io, d, tables, dir, i, @intCast(g.c.experts), @intCast(g.c.hidden), @intCast(g.c.intermediate), 1, 0) catch |err| return moe_quant.fileError(problem, name, err));
            }
            return out;
        }
        fn dropLayers(s: *Self) void {
            for (s.layers.items) |*l| l.deinit();
            s.layers.deinit(s.a);
        }
        pub fn deinit(s: *Self) void {
            s.dropLayers();
            s.kernels.unload();
            s.tables.deinit();
        }
        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            const width = g.c.hidden;
            const top: u32 = @intCast(g.c.top_k);
            if (layer >= s.layers.items.len) return error.Qwen4RouterShape;
            const in = try bind(x, rows, width, .bf16);
            const scores = try bind(logits, rows, moe_quant.experts, .bf16);
            const ids = try bind(picks, rows, top, .i32);
            const w = try bind(weights, rows, top, .bf16);
            const gate = try bind(shared_gate, rows, 1, .bf16);
            const residual = try bind(shared, rows, width, .bf16);
            const scratch = try bind(acts, rows, try std.math.mul(usize, top, g.c.intermediate), .bf16);
            const experts = try bind(expert_out, rows, try std.math.mul(usize, top, width), .bf16);
            const out = try bind(y, rows, width, .bf16);
            const stream = g.backend.stream;
            try dispatchRoute(C, s.route, stream, scores, ids, w, rows);
            // The shared TFQ5 launcher chunks work to the validated BF16 activation allocation.
            try T.moe_rt.launchMoeWithScratch(&s.kernels, stream, s.layers.items[layer].layer, in.addr, width, ids.addr, top, experts.addr, top, rows, top, .swiglu_plain, 0, 0, false, false, .{ .ptr = scratch.addr, .elements = scratch.elements, .fp32 = false });
            try dispatchMix(C, s.mix, stream, experts, w, residual, gate, out, rows, width);
        }
    };
}

test "Qwen4 CUDA routed bindings validate the suballocation, row layout and type before launch" {
    const Mock = struct {
        pub const Buffer = struct {
            len: usize,
            pub fn at(_: @This(), offset: usize) !u64 {
                return 1024 + offset;
            }
        };
    };
    const Tensor = arena.Arena(Mock).Tensor;
    const good: Tensor = .{ .buffer = .{ .len = 256 }, .offset = 16, .rows = 2, .width = 8, .kind = .i32, .allocation_bytes = 64 };
    const b = try bind(good, 2, 8, .i32);
    try std.testing.expectEqual(@as(u64, 1040), b.addr);
    try std.testing.expectEqual(@as(u32, 16), b.elements);
    try std.testing.expectError(error.Qwen4RouterShape, bind(good, 3, 8, .i32));
    try std.testing.expectError(error.Qwen4RouterShape, bind(good, 2, 8, .bf16));
    var short = good;
    short.allocation_bytes -= 4;
    try std.testing.expectError(error.Qwen4RouterExtent, bind(short, 2, 8, .i32));
    var truncated = good;
    truncated.buffer.len = 79;
    try std.testing.expectError(error.Qwen4RouterExtent, bind(truncated, 2, 8, .i32));
}

test "Qwen4 CUDA experts: warp-parallel route, vectorized BF16 mix, and fused F32 mix launch geometry" {
    const MockCuda = struct {
        pub const Function = u32;
        pub const Stream = u32;
        pub const Dim3 = struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 };
        pub const Config = struct { grid: Dim3 = .{}, block: Dim3 = .{} };
        pub const Args = struct {
            vals: [8]u64 = @splat(0),
            len: usize = 0,
            pub fn add(self: *@This(), v: anytype) void {
                self.vals[self.len] = @intCast(v);
                self.len += 1;
            }
        };
        pub const Rec = struct { f: Function, cfg: Config, arg_len: usize, args: [8]u64 };
        var last: Rec = undefined;
        pub const launch = struct {
            pub fn launch(f: Function, cfg: Config, _: Stream, args: *Args) !void {
                last = .{ .f = f, .cfg = cfg, .arg_len = args.len, .args = args.vals };
            }
        };
    };

    const scores: Binding = .{ .addr = 0x1000, .elements = 256 * 8 };
    const ids: Binding = .{ .addr = 0x2000, .elements = 8 * 8 };
    const w: Binding = .{ .addr = 0x3000, .elements = 8 * 8 };
    try dispatchRoute(MockCuda, 1, 0, scores, ids, w, 8);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 256), MockCuda.last.cfg.block.x);
    try std.testing.expectEqual(@as(usize, 3), MockCuda.last.arg_len);
    try std.testing.expectError(error.Qwen4RouterShape, dispatchRoute(MockCuda, 1, 0, scores, ids, w, 0));

    const experts: Binding = .{ .addr = 0x4000, .elements = 8 * 8 * 2048 };
    const shared: Binding = .{ .addr = 0x5000, .elements = 8 * 2048 };
    const gate: Binding = .{ .addr = 0x6000, .elements = 8 };
    const out: Binding = .{ .addr = 0x7000, .elements = 8 * 2048 };
    // Aligned width=2048 uses uint4 vectorized grid (2 blocks * 128 threads * 8 elems = 2048)
    try dispatchMix(MockCuda, 2, 0, experts, w, shared, gate, out, 8, 2048);
    try std.testing.expectEqual(@as(u32, 2), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 128), MockCuda.last.cfg.block.x);
    try std.testing.expectEqual(@as(usize, 6), MockCuda.last.arg_len);

    // Odd width=129 falls back to scalar grid ((129 + 127) / 128 = 2 blocks)
    try dispatchMix(MockCuda, 2, 0, experts, w, shared, gate, out, 4, 129);
    try std.testing.expectEqual(@as(u32, 2), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 4), MockCuda.last.cfg.grid.y);

    // Fused F32 mix: aligned width=2048 uses float4/uint2 vectorized grid (2 blocks * 256 threads * 4 elems = 2048)
    try mixF32(MockCuda, 3, 0, 0x8000, w, shared, gate, out, 8, 2048);
    try std.testing.expectEqual(@as(u32, 2), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 256), MockCuda.last.cfg.block.x);
    try std.testing.expectEqual(@as(u64, 0x8000), MockCuda.last.args[0]);
    try std.testing.expectEqual(@as(u64, 2048), MockCuda.last.args[5]);

    // Unaligned F32 mix falls back to scalar grid ((2048 + 255) / 256 = 8 blocks)
    try mixF32(MockCuda, 3, 0, 0x8004, w, shared, gate, out, 1, 2048);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last.cfg.grid.x);
    try std.testing.expectError(error.Qwen4RouterShape, mixF32(MockCuda, 3, 0, 0, w, shared, gate, out, 1, 2048));
}

test {
    _ = @import("cuda_hc.zig");
    _ = @import("cuda_graph.zig");
}
