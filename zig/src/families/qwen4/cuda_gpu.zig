//! CUDA implements the same dense graph and raw weight products on the engine's own driver and inference stream.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
pub fn Gpu(comptime C: type) type {
    const B = @import("cuda_storage.zig").Backend(C);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Routed = if (@hasDecl(C, "tfq5")) @import("cuda_experts.zig").Experts(C) else void;
    const Tfp6 = if (@hasDecl(C, "tfq6")) @import("cuda_tfq6_experts.zig").Experts(C) else void;
    const Fitq = if (@hasDecl(C, "fitq")) @import("cuda_fitq.zig").Engine(C) else void;
    const has_cublaslt = @hasDecl(C, "cublaslt");
    const LtKey = struct { m: u32, n: u32, k: u32, ldo: u32 };
    const Bf16Part = extern struct { w: u64 = 0, out: u64 = 0, n: i32 = 0, col_off: i32 = 0, ldo: i32 = 0, _pad: i32 = 0 };
    const Bf16Multi = extern struct { p: [4]Bf16Part = @splat(.{}), count: i32 = 0, total_n: i32 = 0 };
    const PendingProj = struct { w: Model.Matrix, y: Tensor };
    const PendingHcUp = struct { w: Model.Matrix, low: Tensor, dst: Tensor };
    const PendingHcMix = struct { w: Model.Matrix, low: Tensor, normed: Tensor, mix_out: Tensor };
    const PendingHcInj = struct { src: Tensor, dst: Tensor };
    const PendingFqDown = struct { w: Model.Matrix, x: Tensor, y: Tensor, low: ?Tensor = null };
    const PendingMoeMix = struct { y_f32_ptr: u64, shared_gate: Tensor, shared_out: Tensor, weights: Tensor, expert_out: Tensor, out: Tensor };
    comptime {
        std.debug.assert(@sizeOf(Bf16Part) == 32 and @sizeOf(Bf16Multi) == 136);
    }
    const Projection = core.weight_only_cuda_adapter(core.weight_only, C);
    const Activation = core.hc_activation_cuda_adapter(core.hc_activation, C);
    const Pointwise = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C);
    const Hc = @import("cuda_hc.zig").Kernels(C);
    const Gdn = @import("cuda_gdn.zig").Kernels(C);
    const Attention = @import("cuda_attention.zig").Kernels(C);
    const Ple = @import("cuda_ple.zig").Kernels(C);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const Cuda = C;
        pub const has_cuda_graph = @hasDecl(C, "keyed_graph");
        pub const kind: @import("native_admission.zig").Backend = .cuda;
        pub const Images = struct { projection: []const u8, hc_scalar: []const u8, hc: []const u8, gdn: []const u8, attention: []const u8, batch: []const u8, ple: []const u8, kv8: []const u8 = &.{}, dflash2: []const u8 = &.{} };
        experts: ?Routed = null,
        tfp6: ?Tfp6 = null,
        fitq: ?Fitq = null,
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        projection: ?Projection.Kernels = null,
        bf16_vec_fn: ?C.Function = null,
        bf16_gemv_cta128_fn: ?C.Function = null,
        bf16_gemv_r4_fn: ?C.Function = null,
        bf16_gemv_m1_cta256_fn: ?C.Function = null,
        bf16_gemv_m1_cta64_fn: ?C.Function = null,
        bf16_gemv_m1_w1_fn: ?C.Function = null,
        bf16_gemv_m4_cta128_fn: ?C.Function = null,
        bf16_small_n_fn: ?C.Function = null,
        bf16_small_n_col_fn: ?C.Function = null,
        stage_copy_fn: ?C.Function = null, // qwen4_stage_copy (decode inputs from mapped host memory)
        bf16_small_n_sk_fn: ?C.Function = null,
        bf16_tc_16x16_fn: ?C.Function = null,
        bf16_tc_16x32_fn: ?C.Function = null,
        bf16_tc_32x64_fn: ?C.Function = null,
        bf16_tc_64x64_fn: ?C.Function = null,
        bf16_tc_64x128_fn: ?C.Function = null,
        bf16_tc64_16x8_fn: ?C.Function = null,
        bf16_tc64_16x8_wk4_fn: ?C.Function = null,
        bf16_tc64_w16x8_wk4_fn: ?C.Function = null,
        bf16_tc64_w16x16_wk4_fn: ?C.Function = null,
        bf16_regtc_w16x8_wk8_fn: ?C.Function = null,
        bf16_tc64_32x32_fn: ?C.Function = null,
        bf16_tc64_32x64_sep_fn: ?C.Function = null,
        bf16_tc64_64x64_sep_fn: ?C.Function = null,
        bf16_sk_reduce_fn: ?C.Function = null,
        bf16_tc64_16x32_fn: ?C.Function = null,
        bf16_tc64_32x64_fn: ?C.Function = null,
        bf16_tc64_64x64_fn: ?C.Function = null,
        bf16_tc64_64x128_fn: ?C.Function = null,
        hc_up_mix_16x8d_fn: ?C.Function = null,
        hc_up_mix_32x16d_fn: ?C.Function = null,
        hc_up_mix_64x32d_fn: ?C.Function = null,
        bf16_fast_ready: bool = false,
        bf16_sm_count: u32 = 80,
        bf16_part: ?C.DeviceBuffer = null,
        bf16_counters: ?C.DeviceBuffer = null,
        pending_proj_x: ?Tensor = null,
        pending_projs: [4]PendingProj = undefined,
        pending_proj_n: usize = 0,
        pending_hc_up: ?PendingHcUp = null,
        pending_hc_mix: ?PendingHcMix = null,
        pending_hc_inj: ?PendingHcInj = null,
        pending_fq_down: ?PendingFqDown = null, // FITQ hc.down (and its activation) awaiting hc.up: one fused launch
        pending_moe_mix: ?PendingMoeMix = null,
        lt_tried: bool = false,
        lt_lib: if (has_cublaslt) ?*C.cublaslt.Library else void = if (has_cublaslt) null else {},
        lt_handle: if (has_cublaslt) C.cublaslt.Handle else void = if (has_cublaslt) null else {},
        lt_plans: if (has_cublaslt) std.AutoHashMapUnmanaged(LtKey, C.cublaslt.Gemm) else void = if (has_cublaslt) .empty else {},
        pack_cols_fn: ?C.Function = null,
        broadcast_fn: ?C.Function = null,
        graph_prepared: bool = false,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        rope: ?C.DeviceBuffer = null,
        /// The engine's image-position blocks, one per stream slot (`media_stride` i32s each); 0 before the engine sets it.
        media_base: u64 = 0,
        media_stride: usize = 0,
        tap_mod: ?C.Module = null,
        tap_copy_fn: ?C.Function = null,
        tap_hc_fn: ?C.Function = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, images: Images, rounding: core.hc_pointwise.Rounding) !Self {
            try b.enter();
            if (b.stream.d != b.driver) return error.Qwen4DeviceContext;
            _ = try @import("native_admission.zig").check(c, .cuda, p);
            var out: Self = .{ .a = a, .backend = b, .c = c, .rounding = rounding };
            errdefer out.drop();
            out.projection = try Projection.Kernels.load(b.driver, images.projection, false);
            out.bf16_vec_fn = try out.projection.?.module.function("qwen4_bf16_proj_vec");
            out.bf16_gemv_cta128_fn = out.projection.?.module.function("qwen4_bf16_gemv_m1_cta128") catch null;
            out.bf16_gemv_r4_fn = out.projection.?.module.function("qwen4_bf16_gemv_m1_r4") catch null;
            out.bf16_gemv_m1_cta256_fn = out.projection.?.module.function("qwen4_bf16_gemv_m1_cta256_u4") catch null;
            out.bf16_gemv_m1_cta64_fn = out.projection.?.module.function("qwen4_bf16_gemv_m1_cta64_u4") catch null;
            out.bf16_gemv_m1_w1_fn = out.projection.?.module.function("qwen4_bf16_gemv_m1_w1_u4") catch null;
            out.bf16_gemv_m4_cta128_fn = out.projection.?.module.function("qwen4_bf16_gemv_m4_cta128") catch null;
            out.bf16_small_n_fn = out.projection.?.module.function("qwen4_bf16_proj_small_n") catch null;
            out.bf16_small_n_col_fn = out.projection.?.module.function("qwen4_bf16_proj_small_n_col") catch null;
            out.stage_copy_fn = out.projection.?.module.function("qwen4_stage_copy") catch null;
            out.bf16_small_n_sk_fn = out.projection.?.module.function("qwen4_bf16_proj_small_n_sk") catch null;
            out.bf16_tc_16x16_fn = out.projection.?.module.function("qwen4_bf16_tc32_16x16") catch null;
            out.bf16_tc_16x32_fn = out.projection.?.module.function("qwen4_bf16_tc32_16x32") catch null;
            out.bf16_tc_32x64_fn = out.projection.?.module.function("qwen4_bf16_tc32_32x64") catch null;
            out.bf16_tc_64x64_fn = out.projection.?.module.function("qwen4_bf16_tc32_64x64") catch null;
            out.bf16_tc_64x128_fn = out.projection.?.module.function("qwen4_bf16_tc32_64x128") catch null;
            out.bf16_tc64_16x8_fn = out.projection.?.module.function("qwen4_bf16_tc64_16x8_w1") catch null;
            out.bf16_tc64_16x8_wk4_fn = out.projection.?.module.function("qwen4_bf16_tc64_16x8_wk4") catch null;
            out.bf16_tc64_w16x8_wk4_fn = out.projection.?.module.function("qwen4_bf16_tc64_w16x8_wk4") catch null;
            out.bf16_tc64_w16x16_wk4_fn = out.projection.?.module.function("qwen4_bf16_tc64_w16x16_wk4") catch null;
            out.bf16_regtc_w16x8_wk8_fn = out.projection.?.module.function("qwen4_bf16_regtc_w16x8_wk8") catch null;
            out.bf16_tc64_32x32_fn = out.projection.?.module.function("qwen4_bf16_tc64_32x32") catch null;
            out.bf16_tc64_32x64_sep_fn = out.projection.?.module.function("qwen4_bf16_tc64_32x64_sep") catch null;
            out.bf16_tc64_64x64_sep_fn = out.projection.?.module.function("qwen4_bf16_tc64_64x64_sep") catch null;
            out.bf16_sk_reduce_fn = out.projection.?.module.function("qwen4_bf16_sk_reduce") catch null;
            out.bf16_tc64_16x32_fn = out.projection.?.module.function("qwen4_bf16_tc64_16x32") catch null;
            out.bf16_tc64_32x64_fn = out.projection.?.module.function("qwen4_bf16_tc64_32x64") catch null;
            out.bf16_tc64_64x64_fn = out.projection.?.module.function("qwen4_bf16_tc64_64x64") catch null;
            out.bf16_tc64_64x128_fn = out.projection.?.module.function("qwen4_bf16_tc64_64x128") catch null;
            out.hc_up_mix_16x8d_fn = out.projection.?.module.function("qwen4_hc_up_mix_16x8d") catch null;
            out.hc_up_mix_32x16d_fn = out.projection.?.module.function("qwen4_hc_up_mix_32x16d") catch null;
            out.hc_up_mix_64x32d_fn = out.projection.?.module.function("qwen4_hc_up_mix_64x32d") catch null;
            out.pack_cols_fn = try out.projection.?.module.function("qwen4_pack_cols");
            out.broadcast_fn = try out.projection.?.module.function("qwen4_broadcast_streams");
            out.activation = try Activation.Kernels.load(b.driver, images.hc_scalar, false);
            out.pointwise = try Pointwise.Kernels.load(b.driver, images.hc_scalar, false);
            out.hc = try Hc.load(b.driver, images.hc, .{ .hidden = c.hidden, .streams = c.streams });
            try out.hc.?.bindDense(try out.activation.?.module.function("qwen4_dense_act"));
            out.hc.?.bindFast(&out.activation.?.module) catch {};
            var linear = false;
            var sparse = false;
            for (c.kinds[0..c.layers]) |layer_kind| {
                linear = linear or layer_kind == .linear_attention;
                sparse = sparse or layer_kind == .indexed_attention;
            }
            if (linear) out.gdn = try Gdn.load(b.driver, images.gdn);
            if (sparse) {
                out.attention = try Attention.loadWithKv8(b.driver, images.attention, images.batch, images.kv8);
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                // CUDA reads INV[i] directly; the three-word Metal prefix is not part of this buffer.
                out.rope = try b.upload(std.mem.sliceAsBytes(table[if (c.rotary == 0) 2 else 3..]));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(b.driver, images.ple, c);
            if (images.dflash2.len > 0) {
                var tm = try C.Module.load(b.driver, images.dflash2);
                errdefer tm.unload();
                out.tap_copy_fn = try tm.function("q4_df2_tap_copy");
                out.tap_hc_fn = try tm.function("q4_df2_tap_hc_reduce");
                out.tap_mod = tm;
            }
            return out;
        }
        pub fn loadExperts(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, p: *cfg.Problem) !void {
            if (Routed == void) return error.Qwen4RoutedLayer;
            g.experts = try Routed.load(a, io, dir, g, rows, p);
        }
        pub fn usesTfp6(_: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            return Tfp6 != void and @import("cuda_tfq6_pack.zig").marked(io, dir);
        }
        pub fn tfp6Bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            return Tfp6.bytes(a, io, dir, c, rows, p);
        }
        pub fn loadTfp6(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, budget: usize, p: *cfg.Problem) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            g.tfp6 = try Tfp6.load(a, io, dir, g, rows, budget, p);
        }
        pub fn usesFitq(_: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            return Fitq != void and @import("fitq_pack.zig").marked(io, dir);
        }
        pub fn fitqBytes(a: std.mem.Allocator, c: *const cfg.Config, r: *const @import("reader.zig").Reader, rows: usize, p: *cfg.Problem) !usize {
            if (Fitq == void) return error.Qwen4RoutedLayer;
            return Fitq.bytes(a, c, r, rows, p);
        }
        pub fn loadFitq(g: *Self, a: std.mem.Allocator, r: *const @import("reader.zig").Reader, dense_names: []const []const u8, rows: usize, p: *cfg.Problem) !void {
            if (Fitq == void) return error.Qwen4RoutedLayer;
            g.fitq = try Fitq.load(a, g, r, dense_names, rows, p);
            try g.initBf16Fast();
        }
        pub fn sharedExpertForward(g: *Self, layer: usize, x: Tensor, acts: Tensor, out: Tensor) !void {
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            try g.flushPendingMoeMix();
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            const packed_experts = if (g.tfp6) |*v| v else return error.Qwen4RoutedLayer;
            try packed_experts.shared(g, layer, x, acts, out);
        }
        pub fn expertsForward(g: *Self, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            try g.flushPendingMoeMix();
            if (Fitq != void) if (g.fitq) |*v| {
                const can_defer = g.trace == null and g.hc != null and g.hc.?.hasMoeMixWriteback() and
                    g.c.streams == 4 and (g.c.hidden & 7) == 0 and g.c.hidden <= 2048 and
                    x.rows > 0 and x.rows <= @import("cuda_hc.zig").max_fast_rows and
                    v.y_f32 != null and (v.y_f32.?.ptr & 15) == 0;
                if (can_defer) {
                    const y_f32_ptr = try v.expertsForwardComputeOnly(g.backend.stream, layer, x, logits, picks, weights);
                    g.pending_moe_mix = .{
                        .y_f32_ptr = y_f32_ptr,
                        .shared_gate = shared_gate,
                        .shared_out = shared,
                        .weights = weights,
                        .expert_out = expert_out,
                        .out = y,
                    };
                    return;
                }
                return v.expertsForward(g.backend.stream, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            };
            if (Tfp6 != void) if (g.tfp6) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Routed == void) return error.Qwen4RoutedLayer;
            try g.experts.?.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }
        fn drop(g: *Self) void {
            if (Routed != void) if (g.experts) |*e| e.deinit();
            if (Fitq != void) if (g.fitq) |*e| e.deinit();
            if (Tfp6 != void) if (g.tfp6) |*e| e.deinit();
            if (comptime has_cublaslt) {
                var it = g.lt_plans.valueIterator();
                while (it.next()) |gm| gm.deinit();
                g.lt_plans.deinit(g.a);
                if (g.lt_lib) |lib| {
                    if (g.lt_handle != null) _ = lib.api.cublasLtDestroy(g.lt_handle);
                    lib.close();
                    g.a.destroy(lib);
                }
            }
            if (g.bf16_counters) |*b| b.free();
            if (g.bf16_part) |*b| b.free();
            if (g.lexical) |*k| k.unloadDrained();
            if (g.gdn) |*k| k.unloadDrained();
            inline for (.{ "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.module.unload();
            if (g.attention) |*k| {
                if (@hasField(@TypeOf(k.*), "split_ws")) if (k.split_ws) |*ws| ws.free();
                if (k.kv8) |*k8| k8.unload();
                k.batch.unload();
                k.attention.unload();
            }
            if (g.tap_mod) |*tm| tm.unload();
            if (g.rope) |b| g.backend.release(b);
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            g.flushAllPending() catch {};
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn begin(g: *Self) !void {
            try g.backend.enter();
            try g.flushAllPending();
        }
        pub fn submit(g: *Self) !void {
            try g.flushAllPending();
        }
        pub fn discard(g: *Self) void {
            g.pending_proj_n = 0;
            g.pending_proj_x = null;
            g.pending_hc_up = null;
            g.pending_hc_mix = null;
            g.pending_hc_inj = null;
            g.pending_moe_mix = null;
        }
        fn view(comptime V: type, t: *const Tensor) !V {
            return .{ .buffer = &t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: *const C.DeviceBuffer) V {
            return .{ .buffer = b, .len = b.len };
        }
        pub fn recordTap(g: *Self, src: Tensor, dst: Tensor, taps_n: usize, tap_idx: usize, hc_reduce: ?u32) !void {
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            try g.flushPendingMoeMix();
            const rows: u32 = @intCast(src.rows);
            const hidden: u32 = @intCast(g.c.hidden);
            const src_ptr = try src.buffer.at(src.offset);
            const dst_ptr = try dst.buffer.at(dst.offset);
            var a: C.Args = .{};
            a.add(src_ptr);
            a.add(dst_ptr);
            a.add(rows);
            a.add(hidden);
            if (hc_reduce) |mode| {
                const f = g.tap_hc_fn orelse return error.Qwen4TapKernelMissing;
                a.add(@as(u32, @intCast(g.c.streams)));
                a.add(@as(u32, @intCast(taps_n)));
                a.add(@as(u32, @intCast(tap_idx)));
                a.add(mode);
                try C.launch.launch(f, .{ .grid = .{ .x = (hidden + 255) / 256, .y = rows }, .block = .{ .x = 256 } }, g.backend.stream, &a);
            } else {
                const f = g.tap_copy_fn orelse return error.Qwen4TapKernelMissing;
                a.add(@as(u32, @intCast(taps_n)));
                a.add(@as(u32, @intCast(tap_idx)));
                try C.launch.launch(f, .{ .grid = .{ .x = (hidden + 255) / 256, .y = rows }, .block = .{ .x = 256 } }, g.backend.stream, &a);
            }
        }
        const bf16_part_bytes: usize = 16 << 20; // 16 MiB shared split-K partials + cuBLASLt workspace
        const bf16_max_counters: usize = 16384; // 64 KiB self-resetting split-K tile counters

        fn initBf16Fast(g: *Self) !void {
            if (g.bf16_fast_ready) return;
            try g.backend.enter();
            var dev: C.abi.Device = 0;
            var sms: c_int = 0;
            if (g.backend.driver.api.cuCtxGetDevice(&dev) == 0 and
                g.backend.driver.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev) == 0 and sms > 0)
            {
                g.bf16_sm_count = @intCast(sms);
            }
            if (g.bf16_tc_64x128_fn) |f| f.allowDynamicShared(53248) catch {};
            if (g.bf16_tc64_64x64_fn) |f| f.allowDynamicShared(53248) catch {};
            if (g.bf16_tc64_64x128_fn) |f| f.allowDynamicShared(77824) catch {};
            if (g.bf16_tc64_w16x16_wk4_fn) |f| f.allowDynamicShared(53248) catch {};
            if (g.hc_up_mix_64x32d_fn) |f| f.allowDynamicShared(53248) catch {};
            // Maximize Ampere SMEM carveout (164 KiB on sm_80, 100 KiB on sm_86) so 24-48 KiB cp.async CTAs run at max occupancy!
            if (comptime @hasDecl(C.Function, "setAttribute")) {
                const carve_fns = [_]?C.Function{
                    g.bf16_tc64_16x8_wk4_fn,
                    g.bf16_tc64_w16x8_wk4_fn,
                    g.bf16_tc64_w16x16_wk4_fn,
                    g.bf16_tc64_32x32_fn,
                    g.bf16_tc64_32x64_sep_fn,
                    g.bf16_tc64_64x64_sep_fn,
                    g.bf16_tc64_16x32_fn,
                    g.bf16_tc_32x64_fn,
                    g.bf16_tc64_64x64_fn,
                    g.bf16_tc64_64x128_fn,
                    g.hc_up_mix_16x8d_fn,
                    g.hc_up_mix_32x16d_fn,
                    g.hc_up_mix_64x32d_fn,
                };
                for (carve_fns) |mf| {
                    if (mf) |f| f.setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                }
            }
            if (g.bf16_part == null) {
                g.bf16_part = try C.DeviceBuffer.alloc(g.backend.driver, bf16_part_bytes);
            }
            if (g.bf16_counters == null) {
                var cnt = try C.DeviceBuffer.alloc(g.backend.driver, bf16_max_counters * @sizeOf(i32));
                errdefer cnt.free();
                try cnt.fill32(0, null);
                g.bf16_counters = cnt;
            }
            g.bf16_fast_ready = true;
        }
        fn initCublasLt(g: *Self) void {
            if (comptime !has_cublaslt) return;
            if (g.lt_tried) return;
            g.lt_tried = true;
            const lib = g.a.create(C.cublaslt.Library) catch return;
            const opened = C.cublaslt.Library.open() catch blk: {
                const fallbacks = [_][]const u8{
                    "/usr/local/cuda/lib64/libcublasLt.so.13",
                    "/usr/local/cuda/lib64/libcublasLt.so",
                    "libcublasLt.so.12",
                    "/usr/local/cuda/lib64/libcublasLt.so.12",
                    "/usr/lib/x86_64-linux-gnu/libcublasLt.so.13",
                    "/usr/lib/x86_64-linux-gnu/libcublasLt.so.12",
                };
                for (fallbacks) |path| {
                    if (C.cublaslt.Library.openPath(path)) |l| break :blk l else |_| {}
                }
                g.a.destroy(lib);
                return;
            };
            lib.* = opened;
            const h = C.cublaslt.createHandle(lib) catch {
                lib.close();
                g.a.destroy(lib);
                return;
            };
            g.lt_lib = lib;
            g.lt_handle = h;
        }
        fn hasCublasLt(g: *Self) bool {
            if (comptime !has_cublaslt) return false;
            if (!g.lt_tried) g.initCublasLt();
            return g.lt_lib != null;
        }
        fn isStreamCapturing(g: *const Self) bool {
            if (comptime @hasDecl(C, "abi") and @hasDecl(C.abi, "CaptureStatus")) {
                var status: C.abi.CaptureStatus = .none;
                if (g.backend.driver.api.cuStreamIsCapturing(g.backend.stream.handle, &status) == 0) {
                    return status != .none;
                }
            }
            return false;
        }
        /// Build a cuBLASLt BF16 GEMM plan strictly restricted to FP32 reduction (NONE or COMPUTE_TYPE),
        /// banning INPLACE/OUTPUT_TYPE BF16 split-K rounding which can introduce 2+ ULP errors!
        fn initCublasLtGemmExact(lib: *const C.cublaslt.Library, handle: C.cublaslt.Handle, rows: usize, n: usize, k: usize, ldo: usize, workspace_limit: usize) !C.cublaslt.Gemm {
            if (comptime !has_cublaslt) return error.NoAlgorithm;
            const api = lib.api;
            var gm: C.cublaslt.Gemm = undefined;
            gm.lt = lib;
            gm.handle = handle;
            try lib.check(api.cublasLtMatmulDescCreate(&gm.desc, C.cublaslt.compute_32f, .f32), "cublasLtMatmulDescCreate");
            errdefer _ = api.cublasLtMatmulDescDestroy(gm.desc);
            const ta: c_int = @backingInt(C.cublaslt.Op.t);
            const tb: c_int = @backingInt(C.cublaslt.Op.n);
            try lib.check(api.cublasLtMatmulDescSetAttribute(gm.desc, C.cublaslt.desc_transa, &ta, @sizeOf(c_int)), "set transa");
            try lib.check(api.cublasLtMatmulDescSetAttribute(gm.desc, C.cublaslt.desc_transb, &tb, @sizeOf(c_int)), "set transb");
            try lib.check(api.cublasLtMatrixLayoutCreate(&gm.a, .bf16, k, n, @intCast(k)), "layout A");
            errdefer _ = api.cublasLtMatrixLayoutDestroy(gm.a);
            try lib.check(api.cublasLtMatrixLayoutCreate(&gm.b, .bf16, k, rows, @intCast(k)), "layout B");
            errdefer _ = api.cublasLtMatrixLayoutDestroy(gm.b);
            try lib.check(api.cublasLtMatrixLayoutCreate(&gm.c, .bf16, n, rows, @intCast(ldo)), "layout C");
            errdefer _ = api.cublasLtMatrixLayoutDestroy(gm.c);
            var pref: C.cublaslt.Preference = null;
            try lib.check(api.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
            defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
            const limit: u64 = workspace_limit;
            try lib.check(api.cublasLtMatmulPreferenceSetAttribute(pref, C.cublaslt.pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
            // CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK = 3; CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE = 2 (NONE=0 always allowed).
            const pref_red_mask_attr: c_int = 3;
            const red_mask: u32 = 2;
            try lib.check(api.cublasLtMatmulPreferenceSetAttribute(pref, pref_red_mask_attr, &red_mask, @sizeOf(u32)), "set red mask");
            var found: [4]C.cublaslt.Heuristic = undefined;
            var count: c_int = 0;
            try lib.check(api.cublasLtMatmulAlgoGetHeuristic(handle, gm.desc, gm.a, gm.b, gm.c, gm.c, pref, 4, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
            const nfound: usize = if (count > 0) @intCast(count) else 0;
            for (found[0..nfound]) |cand| {
                if (cand.state != 0 or cand.workspace_size > workspace_limit) continue;
                var red: c_int = 0;
                var sz: usize = 0;
                if (api.cublasLtMatmulAlgoConfigGetAttribute(&cand.algo, C.cublaslt.algo_config_reduction, &red, @sizeOf(c_int), &sz) == 0) {
                    if (red != 0 and red != 2) continue;
                }
                gm.algo = cand.algo;
                gm.workspace_need = cand.workspace_size;
                return gm;
            }
            return error.NoAlgorithm;
        }
        fn ensureCublasLtPlan(g: *Self, rows: usize, n: usize, k: usize, ldo: usize) bool {
            if (comptime !has_cublaslt) return false;
            if (rows < 17 or n < 64 or k < 256 or ldo < n) return false;
            const lib = g.lt_lib orelse return false;
            const part = g.bf16_part orelse return false;
            const key: LtKey = .{ .m = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldo = @intCast(ldo) };
            if (g.lt_plans.contains(key)) return true;
            if (g.isStreamCapturing()) return false;
            const gm = initCublasLtGemmExact(lib, g.lt_handle, rows, n, k, ldo, part.len) catch return false;
            g.lt_plans.put(g.a, key, gm) catch {
                var tmp = gm;
                tmp.deinit();
                return false;
            };
            return true;
        }
        fn canCublasLtSafe(g: *Self, rows: usize, n: usize, k: usize, ldo: usize) bool {
            if (comptime !has_cublaslt) return false;
            if (rows < 17 or n < 64 or k < 256 or ldo < n) return false;
            if (!g.bf16_fast_ready) return false;
            if (!g.lt_tried) {
                if (g.isStreamCapturing()) return false;
                g.initCublasLt();
            }
            if (g.lt_lib == null) return false;
            const key: LtKey = .{ .m = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldo = @intCast(ldo) };
            if (g.lt_plans.contains(key)) return true;
            if (g.isStreamCapturing()) return false;
            return true;
        }
        fn tryCublasLtBf16(g: *Self, x_addr: u64, w_addr: u64, y_addr: u64, rows: usize, n: usize, k: usize, ldo: usize) !bool {
            if (comptime !has_cublaslt) return false;
            if (rows < 17 or n < 64 or k < 256 or ldo < n) return false;
            if (!g.lt_tried) {
                if (g.isStreamCapturing()) return false;
                g.initCublasLt();
            }
            const lib = g.lt_lib orelse return false;
            const part = g.bf16_part orelse return false;
            const key: LtKey = .{ .m = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldo = @intCast(ldo) };
            const gemm = g.lt_plans.getPtr(key) orelse blk: {
                if (g.isStreamCapturing()) return false;
                const gm = initCublasLtGemmExact(lib, g.lt_handle, rows, n, k, ldo, part.len) catch return false;
                g.lt_plans.put(g.a, key, gm) catch {
                    var tmp = gm;
                    tmp.deinit();
                    return false;
                };
                break :blk g.lt_plans.getPtr(key).?;
            };
            if (gemm.workspace_need > part.len) return false;
            gemm.run(1.0, w_addr, x_addr, 0.0, y_addr, part.ptr, part.len, g.backend.stream.handle) catch return false;
            return true;
        }
        fn canFastBf16(g: *const Self, w: Model.Matrix, x: Tensor) bool {
            return g.trace == null and w.fitq_index == null and w.params.format == .bf16 and
                w.params.n > 0 and w.params.k > 0 and @rem(w.params.k, 8) == 0 and
                w.weight.ptr % 16 == 0 and ((x.buffer.ptr + x.offset) % 16 == 0);
        }
        fn sameTensor(a: Tensor, b: Tensor) bool {
            return a.buffer.ptr == b.buffer.ptr and a.offset == b.offset and a.rows == b.rows and a.width == b.width and a.kind == b.kind;
        }
        fn tensorOverlaps(a: Tensor, b: Tensor) bool {
            if (a.buffer.ptr != b.buffer.ptr) return false;
            const ab = a.bytes() catch return true;
            const bb = b.bytes() catch return true;
            return if (a.offset <= b.offset) b.offset - a.offset < ab else a.offset - b.offset < bb;
        }
        /// Pre-allocate BF16 split-K partials, zeroed counters, and capture-safe FP32-reduced cuBLASLt plans
        /// BEFORE CUDA graph capture (since cublasLtMatmulAlgoGetHeuristic cannot run during stream capture).
        pub fn prepareGraph(g: *Self, model: *const Model, max_rows: usize) !void {
            if (g.graph_prepared) return;
            if (g.trace == null) {
                try g.initBf16Fast();
                if (comptime has_cublaslt) {
                    if (!g.lt_tried) g.initCublasLt();
                    if (g.lt_lib != null and g.bf16_part != null) {
                        const cap_m = @min(max_rows, 128);
                        const warmShape = struct {
                            fn run(self: *Self, n: usize, k: usize, ldo: usize, cap: usize) void {
                                if (n < 128 or k < 256 or ldo < n) return;
                                inline for ([_]usize{ 20, 21, 24 }) |em| {
                                    if (em <= cap) _ = self.ensureCublasLtPlan(em, n, k, ldo);
                                }
                                var m: usize = 32;
                                while (m <= cap) : (m += 8) {
                                    _ = self.ensureCublasLtPlan(m, n, k, ldo);
                                }
                            }
                        }.run;
                        if (model.readout.down.fitq_index == null and model.readout.down.params.format == .bf16) {
                            const n: usize = @intCast(model.readout.down.params.n);
                            const k: usize = @intCast(model.readout.down.params.k);
                            warmShape(g, n, k, n, cap_m);
                        }
                        var warmed_dense = false;
                        var warmed_ple = false;
                        for (model.layers) |layer| {
                            if (!warmed_dense) if (layer.dense) |d| {
                                if (d.down.fitq_index == null and d.down.params.format == .bf16) {
                                    const n: usize = @intCast(d.down.params.n);
                                    const k: usize = @intCast(d.down.params.k);
                                    warmShape(g, n, k, n, cap_m);
                                    warmed_dense = true;
                                }
                            };
                            if (!warmed_ple) if (layer.ple) |pl| {
                                if (pl.key.fitq_index == null and pl.key.params.format == .bf16 and
                                    pl.value.fitq_index == null and pl.value.params.format == .bf16)
                                {
                                    const kn: usize = @intCast(pl.key.params.n);
                                    const vn: usize = @intCast(pl.value.params.n);
                                    const ldo = kn + vn;
                                    warmShape(g, kn, @intCast(pl.key.params.k), ldo, cap_m);
                                    warmShape(g, vn, @intCast(pl.value.params.k), ldo, cap_m);
                                    warmed_ple = true;
                                }
                            };
                            if (warmed_dense and warmed_ple) break;
                        }
                    }
                }
            }
            g.graph_prepared = true;
        }
        fn launchVecBf16(g: *Self, w: Model.Matrix, x: Tensor, out_addr: u64, ldo: u32) !void {
            const f = g.bf16_vec_fn orelse return error.Qwen4ProjectionShape;
            const x_addr = try x.buffer.at(x.offset);
            var a: C.Args = .{};
            a.add(x_addr);
            a.add(w.weight.ptr);
            a.add(out_addr);
            a.add(@as(i32, @intCast(x.rows)));
            a.add(@as(i32, @intCast(w.params.n)));
            a.add(@as(i32, @intCast(w.params.k)));
            a.add(@as(i32, @intCast(ldo)));
            try C.launch.launch(f, .{
                .grid = .{ .x = @intCast(w.params.n), .y = @intCast((x.rows + 7) / 8) },
                .block = .{ .x = 256 },
            }, g.backend.stream, &a);
        }
        pub const StageCopy = extern struct {
            src: [8]u64 = @splat(0),
            dst: [8]u64 = @splat(0),
            len: [8]u32 = @splat(0),
            n: i32 = 0,
            pad: i32 = 0,
        };
        /// Copy the staged segments host -> device with one kernel (false: not available, copy another way).
        pub fn stageCopy(g: *Self, sc: StageCopy) !bool {
            const f = g.stage_copy_fn orelse return false;
            if (sc.n <= 0 or sc.n > 8) return false;
            var a: C.Args = .{};
            a.add(sc);
            try C.launch.launch(f, .{ .grid = .{ .x = 4, .y = @intCast(sc.n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, g.backend.stream, &a);
            return true;
        }
        fn launchSmallN(g: *Self, x_addr: u64, w_addr: u64, y_addr: u64, rows: usize, n: usize, k: usize, ldo: usize) !bool {
            if (rows <= 128) {
                if (g.bf16_small_n_col_fn) |f_col| {
                    var a: C.Args = .{};
                    a.add(x_addr);
                    a.add(w_addr);
                    a.add(y_addr);
                    a.add(@as(i32, @intCast(rows)));
                    a.add(@as(i32, @intCast(n)));
                    a.add(@as(i32, @intCast(k)));
                    a.add(@as(i32, @intCast(ldo)));
                    try C.launch.launch(f_col, .{
                        .grid = .{ .x = @intCast(rows), .y = @intCast(n), .z = 1 },
                        .block = .{ .x = 256, .y = 1, .z = 1 },
                    }, g.backend.stream, &a);
                    return true;
                }
                if (g.bf16_small_n_sk_fn) |f_sk| {
                    const part_buf = g.bf16_part orelse return false;
                    const cnt_buf = g.bf16_counters orelse return false;
                    // Fixed SK independent of rows (for rows <= 128) -> 0-bit row-invariant across c=1..16 Base/DFlash2!
                    const sk: u32 = if (k >= 4096 and rows <= bf16_max_counters and rows * 8 * 8 * 4 <= part_buf.len)
                        8
                    else
                        1;
                    var a: C.Args = .{};
                    a.add(x_addr);
                    a.add(w_addr);
                    a.add(y_addr);
                    a.add(part_buf.ptr);
                    a.add(cnt_buf.ptr);
                    a.add(@as(i32, @intCast(rows)));
                    a.add(@as(i32, @intCast(n)));
                    a.add(@as(i32, @intCast(k)));
                    a.add(@as(i32, @intCast(ldo)));
                    a.add(@as(i32, @intCast(sk)));
                    try C.launch.launch(f_sk, .{
                        .grid = .{ .x = @intCast(rows), .y = 1, .z = sk },
                        .block = .{ .x = 128, .y = 1, .z = 1 },
                    }, g.backend.stream, &a);
                    return true;
                }
            }
            if (g.bf16_small_n_fn) |f_sn| {
                const rpc: usize = if (rows >= @as(usize, g.bf16_sm_count) * 2) 2 else 1;
                var a: C.Args = .{};
                a.add(x_addr);
                a.add(w_addr);
                a.add(y_addr);
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i32, @intCast(n)));
                a.add(@as(i32, @intCast(k)));
                a.add(@as(i32, @intCast(ldo)));
                a.add(@as(i32, @intCast(rpc)));
                try C.launch.launch(f_sn, .{
                    .grid = .{ .x = @intCast((rows + rpc - 1) / rpc), .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                }, g.backend.stream, &a);
                return true;
            }
            return false;
        }
        fn pickSplitK(g: *const Self, base_tiles: usize, k_groups: usize, target_mult: usize, per_slice_bytes: usize, part_len: usize) u32 {
            if (base_tiles == 0 or base_tiles > bf16_max_counters or part_len == 0) return 1;
            const target: usize = @as(usize, g.bf16_sm_count) * target_mult;
            var sk: usize = 1;
            while (sk < 16 and base_tiles * sk < target and k_groups >= (sk * 2) * 2 and
                base_tiles * (sk * 2) * per_slice_bytes <= part_len)
            {
                sk *= 2;
            }
            return @intCast(sk);
        }
        /// Shape-only Split-K for BK=64 rows <= 128 (strictly independent of rows, BM, BN) so decode (c=1..16)
        /// and DFlash2 verify (rows=8..128) share identical K-slice reduction order -> 0-bit greedy parity!
        fn pickSplitKFixed64(g: *const Self, total_n: usize, kg64: usize, part_len: usize) u32 {
            const ct8: usize = (total_n + 7) / 8;
            const ct64: usize = (total_n + 63) / 64;
            const tiles32_128: usize = 4 * ct64;
            if (ct8 == 0 or ct8 > bf16_max_counters or tiles32_128 > bf16_max_counters or part_len == 0) return 1;
            // Wide-N (N >= 2048): SK=1 saturates SMs across 74..188 SMs (shared.down & ple.kv).
            if (total_n >= 2048) return 1;
            // Medium-N (1024 <= N < 2048, e.g. r+g+u+sr & qsa.kvi): SK=4 runs 100% intra-CTA (0 global Split-K!)
            // in tc64_16x8_wk4 at M<=16 and matches tc32_32x64 (SK=4) at M=17..128 with 0-bit parity!
            if (total_n >= 1024) {
                if (kg64 >= 16 and ct8 * 4 * 512 <= part_len and tiles32_128 * 4 * 8192 <= part_len) return 4;
                return 1;
            }
            // Narrow-N (N < 1024): hc.down (N=256 K=8192 -> kg64=128) gets SK=16 (4 intra x 4 inter -> 128 CTAs x 4 warps);
            // gdn.ba (N=64 K=2048 -> kg64=32) gets SK=4 (4 intra x 1 inter -> 0 global Split-K!).
            if (kg64 >= 64 and ct8 * 16 * 512 <= part_len and tiles32_128 * 16 * 8192 <= part_len) return 16;
            const target: usize = @as(usize, g.bf16_sm_count) * 2;
            var sk: usize = 1;
            while (sk < 4 and kg64 >= (sk * 2) * 2 and
                ct8 * (sk * 2) * 512 <= part_len and tiles32_128 * (sk * 2) * 8192 <= part_len)
            {
                sk *= 2;
            }
            if (sk == 4 and ct8 * 4 < target and kg64 >= 32 and total_n >= 128 and
                ct8 * 8 * 512 <= part_len and tiles32_128 * 8 * 8192 <= part_len)
            {
                sk = 8;
            }
            return @intCast(sk);
        }
        /// Shape-only Split-K for BK=32 fallback (k % 64 != 0) rows <= 128.
        fn pickSplitKFixed32(g: *const Self, total_n: usize, kg32: usize, part_len: usize) u32 {
            const bn_ref: usize = if (total_n >= 2048) 32 else 16;
            const ct_ref: usize = (total_n + bn_ref - 1) / bn_ref;
            const tmult_ref: usize = if (total_n >= 2048) 3 else 4;
            const ct_64: usize = (total_n + 63) / 64;
            const max_tiles_128: usize = @max(ct_ref, 4 * ct_64);
            if (ct_ref == 0 or max_tiles_128 > bf16_max_counters or part_len == 0) return 1;
            const max_psb: usize = 8192;
            const target: usize = @as(usize, g.bf16_sm_count) * tmult_ref;
            var sk: usize = 1;
            while (sk < 16 and ct_ref * sk < target and kg32 >= (sk * 2) * 4 and
                max_tiles_128 * (sk * 2) * max_psb <= part_len)
            {
                sk *= 2;
            }
            return @intCast(sk);
        }
        fn launchBf16Multi(g: *Self, x: Tensor, multi: Bf16Multi, out_addr: u64, ldo: usize, act_mode: i32) !bool {
            if (multi.count <= 0 or multi.total_n <= 0) return false;
            if (g.bf16_small_n_fn == null and g.bf16_tc_16x16_fn == null and g.bf16_tc64_16x8_fn == null) return false;
            const rows = x.rows;
            const k = x.width;
            const total_n: usize = @intCast(multi.total_n);
            const x_addr = try x.buffer.at(x.offset);
            if (!g.bf16_fast_ready) try g.initBf16Fast();

            // 1a. Medium/large-M single-matrix BF16 (M >= 32, N >= 128, K >= 256, act_mode == 0):
            //     capture-safe FP32-reduced cuBLASLt (pre-warmed in prepareGraph for CUDA Graph capture!).
            if (multi.count == 1 and rows >= 17 and act_mode == 0 and total_n >= 128 and k >= 256) {
                const pt = multi.p[0];
                const py = if (pt.out != 0) pt.out else out_addr + @as(u64, @intCast(pt.col_off)) * 2;
                const pldo: usize = if (pt.out != 0) @intCast(pt.ldo) else ldo;
                if (g.canCublasLtSafe(rows, total_n, k, pldo)) {
                    if (try g.tryCublasLtBf16(x_addr, pt.w, py, rows, total_n, k, pldo)) return true;
                }
            }

            // 1a2. Medium-M very-wide multi-matrix (M >= 32, every part N >= 2048, e.g. ple.kv): cuBLASLt per part.
            if (multi.count > 1 and rows >= 17 and rows < 192 and act_mode == 0 and k >= 256) {
                const cnt: usize = @intCast(multi.count);
                var all_wide_lt = true;
                for (0..cnt) |j| {
                    const pt = multi.p[j];
                    const pn: usize = @intCast(pt.n);
                    const pldo: usize = if (pt.out != 0) @intCast(pt.ldo) else ldo;
                    if (pn < 2048 or !g.canCublasLtSafe(rows, pn, k, pldo)) {
                        all_wide_lt = false;
                        break;
                    }
                }
                if (all_wide_lt) {
                    var ok_all = true;
                    for (0..cnt) |j| {
                        const pt = multi.p[j];
                        const pn: usize = @intCast(pt.n);
                        const py = if (pt.out != 0) pt.out else out_addr + @as(u64, @intCast(pt.col_off)) * 2;
                        const pldo: usize = if (pt.out != 0) @intCast(pt.ldo) else ldo;
                        if (!try g.tryCublasLtBf16(x_addr, pt.w, py, rows, pn, k, pldo)) {
                            ok_all = false;
                            break;
                        }
                    }
                    if (ok_all) return true;
                }
            }

            // 1b. Large prefill multi-matrix (M >= 192, act_mode == 0): cached cuBLASLt for ALL parts with N >= 128.
            if (rows >= 192 and act_mode == 0 and k >= 256 and g.hasCublasLt()) {
                var any_lt = false;
                var all_eligible = true;
                const cnt: usize = @intCast(multi.count);
                for (0..cnt) |j| {
                    const pt = multi.p[j];
                    const pn: usize = @intCast(pt.n);
                    const pldo: usize = if (pt.out != 0) @intCast(pt.ldo) else ldo;
                    if (pn >= 128 and pldo >= pn) {
                        any_lt = true;
                    } else if (pn > 8) {
                        all_eligible = false;
                    }
                }
                if (any_lt and all_eligible) {
                    var ok_all = true;
                    for (0..cnt) |j| {
                        const pt = multi.p[j];
                        const pn: usize = @intCast(pt.n);
                        const py = if (pt.out != 0) pt.out else out_addr + @as(u64, @intCast(pt.col_off)) * 2;
                        const pldo: usize = if (pt.out != 0) @intCast(pt.ldo) else ldo;
                        if (pn >= 128) {
                            if (!try g.tryCublasLtBf16(x_addr, pt.w, py, rows, pn, k, pldo)) {
                                ok_all = false;
                                break;
                            }
                        } else {
                            if (!try g.launchSmallN(x_addr, pt.w, py, rows, pn, k, pldo)) {
                                ok_all = false;
                                break;
                            }
                        }
                    }
                    if (ok_all) return true;
                }
            }

            // 2. Small-N (N <= 8, single matrix, act_mode == 0): multi-CTA Split-K for M <= 128 (hc.inject!),
            //    single-X-read multi-column for M > 128.
            if (multi.count == 1 and total_n <= 8 and act_mode == 0) {
                const pt = multi.p[0];
                const py = if (pt.out != 0) pt.out else out_addr + @as(u64, @intCast(pt.col_off)) * 2;
                const pldo: usize = if (pt.out != 0) @intCast(pt.ldo) else ldo;
                return g.launchSmallN(x_addr, pt.w, py, rows, total_n, k, pldo);
            }

            // 2b. M == 1 Pure-Register uint4 (8x bf16) GEMV: eliminates 15/16 MMA waste & SMEM W staging!
            //     Measured on CMP 170HX: 1.55x hc.down, 1.83x gdn.ba, 1.65x shared.down, 1.27x r+g+u+sr (940-1026 GB/s)!
            if (rows == 1 and k >= 64 and k % 8 == 0 and total_n >= 16 and total_n <= 65535) {
                if (total_n <= 256) {
                    if (g.bf16_gemv_m1_cta256_fn) |f_g256| {
                        var a: C.Args = .{};
                        a.add(x_addr);
                        a.add(multi);
                        a.add(out_addr);
                        a.add(@as(i32, @intCast(k)));
                        a.add(act_mode);
                        try C.launch.launch(f_g256, .{
                            .grid = .{ .x = @intCast(total_n), .y = 1, .z = 1 },
                            .block = .{ .x = 256, .y = 1, .z = 1 },
                        }, g.backend.stream, &a);
                        return true;
                    }
                } else if (k >= 1024 and total_n <= 2048) {
                    if (g.bf16_gemv_m1_cta64_fn) |f_g64| {
                        var a: C.Args = .{};
                        a.add(x_addr);
                        a.add(multi);
                        a.add(out_addr);
                        a.add(@as(i32, @intCast(k)));
                        a.add(act_mode);
                        try C.launch.launch(f_g64, .{
                            .grid = .{ .x = @intCast(total_n), .y = 1, .z = 1 },
                            .block = .{ .x = 64, .y = 1, .z = 1 },
                        }, g.backend.stream, &a);
                        return true;
                    }
                } else {
                    if (g.bf16_gemv_m1_w1_fn) |f_gw1| {
                        var a: C.Args = .{};
                        a.add(x_addr);
                        a.add(multi);
                        a.add(out_addr);
                        a.add(@as(i32, @intCast(k)));
                        a.add(act_mode);
                        try C.launch.launch(f_gw1, .{
                            .grid = .{ .x = @intCast((total_n + 3) / 4), .y = 1, .z = 1 },
                            .block = .{ .x = 128, .y = 1, .z = 1 },
                        }, g.backend.stream, &a);
                        return true;
                    }
                }
            }

            // 2c. M = 2..4 narrow-N (N <= 64, e.g. gdn.ba): 64-CTA pure-register GEMV beats 8-CTA TC by 1.4x!
            if (rows >= 2 and rows <= 4 and total_n >= 16 and total_n <= 64 and k >= 64 and k % 8 == 0) {
                if (g.bf16_gemv_m4_cta128_fn) |f_m4| {
                    var a: C.Args = .{};
                    a.add(x_addr);
                    a.add(multi);
                    a.add(out_addr);
                    a.add(@as(i32, @intCast(rows)));
                    a.add(@as(i32, @intCast(k)));
                    a.add(@as(i32, @intCast(ldo)));
                    a.add(act_mode);
                    try C.launch.launch(f_m4, .{
                        .grid = .{ .x = @intCast(total_n), .y = 1, .z = 1 },
                        .block = .{ .x = 128, .y = 1, .z = 1 },
                    }, g.backend.stream, &a);
                    return true;
                }
            }

            // 3. Fast BK=64 Tensor Core GEMM (high-occupancy 16x32 SK=16 for M=9..16 hc.down, transposed W16 for M<=16,
            //    and zero-sk_reduce tc64_32x32 / tc64_32x64 for multi-part M=17..128!).
            if (k >= 64 and k % 64 == 0 and total_n >= 16 and g.bf16_tc64_16x8_fn != null) {
                const part_buf = g.bf16_part orelse return false;
                const cnt_buf = g.bf16_counters orelse return false;
                const kg64 = k / 64;

                const fixed_sk = if (rows <= 128) g.pickSplitKFixed64(total_n, kg64, part_buf.len) else 1;
                // 3a00. M = 2..8 narrow-N wide-K (hc.down [256, 8192]): zero-SMEM direct-register TC GEMM (WK=8, SKI=16 -> 256 CTAs!).
                if (rows >= 2 and rows <= 8 and total_n == 256 and k >= 4096) {
                    if (g.bf16_regtc_w16x8_wk8_fn) |f_reg| {
                        const ct16: usize = 16;
                        const sk_inter: usize = 16;
                        if (ct16 <= bf16_max_counters and ct16 * sk_inter * 512 <= part_buf.len) {
                            var a: C.Args = .{};
                            a.add(x_addr);
                            a.add(multi);
                            a.add(out_addr);
                            a.add(part_buf.ptr);
                            a.add(cnt_buf.ptr);
                            a.add(@as(i32, @intCast(rows)));
                            a.add(@as(i32, @intCast(k)));
                            a.add(@as(i32, @intCast(ldo)));
                            a.add(@as(i32, @intCast(sk_inter)));
                            a.add(act_mode);
                            try C.launch.launch(f_reg, .{
                                .grid = .{ .x = @intCast(ct16), .y = 1, .z = @intCast(sk_inter) },
                                .block = .{ .x = 256, .y = 1, .z = 1 },
                                .shared = 0,
                            }, g.backend.stream, &a);
                            return true;
                        }
                    }
                }
                // 3a01. M = 2..8 wide-N moderate-K (shared.down [2048, 512]): 128-CTA w16x8_wk4 (sk_inter=1) beats 64-CTA 16x32 by 1.14x-1.17x!
                if (rows >= 2 and rows <= 8 and total_n >= 2048 and kg64 >= 4 and kg64 % 4 == 0) {
                    if (g.bf16_tc64_w16x8_wk4_fn) |f_wk| {
                        const ct16 = (total_n + 15) / 16;
                        if (ct16 > 0 and ct16 <= 65535) {
                            var a: C.Args = .{};
                            a.add(x_addr);
                            a.add(multi);
                            a.add(out_addr);
                            a.add(part_buf.ptr);
                            a.add(cnt_buf.ptr);
                            a.add(@as(i32, @intCast(rows)));
                            a.add(@as(i32, @intCast(k)));
                            a.add(@as(i32, @intCast(ldo)));
                            a.add(@as(i32, 1));
                            a.add(act_mode);
                            try C.launch.launch(f_wk, .{
                                .grid = .{ .x = @intCast(ct16), .y = 1, .z = 1 },
                                .block = .{ .x = 128, .y = 1, .z = 1 },
                                .shared = 36864,
                            }, g.backend.stream, &a);
                            return true;
                        }
                    }
                }
                // 3a0. M = 9..16 wide-K narrow-N (hc.down [256,8192]): tc64_16x32 SK=16 cuts X L2 traffic 4x vs 16x8_wk4!
                if (rows >= 9 and rows <= 16 and total_n == 256 and k >= 4096 and fixed_sk == 16) {
                    if (g.bf16_tc64_16x32_fn) |f_16x32| {
                        const ct32 = (total_n + 31) / 32;
                        if (ct32 <= bf16_max_counters and ct32 * 16 * 2048 <= part_buf.len) {
                            var a: C.Args = .{};
                            a.add(x_addr);
                            a.add(multi);
                            a.add(out_addr);
                            a.add(part_buf.ptr);
                            a.add(cnt_buf.ptr);
                            a.add(@as(i32, @intCast(rows)));
                            a.add(@as(i32, @intCast(k)));
                            a.add(@as(i32, @intCast(ldo)));
                            a.add(@as(i32, 16));
                            a.add(@as(i32, 1));
                            a.add(act_mode);
                            try C.launch.launch(f_16x32, .{
                                .grid = .{ .x = @intCast(ct32), .y = 1, .z = 16 },
                                .block = .{ .x = 128, .y = 1, .z = 1 },
                                .shared = 24576,
                            }, g.backend.stream, &a);
                            return true;
                        }
                    }
                }
                // 3a. M <= 16 & SK divisible by 4: transposed A=W[16,64], B=X[8/16,64] 4-warp intra-CTA Split-K
                //     on N >= 256 (hc.down, r+g+u+sr, qsa.kvi) with EXACT fixed_sk -> 0-bit identical across M=1..128!
                if (rows <= 16 and total_n >= 256 and fixed_sk >= 4 and fixed_sk % 4 == 0) {
                    const f_w16 = if (rows <= 8) g.bf16_tc64_w16x8_wk4_fn else g.bf16_tc64_w16x16_wk4_fn;
                    if (f_w16) |f_wk| {
                        const ct16 = (total_n + 15) / 16;
                        const sk_inter = fixed_sk / 4;
                        const fits_sm = (rows <= 8) or (ct16 * sk_inter >= @as(usize, g.bf16_sm_count));
                        const w16_slice_bytes: usize = if (rows <= 8) 512 else 1024;
                        if (fits_sm and ct16 > 0 and ct16 <= 65535 and (sk_inter == 1 or (ct16 <= bf16_max_counters and ct16 * @as(usize, fixed_sk) * w16_slice_bytes <= part_buf.len))) {
                            var a: C.Args = .{};
                            a.add(x_addr);
                            a.add(multi);
                            a.add(out_addr);
                            a.add(part_buf.ptr);
                            a.add(cnt_buf.ptr);
                            a.add(@as(i32, @intCast(rows)));
                            a.add(@as(i32, @intCast(k)));
                            a.add(@as(i32, @intCast(ldo)));
                            a.add(@as(i32, @intCast(sk_inter)));
                            a.add(act_mode);
                            try C.launch.launch(f_wk, .{
                                .grid = .{ .x = @intCast(ct16), .y = 1, .z = sk_inter },
                                .block = .{ .x = 128, .y = 1, .z = 1 },
                                .shared = if (rows <= 8) 36864 else 49152,
                            }, g.backend.stream, &a);
                            return true;
                        }
                    }
                }
                if (rows <= 16 and fixed_sk >= 4 and fixed_sk % 4 == 0) {
                    if (g.bf16_tc64_16x8_wk4_fn) |f_wk4| {
                        const ct8 = (total_n + 7) / 8;
                        const sk_inter = fixed_sk / 4;
                        if (ct8 > 0 and ct8 <= 65535) {
                            var a: C.Args = .{};
                            a.add(x_addr);
                            a.add(multi);
                            a.add(out_addr);
                            a.add(part_buf.ptr);
                            a.add(cnt_buf.ptr);
                            a.add(@as(i32, @intCast(rows)));
                            a.add(@as(i32, @intCast(k)));
                            a.add(@as(i32, @intCast(ldo)));
                            a.add(@as(i32, @intCast(sk_inter)));
                            a.add(act_mode);
                            try C.launch.launch(f_wk4, .{
                                .grid = .{ .x = @intCast(ct8), .y = 1, .z = sk_inter },
                                .block = .{ .x = 128, .y = 1, .z = 1 },
                                .shared = 36864,
                            }, g.backend.stream, &a);
                            return true;
                        }
                    }
                }

                // 3b. Medium-M (17..128) narrow multi-part (N <= 64, e.g. gdn.ba [64 x 2048]):
                //     tc64_32x32 with EXACT fixed_sk (SK=4) -> 2x more N-tiles + coalesced SMEM epilogue (1.89x faster, 0-bit exact!)
                if (rows > 16 and rows <= 128 and total_n <= 64 and g.bf16_tc64_32x32_fn != null) {
                    const rt32 = (rows + 31) / 32;
                    const ct32 = (total_n + 31) / 32;
                    const tiles32 = rt32 * ct32;
                    if (tiles32 > 0 and tiles32 <= 65535 and tiles32 * fixed_sk * 4096 <= part_buf.len) {
                        const row_tile_bytes = 32 * k * 2;
                        const group_m: usize = if (rt32 <= 1) 1 else @max(1, @min(rt32, (12 << 20) / row_tile_bytes));
                        var a: C.Args = .{};
                        a.add(x_addr);
                        a.add(multi);
                        a.add(out_addr);
                        a.add(part_buf.ptr);
                        a.add(cnt_buf.ptr);
                        a.add(@as(i32, @intCast(rows)));
                        a.add(@as(i32, @intCast(k)));
                        a.add(@as(i32, @intCast(ldo)));
                        a.add(@as(i32, @intCast(fixed_sk)));
                        a.add(@as(i32, @intCast(group_m)));
                        a.add(act_mode);
                        try C.launch.launch(g.bf16_tc64_32x32_fn.?, .{
                            .grid = .{ .x = @intCast(tiles32), .y = 1, .z = fixed_sk },
                            .block = .{ .x = 128, .y = 1, .z = 1 },
                            .shared = 24576,
                        }, g.backend.stream, &a);
                        return true;
                    }
                }

                // 3b2. Medium-M (17..128) wide multi-part (N >= 1024, e.g. r+g+u+sr, qsa.kvi):
                //      single-launch BK=64 tc64_32x32 (SK=1/2) or tc64_32x64 (SK=1) eliminates 64x64_sep + sk_reduce!
                if (rows > 16 and rows <= 128 and total_n >= 1024) {
                    if (rows > 112 and total_n >= 1536) {
                        if (g.bf16_tc64_32x64_fn) |f_32x64| {
                            const rt32 = (rows + 31) / 32;
                            const ct64 = (total_n + 63) / 64;
                            const tiles = rt32 * ct64;
                            if (tiles > 0 and tiles <= 65535) {
                                var a: C.Args = .{};
                                a.add(x_addr);
                                a.add(multi);
                                a.add(out_addr);
                                a.add(part_buf.ptr);
                                a.add(cnt_buf.ptr);
                                a.add(@as(i32, @intCast(rows)));
                                a.add(@as(i32, @intCast(k)));
                                a.add(@as(i32, @intCast(ldo)));
                                a.add(@as(i32, 1));
                                a.add(@as(i32, @intCast(rt32)));
                                a.add(act_mode);
                                try C.launch.launch(f_32x64, .{
                                    .grid = .{ .x = @intCast(tiles), .y = 1, .z = 1 },
                                    .block = .{ .x = 128, .y = 1, .z = 1 },
                                    .shared = 36864,
                                }, g.backend.stream, &a);
                                return true;
                            }
                        }
                    }
                    if (g.bf16_tc64_32x32_fn) |f_32x32| {
                        const rt32 = (rows + 31) / 32;
                        const ct32 = (total_n + 31) / 32;
                        const tiles32 = rt32 * ct32;
                        const use_sk2 = (rows < 80) and (total_n < 1536 or tiles32 < @as(usize, g.bf16_sm_count)) and
                            (kg64 >= 4) and (tiles32 <= bf16_max_counters) and (tiles32 * 2 * 4096 <= part_buf.len);
                        const sk32: u32 = if (use_sk2) 2 else 1;
                        if (tiles32 > 0 and tiles32 <= 65535) {
                            var a: C.Args = .{};
                            a.add(x_addr);
                            a.add(multi);
                            a.add(out_addr);
                            a.add(part_buf.ptr);
                            a.add(cnt_buf.ptr);
                            a.add(@as(i32, @intCast(rows)));
                            a.add(@as(i32, @intCast(k)));
                            a.add(@as(i32, @intCast(ldo)));
                            a.add(@as(i32, @intCast(sk32)));
                            a.add(@as(i32, @intCast(rt32)));
                            a.add(act_mode);
                            try C.launch.launch(f_32x32, .{
                                .grid = .{ .x = @intCast(tiles32), .y = 1, .z = sk32 },
                                .block = .{ .x = 128, .y = 1, .z = 1 },
                                .shared = 24576,
                            }, g.backend.stream, &a);
                            return true;
                        }
                    }
                }

                // 3c. Medium-M (17..128, N > 64, SK >= 4): 0-bit-exact separate-reduce BK=64 TC64!
                //     Eliminates st.cg/__threadfence/atomicAdd stalls (1.19-1.98x faster on hc.down, 1.11-1.16x on qsa.kvi).
                //     For hc.down [256, 8192] with fused act_mode=1 at M=17..32 or M=64, SK=32 saturates 124 SMs and beats cuBLASLt + hc_act_vec!
                const sep_sk: u32 = if (total_n == 256 and k >= 4096 and act_mode == 1 and rows >= 17 and (rows <= 32 or (rows == 64 and g.bf16_sm_count >= 100))) 32 else fixed_sk;
                if (((sep_sk >= 8 and rows > 16) or (sep_sk >= 4 and rows > 32)) and rows <= 128 and total_n > 64 and g.bf16_sk_reduce_fn != null) {
                    const part_ld: usize = (total_n + 3) & ~@as(usize, 3);
                    const sep_bytes: usize = @as(usize, sep_sk) * rows * part_ld * 4;
                    if (sep_bytes <= part_buf.len) {
                        const ct64 = (total_n + 63) / 64;
                        const rt64 = (rows + 63) / 64;
                        const use64 = rows > 64 and g.bf16_tc64_64x64_sep_fn != null and
                            (rt64 * ct64 * @as(usize, sep_sk) >= @as(usize, g.bf16_sm_count));
                        const f_sep = if (use64) g.bf16_tc64_64x64_sep_fn else g.bf16_tc64_32x64_sep_fn;
                        const bm_sep: usize = if (use64) 64 else 32;
                        const smem_sep: u32 = if (use64) 32768 else 24576;
                        if (f_sep) |fs| {
                            const rt_sep = (rows + bm_sep - 1) / bm_sep;
                            const tiles_sep = rt_sep * ct64;
                            if (tiles_sep > 0 and tiles_sep <= 65535) {
                                const row_tile_bytes = bm_sep * k * 2;
                                const group_m: usize = if (rt_sep <= 1) 1 else @max(1, @min(rt_sep, (12 << 20) / row_tile_bytes));
                                var a: C.Args = .{};
                                a.add(x_addr);
                                a.add(multi);
                                a.add(part_buf.ptr);
                                a.add(@as(i32, @intCast(rows)));
                                a.add(@as(i32, @intCast(k)));
                                a.add(@as(i32, @intCast(sep_sk)));
                                a.add(@as(i32, @intCast(group_m)));
                                try C.launch.launch(fs, .{
                                    .grid = .{ .x = @intCast(tiles_sep), .y = 1, .z = sep_sk },
                                    .block = .{ .x = 128, .y = 1, .z = 1 },
                                    .shared = smem_sep,
                                }, g.backend.stream, &a);

                                const total_f4 = rows * (part_ld / 4);
                                var r: C.Args = .{};
                                r.add(part_buf.ptr);
                                r.add(multi);
                                r.add(out_addr);
                                r.add(@as(i32, @intCast(rows)));
                                r.add(@as(i32, @intCast(ldo)));
                                r.add(@as(i32, @intCast(sep_sk)));
                                r.add(act_mode);
                                try C.launch.launch(g.bf16_sk_reduce_fn.?, .{
                                    .grid = .{ .x = @intCast((total_f4 + 31) / 32), .y = 1, .z = 1 },
                                    .block = .{ .x = 32, .y = 1, .z = 1 },
                                    .shared = 0,
                                }, g.backend.stream, &r);
                                return true;
                            }
                        }
                    }
                }

                const tc_cfg: struct { f: ?C.Function, bm: usize, bn: usize, blk: u32, smem: u32, psb: usize, tmult: usize } =
                    if (rows <= 16)
                        (if (total_n >= 2048 and fixed_sk == 1 and g.bf16_tc64_16x32_fn != null)
                            .{ .f = g.bf16_tc64_16x32_fn, .bm = 16, .bn = 32, .blk = 128, .smem = 24576, .psb = 2048, .tmult = 3 }
                        else
                            .{ .f = g.bf16_tc64_16x8_fn, .bm = 16, .bn = 8, .blk = 32, .smem = 12288, .psb = 512, .tmult = 3 })
                    else if (rows <= 128)
                        (if (rows >= 64 and total_n >= 1024 and fixed_sk == 1 and g.bf16_tc_64x64_fn != null)
                            .{ .f = g.bf16_tc_64x64_fn, .bm = 64, .bn = 64, .blk = 128, .smem = 32768, .psb = 16384, .tmult = 2 }
                        else
                            // STAGES=4 24 KiB tc32_32x64 (4 CTAs/SM!) has identical K-slice reduction order to BK=64 when SK | kg64!
                            .{ .f = g.bf16_tc_32x64_fn, .bm = 32, .bn = 64, .blk = 128, .smem = 24576, .psb = 8192, .tmult = 2 })
                    else if (total_n >= 128 and ((rows + 63) / 64) * ((total_n + 127) / 128) >= @as(usize, g.bf16_sm_count) * 2)
                        .{ .f = g.bf16_tc64_64x128_fn, .bm = 64, .bn = 128, .blk = 256, .smem = 73728, .psb = 32768, .tmult = 2 }
                    else if (total_n > 64)
                        .{ .f = g.bf16_tc64_64x64_fn, .bm = 64, .bn = 64, .blk = 128, .smem = 49152, .psb = 16384, .tmult = 2 }
                    else
                        .{ .f = g.bf16_tc_32x64_fn, .bm = 32, .bn = 64, .blk = 128, .smem = 24576, .psb = 8192, .tmult = 2 };

                if (tc_cfg.f) |f_tc| {
                    const rt = (rows + tc_cfg.bm - 1) / tc_cfg.bm;
                    const ct = (total_n + tc_cfg.bn - 1) / tc_cfg.bn;
                    const tiles = rt * ct;
                    if (tiles > 0 and tiles <= 65535) {
                        const sk = if (rows <= 128)
                            fixed_sk
                        else
                            g.pickSplitK(tiles, kg64, tc_cfg.tmult, tc_cfg.psb, part_buf.len);
                        const row_tile_bytes = tc_cfg.bm * k * 2;
                        const group_m: usize = if (rt <= 1) 1 else @max(1, @min(rt, (12 << 20) / row_tile_bytes));
                        var a: C.Args = .{};
                        a.add(x_addr);
                        a.add(multi);
                        a.add(out_addr);
                        a.add(part_buf.ptr);
                        a.add(cnt_buf.ptr);
                        a.add(@as(i32, @intCast(rows)));
                        a.add(@as(i32, @intCast(k)));
                        a.add(@as(i32, @intCast(ldo)));
                        a.add(@as(i32, @intCast(sk)));
                        a.add(@as(i32, @intCast(group_m)));
                        a.add(act_mode);
                        try C.launch.launch(f_tc, .{
                            .grid = .{ .x = @intCast(tiles), .y = 1, .z = sk },
                            .block = .{ .x = tc_cfg.blk, .y = 1, .z = 1 },
                            .shared = tc_cfg.smem,
                        }, g.backend.stream, &a);
                        return true;
                    }
                }
            }

            // 4. Fallback BK=32 STAGES=4 Tensor Core GEMM (for K % 64 != 0, K % 32 == 0).
            if (k >= 32 and k % 32 == 0 and total_n >= 16) {
                const part_buf = g.bf16_part orelse return false;
                const cnt_buf = g.bf16_counters orelse return false;
                const kg = k / 32;

                const tc_cfg: struct { f: ?C.Function, bm: usize, bn: usize, blk: u32, smem: u32, psb: usize, tmult: usize } =
                    if (rows <= 16)
                        (if (total_n >= 2048)
                            .{ .f = g.bf16_tc_16x32_fn, .bm = 16, .bn = 32, .blk = 128, .smem = 12288, .psb = 2048, .tmult = 3 }
                        else
                            .{ .f = g.bf16_tc_16x16_fn, .bm = 16, .bn = 16, .blk = 64, .smem = 8192, .psb = 1024, .tmult = 4 })
                    else if (rows <= 128 or total_n <= 64)
                        .{ .f = g.bf16_tc_32x64_fn, .bm = 32, .bn = 64, .blk = 128, .smem = 24576, .psb = 8192, .tmult = 2 }
                    else if (total_n >= 128 and ((rows + 63) / 64) * ((total_n + 127) / 128) >= @as(usize, g.bf16_sm_count) * 2)
                        .{ .f = g.bf16_tc_64x128_fn, .bm = 64, .bn = 128, .blk = 256, .smem = 49152, .psb = 32768, .tmult = 2 }
                    else
                        .{ .f = g.bf16_tc_64x64_fn, .bm = 64, .bn = 64, .blk = 128, .smem = 32768, .psb = 16384, .tmult = 2 };

                if (tc_cfg.f) |f_tc| {
                    const rt = (rows + tc_cfg.bm - 1) / tc_cfg.bm;
                    const ct = (total_n + tc_cfg.bn - 1) / tc_cfg.bn;
                    const tiles = rt * ct;
                    if (tiles > 0 and tiles <= 65535) {
                        const sk = if (rows <= 128)
                            g.pickSplitKFixed32(total_n, kg, part_buf.len)
                        else
                            g.pickSplitK(tiles, kg, tc_cfg.tmult, tc_cfg.psb, part_buf.len);
                        const row_tile_bytes = tc_cfg.bm * k * 2;
                        const group_m: usize = if (rt <= 1) 1 else @max(1, @min(rt, (12 << 20) / row_tile_bytes));
                        var a: C.Args = .{};
                        a.add(x_addr);
                        a.add(multi);
                        a.add(out_addr);
                        a.add(part_buf.ptr);
                        a.add(cnt_buf.ptr);
                        a.add(@as(i32, @intCast(rows)));
                        a.add(@as(i32, @intCast(k)));
                        a.add(@as(i32, @intCast(ldo)));
                        a.add(@as(i32, @intCast(sk)));
                        a.add(@as(i32, @intCast(group_m)));
                        a.add(act_mode);
                        try C.launch.launch(f_tc, .{
                            .grid = .{ .x = @intCast(tiles), .y = 1, .z = sk },
                            .block = .{ .x = tc_cfg.blk, .y = 1, .z = 1 },
                            .shared = tc_cfg.smem,
                        }, g.backend.stream, &a);
                        return true;
                    }
                }
            }
            return false;
        }
        fn launchHcUpMix(g: *Self, low: Tensor, w: Model.Matrix, normed: Tensor, mixed: Tensor, w_inj_ptr: u64, inj_out_ptr: u64) !bool {
            const rows = low.rows;
            const d = g.c.hidden;
            const k = low.width;
            if (g.c.streams != 4 or k % 32 != 0 or d % 32 != 0) return false;
            if (!g.bf16_fast_ready) try g.initBf16Fast();
            const low_addr = try low.buffer.at(low.offset);
            const normed_addr = try normed.buffer.at(normed.offset);
            const mixed_addr = try mixed.buffer.at(mixed.offset);
            if ((low_addr | normed_addr | mixed_addr | w.weight.ptr) % 16 != 0) return false;
            if (w_inj_ptr != 0 and (w_inj_ptr % 16 != 0)) return false;

            const cfg_u: struct { f: ?C.Function, bm: usize, bn_d: usize, blk: u32, smem: u32 } =
                if (rows <= 16)
                    .{ .f = g.hc_up_mix_16x8d_fn, .bm = 16, .bn_d = 8, .blk = 128, .smem = if (k == 256) 16384 else 12288 }
                else if (rows <= 96)
                    .{ .f = g.hc_up_mix_32x16d_fn, .bm = 32, .bn_d = 16, .blk = 128, .smem = 24576 }
                else
                    .{ .f = g.hc_up_mix_64x32d_fn, .bm = 64, .bn_d = 32, .blk = 256, .smem = 49152 };

            const f = cfg_u.f orelse return false;
            const rt = (rows + cfg_u.bm - 1) / cfg_u.bm;
            const ct = d / cfg_u.bn_d;
            const mix_tiles = rt * ct;
            const inj_tiles: usize = if (w_inj_ptr != 0) rows * 4 else 0;
            const total_tiles = mix_tiles + inj_tiles;
            if (mix_tiles == 0 or total_tiles > 65535) return false;
            var a: C.Args = .{};
            a.add(low_addr);
            a.add(w.weight.ptr);
            a.add(normed_addr);
            a.add(mixed_addr);
            a.add(w_inj_ptr);
            a.add(inj_out_ptr);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(d)));
            a.add(@as(i32, @intCast(k)));
            try C.launch.launch(f, .{
                .grid = .{ .x = @intCast(total_tiles), .y = 1, .z = 1 },
                .block = .{ .x = cfg_u.blk, .y = 1, .z = 1 },
                .shared = cfg_u.smem,
            }, g.backend.stream, &a);
            return true;
        }
        fn projectDirect(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor, act_mode: i32) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (x.rows == 0) return;
            if (act_mode == 0) {
                if (Fitq != void) if (w.fitq_index) |idx| {
                    const fq_eng = if (g.fitq) |*v| v else return error.Qwen4ProjectionShape;
                    return fq_eng.project(g.backend.stream, idx, x, y);
                };
            }
            if (g.canFastBf16(w, x)) {
                const y_addr = try y.buffer.at(y.offset);
                var multi: Bf16Multi = .{ .count = 1, .total_n = @intCast(w.params.n) };
                multi.p[0] = .{ .w = w.weight.ptr, .out = y_addr, .n = @intCast(w.params.n), .col_off = 0, .ldo = @intCast(y.width) };
                if (try g.launchBf16Multi(x, multi, y_addr, y.width, act_mode)) return;
                if (act_mode == 0 and g.bf16_vec_fn != null) {
                    return g.launchVecBf16(w, x, y_addr, @intCast(y.width));
                }
            }
            if (act_mode != 0) return error.Qwen4ProjectionShape;
            try g.projection.?.encode(g.backend.stream, p, try view(Projection.View, &x), raw(Projection.View, &w.weight), raw(Projection.View, &w.scales), raw(Projection.View, &w.biases), try view(Projection.View, &y));
        }
        fn flushPendingFqDown(g: *Self) !void {
            const p = g.pending_fq_down orelse return;
            g.pending_fq_down = null;
            try g.projectDirect(p.w, p.x, p.y, 0);
            if (p.low) |low| try g.hcActivationDirect(p.y, low, 4, false);
        }
        /// hc.up after a deferred FITQ hc.down + activation: down's tail feeds up's producer row (true: launched).
        fn tryFqDownActUp(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !bool {
            if (Fitq == void) return false;
            const pd = g.pending_fq_down orelse return false;
            const low = pd.low orelse return false;
            const iu = w.fitq_index orelse return false;
            const id = pd.w.fitq_index orelse return false;
            if (!sameTensor(x, low)) return false;
            const fq_eng = if (g.fitq) |*v| v else return false;
            if (!try fq_eng.projectDownActUp(g.backend.stream, id, iu, pd.x, pd.y, low, y)) return false;
            g.pending_fq_down = null;
            return true;
        }
        fn flushPendingProjs(g: *Self) !void {
            try g.flushPendingFqDown();
            if (g.pending_proj_n == 0) return;
            const n = g.pending_proj_n;
            const x = g.pending_proj_x.?;
            var items: [4]PendingProj = undefined;
            for (0..n) |i| items[i] = g.pending_projs[i];
            g.pending_proj_n = 0;
            g.pending_proj_x = null;

            if (n == 1) {
                return g.projectDirect(items[0].w, x, items[0].y, 0);
            }
            // Place wide parts (n >= 8) first and tiny parts (e.g. shared_router n=1) last so every wide part
            // starts on a 256-column aligned boundary and gets full vectorized stores!
            var multi: Bf16Multi = .{};
            var total_n: usize = 0;
            var out_idx: usize = 0;
            for (0..n) |i| {
                if (items[i].w.params.n >= 8) {
                    const y_addr = try items[i].y.buffer.at(items[i].y.offset);
                    multi.p[out_idx] = .{
                        .w = items[i].w.weight.ptr,
                        .out = y_addr,
                        .n = @intCast(items[i].w.params.n),
                        .col_off = 0,
                        .ldo = @intCast(items[i].y.width),
                    };
                    total_n += @intCast(items[i].w.params.n);
                    out_idx += 1;
                }
            }
            for (0..n) |i| {
                if (items[i].w.params.n < 8) {
                    const y_addr = try items[i].y.buffer.at(items[i].y.offset);
                    multi.p[out_idx] = .{
                        .w = items[i].w.weight.ptr,
                        .out = y_addr,
                        .n = @intCast(items[i].w.params.n),
                        .col_off = 0,
                        .ldo = @intCast(items[i].y.width),
                    };
                    total_n += @intCast(items[i].w.params.n);
                    out_idx += 1;
                }
            }
            multi.count = @intCast(out_idx);
            multi.total_n = @intCast(total_n);
            if (try g.launchBf16Multi(x, multi, 0, 0, 0)) return;
            for (0..n) |i| try g.projectDirect(items[i].w, x, items[i].y, 0);
        }
        fn flushPendingHcUp(g: *Self) !void {
            if (g.pending_hc_mix) |mix| {
                g.pending_hc_mix = null;
                if (!try g.launchHcUpMix(mix.low, mix.w, mix.normed, mix.mix_out, 0, 0)) {
                    return error.Qwen4ProjectionShape;
                }
            }
            const rec = g.pending_hc_up orelse return;
            g.pending_hc_up = null;
            try g.projectDirect(rec.w, rec.low, rec.dst, 0);
        }
        fn flushPendingHcInj(g: *Self) !void {
            const rec = g.pending_hc_inj orelse return;
            g.pending_hc_inj = null;
            try g.hcActivationDirect(rec.src, rec.dst, g.c.streams, true);
        }
        fn flushPendingMoeMix(g: *Self) !void {
            const rec = g.pending_moe_mix orelse return;
            g.pending_moe_mix = null;
            if (Fitq != void) if (g.fitq) |*v| {
                return v.finishDeferredMix(g.backend.stream, rec.y_f32_ptr, rec.shared_gate, rec.shared_out, rec.weights, rec.expert_out, rec.out);
            };
            return error.Qwen4RouterShape;
        }
        fn flushAllPending(g: *Self) !void {
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            try g.flushPendingHcInj();
            try g.flushPendingMoeMix();
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (x.rows == 0) return;
            if (g.pending_fq_down != null) {
                if (try g.tryFqDownActUp(w, x, y)) return;
                try g.flushPendingFqDown();
            }
            try g.flushPendingMoeMix();
            // Fuse immediate hc.inject [M, 4] = normed @ w_inj^T directly into pending (hc.up + hc.mix) launch!
            // Runs piggybacked on idle tail SMs of hc_up_mix, eliminating all 80 small_n_col launches at ~0 us cost!
            if (g.pending_hc_mix) |mix| {
                if (g.canFastBf16(w, x) and w.params.n == 4 and w.params.k == 4 * g.c.hidden and
                    sameTensor(x, mix.normed) and !tensorOverlaps(y, mix.low) and
                    !tensorOverlaps(y, mix.normed) and !tensorOverlaps(y, mix.mix_out))
                {
                    g.pending_hc_mix = null;
                    const y_addr = try y.buffer.at(y.offset);
                    if (try g.launchHcUpMix(mix.low, mix.w, mix.normed, mix.mix_out, w.weight.ptr, y_addr)) return;
                    // Should not happen since we checked eligibility before deferring, but handle cleanly:
                    if (!try g.launchHcUpMix(mix.low, mix.w, mix.normed, mix.mix_out, 0, 0)) return error.Qwen4ProjectionShape;
                    return g.projectDirect(w, x, y, 0);
                }
            }
            if (!g.canFastBf16(w, x) or w.params.n > 8192) {
                try g.flushPendingProjs();
                try g.flushPendingHcUp();
                // FITQ hc.down at one token: deferred so its launch can also run the activation and hc.up's rotation
                if (Fitq != void and g.fitq != null and w.fitq_index != null and x.rows == 1 and g.trace == null and
                    w.params.n == 256 and w.params.k == 4 * g.c.hidden and g.c.streams == 4)
                {
                    g.pending_fq_down = .{ .w = w, .x = x, .y = y };
                    return;
                }
                return g.projectDirect(w, x, y, 0);
            }
            // Defer hc.up so immediate hcMix fuses (hc.up + hc.mix) into ONE Tensor Core launch with 0 HBM `up` traffic!
            // At M >= 192 when cuBLASLt is available, cuBLASLt + fast hc_mix_vec beats native tc32 hc_up_mix on 180W/250W.
            if (g.canFastHc(x.rows) and g.c.streams == 4 and
                w.params.n == 4 * g.c.hidden and w.params.k == g.c.lowrank and
                @rem(w.params.k, 32) == 0 and g.c.hidden % 32 == 0 and g.hc_up_mix_16x8d_fn != null and
                (x.rows < 192 or !g.hasCublasLt()))
            {
                try g.flushPendingProjs();
                try g.flushPendingHcUp();
                g.pending_hc_up = .{ .w = w, .low = x, .dst = y };
                return;
            }
            try g.flushPendingHcUp();
            // Standalone small-N (e.g. hc.inject N=4) launches immediately if no prior same-X proj is queued.
            if (g.pending_proj_n == 0 and w.params.n <= 8) {
                return g.projectDirect(w, x, y, 0);
            }
            if (g.pending_proj_n > 0) {
                var compat = sameTensor(x, g.pending_proj_x.?) and !tensorOverlaps(y, x);
                if (compat) {
                    for (0..g.pending_proj_n) |j| {
                        if (tensorOverlaps(y, g.pending_projs[j].y)) {
                            compat = false;
                            break;
                        }
                    }
                }
                if (!compat) try g.flushPendingProjs();
            }
            g.pending_proj_x = x;
            g.pending_projs[g.pending_proj_n] = .{ .w = w, .y = y };
            g.pending_proj_n += 1;
            if (g.pending_proj_n == 4) {
                try g.flushPendingProjs();
            }
        }
        pub fn packProject(g: *Self, scratch: *Scratch, x: Tensor, matrices: []const Model.Matrix, out: Tensor) !void {
            if (x.rows == 0) return;
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            try g.flushPendingMoeMix();
            const out_addr = try out.buffer.at(out.offset);
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;

            const Pending = struct { src: u64 = 0, col: usize = 0, width: usize = 0 };
            var pending: [4]Pending = @splat(.{});
            var pending_n: usize = 0;

            var col: usize = 0;
            var i: usize = 0;
            while (i < matrices.len) {
                const m = matrices[i];
                const n0: usize = @intCast(m.params.n);
                if (x.width != m.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;

                // 1. Fused FITQ pair (shared RHT + A8 quant, strided direct output into `out`)
                if (Fitq != void and i + 1 < matrices.len and out.width % 4 == 0) {
                    if (m.fitq_index) |idx0| if (matrices[i + 1].fitq_index) |idx1| {
                        const fq_eng = if (g.fitq) |*v| v else return error.Qwen4ProjectionShape;
                        const n1: usize = @intCast(matrices[i + 1].params.n);
                        const a0 = out_addr + col * 2;
                        const a1 = out_addr + (col + n0) * 2;
                        if (x.width == matrices[i + 1].params.k and fq_eng.hasPair(idx0, idx1) and a0 % 8 == 0 and a1 % 8 == 0) {
                            try fq_eng.projectPair(g.backend.stream, idx0, idx1, x, a0, a1, @intCast(out.width));
                            col += n0 + n1;
                            i += 2;
                            continue;
                        }
                    };
                }

                // 2. Single FITQ strided direct output into `out`
                if (Fitq != void and out.width % 4 == 0) {
                    if (m.fitq_index) |idx0| {
                        const fq_eng = if (g.fitq) |*v| v else return error.Qwen4ProjectionShape;
                        const a0 = out_addr + col * 2;
                        if (a0 % 8 == 0) {
                            try fq_eng.projectStrided(g.backend.stream, idx0, x, a0, @intCast(out.width));
                            col += n0;
                            i += 1;
                            continue;
                        }
                    }
                }

                // 3. Fused multi-matrix exact BF16 direct strided projection into `out` (zero scratch, zero pack_cols, zero reduce!)
                //    Fuses (gdn.b, gdn.a), (qsa.k, qsa.v, qsa.index), and (ple.key, ple.value) into ONE launch sharing X!
                if (g.canFastBf16(m, x)) {
                    var multi: Bf16Multi = .{};
                    var take: usize = 0;
                    var span_cols: usize = 0;
                    while (i + take < matrices.len and take < 4) {
                        const mk = matrices[i + take];
                        if (mk.params.k != x.width or !g.canFastBf16(mk, x)) break;
                        const nk: usize = @intCast(mk.params.n);
                        multi.p[take] = .{
                            .w = mk.weight.ptr,
                            .out = 0,
                            .n = @intCast(nk),
                            .col_off = @intCast(col + span_cols),
                            .ldo = 0,
                        };
                        span_cols += nk;
                        take += 1;
                    }
                    multi.count = @intCast(take);
                    multi.total_n = @intCast(span_cols);
                    if (try g.launchBf16Multi(x, multi, out_addr, out.width, 0)) {
                        col += span_cols;
                        i += take;
                        continue;
                    }
                    if (g.bf16_vec_fn != null) {
                        try g.launchVecBf16(m, x, out_addr + col * 2, @intCast(out.width));
                        col += n0;
                        i += 1;
                        continue;
                    }
                }

                // 4. Project into scratch and batch-pack with a single GPU kernel launch
                const y = try scratch.take(x.rows, n0, .bf16);
                try g.projectDirect(m, x, y, 0);
                if (pending_n == 4) {
                    try g.flushPackCols(out_addr, x.rows, out.width, pending[0..pending_n]);
                    pending = @splat(.{});
                    pending_n = 0;
                }
                pending[pending_n] = .{ .src = try y.buffer.at(y.offset), .col = col, .width = n0 };
                pending_n += 1;
                col += n0;
                i += 1;
            }
            if (pending_n > 0) {
                try g.flushPackCols(out_addr, x.rows, out.width, pending[0..pending_n]);
            }
        }
        fn flushPackCols(g: *Self, out_addr: u64, rows: usize, dst_width: usize, parts: anytype) !void {
            const f = g.pack_cols_fn orelse return error.Qwen4ProjectionShape;
            var total: usize = 0;
            var vec8 = (out_addr % 16 == 0) and (dst_width % 8 == 0);
            var s: [4]u64 = @splat(0);
            var c: [4]i32 = @splat(0);
            var w: [4]i32 = @splat(0);
            for (parts, 0..) |pt, k| {
                s[k] = pt.src;
                c[k] = @intCast(pt.col);
                w[k] = @intCast(pt.width);
                total += pt.width;
                if (pt.src % 16 != 0 or pt.col % 8 != 0 or pt.width % 8 != 0) vec8 = false;
            }
            if (total == 0) return;
            const units = if (vec8) total / 8 else total;
            var a: C.Args = .{};
            a.add(out_addr);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(dst_width)));
            for (0..4) |k| {
                a.add(s[k]);
                a.add(c[k]);
                a.add(w[k]);
            }
            a.add(@as(i32, if (vec8) 1 else 0));
            try C.launch.launch(f, .{
                .grid = .{ .x = @intCast((units + 255) / 256), .y = @intCast(rows) },
                .block = .{ .x = 256 },
            }, g.backend.stream, &a);
        }
        pub fn broadcastEmbed(g: *Self, src: Tensor, dst: Tensor, hidden: usize, streams: usize) !void {
            if (src.rows == 0 or hidden == 0 or streams == 0) return;
            try g.flushAllPending();
            const f = g.broadcast_fn orelse return error.Qwen4ProjectionShape;
            const src_addr = try src.buffer.at(src.offset);
            const dst_addr = try dst.buffer.at(dst.offset);
            const vec8 = (src_addr % 16 == 0) and (dst_addr % 16 == 0) and (hidden % 8 == 0);
            const total = src.rows * streams * (if (vec8) hidden / 8 else hidden);
            var a: C.Args = .{};
            a.add(src_addr);
            a.add(dst_addr);
            a.add(@as(i32, @intCast(src.rows)));
            a.add(@as(i32, @intCast(hidden)));
            a.add(@as(i32, @intCast(streams)));
            a.add(@as(i32, if (vec8) 1 else 0));
            try C.launch.launch(f, .{
                .grid = .{ .x = @intCast((total + 255) / 256) },
                .block = .{ .x = 256 },
            }, g.backend.stream, &a);
        }
        pub fn canFastHc(g: *const Self, rows: usize) bool {
            return g.trace == null and g.hc != null and g.hc.?.hasFast() and rows > 0 and rows <= @import("cuda_hc.zig").max_fast_rows;
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            try g.flushAllPending();
            if (g.canFastHc(x.rows)) {
                return g.hc.?.hcNormSinglePass(g.backend.stream, x.rows, eps, try view(Hc.View, &x), raw(Hc.View, &n.buffer), try view(Hc.View, &y));
            }
            const p: @import("hc_layout.zig").Call = .{ .rows = x.rows, .eps = eps };
            try g.hc.?.encode(g.backend.stream, .sum, p, &.{ try view(Hc.View, &x), try view(Hc.View, &sums) });
            try g.hc.?.encode(g.backend.stream, .norm, p, &.{ try view(Hc.View, &x), try view(Hc.View, &sums), raw(Hc.View, &n.buffer), try view(Hc.View, &y) });
        }
        fn hcActivationDirect(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            if (g.canFastHc(x.rows) and streams == g.c.streams) {
                return g.hc.?.hcActivationVec(g.backend.stream, x.rows, x.width, injection, try view(Hc.View, &x), try view(Hc.View, &y));
            }
            try g.activation.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, &x), try view(Activation.View, &y));
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            if (g.pending_fq_down) |*pd| {
                if (pd.low == null and !injection and streams == 4 and sameTensor(x, pd.y) and x.width == 256 and x.rows == 1) {
                    pd.low = y;
                    return;
                }
                try g.flushPendingFqDown();
            }
            // 1. Fuse hc_act (S=4, injection=false) directly into the epilogue of pending hc.down for M < 32
            //    (or when cuBLASLt is unavailable). For M >= 32, cuBLASLt + hc_act_vec beats Split-K TC by 1.16-1.44x!
            if (!injection and streams == 4 and g.trace == null and g.pending_proj_n == 1 and
                sameTensor(x, g.pending_projs[0].y) and x.width >= 16)
            {
                const proj_x = g.pending_proj_x.?;
                const proj_w = g.pending_projs[0].w;
                const use_sep32_hc = proj_w.params.n == 256 and proj_x.width >= 4096 and proj_x.width % 64 == 0 and
                    g.bf16_tc64_32x64_sep_fn != null and g.bf16_sk_reduce_fn != null and
                    x.rows >= 17 and (x.rows <= 32 or (x.rows == 64 and g.bf16_sm_count >= 100));
                const use_lt = !use_sep32_hc and x.rows >= 17 and proj_w.params.n >= 128 and proj_x.width >= 256 and
                    g.canCublasLtSafe(x.rows, @intCast(proj_w.params.n), proj_x.width, @intCast(proj_w.params.n));
                if (!use_lt and proj_x.width >= 32 and proj_x.width % 32 == 0 and g.canFastBf16(proj_w, proj_x)) {
                    g.pending_proj_n = 0;
                    g.pending_proj_x = null;
                    return g.projectDirect(proj_w, proj_x, y, 1);
                }
            }
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            try g.flushPendingMoeMix();
            // 2. Defer hc_act (S=4, injection=true) so writeback / writebackNormFused fuses it in registers!
            //    Eliminates 80 qwen4_hc_act_vec launches!
            if (injection and streams == 4 and g.canFastHc(x.rows) and x.width == 4) {
                try g.flushPendingHcInj();
                g.pending_hc_inj = .{ .src = x, .dst = y };
                return;
            }
            try g.hcActivationDirect(x, y, streams, injection);
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, sums: Tensor) !void {
            try g.flushPendingProjs();
            try g.flushPendingMoeMix();
            if (g.pending_hc_up) |rec| {
                if (sameTensor(up, rec.dst)) {
                    g.pending_hc_up = null;
                    // Check if eligible for fused hc_up_mix; if so, defer 1 call to piggyback immediate hc.inject!
                    const d = g.c.hidden;
                    const k = rec.low.width;
                    const low_addr = try rec.low.buffer.at(rec.low.offset);
                    const x_addr = try x.buffer.at(x.offset);
                    const y_addr = try y.buffer.at(y.offset);
                    const has_fn = if (x.rows <= 16) g.hc_up_mix_16x8d_fn != null else if (x.rows <= 96) g.hc_up_mix_32x16d_fn != null else g.hc_up_mix_64x32d_fn != null;
                    if (g.c.streams == 4 and k % 32 == 0 and d % 32 == 0 and has_fn and
                        ((low_addr | x_addr | y_addr | rec.w.weight.ptr) % 16 == 0) and x.rows <= 8192)
                    {
                        if (g.pending_hc_mix != null) try g.flushPendingHcUp();
                        g.pending_hc_mix = .{ .w = rec.w, .low = rec.low, .normed = x, .mix_out = y };
                        return;
                    }
                    try g.projectDirect(rec.w, rec.low, rec.dst, 0);
                } else {
                    try g.flushPendingHcUp();
                }
            } else if (g.pending_hc_mix != null) {
                try g.flushPendingHcUp();
            }
            if (g.canFastHc(x.rows)) {
                return g.hc.?.hcMixSinglePass(g.backend.stream, x.rows, try view(Hc.View, &up), try view(Hc.View, &x), try view(Hc.View, &y));
            }
            try g.hc.?.encode(g.backend.stream, .mix, .{ .rows = x.rows }, &.{ try view(Hc.View, &up), try view(Hc.View, &x), try view(Hc.View, &y), try view(Hc.View, &sums) });
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            var gate = injection;
            var apply_inj = false;
            if (g.pending_hc_inj) |rec| {
                if (sameTensor(injection, rec.dst) and g.canFastHc(x.rows)) {
                    g.pending_hc_inj = null;
                    gate = rec.src;
                    apply_inj = true;
                } else {
                    try g.flushPendingHcInj();
                }
            }
            if (g.pending_moe_mix) |mm| {
                if (sameTensor(branch, mm.out) and g.canFastHc(x.rows) and g.hc.?.hasMoeMixWriteback()) {
                    const sh_addr = try mm.shared_out.buffer.at(mm.shared_out.offset);
                    const x_addr = try x.buffer.at(x.offset);
                    const y_addr = try y.buffer.at(y.offset);
                    if (((sh_addr | x_addr | y_addr) & 15) == 0) {
                        g.pending_moe_mix = null;
                        return g.hc.?.moeMixWritebackVec(
                            g.backend.stream,
                            x.rows,
                            g.rounding == .hf,
                            apply_inj,
                            mm.y_f32_ptr,
                            try view(Hc.View, &mm.weights),
                            try view(Hc.View, &mm.shared_out),
                            try view(Hc.View, &mm.shared_gate),
                            try view(Hc.View, &x),
                            try view(Hc.View, &gate),
                            try view(Hc.View, &y),
                        );
                    }
                }
                try g.flushPendingMoeMix();
            }
            if (g.canFastHc(x.rows)) {
                return g.hc.?.hcWritebackVecFlags(g.backend.stream, x.rows, g.rounding == .hf, apply_inj, try view(Hc.View, &x), try view(Hc.View, &branch), try view(Hc.View, &gate), try view(Hc.View, &y));
            }
            try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding }, .{ try view(Pointwise.View, &x), try view(Pointwise.View, &branch), try view(Pointwise.View, &gate), try view(Pointwise.View, &y) });
        }
        pub fn writebackNormFused(g: *Self, n: Model.Norm, h_in: Tensor, branch: Tensor, injection: Tensor, h_out: Tensor, norm_out: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            var gate = injection;
            var apply_inj = false;
            if (g.pending_hc_inj) |rec| {
                if (sameTensor(injection, rec.dst)) {
                    g.pending_hc_inj = null;
                    gate = rec.src;
                    apply_inj = true;
                } else {
                    try g.flushPendingHcInj();
                }
            }
            if (g.pending_moe_mix) |mm| {
                if (sameTensor(branch, mm.out) and g.canFastHc(h_in.rows) and g.hc.?.hasMoeMixWriteback()) {
                    const sh_addr = try mm.shared_out.buffer.at(mm.shared_out.offset);
                    const hi_addr = try h_in.buffer.at(h_in.offset);
                    const ho_addr = try h_out.buffer.at(h_out.offset);
                    const no_addr = try norm_out.buffer.at(norm_out.offset);
                    if (((sh_addr | hi_addr | ho_addr | no_addr | n.buffer.ptr) & 15) == 0) {
                        g.pending_moe_mix = null;
                        return g.hc.?.moeMixWritebackNormFused(
                            g.backend.stream,
                            h_in.rows,
                            eps,
                            g.rounding == .hf,
                            apply_inj,
                            mm.y_f32_ptr,
                            try view(Hc.View, &mm.weights),
                            try view(Hc.View, &mm.shared_out),
                            try view(Hc.View, &mm.shared_gate),
                            try view(Hc.View, &h_in),
                            try view(Hc.View, &gate),
                            raw(Hc.View, &n.buffer),
                            try view(Hc.View, &h_out),
                            try view(Hc.View, &norm_out),
                        );
                    }
                }
                try g.flushPendingMoeMix();
            }
            return g.hc.?.hcWritebackNormFusedFlags(
                g.backend.stream,
                h_in.rows,
                eps,
                g.rounding == .hf,
                apply_inj,
                try view(Hc.View, &h_in),
                try view(Hc.View, &branch),
                try view(Hc.View, &gate),
                raw(Hc.View, &n.buffer),
                try view(Hc.View, &h_out),
                try view(Hc.View, &norm_out),
            );
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            try g.flushPendingProjs();
            try g.flushPendingHcUp();
            try g.flushPendingMoeMix();
            if (g.canFastHc(gate.rows)) {
                return g.hc.?.denseActVec(g.backend.stream, gate.rows, gate.width, try view(Hc.View, &gate), try view(Hc.View, &up), try view(Hc.View, &y));
            }
            try g.hc.?.encode(g.backend.stream, .act, .{ .rows = gate.rows, .width = gate.width }, &.{ try view(Hc.View, &gate), try view(Hc.View, &up), try view(Hc.View, &y) });
        }
        fn range(g: *Self, b: C.DeviceBuffer, offset: usize, len: usize) !core.weight_only.Range {
            if (b.d != g.backend.driver) return error.Qwen4DeviceContext;
            if (offset > b.len or len > b.len - offset) return error.Qwen4StateRange;
            return .{ .address = try std.math.add(usize, @intCast(b.ptr), offset), .len = len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            const buffer = if (@TypeOf(v.buffer) == C.DeviceBuffer) v.buffer else v.buffer.*;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), .{ .buffer = buffer, .offset = v.offset }, rows, width, element, first);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
            const l = state.layout.layers[layer];
            const cs = try state.current(l.conv);
            const input = try state.current(l.recurrent);
            const out = try state.rowSpan(l.recurrent);
            const final_only = (@hasField(@TypeOf(state.*), "final_only") and state.final_only) or
                (@hasField(@TypeOf(state.*), "direct_end_frame") and state.direct_end_frame);
            const p: @import("cuda_gdn.zig").Params = .{
                .rows = x.rows,
                .keys = g.c.key_heads,
                .values = g.c.value_heads,
                .eps = g.c.eps,
                .gate = if (g.c.gate == .silu) .silu else .sigmoid,
                .row_stride = state.layout.state_bytes,
                .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16),
                .final_only = final_only,
            };
            const ranges = [10]core.weight_only.Range{
                try g.range(x.buffer, x.offset, try x.bytes()),          try g.range(cs.buffer, cs.offset, cs.len),    try g.range(w.conv, 0, w.conv.len),               try g.range(input.buffer, input.offset, input.len),
                try g.range(w.alog, 0, w.alog.len),                      try g.range(w.dt, 0, w.dt.len),               try g.range(w.norm.buffer, 0, w.norm.buffer.len), try g.range(y.buffer, y.offset, try y.bytes()),
                try g.range(sums.buffer, sums.offset, try sums.bytes()), try g.range(out.buffer, out.offset, out.len),
            };
            const conv_dest = try state.rowSpan(l.conv);
            if (g.trace == null and g.gdn.?.fast_mod != null) {
                try g.gdn.?.encodeWithConv(g.backend.stream, p, ranges, try g.range(conv_dest.buffer, conv_dest.offset, conv_dest.len));
            } else {
                try g.gdn.?.encode(g.backend.stream, p, ranges);
                try @import("cuda_gdn.zig").saveConv(g.backend, p, conv_dest, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs);
            }
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        pub fn deltaBatched(g: *Self, w: Model.Linear, lanes_dev_ptr: u64, num_lanes: usize, max_rows: usize) !void {
            const p: @import("cuda_gdn.zig").Params = .{
                .rows = max_rows,
                .keys = g.c.key_heads,
                .values = g.c.value_heads,
                .eps = g.c.eps,
                .gate = if (g.c.gate == .silu) .silu else .sigmoid,
                .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16),
            };
            try g.gdn.?.encodeBatched(
                g.backend.stream,
                lanes_dev_ptr,
                num_lanes,
                max_rows,
                p,
                try g.range(w.conv, 0, w.conv.len),
                try g.range(w.alog, 0, w.alog.len),
                try g.range(w.dt, 0, w.dt.len),
                try g.range(w.norm.buffer, 0, w.norm.buffer.len),
            );
        }
        fn stateView(v: anytype) Tensor {
            return .{ .buffer = v.buffer, .offset = v.offset, .rows = 1, .width = (v.len + 3) / 4, .kind = .f32 };
        }
        fn encodeOutputGate(g: *Self, attn: Attention.View, x: Tensor, qn: *const C.DeviceBuffer, y: Tensor) !void {
            var done: usize = 0;
            while (done < x.rows) {
                const take = @min(x.rows - done, @as(usize, 128));
                const attn_off = attn.offset + done * y.width * 2;
                const attn_len = take * y.width * 2;
                const x_sub = try x.subRows(done, take);
                const y_sub = try y.subRows(done, take);
                try g.pointwise.?.encode(g.backend.stream, .{
                    .rows = @intCast(take),
                    .hidden = @intCast(y.width),
                    .streams = 1,
                    .op = .output_gate,
                    .round_mid = g.rounding,
                    .gate_stride = @intCast(x.width),
                    .gate_dim = 256,
                }, .{
                    .{ .buffer = attn.buffer, .offset = attn_off, .len = attn_len },
                    try view(Pointwise.View, &x_sub),
                    raw(Pointwise.View, qn),
                    try view(Pointwise.View, &y_sub),
                });
                done += take;
            }
        }
        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = g.c.eps, .gate = false, .media = state.media_ptr, .media_n = state.media_n, .media_delta = state.media_delta };
            const z = try @import("cuda_attention.zig").sizes(geometry, p);
            const l = state.layout.layers[layer];
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            var buffers: [23]C.DeviceBuffer = undefined;
            var views: [23]Attention.View = undefined;
            for ([_]usize{ 1, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 }) |i| {
                const span = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = try span.bytes() };
            }
            buffers[0] = x.buffer;
            views[0] = try view(Attention.View, &x);
            buffers[2] = w.qn.buffer;
            buffers[3] = w.kn.buffer;
            buffers[4] = w.iqn.buffer;
            buffers[5] = w.ikn.buffer;
            buffers[6] = g.rope.?;
            for (2..7) |i| views[i] = raw(Attention.View, &buffers[i]);
            const kv = [_]@import("state.zig").State(B).View{ try state.kv(l.key), try state.kv(l.value), try state.kv(l.index), try state.kv(l.pooled) };
            for (kv, [_]usize{ 8, 9, 11, 12 }) |span, i| {
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = span.len };
            }
            if (state.layout.kv_format == .int8) {
                const ks = try state.kv(l.key_scale);
                const vs = try state.kv(l.value_scale);
                var ks_buf = ks.buffer;
                var vs_buf = vs.buffer;
                if (g.trace == null) {
                    if ((p.start + p.rows) / geometry.ratio > geometry.top) {
                        const start: i32 = @intCast(state.base_pos);
                        try g.backend.write(buffers[1], views[1].offset, std.mem.asBytes(&start));
                    }
                    try g.attention.?.encodeInt8Pos(
                        g.backend.stream,
                        geometry,
                        p,
                        views,
                        .{ .buffer = &ks_buf, .offset = ks.offset, .len = ks.len },
                        .{ .buffer = &vs_buf, .offset = vs.offset, .len = vs.len },
                    );
                } else {
                    const start: i32 = @intCast(state.base_pos);
                    try g.backend.write(buffers[1], views[1].offset, std.mem.asBytes(&start));
                    try g.attention.?.encodeInt8(
                        g.backend.stream,
                        geometry,
                        p,
                        views,
                        .{ .buffer = &ks_buf, .offset = ks.offset, .len = ks.len },
                        .{ .buffer = &vs_buf, .offset = vs.offset, .len = vs.len },
                    );
                }
            } else {
                const start: i32 = @intCast(state.base_pos);
                try g.backend.write(buffers[1], views[1].offset, std.mem.asBytes(&start));
                try g.attention.?.encode(g.backend.stream, geometry, p, views);
            }
            if (g.trace != null) {
                try g.note(layer, "self_attn", "rotary_frequencies", views[6], 1, @max(@as(usize, 1), g.c.rotary / 2), .f32, 0);
                try g.note(layer, "self_attn", "position_base", views[1], 1, 1, .i32, 0);
                try g.note(layer, "self_attn", "query", views[7], x.rows, g.c.heads * 256, .bf16, 0);
                var key = views[8];
                key.offset += state.base_pos * g.c.kv_heads * 256 * 2;
                try g.note(layer, "self_attn", "key", key, x.rows, g.c.kv_heads * 256, .bf16, 0);
                var value = views[9];
                value.offset += state.base_pos * g.c.kv_heads * 256 * 2;
                try g.note(layer, "self_attn", "value", value, x.rows, g.c.kv_heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "index_query", views[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
                const plan = try @import("attention_plan.zig").Plan.init(geometry, p);
                for (0..plan.pool_count) |i| {
                    var pooled = views[12];
                    pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                    try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                }
                for (0..x.rows) |r| if (plan.complete[r] > 0) {
                    var scores = views[13];
                    scores.offset += r * z.score_stride * 4;
                    try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
                };
                try g.note(layer, "self_attn", "parts_output", views[17], x.rows, g.c.heads * z.chunks * 256, .f32, 0);
                try g.note(layer, "self_attn", "parts_max", views[18], x.rows, g.c.heads * z.chunks, .f32, 0);
                try g.note(layer, "self_attn", "parts_denominator", views[19], x.rows, g.c.heads * z.chunks, .f32, 0);
                try g.note(layer, "self_attn", "attention", views[20], x.rows, y.width, .bf16, 0);
            }
            try g.encodeOutputGate(views[20], x, &w.qn.buffer, y);
        }
        pub fn indexedInt8Batched(
            g: *Self,
            scratch: *Scratch,
            w: Model.Indexed,
            batch: @import("cuda_attention.zig").BatchInfo,
            capacity: usize,
            lp6_ptr: u64,
            li_ptr: u64,
            num_lanes: usize,
            x: Tensor,
            y: Tensor,
        ) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const p: @import("cuda_attention.zig").Call = .{ .rows = batch.total_rows, .start = 0, .capacity = capacity, .eps = g.c.eps, .gate = false };
            const z = try @import("cuda_attention.zig").sizes(geometry, p);
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            var buffers: [23]C.DeviceBuffer = undefined;
            var views: [23]Attention.View = undefined;
            for ([_]usize{ 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 }) |i| {
                const span = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = try span.bytes() };
            }
            buffers[0] = x.buffer;
            views[0] = try view(Attention.View, &x);
            buffers[2] = w.qn.buffer;
            buffers[3] = w.kn.buffer;
            buffers[4] = w.iqn.buffer;
            buffers[5] = w.ikn.buffer;
            buffers[6] = g.rope.?;
            for (2..7) |i| views[i] = raw(Attention.View, &buffers[i]);
            // Unused slots 1, 8, 9, 11, 12 are skipped by encodeInt8Batched (read from LP6/LI).
            inline for (.{ 1, 8, 9, 11, 12 }) |i| {
                buffers[i] = x.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = 0, .len = 0 };
            }
            try g.attention.?.encodeInt8Batched(g.backend.stream, geometry, batch, capacity, g.c.eps, false, lp6_ptr, li_ptr, num_lanes, views, g.media_base, g.media_stride);
            try g.encodeOutputGate(views[20], x, &w.qn.buffer, y);
        }
        pub fn ple(g: *Self, scratch: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            const tail = try state.current(l.ple);
            const kept = try state.rowSpan(l.ple);
            const sums = try scratch.take(h.rows, g.c.streams, .f32);
            const final_only = (@hasField(@TypeOf(state.*), "final_only") and state.final_only) or
                (@hasField(@TypeOf(state.*), "direct_end_frame") and state.direct_end_frame);
            const buffers = [_]C.DeviceBuffer{ projections.buffer, h.buffer, w.key_norm.buffer, w.query_norm.buffer, w.conv_norm.buffer, gated.buffer, normed.buffer, sums.buffer, w.conv, tail.buffer, cin.buffer, kept.buffer };
            var views: [12]Ple.View = undefined;
            for (&views, &buffers) |*v, *b| v.* = raw(Ple.View, b);
            views[0] = try view(Ple.View, &projections);
            views[1] = try view(Ple.View, &h);
            views[5] = try view(Ple.View, &gated);
            views[6] = try view(Ple.View, &normed);
            views[7] = try view(Ple.View, &sums);
            views[10] = try view(Ple.View, &cin);
            views[9] = .{ .buffer = &buffers[9], .offset = tail.offset, .len = tail.len };
            views[11] = .{ .buffer = &buffers[11], .offset = kept.offset, .len = kept.len };
            if (final_only and g.trace == null) {
                try g.lexical.?.encodeFinalOnly(g.backend, h.rows, views);
            } else {
                try g.lexical.?.encode(g.backend, h.rows, views, state.layout.state_bytes);
            }
        }
        pub fn pleBatched(g: *Self, w: Model.Ple, lanes_dev_ptr: u64, num_lanes: usize, max_rows: usize) !void {
            try g.lexical.?.encodeBatched(
                g.backend.stream,
                lanes_dev_ptr,
                num_lanes,
                max_rows,
                raw(Ple.View, &w.key_norm.buffer),
                raw(Ple.View, &w.query_norm.buffer),
                raw(Ple.View, &w.conv_norm.buffer),
                raw(Ple.View, &w.conv),
            );
        }
    };
}
