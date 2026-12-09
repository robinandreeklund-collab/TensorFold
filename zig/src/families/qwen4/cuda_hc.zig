//! Qwen4 HC and dense activation use the existing Flash Next CUDA image with geometry-checked arguments,
//! plus optional single-pass / 128-bit vectorized fused HC entrypoints from qwen4_hc.cu.
const std = @import("std");
const layout = @import("hc_layout.zig");
const wo = @import("core").weight_only;

pub const max_fast_rows: usize = 2048;

pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const names = [_][:0]const u8{ "fn_hc_writeback0", "fn_hc_normalize_cols", "fn_hc_dense_mix8", "fn_shared_swiglu" };
        pub const fast_names = [_][:0]const u8{
            "qwen4_hc_norm_single",
            "qwen4_hc_mix_vec",
            "qwen4_hc_writeback_vec",
            "qwen4_hc_writeback_norm_fused",
            "qwen4_hc_act_vec",
            "qwen4_dense_act_vec",
        };
        pub const View = struct { buffer: *const cuda.DeviceBuffer, offset: usize = 0, len: usize };
        module: cuda.Module,
        f: [4]cuda.Function = undefined,
        geometry: layout.Geometry,
        dense_bound: bool = false,
        dense_repeat: u32 = 0,
        fast: ?[fast_names.len]cuda.Function = null,
        moe_mix_wb_norm_fn: ?cuda.Function = null,
        moe_mix_wb_vec_fn: ?cuda.Function = null,

        pub fn load(d: *const cuda.Driver, image: []const u8, geometry: layout.Geometry) !Self {
            try geometry.validate();
            var out: Self = .{ .module = try cuda.Module.load(d, image), .geometry = geometry };
            errdefer out.module.unload();
            for (names, 0..) |name, i| {
                out.f[i] = try out.module.function(name);
                if (try out.f[i].attribute(.max_threads_per_block) < 256) return error.Qwen4HcThreads;
            }
            return out;
        }

        /// The caller retains this function's module until every queued HC use drains.
        pub fn bindDense(k: *Self, function: cuda.Function) !void {
            if (function.d != k.module.d) return error.Qwen4HcContext;
            if (try function.attribute(.max_threads_per_block) < 256) return error.Qwen4HcThreads;
            k.f[3] = function;
            k.dense_bound = true;
        }

        /// Bind the fused / vectorized HC entrypoints from the loaded qwen4_hc module.
        /// The caller retains `module` until every queued HC use drains.
        pub fn bindFast(k: *Self, module: *const cuda.Module) !void {
            if (module.d != k.module.d) return error.Qwen4HcContext;
            var fns: [fast_names.len]cuda.Function = undefined;
            for (fast_names, 0..) |name, i| {
                fns[i] = try module.function(name);
                if (try fns[i].attribute(.max_threads_per_block) < 256) return error.Qwen4HcThreads;
            }
            k.fast = fns;
            k.moe_mix_wb_norm_fn = module.function("qwen4_moe_mix_hc_writeback_norm_fused") catch null;
            k.moe_mix_wb_vec_fn = module.function("qwen4_moe_mix_hc_writeback_vec") catch null;
        }

        pub fn hasFast(k: *const Self) bool {
            return k.fast != null;
        }

        pub fn hasMoeMixWriteback(k: *const Self) bool {
            return k.moe_mix_wb_norm_fn != null and k.moe_mix_wb_vec_fn != null;
        }

        pub fn close(k: *Self, s: cuda.Stream) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            try s.synchronize();
            k.module.unload();
            k.* = undefined;
        }

        fn checkView(s: cuda.Stream, v: View, min_bytes: usize, align_to: usize) !wo.Range {
            if (v.buffer.d != s.d) return error.Qwen4HcContext;
            if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset or v.len < min_bytes) return error.Qwen4HcBuffer;
            const address = try std.math.add(usize, @intCast(v.buffer.ptr), v.offset);
            if (address == 0) return error.Qwen4HcBuffer;
            if (address % align_to != 0) return error.Qwen4HcAlignment;
            _ = try std.math.add(usize, address, v.len);
            return .{ .address = address, .len = v.len };
        }

        fn overlaps(a: wo.Range, b: wo.Range) bool {
            return if (a.address <= b.address) b.address - a.address < a.len else a.address - b.address < b.len;
        }

        pub fn encode(k: *const Self, s: cuda.Stream, op: layout.Op, p: layout.Call, views: []const View) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            if (views.len > 4) return error.Qwen4HcBuffer;
            var ranges: [4]wo.Range = undefined;
            var a: cuda.Args = .{};
            for (views, 0..) |v, i| {
                if (v.buffer.d != s.d) return error.Qwen4HcContext;
                if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset) return error.Qwen4HcBuffer;
                const address = try std.math.add(usize, @intCast(v.buffer.ptr), v.offset);
                ranges[i] = .{ .address = address, .len = v.len };
                a.add(@as(u64, @intCast(address)));
            }
            try layout.validate(k.geometry, p, op, ranges[0..views.len]);
            const d = k.geometry.hidden;
            const streams = k.geometry.streams;
            var configuration: cuda.Config = .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } };
            switch (op) {
                .sum => {
                    a.add(@as(c_int, @intCast(d)));
                    a.add(@as(c_int, @intCast(streams)));
                    configuration.grid = .{ .x = @intCast(p.rows), .y = @intCast(d / 256) };
                },
                .norm => {
                    a.add(p.eps);
                    a.add(@as(c_int, @intCast(d)));
                    a.add(@as(c_int, @intCast(streams)));
                    configuration.grid = .{ .x = @intCast(p.rows), .y = @intCast(streams), .z = @intCast(d / 256) };
                },
                .mix => {
                    a.add(@as(c_int, @intCast(d)));
                    a.add(@as(c_int, @intCast(streams)));
                    configuration.grid = .{ .x = @intCast(p.rows), .y = @intCast((d / 32 + 7) / 8) };
                },
                .act => {
                    a.add(@as(c_int, @intCast(p.width)));
                    if (k.dense_bound) a.add(k.dense_repeat);
                    configuration.grid = .{ .x = @intCast(p.rows), .y = @intCast((p.width + 255) / 256) };
                },
            }
            try cuda.launch.launch(k.f[@backingInt(op)], configuration, s, &a);
        }

        /// Single-pass RMSNorm over [rows, streams, hidden] without intermediate global `sums` buffer.
        pub fn hcNormSinglePass(k: *const Self, s: cuda.Stream, rows: usize, eps: f32, x: View, scale: View, out: View) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            const fns = k.fast orelse return error.Qwen4HcFastNotBound;
            if (rows == 0 or rows > max_fast_rows or !std.math.isFinite(eps) or eps <= 0) return error.Qwen4HcShape;
            const d = k.geometry.hidden;
            const streams = k.geometry.streams;
            const wide_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams * d), 2);
            const scale_bytes = try std.math.mul(usize, streams * d, 4);
            const xr = try checkView(s, x, wide_bytes, 2);
            const sr = try checkView(s, scale, scale_bytes, 4);
            const yr = try checkView(s, out, wide_bytes, 2);
            if (overlaps(yr, xr) or overlaps(yr, sr)) return error.Qwen4HcAlias;
            var a: cuda.Args = .{};
            a.add(@as(u64, @intCast(xr.address)));
            a.add(@as(u64, @intCast(sr.address)));
            a.add(@as(u64, @intCast(yr.address)));
            a.add(eps);
            a.add(@as(c_int, @intCast(d)));
            a.add(@as(c_int, @intCast(streams)));
            try cuda.launch.launch(fns[0], .{ .grid = .{ .x = @intCast(rows), .y = @intCast(streams) }, .block = .{ .x = 256 } }, s, &a);
        }

        /// Single-pass vectorized 4-stream HC mix without unused global XSM writes.
        pub fn hcMixSinglePass(k: *const Self, s: cuda.Stream, rows: usize, up: View, normed: View, out: View) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            const fns = k.fast orelse return error.Qwen4HcFastNotBound;
            if (rows == 0 or rows > max_fast_rows) return error.Qwen4HcShape;
            const d = k.geometry.hidden;
            const streams = k.geometry.streams;
            const wide_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams * d), 2);
            const out_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, d), 2);
            const ur = try checkView(s, up, wide_bytes, 2);
            const nr = try checkView(s, normed, wide_bytes, 2);
            const yr = try checkView(s, out, out_bytes, 2);
            if (overlaps(yr, ur) or overlaps(yr, nr)) return error.Qwen4HcAlias;
            const ptr_or = ur.address | nr.address | yr.address;
            var block_x: u32 = 256;
            var grid_y: u32 = @intCast((d + 255) / 256);
            if (rows >= 32 and (d & 7) == 0 and (ptr_or & 15) == 0) {
                const bx: usize = if (d <= 1024) 64 else 256;
                const gy = (d / 8 + bx - 1) / bx;
                if (gy * bx * 4 < d) {
                    block_x = @intCast(bx);
                    grid_y = @intCast(gy);
                }
            } else if ((d & 1) == 0 and (ptr_or & 3) == 0) {
                const bx: usize = if (rows >= 8) 256 else 128;
                const gy = (d / 2 + bx - 1) / bx;
                if (gy * bx < d) {
                    block_x = @intCast(bx);
                    grid_y = @intCast(gy);
                }
            }
            var a: cuda.Args = .{};
            a.add(@as(u64, @intCast(ur.address)));
            a.add(@as(u64, @intCast(nr.address)));
            a.add(@as(u64, @intCast(yr.address)));
            a.add(@as(c_int, @intCast(d)));
            a.add(@as(c_int, @intCast(streams)));
            try cuda.launch.launch(fns[1], .{ .grid = .{ .x = @intCast(rows), .y = grid_y }, .block = .{ .x = block_x } }, s, &a);
        }

        /// Vectorized multi-stream branch writeback (reads `branch` once across all streams; supports in-place `out == x`).
        pub fn hcWritebackVec(k: *const Self, s: cuda.Stream, rows: usize, round_mid: bool, x: View, branch: View, gate: View, out: View) !void {
            return k.hcWritebackVecFlags(s, rows, round_mid, false, x, branch, gate, out);
        }

        /// Vectorized multi-stream branch writeback with optional fused injection activation (`apply_inj_act`).
        pub fn hcWritebackVecFlags(k: *const Self, s: cuda.Stream, rows: usize, round_mid: bool, apply_inj_act: bool, x: View, branch: View, gate: View, out: View) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            const fns = k.fast orelse return error.Qwen4HcFastNotBound;
            if (rows == 0 or rows > max_fast_rows) return error.Qwen4HcShape;
            const d = k.geometry.hidden;
            const streams = k.geometry.streams;
            const wide_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams * d), 2);
            const branch_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, d), 2);
            const gate_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams), 2);
            const xr = try checkView(s, x, wide_bytes, 2);
            const br = try checkView(s, branch, branch_bytes, 2);
            const gr = try checkView(s, gate, gate_bytes, 2);
            const yr = try checkView(s, out, wide_bytes, 2);
            const exact_inplace = yr.address == xr.address and yr.len == xr.len;
            if ((!exact_inplace and overlaps(yr, xr)) or overlaps(yr, br) or overlaps(yr, gr)) return error.Qwen4HcAlias;
            const aligned16 = ((xr.address | br.address | yr.address) & 15) == 0;
            var block_x: u32 = 256;
            var grid_y: u32 = @intCast((d + 255) / 256);
            if ((d & 7) == 0 and aligned16) {
                const bx: usize = if (rows < 16 and d >= 512) 64 else 256;
                const gy = (d / 8 + bx - 1) / bx;
                if (gy * bx < d) {
                    block_x = @intCast(bx);
                    grid_y = @intCast(gy);
                }
            }
            var a: cuda.Args = .{};
            a.add(@as(u64, @intCast(xr.address)));
            a.add(@as(u64, @intCast(br.address)));
            a.add(@as(u64, @intCast(gr.address)));
            a.add(@as(u64, @intCast(yr.address)));
            a.add(@as(c_int, @intCast(d)));
            a.add(@as(c_int, @intCast(streams)));
            const flags: c_int = @as(c_int, @intFromBool(round_mid)) | (if (apply_inj_act) @as(c_int, 2) else 0);
            a.add(flags);
            try cuda.launch.launch(fns[2], .{ .grid = .{ .x = @intCast(rows), .y = grid_y }, .block = .{ .x = block_x } }, s, &a);
        }

        /// Fused writeback + next-boundary RMSNorm (3 launches -> 1 launch; supports in-place `h_out == h_in`).
        pub fn hcWritebackNormFused(k: *const Self, s: cuda.Stream, rows: usize, eps: f32, round_mid: bool, h_in: View, branch: View, gate: View, scale: View, h_out: View, norm_out: View) !void {
            return k.hcWritebackNormFusedFlags(s, rows, eps, round_mid, false, h_in, branch, gate, scale, h_out, norm_out);
        }

        /// Fused writeback + next-boundary RMSNorm with optional fused injection activation (`apply_inj_act`).
        pub fn hcWritebackNormFusedFlags(k: *const Self, s: cuda.Stream, rows: usize, eps: f32, round_mid: bool, apply_inj_act: bool, h_in: View, branch: View, gate: View, scale: View, h_out: View, norm_out: View) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            const fns = k.fast orelse return error.Qwen4HcFastNotBound;
            if (rows == 0 or rows > max_fast_rows or !std.math.isFinite(eps) or eps <= 0) return error.Qwen4HcShape;
            const d = k.geometry.hidden;
            const streams = k.geometry.streams;
            const wide_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams * d), 2);
            const branch_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, d), 2);
            const gate_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams), 2);
            const scale_bytes = try std.math.mul(usize, streams * d, 4);
            const hr = try checkView(s, h_in, wide_bytes, 2);
            const br = try checkView(s, branch, branch_bytes, 2);
            const gr = try checkView(s, gate, gate_bytes, 2);
            const sr = try checkView(s, scale, scale_bytes, 4);
            const hor = try checkView(s, h_out, wide_bytes, 2);
            const nr = try checkView(s, norm_out, wide_bytes, 2);
            const exact_inplace = hor.address == hr.address and hor.len == hr.len;
            if ((!exact_inplace and overlaps(hor, hr)) or overlaps(hor, br) or overlaps(hor, gr) or overlaps(hor, sr)) return error.Qwen4HcAlias;
            if (overlaps(nr, hr) or overlaps(nr, br) or overlaps(nr, gr) or overlaps(nr, sr) or overlaps(nr, hor)) return error.Qwen4HcAlias;
            var a: cuda.Args = .{};
            a.add(@as(u64, @intCast(hr.address)));
            a.add(@as(u64, @intCast(br.address)));
            a.add(@as(u64, @intCast(gr.address)));
            a.add(@as(u64, @intCast(sr.address)));
            a.add(@as(u64, @intCast(hor.address)));
            a.add(@as(u64, @intCast(nr.address)));
            a.add(eps);
            a.add(@as(c_int, @intCast(d)));
            a.add(@as(c_int, @intCast(streams)));
            const flags: c_int = @as(c_int, @intFromBool(round_mid)) | (if (apply_inj_act) @as(c_int, 2) else 0);
            a.add(flags);
            const aligned16 = ((hr.address | br.address | hor.address | nr.address | sr.address) & 15) == 0;
            const fuse_streams = rows >= 256 and streams == 4 and (d & 7) == 0 and d <= 2048 and aligned16;
            const grid_y: u32 = if (fuse_streams) 1 else @intCast(streams);
            try cuda.launch.launch(fns[3], .{ .grid = .{ .x = @intCast(rows), .y = grid_y }, .block = .{ .x = 256 } }, s, &a);
        }

        /// Vectorized 128-bit HC activation (`rows * cols` BF16 elements).
        pub fn hcActivationVec(k: *const Self, s: cuda.Stream, rows: usize, cols: usize, injection: bool, x: View, out: View) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            const fns = k.fast orelse return error.Qwen4HcFastNotBound;
            if (rows == 0 or rows > max_fast_rows or cols == 0) return error.Qwen4HcShape;
            const count = try std.math.mul(usize, rows, cols);
            const bytes = try std.math.mul(usize, count, 2);
            const xr = try checkView(s, x, bytes, 2);
            const yr = try checkView(s, out, bytes, 2);
            if (overlaps(yr, xr)) return error.Qwen4HcAlias;
            const aligned16 = ((xr.address | yr.address) & 15) == 0;
            var block_x: u32 = 256;
            var grid_x: u32 = @intCast((count + 255) / 256);
            if (count <= 32) {
                block_x = 32;
                grid_x = 1;
            } else if (count <= 256) {
                block_x = 64;
                grid_x = @intCast((count + 63) / 64);
            } else if ((count & 7) == 0 and aligned16) {
                const bx: usize = if (count <= 65536) 32 else 256;
                const gx = (count / 8 + bx - 1) / bx;
                if (gx * bx < count) {
                    block_x = @intCast(bx);
                    grid_x = @intCast(gx);
                }
            }
            var a: cuda.Args = .{};
            a.add(@as(u64, @intCast(xr.address)));
            a.add(@as(u64, @intCast(yr.address)));
            a.add(@as(c_int, @intCast(rows)));
            a.add(@as(c_int, @intCast(cols)));
            a.add(@as(c_int, @intCast(k.geometry.streams)));
            a.add(@as(c_int, @intFromBool(injection)));
            try cuda.launch.launch(fns[4], .{ .grid = .{ .x = grid_x }, .block = .{ .x = block_x } }, s, &a);
        }

        /// Vectorized 128-bit dense SwiGLU activation (`rows * width` BF16 elements).
        pub fn denseActVec(k: *const Self, s: cuda.Stream, rows: usize, width: usize, gate: View, up: View, out: View) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            const fns = k.fast orelse return error.Qwen4HcFastNotBound;
            if (rows == 0 or rows > max_fast_rows or width == 0) return error.Qwen4HcShape;
            const bytes = try std.math.mul(usize, try std.math.mul(usize, rows, width), 2);
            const gr = try checkView(s, gate, bytes, 2);
            const ur = try checkView(s, up, bytes, 2);
            const yr = try checkView(s, out, bytes, 2);
            if (overlaps(yr, gr) or overlaps(yr, ur)) return error.Qwen4HcAlias;
            const ptr_or = gr.address | ur.address | yr.address;
            var block_x: u32 = 256;
            var grid_y: u32 = @intCast((width + 255) / 256);
            if (rows >= 32 and (width & 7) == 0 and (ptr_or & 15) == 0) {
                const bx: usize = if (width <= 1024) 64 else 256;
                const gy = (width / 8 + bx - 1) / bx;
                if (gy * bx * 4 < width) {
                    block_x = @intCast(bx);
                    grid_y = @intCast(gy);
                }
            } else if (rows >= 8 and (width & 3) == 0 and (ptr_or & 7) == 0) {
                const bx: usize = 64;
                const gy = (width / 4 + bx - 1) / bx;
                if (gy * bx * 2 < width) {
                    block_x = @intCast(bx);
                    grid_y = @intCast(gy);
                }
            } else if ((width & 1) == 0 and (ptr_or & 3) == 0) {
                const bx: usize = 64;
                const gy = (width / 2 + bx - 1) / bx;
                if (gy * bx < width) {
                    block_x = @intCast(bx);
                    grid_y = @intCast(gy);
                }
            }
            var a: cuda.Args = .{};
            a.add(@as(u64, @intCast(gr.address)));
            a.add(@as(u64, @intCast(ur.address)));
            a.add(@as(u64, @intCast(yr.address)));
            a.add(@as(c_int, @intCast(width)));
            try cuda.launch.launch(fns[5], .{ .grid = .{ .x = @intCast(rows), .y = grid_y }, .block = .{ .x = block_x } }, s, &a);
        }

        /// Fused MoE FP32 top-8 mix + HC residual writeback + next-boundary RMSNorm (0-bit exact).
        pub fn moeMixWritebackNormFused(
            k: *const Self,
            s: cuda.Stream,
            rows: usize,
            eps: f32,
            round_mid: bool,
            apply_inj_act: bool,
            experts_f32_ptr: u64,
            weights: View,
            shared: View,
            shared_gate: View,
            h_in: View,
            hc_gate: View,
            scale: View,
            h_out: View,
            norm_out: View,
        ) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            const fn_ = k.moe_mix_wb_norm_fn orelse return error.Qwen4HcFastNotBound;
            const d = k.geometry.hidden;
            const streams = k.geometry.streams;
            if (rows == 0 or rows > max_fast_rows or !std.math.isFinite(eps) or eps <= 0 or (d & 7) != 0 or d > 2048 or streams != 4) return error.Qwen4HcShape;
            if (experts_f32_ptr == 0 or (experts_f32_ptr & 15) != 0) return error.Qwen4HcAlignment;
            const wide_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams * d), 2);
            const branch_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, d), 2);
            const w_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, 8), 2);
            const sg_bytes = try std.math.mul(usize, rows, 2);
            const gate_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams), 2);
            const scale_bytes = try std.math.mul(usize, streams * d, 4);
            const wr = try checkView(s, weights, w_bytes, 2);
            const shr = try checkView(s, shared, branch_bytes, 16);
            const sgr = try checkView(s, shared_gate, sg_bytes, 2);
            const hr = try checkView(s, h_in, wide_bytes, 16);
            const gr = try checkView(s, hc_gate, gate_bytes, 2);
            const sr = try checkView(s, scale, scale_bytes, 16);
            const hor = try checkView(s, h_out, wide_bytes, 16);
            const nr = try checkView(s, norm_out, wide_bytes, 16);
            const exact_inplace = hor.address == hr.address and hor.len == hr.len;
            if ((!exact_inplace and overlaps(hor, hr)) or overlaps(hor, shr) or overlaps(hor, gr) or overlaps(hor, sr)) return error.Qwen4HcAlias;
            if (overlaps(nr, hr) or overlaps(nr, shr) or overlaps(nr, gr) or overlaps(nr, sr) or overlaps(nr, hor)) return error.Qwen4HcAlias;
            var a: cuda.Args = .{};
            a.add(experts_f32_ptr);
            a.add(@as(u64, @intCast(wr.address)));
            a.add(@as(u64, @intCast(shr.address)));
            a.add(@as(u64, @intCast(sgr.address)));
            a.add(@as(u64, @intCast(hr.address)));
            a.add(@as(u64, @intCast(gr.address)));
            a.add(@as(u64, @intCast(sr.address)));
            a.add(@as(u64, @intCast(hor.address)));
            a.add(@as(u64, @intCast(nr.address)));
            a.add(eps);
            a.add(@as(c_int, @intCast(d)));
            a.add(@as(c_int, @intCast(streams)));
            const flags: c_int = @as(c_int, @intFromBool(round_mid)) | (if (apply_inj_act) @as(c_int, 2) else 0);
            a.add(flags);
            const grid_y: u32 = if (rows >= 64) 1 else @intCast(streams);
            try cuda.launch.launch(fn_, .{ .grid = .{ .x = @intCast(rows), .y = grid_y }, .block = .{ .x = 256 } }, s, &a);
        }

        /// Fused MoE FP32 top-8 mix + HC residual writeback without RMSNorm (0-bit exact).
        pub fn moeMixWritebackVec(
            k: *const Self,
            s: cuda.Stream,
            rows: usize,
            round_mid: bool,
            apply_inj_act: bool,
            experts_f32_ptr: u64,
            weights: View,
            shared: View,
            shared_gate: View,
            h_in: View,
            hc_gate: View,
            h_out: View,
        ) !void {
            if (s.d != k.module.d) return error.Qwen4HcContext;
            const fn_ = k.moe_mix_wb_vec_fn orelse return error.Qwen4HcFastNotBound;
            const d = k.geometry.hidden;
            const streams = k.geometry.streams;
            if (rows == 0 or rows > max_fast_rows or (d & 7) != 0 or d > 2048) return error.Qwen4HcShape;
            if (experts_f32_ptr == 0 or (experts_f32_ptr & 15) != 0) return error.Qwen4HcAlignment;
            const wide_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams * d), 2);
            const branch_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, d), 2);
            const w_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, 8), 2);
            const sg_bytes = try std.math.mul(usize, rows, 2);
            const gate_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, streams), 2);
            const wr = try checkView(s, weights, w_bytes, 2);
            const shr = try checkView(s, shared, branch_bytes, 16);
            const sgr = try checkView(s, shared_gate, sg_bytes, 2);
            const hr = try checkView(s, h_in, wide_bytes, 16);
            const gr = try checkView(s, hc_gate, gate_bytes, 2);
            const hor = try checkView(s, h_out, wide_bytes, 16);
            const exact_inplace = hor.address == hr.address and hor.len == hr.len;
            if ((!exact_inplace and overlaps(hor, hr)) or overlaps(hor, shr) or overlaps(hor, gr)) return error.Qwen4HcAlias;
            var a: cuda.Args = .{};
            a.add(experts_f32_ptr);
            a.add(@as(u64, @intCast(wr.address)));
            a.add(@as(u64, @intCast(shr.address)));
            a.add(@as(u64, @intCast(sgr.address)));
            a.add(@as(u64, @intCast(hr.address)));
            a.add(@as(u64, @intCast(gr.address)));
            a.add(@as(u64, @intCast(hor.address)));
            a.add(@as(c_int, @intCast(d)));
            a.add(@as(c_int, @intCast(streams)));
            const flags: c_int = @as(c_int, @intFromBool(round_mid)) | (if (apply_inj_act) @as(c_int, 2) else 0);
            a.add(flags);
            try cuda.launch.launch(fn_, .{ .grid = .{ .x = @intCast(rows), .y = 1 }, .block = .{ .x = 256 } }, s, &a);
        }
    };
}

test "Qwen4 CUDA HC fast entrypoints validate geometry, alignment, aliasing, and launch configs across rows=1..2048" {
    const MockCuda = struct {
        const SelfCuda = @This();
        pub const Driver = struct { id: u32 = 1 };
        pub const Stream = struct {
            d: *const Driver,
            pub fn synchronize(_: @This()) !void {}
        };
        pub const DeviceBuffer = struct { d: *const Driver, ptr: u64, len: usize };
        pub const Attr = enum { max_threads_per_block };
        pub const Function = struct {
            d: *const Driver,
            id: u32,
            pub fn attribute(_: @This(), _: Attr) !c_int {
                return 256;
            }
        };
        pub const Module = struct {
            d: *const Driver,
            pub fn load(d: *const Driver, _: []const u8) !@This() {
                return .{ .d = d };
            }
            pub fn unload(_: *@This()) void {}
            pub fn function(self: @This(), name: [:0]const u8) !Function {
                const K = Kernels(SelfCuda);
                for (K.names, 0..) |n, i| if (std.mem.eql(u8, n, name)) return .{ .d = self.d, .id = @intCast(i + 1) };
                for (K.fast_names, 0..) |n, i| if (std.mem.eql(u8, n, name)) return .{ .d = self.d, .id = @intCast(100 + i) };
                return error.NotFound;
            }
        };
        pub const Dim3 = struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 };
        pub const Config = struct { grid: Dim3 = .{}, block: Dim3 = .{} };
        pub const Args = struct {
            vals: [12]u64 = @splat(0),
            len: usize = 0,
            pub fn add(self: *@This(), v: anytype) void {
                const T = @TypeOf(v);
                self.vals[self.len] = if (T == f32) @as(u32, @bitCast(v)) else @intCast(v);
                self.len += 1;
            }
        };
        pub const Rec = struct { fn_id: u32, cfg: Config, arg_len: usize };
        var last: Rec = undefined;
        pub const launch = struct {
            pub fn launch(f: Function, cfg: Config, _: Stream, args: *Args) !void {
                last = .{ .fn_id = f.id, .cfg = cfg, .arg_len = args.len };
            }
        };
    };

    const K = Kernels(MockCuda);
    const d: MockCuda.Driver = .{};
    const s: MockCuda.Stream = .{ .d = &d };
    var k = try K.load(&d, &.{1}, .{ .hidden = 2048, .streams = 4 });
    defer k.close(s) catch {};

    const wide_2048 = 2048 * 4 * 2048 * 2;
    const branch_2048 = 2048 * 2048 * 2;
    const gate_2048 = 2048 * 4 * 2;
    const scale_bytes = 4 * 2048 * 4;
    const b_x: MockCuda.DeviceBuffer = .{ .d = &d, .ptr = 0x10000000, .len = wide_2048 };
    const b_y: MockCuda.DeviceBuffer = .{ .d = &d, .ptr = 0x20000000, .len = wide_2048 };
    const b_z: MockCuda.DeviceBuffer = .{ .d = &d, .ptr = 0x30000000, .len = wide_2048 };
    const b_br: MockCuda.DeviceBuffer = .{ .d = &d, .ptr = 0x40000000, .len = branch_2048 };
    const b_gt: MockCuda.DeviceBuffer = .{ .d = &d, .ptr = 0x50000000, .len = gate_2048 };
    const b_sc: MockCuda.DeviceBuffer = .{ .d = &d, .ptr = 0x60000000, .len = scale_bytes };

    const vx: K.View = .{ .buffer = &b_x, .len = b_x.len };
    const vy: K.View = .{ .buffer = &b_y, .len = b_y.len };
    const vz: K.View = .{ .buffer = &b_z, .len = b_z.len };
    const vbr: K.View = .{ .buffer = &b_br, .len = b_br.len };
    const vgt: K.View = .{ .buffer = &b_gt, .len = b_gt.len };
    const vsc: K.View = .{ .buffer = &b_sc, .len = b_sc.len };

    // Refuses before bindFast
    try std.testing.expect(!k.hasFast());
    try std.testing.expectError(error.Qwen4HcFastNotBound, k.hcNormSinglePass(s, 1, 1e-6, vx, vsc, vy));

    const fast_mod: MockCuda.Module = .{ .d = &d };
    try k.bindFast(&fast_mod);
    try std.testing.expect(k.hasFast());

    // Single-pass RMSNorm at rows=2048
    try k.hcNormSinglePass(s, 2048, 1e-6, vx, vsc, vy);
    try std.testing.expectEqual(@as(u32, 100), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 2048), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 4), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 256), MockCuda.last.cfg.block.x);
    try std.testing.expectError(error.Qwen4HcAlias, k.hcNormSinglePass(s, 1, 1e-6, vx, vsc, vx));
    try std.testing.expectError(error.Qwen4HcShape, k.hcNormSinglePass(s, 2049, 1e-6, vx, vsc, vy));

    // Single-pass mix at rows=16 (vec2 bf16x2: 2048/2 = 1024 -> 4 blocks/row x 256 threads = 64 CTAs)
    try k.hcMixSinglePass(s, 16, vx, vy, vbr);
    try std.testing.expectEqual(@as(u32, 101), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 16), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 4), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 256), MockCuda.last.cfg.block.x);
    // Single-pass mix at rows=512 (vec8 uint4: 2048/8 = 256 -> 1 block/row x 256 threads = 512 CTAs)
    try k.hcMixSinglePass(s, 512, vx, vy, vbr);
    try std.testing.expectEqual(@as(u32, 512), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 1), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 256), MockCuda.last.cfg.block.x);
    // Single-pass mix at rows=1 (vec2 bf16x2: 2048/2 = 1024 -> 8 blocks/row x 128 threads)
    try k.hcMixSinglePass(s, 1, vx, vy, vbr);
    try std.testing.expectEqual(@as(u32, 1), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 128), MockCuda.last.cfg.block.x);

    // Vectorized writeback supports in-place out == x (rows=8 uses 4 blocks/row x 64 threads for multi-SM occupancy)
    try k.hcWritebackVec(s, 8, true, vx, vbr, vgt, vx);
    try std.testing.expectEqual(@as(u32, 102), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 4), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 64), MockCuda.last.cfg.block.x);

    // Fused writeback + norm supports in-place h_out == h_in while rejecting norm_out aliasing h_out
    try k.hcWritebackNormFused(s, 16, 1e-6, true, vx, vbr, vgt, vsc, vx, vz);
    try std.testing.expectEqual(@as(u32, 103), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 16), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 4), MockCuda.last.cfg.grid.y);
    try k.hcWritebackNormFusedFlags(s, 16, 1e-6, true, true, vx, vbr, vgt, vsc, vx, vz);
    try std.testing.expectEqual(@as(u32, 103), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 16), MockCuda.last.cfg.grid.x);
    try k.hcWritebackVecFlags(s, 8, true, true, vx, vbr, vgt, vx);
    try std.testing.expectEqual(@as(u32, 102), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last.cfg.grid.x);
    try std.testing.expectError(error.Qwen4HcAlias, k.hcWritebackNormFused(s, 16, 1e-6, true, vx, vbr, vgt, vsc, vx, vx));

    // Fused writeback + norm uses 1 CTA/row (grid.y = 1) at rows >= 256 to read BRANCH once across all 4 streams
    try k.hcWritebackNormFusedFlags(s, 256, 1e-6, true, true, vx, vbr, vgt, vsc, vx, vz);
    try std.testing.expectEqual(@as(u32, 103), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 256), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 1), MockCuda.last.cfg.grid.y);

    // Vectorized HC activation (16 rows * 256 cols = 4096 -> 4096/8 = 512 -> grid.x = 16 x 32 threads for SM occupancy)
    try k.hcActivationVec(s, 16, 256, false, vx, vy);
    try std.testing.expectEqual(@as(u32, 104), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 16), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 32), MockCuda.last.cfg.block.x);

    // Vectorized dense SwiGLU (rows=8, width=512 -> vec4: 512/4 = 128 -> grid.y = 2 x 64 threads; rows=1 -> grid.y = 4 x 64)
    try k.denseActVec(s, 8, 512, vx, vy, vz);
    try std.testing.expectEqual(@as(u32, 105), MockCuda.last.fn_id);
    try std.testing.expectEqual(@as(u32, 8), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 2), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 64), MockCuda.last.cfg.block.x);
    try k.denseActVec(s, 1, 512, vx, vy, vz);
    try std.testing.expectEqual(@as(u32, 1), MockCuda.last.cfg.grid.x);
    try std.testing.expectEqual(@as(u32, 4), MockCuda.last.cfg.grid.y);
    try std.testing.expectEqual(@as(u32, 64), MockCuda.last.cfg.block.x);
}
