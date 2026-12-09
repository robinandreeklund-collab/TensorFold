//! Native CUDA lexical gates and dilated convolution publish every row's tail on the owning inference stream.
const std = @import("std");
const cfg = @import("config.zig");
const wo = @import("core").weight_only;
/// Device descriptor for batched multi-stream PLE (matches q4_ple::PleLane in qwen4_kv8.cu).
pub const LaneDesc = extern struct {
    projections: u64,
    h: u64,
    gated: u64,
    normed: u64,
    pss: u64,
    tail: u64,
    kept: u64,
    tail_stride_bf16: u64,
    rows: i32,
    final_only: i32,
};
pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const names = [_][:0]const u8{ "qwen4_ple_gate", "qwen4_ple_conv" };
        pub const View = struct { buffer: *const cuda.DeviceBuffer, offset: usize = 0, len: usize };
        module: cuda.Module,
        f: [2]cuda.Function,
        c: *const cfg.Config,
        controls: ?[8]cuda.Function = null,
        fast_mod: ?cuda.Module = null,
        conv_fused: ?cuda.Function = null,
        gate_lanes: ?cuda.Function = null,
        conv_fused_lanes: ?cuda.Function = null,
        pub fn load(d: *const cuda.Driver, image: []const u8, c: *const cfg.Config) !Self {
            return loadControls(d, image, c, false);
        }
        pub fn loadControls(d: *const cuda.Driver, image: []const u8, c: *const cfg.Config, controls: bool) !Self {
            var m = try cuda.Module.load(d, image);
            errdefer m.unload();
            var functions: [2]cuda.Function = undefined;
            for (names, 0..) |name, i| {
                functions[i] = try m.function(name);
                if (try functions[i].attribute(.max_threads_per_block) < 512) return error.Qwen4PleThreads;
            }
            var out: Self = .{ .module = m, .f = functions, .c = c };
            if (controls) {
                var all: [8]cuda.Function = undefined;
                for (@import("ple_control_source.zig").names, 0..) |name, i| {
                    all[i] = try m.function(name);
                    if (try all[i].attribute(.max_threads_per_block) < 512) return error.Qwen4PleThreads;
                }
                out.controls = all;
            }
            if (comptime @hasDecl(cuda, "kernels")) {
                if (cuda.kernels.qwen4_kv8.len > 0) {
                    var fm = try cuda.Module.load(d, cuda.kernels.qwen4_kv8);
                    errdefer fm.unload();
                    out.conv_fused = try fm.function("qwen4_ple_conv_fused");
                    out.gate_lanes = try fm.function("qwen4_ple_gate_lanes");
                    out.conv_fused_lanes = try fm.function("qwen4_ple_conv_fused_lanes");
                    out.fast_mod = fm;
                }
            }
            return out;
        }
        pub fn unloadDrained(k: *Self) void {
            if (k.fast_mod) |*fm| fm.unload();
            k.module.unload();
            k.* = undefined;
        }
        pub fn close(k: *Self, s: cuda.Stream) !void {
            if (s.d != k.module.d) return error.Qwen4PleContext;
            try s.synchronize();
            k.unloadDrained();
        }
        pub fn encode(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize) !void {
            return k.testEncode(b, rows, v, tail_stride, .production, 0);
        }
        /// Prefill / final-only PLE encode: fuses conv + final tail write in 2 launches total (zero DtoD memcpys).
        pub fn encodeFinalOnly(k: *const Self, b: anytype, rows: usize, v: [12]View) !void {
            return k.encodeImpl(b, rows, v, 0, .production, 0, true);
        }
        /// Batched multi-stream PLE encode: launches all `num_lanes` streams in 2 kernels (gate + fused conv/tail).
        pub fn encodeBatched(
            k: *const Self,
            stream: cuda.Stream,
            lanes_dev_ptr: u64,
            num_lanes: usize,
            max_rows: usize,
            w_nk: View,
            w_nq: View,
            w_nc: View,
            w_conv: View,
        ) !void {
            if (stream.d != k.module.d) return error.Qwen4PleContext;
            if (num_lanes == 0 or max_rows == 0 or max_rows > 4096) return error.Qwen4PleGeometry;
            const fg = k.gate_lanes orelse return error.Qwen4PleControls;
            const fc = k.conv_fused_lanes orelse return error.Qwen4PleControls;
            const c = k.c;
            const wide = c.wide();
            const nk_ptr = try std.math.add(usize, @intCast(w_nk.buffer.ptr), w_nk.offset);
            const nq_ptr = try std.math.add(usize, @intCast(w_nq.buffer.ptr), w_nq.offset);
            const nc_ptr = try std.math.add(usize, @intCast(w_nc.buffer.ptr), w_nc.offset);
            const cw_ptr = try std.math.add(usize, @intCast(w_conv.buffer.ptr), w_conv.offset);

            var a: cuda.Args = .{};
            a.add(lanes_dev_ptr);
            a.add(@as(u64, @intCast(nk_ptr)));
            a.add(@as(u64, @intCast(nq_ptr)));
            a.add(c.eps);
            a.add(@as(c_int, @intCast(c.hidden)));
            a.add(@as(c_int, @intCast(c.streams)));
            try cuda.launch.launch(fg, .{ .grid = .{ .x = @intCast(max_rows), .y = 1, .z = @intCast(num_lanes) }, .block = .{ .x = 512 } }, stream, &a);

            a = .{};
            a.add(lanes_dev_ptr);
            a.add(@as(u64, @intCast(nc_ptr)));
            a.add(@as(u64, @intCast(cw_ptr)));
            a.add(c.eps);
            for ([_]usize{ c.hidden, c.streams, c.ple_conv, c.ngram }) |n| a.add(@as(c_int, @intCast(n)));
            try cuda.launch.launch(fc, .{ .grid = .{ .x = @intCast(max_rows), .y = @intCast((wide + 511) / 512), .z = @intCast(num_lanes) }, .block = .{ .x = 512 } }, stream, &a);
        }
        pub fn testEncode(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize, control: @import("ple_control_source.zig").Control, repeat: u32) !void {
            return k.encodeImpl(b, rows, v, tail_stride, control, repeat, false);
        }
        fn encodeImpl(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize, control: @import("ple_control_source.zig").Control, repeat: u32, final_only: bool) !void {
            const c = k.c;
            const wide = c.wide();
            const functions = if (control == .production) k.f else (k.controls orelse return error.Qwen4PleControls)[(@backingInt(control) - 1) * 2 ..][0..2].*;
            const tail_rows = (c.ple_conv - 1) * c.ngram;
            if (rows == 0 or rows > 4096 or rows * wide > std.math.maxInt(c_int) or tail_stride % 16 != 0) return error.Qwen4PleGeometry;
            const tail = try std.math.mul(usize, tail_rows, wide * 2);
            const kept = if (final_only) tail else try std.math.add(usize, try std.math.mul(usize, rows - 1, tail_stride), tail);
            const cin_need = if (final_only and k.conv_fused != null) @as(usize, 0) else tail + rows * wide * 2;
            const needs = [_]usize{ rows * (wide + c.hidden) * 2, rows * wide * 2, wide * 4, wide * 4, wide * 4, rows * wide * 2, rows * wide * 2, rows * c.streams * 4, wide * c.ple_conv * 4, tail, cin_need, kept };
            if (b.stream.d != k.module.d) return error.Qwen4PleContext;
            var pointers: [12]u64 = undefined;
            var ranges: [12]wo.Range = undefined;
            for (v, needs, 0..) |view, n, i| {
                if (view.buffer.d != k.module.d) return error.Qwen4PleContext;
                if (view.offset > view.buffer.len or view.len > view.buffer.len - view.offset or view.len < n) return error.Qwen4PleBuffer;
                const address = try std.math.add(usize, @intCast(view.buffer.ptr), view.offset);
                if (n > 0 and (address == 0 or address % @as(usize, if ((i >= 2 and i <= 4) or i == 7 or i == 8) 4 else 2) != 0)) return error.Qwen4PleAlignment;
                _ = try std.math.add(usize, address, view.len);
                pointers[i] = address;
                ranges[i] = .{ .address = address, .len = if (n == 0) 0 else view.len };
            }
            for ([_]usize{ 5, 6, 7, 10, 11 }) |i| for (0..12) |j| {
                if (i == j or ranges[i].len == 0 or ranges[j].len == 0) continue;
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4PleAlias;
            };
            var a: cuda.Args = .{};
            for ([_]u64{ pointers[0], pointers[0] + wide * 2, pointers[1], pointers[2], pointers[3], pointers[5], pointers[7] }) |ptr| a.add(ptr);
            a.add(c.eps);
            a.add(@as(c_int, @intCast(c.hidden)));
            a.add(@as(c_int, @intCast(c.streams)));
            if (control != .production) a.add(repeat);
            try cuda.launch.launch(functions[0], .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } }, b.stream, &a);

            if (control == .production) if (k.conv_fused) |fused| {
                a = .{};
                for ([_]u64{ pointers[5], pointers[7], pointers[4], pointers[9], pointers[8], pointers[1], pointers[1], pointers[6], pointers[11] }) |ptr| a.add(ptr);
                a.add(@as(u64, @intCast(tail_stride / 2)));
                a.add(c.eps);
                for ([_]usize{ rows, c.hidden, c.streams, c.ple_conv, c.ngram, @intFromBool(final_only) }) |n| a.add(@as(c_int, @intCast(n)));
                try cuda.launch.launch(fused, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((wide + 511) / 512) }, .block = .{ .x = 512 } }, b.stream, &a);
                return;
            };

            a = .{};
            for ([_]u64{ pointers[5], pointers[7], pointers[4], pointers[9], pointers[8], pointers[1], pointers[1], pointers[6] }) |ptr| a.add(ptr);
            a.add(c.eps);
            for ([_]usize{ c.hidden, c.streams, c.ple_conv, c.ngram }) |n| a.add(@as(c_int, @intCast(n)));
            if (control != .production) a.add(repeat);
            try cuda.launch.launch(functions[1], .{ .grid = .{ .x = @intCast(rows), .y = @intCast((wide + 511) / 512) }, .block = .{ .x = 512 } }, b.stream, &a);
            try b.copy(v[10].buffer.*, v[10].offset, v[9].buffer.*, v[9].offset, tail);
            try b.copy(v[10].buffer.*, v[10].offset + tail, v[6].buffer.*, v[6].offset, rows * wide * 2);
            if (final_only) {
                try b.copy(v[11].buffer.*, v[11].offset, v[10].buffer.*, v[10].offset + rows * wide * 2, tail);
            } else {
                for (0..rows) |r| try b.copy(v[11].buffer.*, v[11].offset + r * tail_stride, v[10].buffer.*, v[10].offset + (r + 1) * wide * 2, tail);
            }
        }
    };
}
