//! Qwen4 uses Flash Next's maintained 128-wide recurrence with runtime heads, exact weight reads and explicit gating.
const std = @import("std");
const wo = @import("core").weight_only;
// GDN kernels & workspace support up to 4096 rows; matches native_admission/cuda_attention 2048-row prefill chunks.
pub const max_rows: usize = 2048;
pub const Gate = enum(c_int) { silu, sigmoid };
pub const Control = @import("gdn_control_source.zig").Control;
pub const Params = struct {
    rows: usize,
    keys: usize,
    values: usize,
    eps: f32,
    gate: Gate = .silu,
    weight_flags: u4 = 3,
    row_stride: usize = 0,
    final_only: bool = false,
};
/// Device descriptor for batched multi-stream GDN decode/verify (matches q4_gdn::GdnLane in qwen4_kv8.cu).
pub const LaneDesc = extern struct {
    proj: u64,
    cs: u64,
    state_in: u64,
    out: u64,
    xs: u64,
    state_out: u64,
    conv_out: u64,
    state_stride_f32: u64,
    conv_stride_bf16: u64,
    rows: i32,
    final_only: i32,
};
/// Widened storage retains checkpoint dtypes at the convolution and norm rounding nodes.
pub fn weightFlags(conv_bf16: bool, norm_bf16: bool) u4 {
    return @as(u4, if (norm_bf16) 3 else 7) | @as(u4, if (conv_bf16) 8 else 0);
}
pub const Sizes = struct { projection: usize, conv_state: usize, snapshots: usize, conv_weight: usize, state: usize, scalar: usize, norm: usize, output: usize, sums: usize };
pub fn sizes(p: Params) !Sizes {
    if (p.rows == 0 or p.rows > 4096 or p.keys == 0 or p.values == 0 or p.keys > p.values or p.values % p.keys != 0 or !std.math.isFinite(p.eps) or p.eps <= 0) return error.Qwen4GdnShape;
    if (p.weight_flags & 4 != 0 and p.weight_flags & 2 == 0) return error.Qwen4GdnShape;
    const channels = try std.math.add(usize, try std.math.mul(usize, p.keys, 256), try std.math.mul(usize, p.values, 128));
    const width = try std.math.add(usize, channels, try std.math.mul(usize, p.values, 130));
    if (channels > std.math.maxInt(c_int) / 4 or width > std.math.maxInt(c_int)) return error.Qwen4GdnShape;
    const state = try std.math.mul(usize, p.values, 128 * 128 * 4);
    const conv = try std.math.mul(usize, channels, 6);
    if (p.row_stride != 0 and (p.row_stride < @max(state, conv) or p.row_stride % 16 != 0)) return error.Qwen4GdnShape;
    return .{
        .projection = try std.math.mul(usize, try std.math.mul(usize, p.rows, width), 2),
        .conv_state = try std.math.mul(usize, channels, 6),
        .conv_weight = try std.math.mul(usize, channels, if (p.weight_flags & 1 != 0) @as(usize, 16) else 8),
        .state = try std.math.mul(usize, p.values, 128 * 128 * 4),
        .snapshots = try extent(p, state),
        .scalar = try std.math.mul(usize, p.values, 4),
        .norm = if (p.weight_flags & 2 != 0) 512 else 256,
        .output = try std.math.mul(usize, try std.math.mul(usize, p.rows, p.values), 256),
        .sums = try std.math.mul(usize, try std.math.mul(usize, p.rows, p.values), 16),
    };
}
pub fn extent(p: Params, bytes: usize) !usize {
    if (p.rows == 0) return error.Qwen4GdnShape;
    if (p.final_only) return bytes;
    return std.math.add(usize, try std.math.mul(usize, p.rows - 1, if (p.row_stride == 0) bytes else p.row_stride), bytes);
}

// Per-driver cache of qwen4_gdn_save_conv CUfunction handles so saveConv() replaces 3*rows DtoD memcpys
// with 1 vectorized GPU kernel launch without changing the saveConv() caller signature.
const SaveConvCache = struct {
    const Entry = struct {
        driver_key: usize = 0,
        fn_addr: usize = 0,
        refs: usize = 0,
    };
    var lock: std.atomic.Value(u32) = .init(0);
    var entries: [8]Entry = @splat(.{});

    fn acquire() void {
        while (lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn release() void {
        lock.store(0, .release);
    }

    fn register(driver_key: usize, fn_addr: usize) void {
        acquire();
        defer release();
        for (&entries) |*e| {
            if (e.driver_key == driver_key and e.refs > 0) {
                e.fn_addr = fn_addr;
                e.refs += 1;
                return;
            }
        }
        for (&entries) |*e| {
            if (e.refs == 0) {
                e.* = .{ .driver_key = driver_key, .fn_addr = fn_addr, .refs = 1 };
                return;
            }
        }
    }

    fn unregister(driver_key: usize) void {
        acquire();
        defer release();
        for (&entries) |*e| {
            if (e.driver_key == driver_key and e.refs > 0) {
                e.refs -= 1;
                if (e.refs == 0) e.* = .{};
                return;
            }
        }
    }

    fn lookup(driver_key: usize) usize {
        acquire();
        defer release();
        for (entries) |e| {
            if (e.driver_key == driver_key and e.refs > 0) return e.fn_addr;
        }
        return 0;
    }
};

/// Save raw convolution inputs for every accepted prefix on the same inference queue.
pub fn saveConv(backend: anytype, p: Params, dest: anytype, projection: anytype, prior: anytype) !void {
    const z = try sizes(p);
    const width = z.conv_state / 3;
    const input_stride = z.projection / p.rows;
    const stride = if (p.row_stride == 0) z.conv_state else p.row_stride;
    if (dest.len < try extent(p, z.conv_state) or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
    const B = @TypeOf(backend.*);
    if (comptime @hasField(B, "driver") and @hasField(B, "stream") and @hasField(@TypeOf(dest.buffer), "ptr")) {
        const fn_addr = SaveConvCache.lookup(@intFromPtr(backend.driver));
        if (fn_addr != 0) {
            try backend.enter();
            if (backend.stream.d != backend.driver or dest.buffer.d != backend.driver or projection.buffer.d != backend.driver or prior.buffer.d != backend.driver) return error.Qwen4DeviceContext;
            var proj_ptr: u64 = try projection.buffer.at(projection.offset);
            var cs_ptr: u64 = try prior.buffer.at(prior.offset);
            var dst_ptr: u64 = try dest.buffer.at(dest.offset);
            var rows_i: c_int = @intCast(p.rows);
            var c_i: c_int = @intCast(width / 2);
            var pw_i: c_int = @intCast(input_stride / 2);
            var conv_stride_bf16: u64 = @intCast(stride / 2);
            var final_i: c_int = if (p.final_only) 1 else 0;
            const c_u: usize = width / 2;
            const pw_u: usize = input_stride / 2;
            const a16 = ((proj_ptr | cs_ptr | dst_ptr) & 15) == 0 and (c_u & 7) == 0 and (pw_u & 7) == 0 and (conv_stride_bf16 & 7) == 0 and dst_ptr != cs_ptr;
            const units = if (a16) c_u / 8 else c_u;
            const gx: c_uint = @intCast((units + 255) / 256);
            const gy: c_uint = @intCast(if (p.final_only) 1 else p.rows);
            var arg_ptrs = [_]?*anyopaque{
                @ptrCast(&proj_ptr),
                @ptrCast(&cs_ptr),
                @ptrCast(&dst_ptr),
                @ptrCast(&rows_i),
                @ptrCast(&c_i),
                @ptrCast(&pw_i),
                @ptrCast(&conv_stride_bf16),
                @ptrCast(&final_i),
            };
            try backend.driver.check(
                backend.driver.api.cuLaunchKernel(@ptrFromInt(fn_addr), gx, gy, 1, 256, 1, 1, 0, backend.stream.handle, &arg_ptrs, null),
                "qwen4_gdn_save_conv",
            );
            return;
        }
    }
    if (p.final_only) {
        const r = p.rows - 1;
        for (0..3) |tap| {
            const at = r + tap + 1;
            if (at < 3) try backend.copy(dest.buffer, dest.offset + tap * width, prior.buffer, prior.offset + at * width, width) else try backend.copy(dest.buffer, dest.offset + tap * width, projection.buffer, projection.offset + (at - 3) * input_stride, width);
        }
        return;
    }
    for (0..p.rows) |r| for (0..3) |tap| {
        const at = r + tap + 1;
        if (at < 3) try backend.copy(dest.buffer, dest.offset + r * stride + tap * width, prior.buffer, prior.offset + at * width, width) else try backend.copy(dest.buffer, dest.offset + r * stride + tap * width, projection.buffer, projection.offset + (at - 3) * input_stride, width);
    };
}
fn overlaps(a: wo.Range, b: wo.Range) bool {
    if (a.len == 0 or b.len == 0) return false;
    return if (a.address <= b.address) b.address - a.address < a.len else a.address - b.address < b.len;
}
pub fn validate(p: Params, ranges: [10]wo.Range) !void {
    const s = try sizes(p);
    const bytes = [_]usize{ s.projection, s.conv_state, s.conv_weight, s.state, s.scalar, s.scalar, s.norm, s.output, s.sums, s.snapshots };
    for (ranges, bytes, 0..) |range, need, i| {
        if (range.address == 0 or range.len < need) return error.Qwen4GdnBuffer;
        _ = std.math.add(usize, range.address, range.len) catch return error.Qwen4GdnBuffer;
        const align_to: usize = if (i == 0 or i == 1 or i == 7 or (i == 2 and p.weight_flags & 1 == 0) or (i == 6 and p.weight_flags & 2 == 0)) 2 else 4;
        if (range.address % align_to != 0) return error.Qwen4GdnAlignment;
    }
    for (7..10) |i| for (0..i) |j| {
        // The recurrence may consume and publish exactly the same state allocation when writing only the final state.
        if ((p.rows == 1 or p.final_only) and i == 9 and j == 3 and ranges[i].address == ranges[j].address and ranges[i].len == ranges[j].len) continue;
        if (overlaps(ranges[i], ranges[j])) return error.Qwen4GdnAlias;
    };
}
fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}
pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        module: cuda.Module,
        function: cuda.Function,
        controls: ?[4]cuda.Function = null,
        fast_mod: ?cuda.Module = null,
        tile16: ?cuda.Function = null,
        tile32: ?cuda.Function = null,
        norm_gate: ?cuda.Function = null,
        tile_lanes: ?cuda.Function = null,
        norm_lanes: ?cuda.Function = null,
        norm_lanes_noconv: ?cuda.Function = null,
        fused_hk_lanes_1: ?cuda.Function = null,
        fused_hk_lanes_1_512: ?cuda.Function = null,
        fused_hk_lanes_1_split: ?cuda.Function = null,
        fused_lanes_multi: ?cuda.Function = null,
        fused_lanes_multi_split: ?cuda.Function = null,
        lanes_front: ?cuda.Function = null,
        fused_hk_lanes_multi: ?cuda.Function = null,
        save_conv_fn: ?cuda.Function = null,
        prefill_front: ?cuda.Function = null,
        prefill_front_wy: ?cuda.Function = null,
        prefill_scan: ?cuda.Function = null,
        wy_prep: ?cuda.Function = null,
        wy_scan: ?cuda.Function = null,
        wy_prep_bf16: ?cuda.Function = null,
        wy_prep_bf16_hk: ?cuda.Function = null,
        wy_scan_bf16: ?cuda.Function = null,
        wy_force_tf32: bool = false,
        prefill_ws: ?cuda.DeviceBuffer = null,
        lanes_ws: ?cuda.DeviceBuffer = null,
        split_done_ws: ?cuda.DeviceBuffer = null,
        sms: usize = 74,
        pub fn load(driver: *const cuda.Driver, image: []const u8) !Self {
            return loadControls(driver, image, false);
        }
        pub fn loadControls(driver: *const cuda.Driver, image: []const u8, controls: bool) !Self {
            var module = try cuda.Module.load(driver, image);
            errdefer module.unload();
            const function = try module.function("qwen4_gdn_chain");
            if (try function.attribute(.max_threads_per_block) < 1024) return error.Qwen4GdnThreads;
            var out: Self = .{ .module = module, .function = function };
            if (controls) {
                var fns: [4]cuda.Function = undefined;
                for (&fns, @import("gdn_control_source.zig").cuda_names) |*f, name| {
                    f.* = try module.function(name);
                    if (try f.attribute(.max_threads_per_block) < 1024) return error.Qwen4GdnThreads;
                }
                out.controls = fns;
            }
            if (comptime @hasDecl(cuda, "kernels")) {
                if (cuda.kernels.qwen4_kv8.len > 0) {
                    var fm = try cuda.Module.load(driver, cuda.kernels.qwen4_kv8);
                    errdefer fm.unload();
                    var dev: cuda.abi.Device = 0;
                    var sms_i: c_int = 74;
                    if (driver.api.cuCtxGetDevice(&dev) == cuda.abi.success and
                        driver.api.cuDeviceGetAttribute(&sms_i, .multiprocessor_count, dev) == cuda.abi.success and
                        sms_i > 0)
                    {
                        out.sms = @intCast(sms_i);
                    }
                    out.tile16 = try fm.function("qwen4_gdn_tile_step_16");
                    out.tile32 = try fm.function("qwen4_gdn_tile_step_32");
                    out.norm_gate = try fm.function("qwen4_gdn_norm_gate");
                    out.tile_lanes = try fm.function("qwen4_gdn_tile_step_lanes");
                    out.norm_lanes = try fm.function("qwen4_gdn_norm_gate_lanes");
                    out.norm_lanes_noconv = fm.function("qwen4_gdn_norm_gate_lanes_noconv") catch null;
                    out.fused_hk_lanes_1 = fm.function("qwen4_gdn_fused_hk_lanes_1") catch null;
                    out.fused_hk_lanes_1_512 = fm.function("qwen4_gdn_fused_hk_lanes_1_512") catch null;
                    out.fused_hk_lanes_1_split = fm.function("qwen4_gdn_fused_hk_lanes_1_split") catch null;
                    out.fused_lanes_multi = fm.function("qwen4_gdn_fused_lanes_multi") catch null;
                    out.fused_lanes_multi_split = fm.function("qwen4_gdn_fused_lanes_multi_split") catch null;
                    out.lanes_front = fm.function("qwen4_gdn_lanes_front") catch null;
                    out.fused_hk_lanes_multi = fm.function("qwen4_gdn_fused_hk_lanes_multi") catch null;
                    out.lanes_ws = cuda.DeviceBuffer.alloc(driver, 7 * 1024 * 1024) catch null;
                    if (cuda.DeviceBuffer.alloc(driver, 8192)) |done_buf| {
                        if (driver.api.cuMemsetD8_v2(done_buf.ptr, 0, done_buf.len) == cuda.abi.success) {
                            out.split_done_ws = done_buf;
                        } else {
                            var tmp_buf = done_buf;
                            tmp_buf.free();
                        }
                    } else |_| {}
                    out.save_conv_fn = try fm.function("qwen4_gdn_save_conv");
                    out.prefill_front = try fm.function("qwen4_gdn_prefill_front");
                    out.prefill_front_wy = fm.function("qwen4_gdn_prefill_front_wy") catch null;
                    out.prefill_scan = try fm.function("qwen4_gdn_prefill_scan");
                    out.wy_prep = try fm.function("qwen4_gdn_wy_prep");
                    out.wy_scan = try fm.function("qwen4_gdn_wy_scan");
                    out.wy_prep_bf16 = fm.function("qwen4_gdn_wy_prep_bf16") catch null;
                    out.wy_prep_bf16_hk = fm.function("qwen4_gdn_wy_prep_bf16_hk") catch null;
                    out.wy_scan_bf16 = fm.function("qwen4_gdn_wy_scan_bf16") catch null;
                    if (std.c.getenv("TF_QWEN4_GDN_WY_TF32")) |ev| {
                        const sv = std.mem.span(ev);
                        if (std.mem.eql(u8, sv, "1") or std.mem.eql(u8, sv, "true")) out.wy_force_tf32 = true;
                    }
                    out.fast_mod = fm;
                    SaveConvCache.register(@intFromPtr(driver), @intFromPtr(out.save_conv_fn.?.handle));
                }
            }
            return out;
        }
        pub fn unloadDrained(self: *Self) void {
            if (self.split_done_ws) |*ws| ws.free();
            if (self.lanes_ws) |*ws| ws.free();
            if (self.prefill_ws) |*ws| ws.free();
            if (self.fast_mod) |*fm| {
                SaveConvCache.unregister(@intFromPtr(self.module.d));
                fm.unload();
            }
            self.module.unload();
            self.* = undefined;
        }
        pub fn close(self: *Self, stream: cuda.Stream) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            try stream.synchronize();
            self.unloadDrained();
        }
        fn ensureWorkspace(self: *Self, need: usize) !u64 {
            if (self.prefill_ws) |ws| {
                if (ws.len >= need) return ws.ptr;
            }
            if (self.prefill_ws) |*old| old.free();
            const fresh = try cuda.DeviceBuffer.alloc(self.module.d, need);
            self.prefill_ws = fresh;
            return fresh.ptr;
        }
        pub fn encode(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range) !void {
            return self.testEncode(stream, p, ranges, .production, 0);
        }
        /// High-occupancy GDN recurrence with fused conv-tail save (zero separate saveConv launch).
        pub fn encodeWithConv(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, conv_dest: wo.Range) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            try validate(p, ranges);
            const s = try sizes(p);
            const conv_need = try extent(p, s.conv_state);
            if (conv_dest.address == 0 or conv_dest.len < conv_need or conv_dest.address % 2 != 0) return error.Qwen4GdnBuffer;
            if (self.fast_mod == null) return error.Qwen4GdnControls;
            try self.encodeFast(stream, p, ranges, conv_dest);
        }
        /// Batched multi-stream GDN decode/verify: fused 1-kernel HBM-saturating path when SM-saturated, else split-V + norm.
        pub fn encodeBatched(
            self: *Self,
            stream: cuda.Stream,
            lanes_dev_ptr: u64,
            num_lanes: usize,
            batch_max_rows: usize,
            p: Params,
            cw: wo.Range,
            a_log: wo.Range,
            dt_bias: wo.Range,
            norm_w: wo.Range,
        ) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            if (num_lanes == 0 or batch_max_rows == 0 or batch_max_rows > 4096) return error.Qwen4GdnShape;
            if (batch_max_rows == 1) {
                const use_256 = num_lanes * p.values * 2 >= self.sms;
                const f_opt = if (use_256) self.fused_hk_lanes_1 else (self.fused_hk_lanes_1_512 orelse self.fused_hk_lanes_1);
                if (f_opt) |f_fused| {
                    const blk: u32 = if (!use_256 and self.fused_hk_lanes_1_512 != null) 512 else 256;
                    var a: cuda.Args = .{};
                    a.add(lanes_dev_ptr);
                    a.add(@as(u64, @intCast(cw.address)));
                    a.add(@as(u64, @intCast(a_log.address)));
                    a.add(@as(u64, @intCast(dt_bias.address)));
                    a.add(@as(u64, @intCast(norm_w.address)));
                    a.add(p.eps);
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    a.add(@as(c_int, @backingInt(p.gate)));
                    a.add(@as(c_int, p.weight_flags));
                    try cuda.launch.launch(f_fused, .{ .grid = .{ .x = @intCast(p.values), .y = 1, .z = @intCast(num_lanes) }, .block = .{ .x = blk } }, stream, &a);
                    return;
                }
            }
            if (batch_max_rows >= 2 and batch_max_rows <= 8) {
                if (num_lanes * p.values >= self.sms) {
                    if (self.fused_lanes_multi) |f_fused_m| {
                        var a: cuda.Args = .{};
                        a.add(lanes_dev_ptr);
                        a.add(@as(u64, @intCast(cw.address)));
                        a.add(@as(u64, @intCast(a_log.address)));
                        a.add(@as(u64, @intCast(dt_bias.address)));
                        a.add(@as(u64, @intCast(norm_w.address)));
                        a.add(p.eps);
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        a.add(@as(c_int, @backingInt(p.gate)));
                        a.add(@as(c_int, p.weight_flags));
                        try cuda.launch.launch(f_fused_m, .{ .grid = .{ .x = @intCast(p.values), .y = 1, .z = @intCast(num_lanes) }, .block = .{ .x = 256 } }, stream, &a);
                        return;
                    }
                } else {
                    if (self.fused_lanes_multi_split) |f_split_m| if (self.lanes_ws) |ws| if (self.split_done_ws) |done_ws| {
                        const split_v: usize = if (num_lanes * p.values * 4 <= self.sms * 2) 4 else 2;
                        const ys_bytes = alignUp(num_lanes * 8 * p.values * 128 * 2, 256);
                        const ss_bytes = alignUp(num_lanes * 8 * p.values * 4 * 4, 256);
                        if (ys_bytes + ss_bytes <= ws.len and num_lanes * p.values * 4 <= done_ws.len) {
                            var a: cuda.Args = .{};
                            a.add(lanes_dev_ptr);
                            a.add(@as(u64, @intCast(cw.address)));
                            a.add(@as(u64, @intCast(a_log.address)));
                            a.add(@as(u64, @intCast(dt_bias.address)));
                            a.add(@as(u64, @intCast(norm_w.address)));
                            a.add(p.eps);
                            a.add(ws.ptr);
                            a.add(ws.ptr + ys_bytes);
                            a.add(done_ws.ptr);
                            a.add(@as(c_int, @intCast(split_v)));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            a.add(@as(c_int, @backingInt(p.gate)));
                            a.add(@as(c_int, p.weight_flags));
                            try cuda.launch.launch(f_split_m, .{ .grid = .{ .x = @intCast(p.values), .y = @intCast(split_v), .z = @intCast(num_lanes) }, .block = .{ .x = 128 } }, stream, &a);
                            return;
                        }
                    };
                }
            }
            if (batch_max_rows > 1 and p.values == p.keys * 2) {
                if (self.lanes_front) |f_front| if (self.fused_hk_lanes_multi) |f_multi| if (self.norm_lanes_noconv orelse self.norm_lanes) |f_norm| if (self.lanes_ws) |ws| {
                    const tot_rows = num_lanes * batch_max_rows;
                    const qn_bytes = alignUp(tot_rows * p.keys * 128 * 4, 256);
                    const kn_bytes = alignUp(tot_rows * p.keys * 128 * 4, 256);
                    const v_bytes = alignUp(tot_rows * p.values * 128 * 2, 256);
                    const gb_bytes = alignUp(tot_rows * p.values * 2 * 4, 256);
                    if (qn_bytes + kn_bytes + v_bytes + gb_bytes <= ws.len) {
                        const qn_ptr = ws.ptr;
                        const kn_ptr = qn_ptr + qn_bytes;
                        const v_ptr = kn_ptr + kn_bytes;
                        const gb_ptr = v_ptr + v_bytes;

                        var a: cuda.Args = .{};
                        a.add(lanes_dev_ptr);
                        a.add(@as(u64, @intCast(cw.address)));
                        a.add(@as(u64, @intCast(a_log.address)));
                        a.add(@as(u64, @intCast(dt_bias.address)));
                        a.add(qn_ptr);
                        a.add(kn_ptr);
                        a.add(v_ptr);
                        a.add(gb_ptr);
                        a.add(@as(c_int, @intCast(batch_max_rows)));
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        a.add(@as(c_int, p.weight_flags));
                        try cuda.launch.launch(f_front, .{ .grid = .{ .x = @intCast(2 * p.keys + p.values), .y = @intCast(num_lanes), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);

                        a = .{};
                        a.add(lanes_dev_ptr);
                        a.add(qn_ptr);
                        a.add(kn_ptr);
                        a.add(v_ptr);
                        a.add(gb_ptr);
                        a.add(@as(c_int, @intCast(batch_max_rows)));
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        try cuda.launch.launch(f_multi, .{ .grid = .{ .x = @intCast(p.keys), .y = 8, .z = @intCast(num_lanes) }, .block = .{ .x = 256 } }, stream, &a);

                        a = .{};
                        a.add(lanes_dev_ptr);
                        a.add(@as(u64, @intCast(norm_w.address)));
                        a.add(p.eps);
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        a.add(@as(c_int, @backingInt(p.gate)));
                        a.add(@as(c_int, p.weight_flags));
                        try cuda.launch.launch(f_norm, .{ .grid = .{ .x = @intCast((p.values * batch_max_rows + 3) / 4), .y = 1, .z = @intCast(num_lanes) }, .block = .{ .x = 128 } }, stream, &a);
                        return;
                    }
                };
            }
            const f_step = self.tile_lanes orelse return error.Qwen4GdnControls;
            const f_norm = self.norm_lanes orelse return error.Qwen4GdnControls;
            var a: cuda.Args = .{};
            a.add(lanes_dev_ptr);
            a.add(@as(u64, @intCast(cw.address)));
            a.add(@as(u64, @intCast(a_log.address)));
            a.add(@as(u64, @intCast(dt_bias.address)));
            a.add(@as(c_int, @intCast(p.keys)));
            a.add(@as(c_int, @intCast(p.values)));
            a.add(@as(c_int, p.weight_flags));
            try cuda.launch.launch(f_step, .{ .grid = .{ .x = @intCast(p.values), .y = 8, .z = @intCast(num_lanes) }, .block = .{ .x = 128 } }, stream, &a);

            a = .{};
            a.add(lanes_dev_ptr);
            a.add(@as(u64, @intCast(norm_w.address)));
            a.add(p.eps);
            a.add(@as(c_int, @intCast(p.keys)));
            a.add(@as(c_int, @intCast(p.values)));
            a.add(@as(c_int, @backingInt(p.gate)));
            a.add(@as(c_int, p.weight_flags));
            try cuda.launch.launch(f_norm, .{ .grid = .{ .x = @intCast((p.values * batch_max_rows + 3) / 4), .y = 1, .z = @intCast(num_lanes) }, .block = .{ .x = 128 } }, stream, &a);
        }
        fn encodeFast(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, conv_dest: ?wo.Range) !void {
            const s = try sizes(p);
            const state_stride_f32: u64 = @intCast((if (p.row_stride == 0) s.state else p.row_stride) / 4);
            const conv_stride_bf16: u64 = @intCast((if (p.row_stride == 0) s.conv_state else p.row_stride) / 2);
            const final_i: c_int = if (p.final_only) 1 else 0;
            const conv_ptr: u64 = if (conv_dest) |cd| @intCast(cd.address) else 0;

            if (p.rows >= 32) {
                const use_wy = p.final_only and p.rows >= 64 and self.wy_prep != null and self.wy_scan != null;
                const use_wy_bf16 = use_wy and !self.wy_force_tf32 and self.prefill_front_wy != null and self.wy_prep_bf16 != null and self.wy_scan_bf16 != null;
                if (use_wy_bf16) {
                    const num_chunks = (p.rows + 63) / 64;
                    const qn_bytes = alignUp(p.rows * p.keys * 128 * 2, 256);
                    const kn_bytes = alignUp(p.rows * p.keys * 128 * 2, 256);
                    const v_bytes = alignUp(p.rows * p.values * 128 * 2, 256);
                    const beta_bytes = alignUp(p.rows * p.values * 4, 256);
                    const glog_bytes = alignUp(p.rows * p.values * 4, 256);
                    const w_bytes = alignUp(num_chunks * p.values * 64 * 128 * 2, 256);
                    const u_bytes = alignUp(num_chunks * p.values * 64 * 128 * 2, 256);
                    const m_bytes = alignUp(num_chunks * p.values * 64 * 64 * 2, 256);
                    const g_bytes = alignUp(num_chunks * p.values * 64 * 4, 256);
                    const total_ws = qn_bytes + kn_bytes + v_bytes + beta_bytes + glog_bytes + w_bytes + u_bytes + m_bytes + g_bytes;

                    const base = try self.ensureWorkspace(total_ws);
                    const qn_ptr = base;
                    const kn_ptr = qn_ptr + qn_bytes;
                    const v_ptr = kn_ptr + kn_bytes;
                    const beta_ptr = v_ptr + v_bytes;
                    const glog_ptr = beta_ptr + beta_bytes;
                    const w_ptr = glog_ptr + glog_bytes;
                    const u_ptr = w_ptr + w_bytes;
                    const m_ptr = u_ptr + u_bytes;
                    const g_ptr = m_ptr + m_bytes;

                    var a: cuda.Args = .{};
                    a.add(@as(u64, @intCast(ranges[0].address)));
                    a.add(@as(u64, @intCast(ranges[1].address)));
                    a.add(@as(u64, @intCast(ranges[2].address)));
                    a.add(@as(u64, @intCast(ranges[4].address)));
                    a.add(@as(u64, @intCast(ranges[5].address)));
                    a.add(qn_ptr);
                    a.add(kn_ptr);
                    a.add(v_ptr);
                    a.add(beta_ptr);
                    a.add(glog_ptr);
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    a.add(@as(c_int, p.weight_flags));
                    try cuda.launch.launch(self.prefill_front_wy.?, .{ .grid = .{ .x = @intCast((p.rows + 31) / 32), .y = @intCast(2 * p.keys + p.values) }, .block = .{ .x = 128 } }, stream, &a);

                    a = .{};
                    a.add(qn_ptr);
                    a.add(kn_ptr);
                    a.add(v_ptr);
                    a.add(beta_ptr);
                    a.add(glog_ptr);
                    a.add(w_ptr);
                    a.add(u_ptr);
                    a.add(m_ptr);
                    a.add(g_ptr);
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    if (p.values == p.keys * 2 and self.wy_prep_bf16_hk != null) {
                        try cuda.launch.launch(self.wy_prep_bf16_hk.?, .{ .grid = .{ .x = @intCast(num_chunks), .y = @intCast(p.keys) }, .block = .{ .x = 256 } }, stream, &a);
                    } else {
                        try cuda.launch.launch(self.wy_prep_bf16.?, .{ .grid = .{ .x = @intCast(num_chunks), .y = @intCast(p.values) }, .block = .{ .x = 256 } }, stream, &a);
                    }

                    a = .{};
                    a.add(qn_ptr);
                    a.add(kn_ptr);
                    a.add(w_ptr);
                    a.add(u_ptr);
                    a.add(m_ptr);
                    a.add(g_ptr);
                    a.add(@as(u64, @intCast(ranges[3].address)));
                    a.add(@as(u64, @intCast(ranges[9].address)));
                    a.add(@as(u64, @intCast(ranges[7].address)));
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    try cuda.launch.launch(self.wy_scan_bf16.?, .{ .grid = .{ .x = 4, .y = @intCast(p.values) }, .block = .{ .x = 256 } }, stream, &a);
                } else {
                const qn_bytes = alignUp(p.rows * p.keys * 128 * 4, 256);
                const kn_bytes = alignUp(p.rows * p.keys * 128 * 4, 256);
                const v_bytes = alignUp(p.rows * p.values * 128 * 2, 256);
                const gb_bytes = alignUp(p.rows * p.values * 2 * 4, 256);
                const glog_bytes = alignUp(p.rows * p.values * 4, 256);
                var total_ws = qn_bytes + kn_bytes + v_bytes + gb_bytes + glog_bytes;
                const num_chunks = (p.rows + 63) / 64;
                const w_bytes = if (use_wy) alignUp(num_chunks * p.values * 64 * 128 * 4, 256) else 0;
                const u_bytes = if (use_wy) alignUp(num_chunks * p.values * 64 * 128 * 4, 256) else 0;
                const m_bytes = if (use_wy) alignUp(num_chunks * p.values * 64 * 64 * 4, 256) else 0;
                const g_bytes = if (use_wy) alignUp(num_chunks * p.values * 64 * 4, 256) else 0;
                total_ws += w_bytes + u_bytes + m_bytes + g_bytes;

                const base = try self.ensureWorkspace(total_ws);
                const qn_ptr = base;
                const kn_ptr = qn_ptr + qn_bytes;
                const v_ptr = kn_ptr + kn_bytes;
                const gb_ptr = v_ptr + v_bytes;
                const glog_ptr = gb_ptr + gb_bytes;

                var a: cuda.Args = .{};
                a.add(@as(u64, @intCast(ranges[0].address)));
                a.add(@as(u64, @intCast(ranges[1].address)));
                a.add(@as(u64, @intCast(ranges[2].address)));
                a.add(@as(u64, @intCast(ranges[4].address)));
                a.add(@as(u64, @intCast(ranges[5].address)));
                a.add(qn_ptr);
                a.add(kn_ptr);
                a.add(v_ptr);
                a.add(gb_ptr);
                a.add(glog_ptr);
                a.add(@as(c_int, @intCast(p.rows)));
                a.add(@as(c_int, @intCast(p.keys)));
                a.add(@as(c_int, @intCast(p.values)));
                a.add(@as(c_int, p.weight_flags));
                a.add(@as(c_int, 0)); // bit-exact FP32 qn/kn (tf32 rounded after expG/beta_exp scale, matching baseline)
                try cuda.launch.launch(self.prefill_front.?, .{ .grid = .{ .x = @intCast((p.rows + 15) / 16), .y = @intCast(2 * p.keys + p.values) }, .block = .{ .x = 128 } }, stream, &a);

                if (use_wy) {
                    const w_ptr = glog_ptr + glog_bytes;
                    const u_ptr = w_ptr + w_bytes;
                    const m_ptr = u_ptr + u_bytes;
                    const g_ptr = m_ptr + m_bytes;

                    a = .{};
                    a.add(qn_ptr);
                    a.add(kn_ptr);
                    a.add(v_ptr);
                    a.add(gb_ptr);
                    a.add(glog_ptr);
                    a.add(w_ptr);
                    a.add(u_ptr);
                    a.add(m_ptr);
                    a.add(g_ptr);
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    try cuda.launch.launch(self.wy_prep.?, .{ .grid = .{ .x = @intCast(num_chunks), .y = @intCast(p.values) }, .block = .{ .x = 256 } }, stream, &a);

                    a = .{};
                    a.add(qn_ptr);
                    a.add(kn_ptr);
                    a.add(w_ptr);
                    a.add(u_ptr);
                    a.add(m_ptr);
                    a.add(g_ptr);
                    a.add(@as(u64, @intCast(ranges[3].address)));
                    a.add(@as(u64, @intCast(ranges[9].address)));
                    a.add(@as(u64, @intCast(ranges[7].address)));
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    try cuda.launch.launch(self.wy_scan.?, .{ .grid = .{ .x = 4, .y = @intCast(p.values) }, .block = .{ .x = 256 } }, stream, &a);
                } else {
                    a = .{};
                    a.add(qn_ptr);
                    a.add(kn_ptr);
                    a.add(v_ptr);
                    a.add(gb_ptr);
                    a.add(@as(u64, @intCast(ranges[3].address)));
                    a.add(@as(u64, @intCast(ranges[9].address)));
                    a.add(@as(u64, @intCast(ranges[7].address)));
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    a.add(state_stride_f32);
                    a.add(final_i);
                    try cuda.launch.launch(self.prefill_scan.?, .{ .grid = .{ .x = @intCast(p.values), .y = 8 }, .block = .{ .x = 128 } }, stream, &a);
                }
                }
            } else {
                var a: cuda.Args = .{};
                a.add(@as(u64, @intCast(ranges[0].address)));
                a.add(@as(u64, @intCast(ranges[1].address)));
                a.add(@as(u64, @intCast(ranges[2].address)));
                a.add(@as(u64, @intCast(ranges[3].address)));
                a.add(@as(u64, @intCast(ranges[4].address)));
                a.add(@as(u64, @intCast(ranges[5].address)));
                a.add(@as(c_int, @intCast(p.rows)));
                a.add(@as(u64, @intCast(ranges[7].address)));
                a.add(@as(u64, @intCast(ranges[9].address)));
                a.add(@as(c_int, @intCast(p.keys)));
                a.add(@as(c_int, @intCast(p.values)));
                a.add(@as(c_int, p.weight_flags));
                a.add(state_stride_f32);
                a.add(final_i);
                if (p.rows <= 4) {
                    try cuda.launch.launch(self.tile16.?, .{ .grid = .{ .x = @intCast(p.values), .y = 8 }, .block = .{ .x = 128 } }, stream, &a);
                } else {
                    try cuda.launch.launch(self.tile32.?, .{ .grid = .{ .x = @intCast(p.values), .y = 4 }, .block = .{ .x = 256 } }, stream, &a);
                }
            }

            var na: cuda.Args = .{};
            na.add(@as(u64, @intCast(ranges[0].address)));
            na.add(@as(u64, @intCast(ranges[1].address)));
            na.add(@as(u64, @intCast(ranges[6].address)));
            na.add(p.eps);
            na.add(@as(c_int, @intCast(p.rows)));
            na.add(@as(u64, @intCast(ranges[7].address)));
            na.add(@as(u64, @intCast(ranges[8].address)));
            na.add(conv_ptr);
            na.add(conv_stride_bf16);
            na.add(@as(c_int, @intCast(p.keys)));
            na.add(@as(c_int, @intCast(p.values)));
            na.add(@as(c_int, @backingInt(p.gate)));
            na.add(@as(c_int, p.weight_flags));
            na.add(final_i);
            try cuda.launch.launch(self.norm_gate.?, .{ .grid = .{ .x = @intCast((p.values * p.rows + 3) / 4), .y = 1 }, .block = .{ .x = 128 } }, stream, &na);
        }
        pub fn testEncode(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, control: Control, repeat: u32) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            if (repeat > std.math.maxInt(c_int)) return error.Qwen4GdnShape;
            try validate(p, ranges);
            if (control == .production and self.fast_mod != null) {
                return self.encodeFast(stream, p, ranges, null);
            }
            const function = if (control == .production) self.function else (self.controls orelse return error.Qwen4GdnControls)[@backingInt(control) - 1];
            var args: cuda.Args = .{};
            for (ranges[0..7]) |range| args.add(@as(u64, @intCast(range.address)));
            args.add(p.eps);
            args.add(@as(c_int, @intCast(p.rows)));
            for (ranges[7..]) |range| args.add(@as(u64, @intCast(range.address)));
            args.add(@as(c_int, @intCast(p.keys)));
            args.add(@as(c_int, @intCast(p.values)));
            args.add(@as(c_int, @backingInt(p.gate)));
            args.add(@as(c_int, p.weight_flags));
            args.add(@as(u64, @intCast((if (p.row_stride == 0) (try sizes(p)).state else p.row_stride) / 4)));
            if (control != .production) args.add(@as(c_int, @intCast(repeat)));
            try cuda.launch.launch(function, .{ .grid = .{ .x = @intCast(p.values) }, .block = .{ .x = 1024 } }, stream, &args);
        }
    };
}
