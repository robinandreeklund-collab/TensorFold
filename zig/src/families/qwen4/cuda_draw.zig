//! Keyed CUDA draws and raw BF16 argmax reuse the maintained images; readback contains token IDs only.
const std = @import("std");
pub const max_rows: usize = 512;
pub fn Drawer(comptime C: type, comptime L: type, comptime B: type) type {
    const Tensor = @import("arena.zig").Arena(B).Tensor;
    return struct {
        const Self = @This();
        pub const Rule = C.sample.Rule;
        backend: *B,
        vocab: usize,
        rows: usize,
        words: usize,
        output: B.Buffer = undefined,
        meta: B.Buffer = undefined,
        sample: C.Module = undefined,
        argmax: C.Module = undefined,
        modules: usize = 0,
        buffers: usize = 0,
        draws: C.sample.Draws = undefined,
        greedy: C.Function = undefined,
        host_copy: ?C.Function = null, // tf_copy_u32_host_kernel
        host_ids: ?[*]volatile u32 = null, // page-locked mapped token ids (max_rows), host side
        host_ids_dev: u64 = 0,
        greedy_part: ?C.Function = null,
        greedy_join: ?C.Function = null,
        sms: usize = 64,
        mask: C.Function = undefined,
        pub fn bytes(vocab: usize, rows: usize, streams: usize) !usize {
            if (vocab == 0 or rows == 0 or rows > max_rows or streams == 0 or streams > 128 or rows > std.math.maxInt(i32) / vocab) return error.Qwen4DrawShape;
            const metadata = try std.math.mul(usize, rows, @sizeOf(C.sample.Rule) + 4 + 4 * ((vocab + 31) / 32));
            return std.math.add(usize, metadata, try std.math.mul(usize, try std.math.add(usize, rows, streams), 4));
        }
        pub fn load(b: *B, vocab: usize, rows: usize, streams: usize, sample: []const u8, argmax: []const u8) !Self {
            _ = try bytes(vocab, rows, streams);
            try b.enter();
            var out: Self = .{ .backend = b, .vocab = vocab, .rows = rows, .words = (vocab + 31) / 32 };
            errdefer out.deinitDrained();
            out.sample = try C.Module.load(b.driver, sample);
            out.modules = 1;
            out.argmax = try C.Module.load(b.driver, argmax);
            out.modules = 2;
            out.draws = try C.sample.Draws.resolve(out.sample);
            if (out.draws.draw_rows_fn == null) return error.Qwen4DrawRowsMissing;
            out.mask = try out.sample.function("tf_grammar_mask");
            out.greedy = try out.argmax.function("tf_argmax_rows_i32_kernel");
            out.greedy_part = out.argmax.function("tf_argmax_rows_i32_part_kernel") catch null;
            out.greedy_join = out.argmax.function("tf_argmax_rows_i32_join_kernel") catch null;
            if (comptime @hasField(B, "driver") and @hasDecl(C, "abi")) zc: {
                if (std.c.getenv("TF_ZC_TOKENS")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) break :zc;
                const f = out.argmax.function("tf_copy_u32_host_kernel") catch break :zc;
                var hp: ?*anyopaque = null;
                // CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP
                if (b.driver.api.cuMemHostAlloc(@ptrCast(&hp), max_rows * 4, 0x01 | 0x02) != 0 or hp == null) break :zc;
                var dp: C.abi.DevicePtr = 0;
                if (b.driver.api.cuMemHostGetDevicePointer_v2(&dp, hp, 0) != 0) {
                    _ = b.driver.api.cuMemFreeHost(hp);
                    break :zc;
                }
                out.host_copy = f;
                out.host_ids = @ptrCast(@alignCast(hp));
                out.host_ids_dev = dp;
            }
            if (try out.mask.attribute(.max_threads_per_block) < 256 or try out.greedy.attribute(.max_threads_per_block) < 256 or try out.draws.draw_rows_fn.?.attribute(.max_threads_per_block) < 1024) return error.Qwen4DrawThreads;
            if (out.greedy_part) |gp| {
                if (try gp.attribute(.max_threads_per_block) < 256) out.greedy_part = null;
            }
            if (out.greedy_join) |gj| {
                if (try gj.attribute(.max_threads_per_block) < 32) out.greedy_join = null;
            }
            var dev: C.abi.Device = 0;
            var sm_count: c_int = 0;
            if (b.driver.api.cuCtxGetDevice(&dev) == 0 and b.driver.api.cuDeviceGetAttribute(&sm_count, .multiprocessor_count, dev) == 0 and sm_count > 0) {
                out.sms = @intCast(sm_count);
            }
            out.meta = try b.allocate(rows * (@sizeOf(C.sample.Rule) + 4 + out.words * 4));
            out.buffers = 1;
            out.output = try b.allocate((rows + streams) * 4);
            out.buffers = 2;
            return out;
        }
        pub fn deinitDrained(d: *Self) void {
            if (comptime @hasField(B, "driver")) if (d.host_ids) |h| {
                _ = d.backend.driver.api.cuMemFreeHost(@ptrCast(@volatileCast(h)));
            };
            if (d.buffers == 2) d.backend.release(d.output);
            if (d.buffers > 0) d.backend.release(d.meta);
            if (d.modules == 2) d.argmax.unload();
            if (d.modules > 0) d.sample.unload();
            d.* = undefined;
        }
        pub fn close(d: *Self) !void {
            try d.backend.drain();
            d.deinitDrained();
        }
        pub fn ruleFor(sampling: ?L.Sampling) ?C.sample.Rule {
            return C.sample.ruleFor(sampling);
        }
        pub fn draw(d: *Self, logits: Tensor, offset: usize, positions: []const u64, sampling: ?L.Sampling, bits: []const u32) !void {
            const n = positions.len;
            if (n == 0 or n > d.rows or n > max_rows or logits.rows != n or logits.width != d.vocab or logits.kind != .bf16 or offset % 4 != 0 or offset > d.output.len or n * 4 > d.output.len - offset) return error.Qwen4DrawShape;
            if (logits.buffer.d != d.backend.driver or logits.offset > logits.buffer.len or try logits.bytes() > logits.buffer.len - logits.offset) return error.Qwen4DrawBuffer;
            if (bits.len != 0 and bits.len != n * d.words) return error.Qwen4DrawMask;
            try @import("draw_inputs.zig").check(d.vocab, positions, sampling, bits);
            var pos: [max_rows]i32 = undefined;
            for (positions, 0..) |p, i| {
                if (p == 0 or p > std.math.maxInt(i32)) return error.Qwen4DrawPosition;
                pos[i] = @intCast(p - 1);
            }
            try d.backend.enter();
            const ptr = try logits.buffer.at(logits.offset);
            const output = try d.output.at(offset);
            if (bits.len > 0) {
                const off = d.rows * (@sizeOf(C.sample.Rule) + 4);
                try d.backend.write(d.meta, off, std.mem.sliceAsBytes(bits));
                var args: C.Args = .{};
                args.add(ptr);
                args.add(@as(u32, @intCast(d.vocab)));
                args.add(try d.meta.at(off));
                args.add(@as(u32, @intCast(d.words)));
                try C.launch.launch(d.mask, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, d.backend.stream, &args);
            }
            if (C.sample.ruleFor(sampling)) |rule| {
                const rules: [max_rows]C.sample.Rule = @splat(rule);
                try d.backend.write(d.meta, 0, std.mem.sliceAsBytes(rules[0..n]));
                const off = d.rows * @sizeOf(C.sample.Rule);
                try d.backend.write(d.meta, off, std.mem.sliceAsBytes(pos[0..n]));
                const scratch_off = d.rows * (@sizeOf(C.sample.Rule) + 4);
                const scratch: ?u64 = if (d.words * 4 >= C.sample.Draws.row_scratch) try d.meta.at(scratch_off) else null;
                try d.draws.drawRows(d.backend.stream, ptr, d.vocab, d.meta.ptr, try d.meta.at(off), output, n, scratch);
            } else {
                const target_ctas: usize = if (n == 1) @max(d.sms, 1) else @max(d.sms * 2, 1);
                const want_parts = (target_ctas + n - 1) / n;
                const max_work_parts = d.vocab / (256 * 8);
                const max_meta_parts = d.meta.len / (n * 16);
                const parts: usize = @min(@min(want_parts, @min(max_work_parts, max_meta_parts)), 256);
                if (d.greedy_part != null and d.greedy_join != null and d.vocab >= 32768 and parts >= 2) {
                    var pargs: C.Args = .{};
                    pargs.add(ptr);
                    pargs.add(d.meta.ptr);
                    pargs.add(@as(i64, @intCast(n)));
                    pargs.add(@as(i64, @intCast(d.vocab)));
                    pargs.add(@as(i64, @intCast(d.vocab)));
                    pargs.add(@as(i32, 0));
                    pargs.add(@as(i32, @intCast(parts)));
                    try C.launch.launch(d.greedy_part.?, .{ .grid = .{ .x = @intCast(parts), .y = @intCast(n) }, .block = .{ .x = 256 } }, d.backend.stream, &pargs);
                    var jargs: C.Args = .{};
                    jargs.add(d.meta.ptr);
                    jargs.add(output);
                    jargs.add(@as(i64, @intCast(n)));
                    jargs.add(@as(i32, @intCast(parts)));
                    try C.launch.launch(d.greedy_join.?, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 32 } }, d.backend.stream, &jargs);
                } else {
                    var args: C.Args = .{};
                    args.add(ptr);
                    args.add(output);
                    args.add(@as(i64, @intCast(n)));
                    args.add(@as(i64, @intCast(d.vocab)));
                    args.add(@as(i64, @intCast(d.vocab)));
                    args.add(@as(i32, 0));
                    try C.launch.launch(d.greedy, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, d.backend.stream, &args);
                }
            }
        }
        /// Batched heterogeneous sampling across multiple unmasked streams in one single `drawRows` kernel launch.
        pub fn drawRules(d: *Self, logits: Tensor, offset: usize, positions: []const u64, rules: []const C.sample.Rule) !void {
            const n = positions.len;
            if (n == 0 or n > d.rows or n > max_rows or rules.len != n or logits.rows != n or logits.width != d.vocab or logits.kind != .bf16 or offset % 4 != 0 or offset > d.output.len or n * 4 > d.output.len - offset) return error.Qwen4DrawShape;
            if (logits.buffer.d != d.backend.driver or logits.offset > logits.buffer.len or try logits.bytes() > logits.buffer.len - logits.offset) return error.Qwen4DrawBuffer;
            var pos: [max_rows]i32 = undefined;
            for (positions, 0..) |p, i| {
                if (p == 0 or p > std.math.maxInt(i32)) return error.Qwen4DrawPosition;
                pos[i] = @intCast(p - 1);
            }
            try d.backend.enter();
            const ptr = try logits.buffer.at(logits.offset);
            const output = try d.output.at(offset);
            try d.backend.write(d.meta, 0, std.mem.sliceAsBytes(rules));
            const off = d.rows * @sizeOf(C.sample.Rule);
            try d.backend.write(d.meta, off, std.mem.sliceAsBytes(pos[0..n]));
            const scratch_off = d.rows * (@sizeOf(C.sample.Rule) + 4);
            const scratch: ?u64 = if (d.words * 4 >= C.sample.Draws.row_scratch) try d.meta.at(scratch_off) else null;
            try d.draws.drawRows(d.backend.stream, ptr, d.vocab, d.meta.ptr, try d.meta.at(off), output, n, scratch);
        }
        pub fn read(d: *Self, offset: usize, out: []u32) !void {
            if (offset % 4 != 0 or offset > d.output.len or out.len * 4 > d.output.len - offset) return error.Qwen4DrawBuffer;
            // a discrete GPU: the copy rides the stream into this thread's page-locked bounce, so the one drain also
            // lands the tokens (a synchronous pageable cuMemcpyDtoH after it took 24 us a token)
            if (comptime @hasField(B, "driver")) if (d.host_copy) |f| if (out.len > 0 and out.len <= max_rows) {
                try d.backend.enter();
                var a: C.Args = .{};
                a.add(try d.output.at(offset));
                a.add(d.host_ids_dev);
                a.add(@as(i32, @intCast(out.len)));
                try C.launch.launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, d.backend.stream, &a);
                try d.backend.drain();
                const h = d.host_ids.?;
                for (out, 0..) |*o, i| o.* = h[i];
                for (out) |token| if (token >= d.vocab) return error.Qwen4DrawToken;
                return;
            };
            if (comptime @hasDecl(C, "download_stage") and @hasField(B, "driver")) {
                const n = out.len * 4;
                if (n > 0 and n <= 64 << 10 and !(try C.download_stage.integrated(d.backend.driver))) {
                    try d.backend.enter();
                    const bounce = try C.download_stage.take(d.backend.driver, n);
                    const src = try d.output.at(offset);
                    try d.backend.driver.check(d.backend.driver.api.cuMemcpyDtoHAsync_v2(bounce.ptr, src, n, d.backend.stream.handle), "cuMemcpyDtoHAsync");
                    try d.backend.drain();
                    @memcpy(std.mem.sliceAsBytes(out), bounce[0..n]);
                    for (out) |token| if (token >= d.vocab) return error.Qwen4DrawToken;
                    return;
                }
            }
            try d.backend.drain();
            try d.output.download(offset, std.mem.sliceAsBytes(out));
            for (out) |token| if (token >= d.vocab) return error.Qwen4DrawToken;
        }
    };
}
