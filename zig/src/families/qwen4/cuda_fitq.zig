//! Single-device CUDA FITQ 1.0 dense projection and mixed-code routed MoE execution for Qwen4.
const std = @import("std");
const core = @import("core");
const fitq_file = core.fitq;
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const moe = @import("moe_quant.zig");
const pack = @import("fitq_pack.zig");
const native = @import("cuda_experts.zig");
const Reader = @import("reader.zig").Reader;

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

pub fn Engine(comptime C: type) type {
    const fq = C.fitq;
    const fmoe = fq.moe;
    const fdense = fq.dense;
    const Code = fq.Code;

    return struct {
        const Self = @This();

        const Layer = struct {
            weights: C.DeviceBuffer,
            owned: fmoe.Owned,
            fn deinit(self: *Layer) void {
                self.owned.free();
                self.weights.free();
            }
        };

        a: std.mem.Allocator,
        kernels: fq.Kernels,
        moe_kernels: fmoe.Experts,
        experts_mod: C.Module,
        router: C.grouped.Router,
        route_fn: C.Function,
        mix_fn: C.Function,
        mix_f32_fn: ?C.Function = null,
        rot_u1_plain8_2k_fn: ?C.Function = null,
        narrow_wn_t5_2_fn: ?C.Function = null,
        narrow_wn_t6_2_fn: ?C.Function = null,
        dense_buf: C.DeviceBuffer,
        sk_nacc: ?C.DeviceBuffer = null,
        sk_cnt: ?C.DeviceBuffer = null,
        kit: fdense.Kit,
        pair_map: std.AutoHashMapUnmanaged(u64, u32) = .empty,
        layers: []Layer,
        work: ?fmoe.Work = null,
        plan_buf: ?C.DeviceBuffer = null,
        plan: C.grouped.Plan = undefined,
        y_f32: ?C.DeviceBuffer = null,
        rows: usize,
        experts: usize,
        hidden: usize,
        intermediate: usize,

        fn recordCode(r: *const fitq_file.Record) !Code {
            return switch (r.kind) {
                .@"packed" => switch (r.code orelse return error.UnsupportedFitqCode) {
                    .t2 => .t2,
                    .t2p5 => .t2p5,
                    .t3 => .t3,
                    .t3p5 => .t3p5,
                    .t4 => .t4,
                    .t5 => .t5,
                    .t6 => .t6,
                },
                .plain8 => .plain8,
                else => error.UnsupportedFitqKind,
            };
        }

        fn recordRawBytes(r: *const fitq_file.Record) ![]const u8 {
            return switch (r.kind) {
                .@"packed" => if (r.parts.streams.len > 0) r.parts.streams else error.FitqMissingPart,
                .plain8 => if (r.parts.u8.len > 0) r.parts.u8 else error.FitqMissingPart,
                else => error.UnsupportedFitqKind,
            };
        }

        fn recordUnit(r: *const fitq_file.Record) f64 {
            return if (r.kind == .plain8) 1.0 else r.unit;
        }

        fn recordGpuBytes(r: *const fitq_file.Record) !usize {
            const code = try recordCode(r);
            const n: u32 = @intCast(r.shape[0]);
            const k: u32 = @intCast(r.shape[1]);
            var total = alignUp(try fq.layout(code, n, k), 256);
            total = try std.math.add(usize, total, alignUp(2 * @as(usize, n), 16));
            if (r.rot_out > 1) {
                const os = ((@as(usize, n) + 31) / 32) * 4;
                total = try std.math.add(usize, total, alignUp(os, 16));
            }
            return total;
        }

        fn denseRecordGpuBytes(r: *const fitq_file.Record) !usize {
            var total = try recordGpuBytes(r);
            const code = try recordCode(r);
            if (code.hasVsum()) {
                const n: u32 = @intCast(r.shape[0]);
                total = try std.math.add(usize, total, alignUp(@as(usize, fq.host.rows128(n)) * 4, 16));
            }
            return total;
        }

        fn pairKey(a_idx: u32, b_idx: u32) u64 {
            return (@as(u64, a_idx) << 32) | @as(u64, b_idx);
        }

        /// Select direct-from-sW MoE tile:
        /// - rows * top >= experts * 48 (e.g. 2048-tok prefill, avg >= 48 tok/expert): prompt_tile (128 = pre4 for <=64 + pre8 for 65..128)
        ///   cuts hot-expert weight reads 2x while keeping cold experts in 4-warp pre4.
        /// - rows >= 65: quarter_tile (64-tok IMMA + fused scatter), avoiding legacy decodeTable and split verify.
        fn qwen4MoeTile(lay: fmoe.Layer, rows: usize, top: usize, smem_optin: u32) usize {
            if (rows >= 65) {
                if (std.c.getenv("TF_QWEN4_MOE_TILE")) |ev| {
                    if (std.fmt.parseInt(usize, std.mem.span(ev), 10)) |ov| {
                        if (ov == fmoe.quarter_tile or ov == fmoe.prompt_tile) {
                            return fmoe.capTileForSmem(ov, smem_optin);
                        }
                    } else |_| {}
                }
                // Measured A/B at rows=2048 on 5.00bpw: single-launch occ=4 pre4 (tile=64) beats 2-launch pre4+pre8 (tile=128)
                // by +7.1% on both 4K (8863 vs 8274 tok/s) and 16K (8335 vs 7804 tok/s); keep TF_QWEN4_MOE_TILE override.
            }
            const base = fmoe.capTileForSmem(fmoe.tileFor(lay, rows, top), smem_optin);
            if (base == fmoe.tile and rows >= 65) {
                return fmoe.capTileForSmem(fmoe.quarter_tile, smem_optin);
            }
            return base;
        }

        /// Conservative upper bound of all FITQ device allocations (dense weights, routed experts, runtime scratch).
        pub fn bytes(a: std.mem.Allocator, c: *const cfg.Config, r: *const Reader, rows: usize, p: *cfg.Problem) !usize {
            const file = if (r.fitq) |*f| f else return p.reject("model.fitq");
            var seen_signs: std.StringHashMapUnmanaged(void) = .empty;
            defer seen_signs.deinit(a);

            var total: usize = 0;
            // Dense quantized matrices via schema walk
            var counter = struct {
                file: *const fitq_file.File,
                seen: *std.StringHashMapUnmanaged(void),
                a: std.mem.Allocator,
                total: usize = 0,
                pub fn take(self: *@This(), name: []const u8, w: schema.Want) !void {
                    if (w.role != .matrix) return;
                    var buf: [320]u8 = undefined;
                    const key = try std.fmt.bufPrint(&buf, "{s}.weight", .{name});
                    const rec = self.file.record(key) orelse return error.TensorNotFound;
                    if (rec.kind == .exact) return;
                    self.total = try std.math.add(usize, self.total, try denseRecordGpuBytes(rec));
                    if (rec.sign_in) |sn| {
                        if (!self.seen.contains(sn)) {
                            try self.seen.put(self.a, sn, {});
                            const sr = self.file.record(sn) orelse return error.TensorNotFound;
                            const bits = sr.parts.bits;
                            if (bits.len == 0) return error.FitqMissingPart;
                            self.total = try std.math.add(usize, self.total, alignUp(bits.len, 16));
                        }
                    }
                }
            }{ .file = file, .seen = &seen_signs, .a = a };
            try schema.walkLayout(c, r.namespace, .int8row, .safetensors, &counter, p);
            total = try std.math.add(usize, total, alignUp(counter.total, 256) + 256);

            // Routed MoE layers
            if (c.experts > 0) {
                try moe.geometry(c);
                const pre = r.namespace.prefix();
                var buf: [256]u8 = undefined;
                for (0..c.layers) |l| {
                    var layer_bytes: usize = 0;
                    for (0..c.experts) |e| {
                        const gu = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.gate_up", .{ pre, l, e })) orelse return p.reject("gate_up");
                        const dn = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.down", .{ pre, l, e })) orelse return p.reject("down");
                        layer_bytes = try std.math.add(usize, layer_bytes, try recordGpuBytes(gu));
                        layer_bytes = try std.math.add(usize, layer_bytes, try recordGpuBytes(dn));
                        if (e == 0) {
                            if (gu.sign_in) |sn| {
                                const sr = file.record(sn) orelse return p.reject(sn);
                                layer_bytes = try std.math.add(usize, layer_bytes, alignUp(sr.parts.bits.len, 16));
                            }
                        }
                        if (dn.sign_in) |sn| {
                            const sr = file.record(sn) orelse return p.reject(sn);
                            layer_bytes = try std.math.add(usize, layer_bytes, alignUp(sr.parts.bits.len, 16));
                        }
                    }
                    // Owned descriptor table + mixed-code maps + dn signs copy
                    const meta_bytes = 2 * c.experts * @sizeOf(fmoe.W) + c.experts * ((c.intermediate + 31) / 32) * 4 + 2 * c.experts;
                    total = try std.math.add(usize, total, alignUp(layer_bytes, 256) + alignUp(meta_bytes, 256));
                }
                // MoE work + y_f32 + plan_buf scaled to rows (up to 2048).
                // Matches fitq_moe_work.zig Work.init (cap*dims + pairs*(7*width + 2*dims + 24) + 8 MiB ks_acc + segs/mix/plan) + 16 MiB margin.
                const pairs = rows * c.top_k;
                const y_bytes = pairs * c.hidden * 4;
                const moe_work_est = rows * c.hidden + pairs * (7 * c.intermediate + 2 * c.hidden + 24) + (24 << 20);
                total = try std.math.add(usize, total, y_bytes + moe_work_est);
            }
            // Dense Kit work buffer: lm_head split-K accBytes + promptOnce (<=16 MiB) + rows/sk_nacc + margin.
            const dense_kit_est = fq.host.accBytes(@intCast(c.vocab)) + (48 << 20);
            total = try std.math.add(usize, total, dense_kit_est);
            return total;
        }

        fn packMatrix(
            fq_k: *const fq.Kernels,
            stream: C.Stream,
            r: *const fitq_file.Record,
            dst_buf: *C.DeviceBuffer,
            dst_off: *usize,
            staging: *C.DeviceBuffer,
            stg_off: *usize,
        ) !fq.Matrix {
            const code = try recordCode(r);
            const n: u32 = @intCast(r.shape[0]);
            const k: u32 = @intCast(r.shape[1]);
            const raw = try recordRawBytes(r);
            const srow = r.parts.s_row;
            if (srow.len == 0) return error.FitqMissingPart;

            const w_bytes = try fq.layout(code, n, k);
            const w_off = alignUp(dst_off.*, 256);
            dst_off.* = w_off + w_bytes;

            const s_off = alignUp(dst_off.*, 16);
            dst_off.* = s_off + srow.len;

            var osign_ptr: u64 = 0;
            if (r.rot_out > 1) {
                const os = r.parts.out_signs;
                if (os.len == 0) return error.FitqMissingPart;
                const o_off = alignUp(dst_off.*, 16);
                dst_off.* = o_off + os.len;
                try dst_buf.upload(o_off, os);
                osign_ptr = try dst_buf.at(o_off);
            }
            try dst_buf.upload(s_off, srow);

            // Stage raw bytes and repack on GPU
            const stg_at = alignUp(stg_off.*, 16);
            if (stg_at + raw.len > staging.len) {
                try stream.synchronize();
                stg_off.* = 0;
            }
            const cur_stg = alignUp(stg_off.*, 16);
            if (cur_stg + raw.len > staging.len) return error.FitqStagingOverflow;
            try staging.upload(cur_stg, raw);
            stg_off.* = cur_stg + raw.len;

            const w_ptr = try dst_buf.at(w_off);
            try fq_k.repack(stream, code, try staging.at(cur_stg), n, k, w_ptr);

            return .{
                .code = code,
                .w = w_ptr,
                .n = n,
                .k = k,
                .srow = try dst_buf.at(s_off),
                .osign = osign_ptr,
                .rot_in = @intCast(r.rot_in),
                .rot_out = @intCast(r.rot_out),
                .unit = recordUnit(r),
                .vsum = 0,
            };
        }

        pub fn load(
            a: std.mem.Allocator,
            g: anytype,
            r: *const Reader,
            dense_names: []const []const u8,
            rows: usize,
            p: *cfg.Problem,
        ) !Self {
            const c = g.c;
            const file = if (r.fitq) |*f| f else return p.reject("model.fitq");
            if (rows == 0 or rows > 2048) return p.reject("FITQ launch rows");
            try g.backend.enter();
            const d = g.backend.driver;
            const stream = g.backend.stream;

            var fq_k = try fq.Kernels.load(d);
            errdefer fq_k.unload();
            var moe_k = try fmoe.Experts.load(d);
            errdefer moe_k.unload();
            var experts_mod = try C.Module.load(d, C.kernels.experts);
            errdefer experts_mod.unload();
            const router = try C.grouped.Router.resolve(experts_mod);
            const route_fn = try g.activation.?.module.function("q4_route");
            const mix_fn = try g.activation.?.module.function("q4_mix");
            const mix_f32_fn = g.activation.?.module.function(native.mix_f32_symbol) catch null;

            // Measure dense buffer + max raw single tensor for staging + max K for vsum ones row
            var dense_total: usize = 0;
            var max_raw: usize = 64 << 20;
            var max_vsum_k: u32 = 0;
            var sign_offsets: std.StringHashMapUnmanaged(usize) = .empty;
            defer sign_offsets.deinit(a);

            for (dense_names) |name| {
                const rec = file.record(name) orelse return p.reject(name);
                dense_total = alignUp(dense_total, 256);
                dense_total = try std.math.add(usize, dense_total, try denseRecordGpuBytes(rec));
                if ((try recordCode(rec)).hasVsum()) {
                    max_vsum_k = @max(max_vsum_k, @as(u32, @intCast(rec.shape[1])));
                }
                const raw = try recordRawBytes(rec);
                max_raw = @max(max_raw, alignUp(raw.len, 16));
                if (rec.sign_in) |sn| {
                    if (!sign_offsets.contains(sn)) {
                        const sr = file.record(sn) orelse return p.reject(sn);
                        const bits = sr.parts.bits;
                        if (bits.len == 0) return p.reject(sn);
                        dense_total = alignUp(dense_total, 16);
                        try sign_offsets.put(a, sn, dense_total);
                        dense_total = try std.math.add(usize, dense_total, bits.len);
                    }
                }
            }

            // Single reusable staging buffer for GPU repacking (freed before returning!)
            var staging = try C.DeviceBuffer.alloc(d, alignUp(max_raw, 256));
            defer staging.free();
            var stg_off: usize = 0;

            var ones: ?C.DeviceBuffer = if (max_vsum_k > 0) blk: {
                var ob = try C.DeviceBuffer.alloc(d, @max(fq.rowPitch(max_vsum_k), 256));
                errdefer ob.free();
                try ob.fill8(1, stream.handle);
                break :blk ob;
            } else null;
            defer if (ones) |*ob| {
                _ = stream.synchronize() catch {};
                ob.free();
            };

            var dense_buf = try C.DeviceBuffer.alloc(d, @max(alignUp(dense_total, 256), 256));
            errdefer dense_buf.free();

            // Upload dense sign vectors, pack dense matrices, and compute vsum for u4v decode4
            var sign_ptrs: std.StringHashMapUnmanaged(u64) = .empty;
            defer sign_ptrs.deinit(a);
            var name_to_idx: std.StringHashMapUnmanaged(u32) = .empty;
            defer name_to_idx.deinit(a);

            const mats = try a.alloc(fdense.Mat, dense_names.len);
            defer a.free(mats);
            var calls_list: std.ArrayList(fdense.Call) = .empty;
            defer calls_list.deinit(a);
            try calls_list.ensureTotalCapacity(a, dense_names.len + 64);
            var pair_map: std.AutoHashMapUnmanaged(u64, u32) = .empty;
            errdefer pair_map.deinit(a);

            var dense_off: usize = 0;
            for (dense_names, 0..) |name, i| {
                const rec = file.record(name) orelse return p.reject(name);
                var mat = try packMatrix(&fq_k, stream, rec, &dense_buf, &dense_off, &staging, &stg_off);
                if (mat.code.hasVsum()) {
                    const v_off = alignUp(dense_off, 16);
                    const v_bytes = @as(usize, fq.host.rows128(mat.n)) * 4;
                    dense_off = v_off + v_bytes;
                    const v_ptr = try dense_buf.at(v_off);
                    try fdense.rowSumsInto(stream, &fq_k, ones.?.ptr, mat, v_ptr);
                    mat.vsum = v_ptr;
                }
                var isign_ptr: u64 = 0;
                if (rec.sign_in) |sn| {
                    if (sign_ptrs.get(sn)) |ptr| {
                        isign_ptr = ptr;
                    } else {
                        const sr = file.record(sn) orelse return p.reject(sn);
                        const bits = sr.parts.bits;
                        if (bits.len == 0) return p.reject(sn);
                        const off = alignUp(dense_off, 16);
                        dense_off = off + bits.len;
                        try dense_buf.upload(off, bits);
                        isign_ptr = try dense_buf.at(off);
                        try sign_ptrs.put(a, sn, isign_ptr);
                    }
                }
                mats[i] = .{ .m = mat, .isign = isign_ptr };
                try name_to_idx.put(a, name, @intCast(i));
                try calls_list.append(a, try fdense.Call.of(mats[i], 16, mat.n));
            }
            try stream.synchronize();
            stg_off = 0;

            // Pre-plan fused 2-matrix FITQ calls for shared-input pairs (GDN qkv+z, PLE key+value).
            // fdense.Kit coalesces same-(k, isign, rot_in) pairs into 1 RHT+A8 quant produce and 1 launch.
            const pair_suffixes = [_][2][]const u8{
                .{ ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight" },
                .{ ".ple.key_proj.weight", ".ple.value_proj.weight" },
            };
            var pbuf: [320]u8 = undefined;
            for (dense_names, 0..) |name, i| {
                for (pair_suffixes) |ps| {
                    if (!std.mem.endsWith(u8, name, ps[0])) continue;
                    const stem = name[0 .. name.len - ps[0].len];
                    const partner = std.fmt.bufPrint(&pbuf, "{s}{s}", .{ stem, ps[1] }) catch continue;
                    const j = name_to_idx.get(partner) orelse continue;
                    const m0 = mats[i];
                    const m1 = mats[j];
                    if (m0.m.k != m1.m.k or m0.m.n % 4 != 0 or m1.m.n % 4 != 0) continue;
                    var pc: fdense.Call = .{};
                    const total_n = m0.m.n + m1.m.n;
                    try pc.add(m0, 16, total_n);
                    try pc.add(m1, 16 + @as(u64, m0.m.n) * 2, total_n);
                    const tbl_idx: u32 = @intCast(calls_list.items.len);
                    try calls_list.append(a, pc);
                    try pair_map.put(a, pairKey(@intCast(i), j), tbl_idx);
                }
            }

            var kit = try fdense.Kit.init(a, d, &fq_k, @intCast(rows), calls_list.items);
            errdefer kit.deinit();

            const rot_u1_plain8_2k_fn = fq_k.dec_mod.function("tf_fitq_dec_rot_u1_plain8_2k") catch null;
            const narrow_wn_t5_2_fn = fq_k.dec_mod.function("tf_fitq_dec_narrow_wn_t5_2") catch null;
            const narrow_wn_t6_2_fn = fq_k.dec_mod.function("tf_fitq_dec_narrow_wn_t6_2") catch null;

            var max_sk_blocks: u32 = 0;
            for (kit.tables.items) |t| {
                if (t.count == 1) {
                    const l = t.l[0];
                    if (l.blocks <= 2 * fq_k.sms) max_sk_blocks = @max(max_sk_blocks, l.blocks);
                }
            }
            var sk_nacc: ?C.DeviceBuffer = null;
            errdefer if (sk_nacc) |*b| b.free();
            var sk_cnt: ?C.DeviceBuffer = null;
            errdefer if (sk_cnt) |*b| b.free();
            if (max_sk_blocks > 0) {
                const max_n128: usize = @as(usize, max_sk_blocks) * 128;
                const nacc_bytes = alignUp(3 * 16 * max_n128 * 4, 256) + fq.host.seg_tab * 256;
                const cnt_bytes = alignUp(@as(usize, max_sk_blocks) * 4, 256) + fq.host.seg_tab * 256;
                var nb = try C.DeviceBuffer.alloc(d, nacc_bytes);
                errdefer nb.free();
                var cb = try C.DeviceBuffer.alloc(d, cnt_bytes);
                errdefer cb.free();
                try cb.fill8(0, null);
                sk_nacc = nb;
                sk_cnt = cb;
            }

            // Load routed MoE layers
            var layers = try a.alloc(Layer, if (c.experts > 0) c.layers else 0);
            errdefer a.free(layers);
            var loaded_layers: usize = 0;
            errdefer for (layers[0..loaded_layers]) |*l| l.deinit();

            var work: ?fmoe.Work = null;
            errdefer if (work) |*w| w.free();
            var plan_buf: ?C.DeviceBuffer = null;
            errdefer if (plan_buf) |*b| b.free();
            var y_f32: ?C.DeviceBuffer = null;
            errdefer if (y_f32) |*b| b.free();
            var plan: C.grouped.Plan = undefined;

            if (c.experts > 0) {
                try moe.geometry(c);
                const pre = r.namespace.prefix();
                const gu_mats = try a.alloc(fq.Matrix, c.experts);
                defer a.free(gu_mats);
                const dn_mats = try a.alloc(fq.Matrix, c.experts);
                defer a.free(dn_mats);
                const gu_signs = try a.alloc(u64, c.experts);
                defer a.free(gu_signs);
                const dn_signs = try a.alloc(u64, c.experts);
                defer a.free(dn_signs);

                var buf: [256]u8 = undefined;
                for (0..c.layers) |l| {
                    var layer_total: usize = 0;
                    for (0..c.experts) |e| {
                        const gu = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.gate_up", .{ pre, l, e })) orelse return p.reject("gate_up");
                        const dn = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.down", .{ pre, l, e })) orelse return p.reject("down");
                        layer_total = alignUp(layer_total, 256);
                        layer_total = try std.math.add(usize, layer_total, try recordGpuBytes(gu));
                        layer_total = alignUp(layer_total, 256);
                        layer_total = try std.math.add(usize, layer_total, try recordGpuBytes(dn));
                        if (e == 0) {
                            if (gu.sign_in) |sn| {
                                const sr = file.record(sn) orelse return p.reject(sn);
                                layer_total = alignUp(layer_total, 16) + sr.parts.bits.len;
                            }
                        }
                        if (dn.sign_in) |sn| {
                            const sr = file.record(sn) orelse return p.reject(sn);
                            layer_total = alignUp(layer_total, 16) + sr.parts.bits.len;
                        }
                    }

                    var layer_buf = try C.DeviceBuffer.alloc(d, alignUp(layer_total, 256) + 256);
                    errdefer layer_buf.free();
                    var layer_off: usize = 0;

                    var gu_shared_sign: u64 = 0;
                    for (0..c.experts) |e| {
                        const gu = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.gate_up", .{ pre, l, e })) orelse return p.reject("gate_up");
                        const dn = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.down", .{ pre, l, e })) orelse return p.reject("down");
                        gu_mats[e] = try packMatrix(&fq_k, stream, gu, &layer_buf, &layer_off, &staging, &stg_off);
                        dn_mats[e] = try packMatrix(&fq_k, stream, dn, &layer_buf, &layer_off, &staging, &stg_off);
                        if (e == 0) {
                            if (gu.sign_in) |sn| {
                                const sr = file.record(sn) orelse return p.reject(sn);
                                const bits = sr.parts.bits;
                        if (bits.len == 0) return p.reject(sn);
                                const off = alignUp(layer_off, 16);
                                layer_off = off + bits.len;
                                try layer_buf.upload(off, bits);
                                gu_shared_sign = try layer_buf.at(off);
                            }
                        }
                        gu_signs[e] = gu_shared_sign;
                        var dn_sign_ptr: u64 = 0;
                        if (dn.sign_in) |sn| {
                            const sr = file.record(sn) orelse return p.reject(sn);
                            const bits = sr.parts.bits;
                        if (bits.len == 0) return p.reject(sn);
                            const off = alignUp(layer_off, 16);
                            layer_off = off + bits.len;
                            try layer_buf.upload(off, bits);
                            dn_sign_ptr = try layer_buf.at(off);
                        }
                        dn_signs[e] = dn_sign_ptr;
                    }
                    try stream.synchronize();
                    stg_off = 0;

                    const owned = try fmoe.Owned.init(d, stream, a, gu_mats, gu_signs, dn_mats, dn_signs);
                    layers[l] = .{ .weights = layer_buf, .owned = owned };
                    loaded_layers += 1;
                }

                work = try fmoe.Work.init(d, @intCast(rows), @intCast(c.top_k), @intCast(c.experts), @intCast(c.intermediate), @intCast(c.hidden));
                const pairs = rows * c.top_k;
                const max_items = C.grouped.maxItems(pairs, c.experts + 1, fmoe.tile);
                const nblk = (pairs + 1023) / 1024;
                const members_bytes = alignUp(pairs * 4, 16);
                const items_bytes = alignUp(max_items * 3 * 4, 16);
                const counts_bytes = 64;
                const rank_bytes = alignUp(pairs * 4, 16);
                const hist_bytes = alignUp(nblk * (c.experts + 1) * 4, 16);
                const total_plan = members_bytes + items_bytes + counts_bytes + rank_bytes + hist_bytes;
                var pb = try C.DeviceBuffer.alloc(d, total_plan);
                errdefer pb.free();
                try pb.fill8(0, null);
                plan = .{
                    .members = pb.ptr,
                    .items = pb.ptr + members_bytes,
                    .counts = pb.ptr + members_bytes + items_bytes,
                    .rank = pb.ptr + members_bytes + items_bytes + counts_bytes,
                    .hist = pb.ptr + members_bytes + items_bytes + counts_bytes + rank_bytes,
                };
                plan_buf = pb;
                y_f32 = try C.DeviceBuffer.alloc(d, pairs * c.hidden * 4);
            }

            return .{
                .a = a,
                .kernels = fq_k,
                .moe_kernels = moe_k,
                .experts_mod = experts_mod,
                .router = router,
                .route_fn = route_fn,
                .mix_fn = mix_fn,
                .mix_f32_fn = mix_f32_fn,
                .rot_u1_plain8_2k_fn = rot_u1_plain8_2k_fn,
                .narrow_wn_t5_2_fn = narrow_wn_t5_2_fn,
                .narrow_wn_t6_2_fn = narrow_wn_t6_2_fn,
                .dense_buf = dense_buf,
                .sk_nacc = sk_nacc,
                .sk_cnt = sk_cnt,
                .kit = kit,
                .pair_map = pair_map,
                .layers = layers,
                .work = work,
                .plan_buf = plan_buf,
                .plan = plan,
                .y_f32 = y_f32,
                .rows = rows,
                .experts = c.experts,
                .hidden = c.hidden,
                .intermediate = c.intermediate,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.y_f32) |*b| b.free();
            if (self.plan_buf) |*b| b.free();
            if (self.work) |*w| w.free();
            for (self.layers) |*l| l.deinit();
            self.a.free(self.layers);
            self.pair_map.deinit(self.a);
            if (self.sk_cnt) |*b| b.free();
            if (self.sk_nacc) |*b| b.free();
            self.kit.deinit();
            self.dense_buf.free();
            self.experts_mod.unload();
            self.moe_kernels.unload();
            self.kernels.unload();
        }

        fn runDense(self: *const Self, stream: C.Stream, tbl_idx: u32, in_addr: u64, outs: []const u64, ldo: []const u32, rows: u32) !void {
            const t = self.kit.at(tbl_idx);
            if (t.count == 1 and fdense.optOn()) {
                const l = &t.l[0];
                const sms = self.kernels.sms;
                if (rows == 1 and l.produce and l.code == .plain8 and l.k == 2048 and l.rot_in == 2048 and
                    l.isign != 0 and l.blocks >= 48 and l.blocks <= 2 * sms and in_addr % 16 == 0 and l.nseg > 0)
                {
                    if (self.rot_u1_plain8_2k_fn) |fn_| {
                        const base = self.kit.tabs.items[l.tab][0..l.nseg];
                        if (base[0].tok_in == 0 and (l.blocks >= sms or (self.sk_nacc != null and self.sk_cnt != null))) {
                            const nks: i32 = if (l.blocks >= sms) 1 else 2;
                            var segs: [fq.host.seg_tab]fq.Seg = undefined;
                            var acc_ptr: u64 = if (self.sk_nacc) |b| b.ptr else 0;
                            var cnt_ptr: u64 = if (self.sk_cnt) |b| b.ptr else 0;
                            var unit_off: i32 = 0;
                            for (base, 0..) |sg0, i| {
                                var sg = sg0;
                                const mi = l.member_idx[i];
                                sg.out = outs[mi];
                                sg.ldo = @intCast(ldo[mi]);
                                const nb: i32 = @divExact(sg.n128, 128);
                                sg.nks = nks;
                                sg.kts = @divTrunc(sg.kt + nks - 1, nks);
                                sg.unit0 = unit_off;
                                sg.units = nb * nks;
                                unit_off += sg.units;
                                if (nks > 1) {
                                    sg.acc = acc_ptr;
                                    sg.cnt = cnt_ptr;
                                    acc_ptr += alignUp(@as(usize, @intCast(nks)) * 16 * @as(usize, @intCast(sg.n128)) * 4, 256);
                                    cnt_ptr += alignUp(@as(usize, @intCast(nb)) * 4, 256);
                                }
                                segs[i] = sg;
                            }
                            const grid: u32 = @min(4 * sms, @as(u32, @intCast(unit_off)));
                            var args: C.Args = .{};
                            inline for (.{ try fq.SegTab.of(segs[0..l.nseg]), @as(i32, @intCast(l.nseg)), in_addr, l.isign }) |v| args.add(v);
                            try C.launch.launch(fn_, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = 10240 }, stream, &args);
                            return;
                        }
                    }
                } else if (rows >= 9 and rows <= 16 and l.produce and (l.code == .t5 or l.code == .t6) and
                    l.k == 2048 and l.rot_in == 2048 and l.blocks > 64 and l.blocks <= 2 * sms and l.nseg > 0)
                {
                    const maybe_fn = if (l.code == .t5) self.narrow_wn_t5_2_fn else self.narrow_wn_t6_2_fn;
                    if (maybe_fn) |fn_| if (self.sk_nacc != null and self.sk_cnt != null) {
                        const base = self.kit.tabs.items[l.tab][0..l.nseg];
                        if (base[0].kt >= 3) {
                            try self.kernels.produce(stream, in_addr, l.k, l.k, l.rot_in, l.isign, 0, 0, self.kit.x, rows, self.kit.rot_spread);
                            const nks: i32 = 3;
                            var segs: [fq.host.seg_tab]fq.Seg = undefined;
                            var acc_ptr: u64 = self.sk_nacc.?.ptr;
                            var cnt_ptr: u64 = self.sk_cnt.?.ptr;
                            var unit_off: i32 = 0;
                            for (base, 0..) |sg0, i| {
                                var sg = sg0;
                                const mi = l.member_idx[i];
                                sg.out = outs[mi];
                                sg.ldo = @intCast(ldo[mi]);
                                const nb: i32 = @divExact(sg.n128, 128);
                                sg.nks = nks;
                                sg.kts = @divTrunc(sg.kt + nks - 1, nks);
                                sg.unit0 = unit_off;
                                sg.units = nb * nks;
                                unit_off += sg.units;
                                sg.acc = acc_ptr;
                                sg.cnt = cnt_ptr;
                                acc_ptr += alignUp(@as(usize, @intCast(nks)) * 16 * @as(usize, @intCast(sg.n128)) * 4, 256);
                                cnt_ptr += alignUp(@as(usize, @intCast(nb)) * 4, 256);
                                segs[i] = sg;
                            }
                            const grid: u32 = @min(4 * sms, @as(u32, @intCast(unit_off)));
                            var args: C.Args = .{};
                            inline for (.{ try fq.SegTab.of(segs[0..l.nseg]), @as(i32, @intCast(l.nseg)), @as(i32, @intCast(rows)) }) |v| args.add(v);
                            try C.launch.launch(fn_, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = 8208 }, stream, &args);
                            return;
                        }
                    };
                }
            }
            try self.kit.runInto(stream, &self.kernels, t, in_addr, outs, ldo, rows);
        }

        pub fn project(self: *const Self, stream: C.Stream, index: u32, x: anytype, y: anytype) !void {
            if (x.rows == 0 or x.rows > self.rows) return error.Qwen4ProjectionShape;
            const in_addr = try x.buffer.at(x.offset);
            const out_addr = try y.buffer.at(y.offset);
            try self.runDense(stream, index, in_addr, &.{out_addr}, &.{@intCast(y.width)}, @intCast(x.rows));
        }

        /// One token: hc.down (index `down`, x -> mid) with the act + rot_256_8 tail (mid -> low, the producer row),
        /// then hc.up (index `up`, low -> y) on that row. False when not fused (nothing launched).
        pub fn projectDownActUp(self: *const Self, stream: C.Stream, down: u32, up: u32, x: anytype, mid: anytype, low: anytype, y: anytype) !bool {
            if (x.rows != 1 or mid.rows != 1 or low.rows != 1 or y.rows != 1 or mid.width != 256 or low.width != 256) return false;
            const td = self.kit.at(down);
            const tu = self.kit.at(up);
            const in_addr = try x.buffer.at(x.offset);
            const mid_addr = try mid.buffer.at(mid.offset);
            const low_addr = try low.buffer.at(low.offset);
            if (!try self.kit.runDownActRot(stream, &self.kernels, td, in_addr, mid_addr, @intCast(mid.width), tu, low_addr)) return false;
            const out_addr = try y.buffer.at(y.offset);
            try self.kit.runFed(stream, &self.kernels, &tu.l[0], &.{out_addr}, &.{@intCast(y.width)}, 1);
            return true;
        }

        pub fn hasPair(self: *const Self, idx0: u32, idx1: u32) bool {
            return self.pair_map.contains(pairKey(idx0, idx1));
        }

        pub fn projectStrided(self: *const Self, stream: C.Stream, index: u32, x: anytype, out_addr: u64, ldo: u32) !void {
            if (x.rows == 0 or x.rows > self.rows) return error.Qwen4ProjectionShape;
            const in_addr = try x.buffer.at(x.offset);
            try self.runDense(stream, index, in_addr, &.{out_addr}, &.{ldo}, @intCast(x.rows));
        }

        pub fn projectPair(self: *const Self, stream: C.Stream, idx0: u32, idx1: u32, x: anytype, out0_addr: u64, out1_addr: u64, ldo: u32) !void {
            if (x.rows == 0 or x.rows > self.rows) return error.Qwen4ProjectionShape;
            const tbl_idx = self.pair_map.get(pairKey(idx0, idx1)) orelse return error.Qwen4ProjectionShape;
            const in_addr = try x.buffer.at(x.offset);
            try self.runDense(stream, tbl_idx, in_addr, &.{ out0_addr, out1_addr }, &.{ ldo, ldo }, @intCast(x.rows));
        }

        pub fn expertsForward(
            self: *Self,
            stream: C.Stream,
            layer: usize,
            x: anytype,
            logits: anytype,
            shared_gate: anytype,
            shared_out: anytype,
            picks: anytype,
            weights: anytype,
            acts: anytype,
            expert_out: anytype,
            y: anytype,
        ) !void {
            _ = acts;
            const rows = x.rows;
            const width = self.hidden;
            const top = moe.top;
            if (rows == 0 or rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            const in = try native.bind(x, rows, width, .bf16);
            const scores = try native.bind(logits, rows, moe.experts, .bf16);
            const ids = try native.bind(picks, rows, top, .i32);
            const w = try native.bind(weights, rows, top, .bf16);
            const gate = try native.bind(shared_gate, rows, 1, .bf16);
            const residual = try native.bind(shared_out, rows, width, .bf16);
            const experts = try native.bind(expert_out, rows, top * width, .bf16);
            const out = try native.bind(y, rows, width, .bf16);

            try native.dispatchRoute(C, self.route_fn, stream, scores, ids, w, rows);
            const lay = self.layers[layer].owned.layer;
            const t = qwen4MoeTile(lay, rows, top, self.kernels.smem_optin);
            if (!fmoe.plansItself(lay, rows, top)) {
                try self.router.route(stream, ids.addr, rows * top, lay.experts + 1, t, self.plan);
            }
            const y_f32_ptr = self.y_f32.?.ptr;
            try self.moe_kernels.run(&self.kernels, stream, lay, &self.work.?, .{
                .x = in.addr,
                .ldx = @intCast(width),
                .rows = @intCast(rows),
                .topk = top,
                .picks = ids.addr,
                .plan = self.plan,
                .y = y_f32_ptr,
                .ldy = @intCast(width),
                .tile = @intCast(t),
            });
            if (self.mix_f32_fn) |mf| {
                try native.mixF32(C, mf, stream, y_f32_ptr, w, residual, gate, out, rows, width);
            } else {
                try self.kernels.f32ToBf16(stream, y_f32_ptr, experts.addr, @intCast(rows * top * width));
                try native.dispatchMix(C, self.mix_fn, stream, experts, w, residual, gate, out, rows, width);
            }
        }

        /// Runs routed MoE GEMMs into `self.y_f32` and returns the FP32 expert buffer pointer so the caller
        /// can fuse `q4_mix_f32` directly into HC writeback (+ next-boundary RMSNorm).
        pub fn expertsForwardComputeOnly(
            self: *Self,
            stream: C.Stream,
            layer: usize,
            x: anytype,
            logits: anytype,
            picks: anytype,
            weights: anytype,
        ) !u64 {
            const rows = x.rows;
            const width = self.hidden;
            const top = moe.top;
            if (rows == 0 or rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            const in = try native.bind(x, rows, width, .bf16);
            const scores = try native.bind(logits, rows, moe.experts, .bf16);
            const ids = try native.bind(picks, rows, top, .i32);
            const w = try native.bind(weights, rows, top, .bf16);

            try native.dispatchRoute(C, self.route_fn, stream, scores, ids, w, rows);
            const lay = self.layers[layer].owned.layer;
            const t = qwen4MoeTile(lay, rows, top, self.kernels.smem_optin);
            if (!fmoe.plansItself(lay, rows, top)) {
                try self.router.route(stream, ids.addr, rows * top, lay.experts + 1, t, self.plan);
            }
            const y_f32_ptr = self.y_f32.?.ptr;
            try self.moe_kernels.run(&self.kernels, stream, lay, &self.work.?, .{
                .x = in.addr,
                .ldx = @intCast(width),
                .rows = @intCast(rows),
                .topk = top,
                .picks = ids.addr,
                .plan = self.plan,
                .y = y_f32_ptr,
                .ldy = @intCast(width),
                .tile = @intCast(t),
            });
            return y_f32_ptr;
        }

        /// Fallback mix when a deferred MoE result cannot be fused into HC writeback.
        pub fn finishDeferredMix(
            self: *Self,
            stream: C.Stream,
            y_f32_ptr: u64,
            shared_gate: anytype,
            shared_out: anytype,
            weights: anytype,
            expert_out: anytype,
            y: anytype,
        ) !void {
            const rows = y.rows;
            const width = self.hidden;
            const top = moe.top;
            const w = try native.bind(weights, rows, top, .bf16);
            const gate = try native.bind(shared_gate, rows, 1, .bf16);
            const residual = try native.bind(shared_out, rows, width, .bf16);
            const experts = try native.bind(expert_out, rows, top * width, .bf16);
            const out = try native.bind(y, rows, width, .bf16);
            if (self.mix_f32_fn) |mf| {
                try native.mixF32(C, mf, stream, y_f32_ptr, w, residual, gate, out, rows, width);
            } else {
                try self.kernels.f32ToBf16(stream, y_f32_ptr, experts.addr, @intCast(rows * top * width));
                try native.dispatchMix(C, self.mix_fn, stream, experts, w, residual, gate, out, rows, width);
            }
        }
    };
}
