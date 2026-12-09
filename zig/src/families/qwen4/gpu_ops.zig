//! One dense forward adapter owns tensor layout on both native backends; no host arithmetic substitutes a layer.
const std = @import("std");
const graph = @import("hybrid_graph");
const cfg = @import("config.zig");
const arena_ = @import("arena.zig");
/// A prompt chunk's image rows on the host: bf16 feature rows `width` wide, and each token's row or -1.
pub const ImageRows = struct { feats: []const u16, src: []const i32, width: usize };
pub fn Ops(comptime G: type) type {
    const B = G.Storage;
    const Model = @import("model.zig").Model(B);
    const Scratch = arena_.Arena(B);
    return struct {
        const Self = @This();
        pub const Tensor = Scratch.Tensor;
        pub const TapMode = enum { attn_next, attn_same, mlp_same, hc_mean, hc_sum, hc_s0 };
        pub const TapCapture = struct { layers: []const u32, dst: Tensor, mode: TapMode = .attn_next };
        pub const ReplayCapture = struct {
            buf: B.Buffer,
            gdn_offs: [cfg.max_layers]usize = @splat(0),
            ple_offs: [cfg.max_layers]usize = @splat(0),
            rows: usize = 0,
        };
        pub const has_batched_cuda = @hasDecl(G, "deltaBatched") and @hasDecl(G, "indexedInt8Batched") and @hasDecl(G, "pleBatched");
        pub const GdnOffs = struct { proj_off: usize = 0, out_off: usize = 0, xs_off: usize = 0, proj_width: usize = 0, valid: bool = false };
        pub const PleOffs = struct { proj_off: usize = 0, h_off: usize = 0, gated_off: usize = 0, normed_off: usize = 0, pss_off: usize = 0, proj_width: usize = 0, valid: bool = false };
        pub const LayerOffs = struct {
            gdn: [cfg.max_layers]GdnOffs = @splat(.{}),
            ple: [cfg.max_layers]PleOffs = @splat(.{}),
            logits: Tensor = undefined,
            recorded: bool = false,
        };
        pub const BatchedCtx = if (has_batched_cuda) struct {
            embed_tensor: Tensor,
            ple_tensors: [cfg.max_layers]?Tensor = @splat(null),
            num_lanes: usize,
            max_rows: usize,
            capacity: usize,
            qsa_batch: @import("cuda_attention.zig").BatchInfo,
            gdn_lanes_dev: [cfg.max_layers]u64 = @splat(0),
            gdn_dev_off: [cfg.max_layers]usize = @splat(0),
            qsa_lp6_dev: [cfg.max_layers]u64 = @splat(0),
            qsa_li_dev: [cfg.max_layers]u64 = @splat(0),
            ple_lanes_dev: [cfg.max_layers]u64 = @splat(0),
            ple_dev_off: [cfg.max_layers]usize = @splat(0),
            stage_dev: *const B.Buffer,
            offs: *LayerOffs,
            recording: bool = false,
        } else void;
        gpu: *G,
        model: *Model,
        scratch: *Scratch,
        host: std.mem.Allocator,
        problem: *cfg.Problem,
        hidden: ?Tensor = null,
        layer_mark: usize = 0,
        last_row_only: bool = false,
        /// Image rows that replace token embeddings in this pass (one `src` entry per token; -1 keeps the token's).
        image: ?ImageRows = null,
        skip_head: bool = false,
        next_norm_slot: ?Tensor = null,
        prefused_norm: ?Tensor = null,
        prefused_layer: usize = 0,
        prefused_boundary: graph.Boundary = .attention,
        cur_layer: usize = 0,
        cur_boundary: graph.Boundary = .attention,
        batched: if (has_batched_cuda) ?*BatchedCtx else void = if (has_batched_cuda) null else {},
        taps: ?TapCapture = null,
        replay: ?ReplayCapture = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        trace_layer: ?usize = null,
        trace_scope: []const u8 = "",
        fn note(o: *Self, layer: ?usize, scope: []const u8, node: []const u8, x: Tensor) !void {
            const sink = o.trace orelse return;
            var buffer: [192]u8 = undefined;
            try sink.tensor(try @import("node_trace.zig").label(&buffer, layer, scope, node), x);
        }
        fn hcScope(b: graph.Boundary) []const u8 {
            return switch (b) {
                .readout => "model.hyper_connection_mixer",
                .attention => "attn_hyper_connection",
                .mlp => "mlp_hyper_connection",
            };
        }
        fn take(o: *Self, rows: usize, width: usize) !Tensor {
            return o.scratch.take(rows, width, .bf16);
        }
        pub fn project(o: *Self, matrix: Model.Matrix, x: Tensor) !Tensor {
            if (x.width != matrix.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
            const y = try o.take(x.rows, @intCast(matrix.params.n));
            try o.gpu.project(matrix, x, y);
            return y;
        }
        pub fn embed(o: *Self, tokens: []const u32, hidden: usize, streams: usize) !Tensor {
            const h = try o.take(tokens.len, hidden * streams);
            if (tokens.len > 0) {
                const used_staged = if (comptime has_batched_cuda) blk: {
                    if (o.batched) |bc| {
                        if (o.image != null) return error.Qwen4ImageRows;
                        try o.gpu.broadcastEmbed(bc.embed_tensor, h, hidden, streams);
                        break :blk true;
                    }
                    break :blk false;
                } else false;
                if (!used_staged) {
                    const staged = try o.host.alloc(u16, try std.math.mul(usize, tokens.len, hidden));
                    defer o.host.free(staged);
                    try o.model.weights.lookupBatch(o.model.embedding, tokens, hidden, staged, o.problem);
                    if (o.image) |im| {
                        if (im.src.len != tokens.len or im.width != hidden) return error.Qwen4ImageRows;
                        for (im.src, 0..) |sr, r| if (sr >= 0) {
                            const at = @as(usize, @intCast(sr)) * hidden;
                            if (at + hidden > im.feats.len) return error.Qwen4ImageRows;
                            @memcpy(staged[r * hidden ..][0..hidden], im.feats[at..][0..hidden]);
                        };
                    }
                    if (@hasDecl(G, "broadcastEmbed")) {
                        const mark = o.scratch.used;
                        defer o.scratch.rewind(mark) catch unreachable;
                        const raw_emb = try o.take(tokens.len, hidden);
                        try o.scratch.backend.write(raw_emb.buffer, raw_emb.offset, std.mem.sliceAsBytes(staged));
                        try o.gpu.broadcastEmbed(raw_emb, h, hidden, streams);
                    } else {
                        const wide = try o.host.alloc(u16, try std.math.mul(usize, tokens.len, try std.math.mul(usize, streams, hidden)));
                        defer o.host.free(wide);
                        for (0..tokens.len) |r| {
                            const src_row = staged[r * hidden ..][0..hidden];
                            for (0..streams) |s| @memcpy(wide[(r * streams + s) * hidden ..][0..hidden], src_row);
                        }
                        try o.scratch.backend.write(h.buffer, h.offset, std.mem.sliceAsBytes(wide));
                    }
                }
            }
            try o.note(null, "", "embed", h);
            o.hidden = h;
            o.prefused_norm = null;
            o.next_norm_slot = null;
            if (@hasDecl(G, "writebackNormFused") and @hasDecl(G, "canFastHc")) {
                if (o.trace == null and o.gpu.canFastHc(tokens.len)) {
                    o.next_norm_slot = try o.take(tokens.len, hidden * streams);
                }
            }
            o.layer_mark = o.scratch.used;
            return h;
        }
        fn hc(o: *Self, layer: usize, b: graph.Boundary) Model.Hc {
            return switch (b) {
                .readout => o.model.readout,
                .attention => o.model.layers[layer].attention,
                .mlp => o.model.layers[layer].mlp,
            };
        }
        pub fn hcNorm(o: *Self, layer: usize, b: graph.Boundary, h: Tensor, hidden: usize, eps: f32) !Tensor {
            if (hidden != o.model.c.hidden or h.width != o.model.c.wide()) return error.Qwen4HcGeometry;
            o.cur_layer = layer;
            o.cur_boundary = b;
            o.trace_layer = if (b == .readout) null else layer;
            o.trace_scope = hcScope(b);
            if (o.prefused_norm) |pre| {
                if (o.prefused_layer == layer and o.prefused_boundary == b) {
                    o.prefused_norm = null;
                    return pre;
                }
                o.prefused_norm = null;
            }
            const sums = try o.scratch.take(h.rows, h.width / 256, .f32);
            const out = try o.take(h.rows, h.width);
            try o.gpu.hcNorm(o.hc(layer, b).norm, h, sums, out, eps);
            try o.note(o.trace_layer, o.trace_scope, "sums", sums);
            try o.note(o.trace_layer, o.trace_scope, "norm", out);
            return out;
        }
        pub fn hcProject(o: *Self, layer: usize, b: graph.Boundary, p: graph.Projection, x: Tensor) !Tensor {
            const h = o.hc(layer, b);
            const out = try o.project(switch (p) {
                .down => h.down,
                .up => h.up,
                .inject => h.inject orelse return error.Qwen4InjectionMissing,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(if (b == .readout) null else layer, hcScope(b), if (p == .inject) "raw_inject" else @tagName(p), out);
            return out;
        }
        pub fn hcActivate(o: *Self, x: Tensor, streams: usize) !Tensor {
            return o.activate(x, streams, false);
        }
        pub fn hcInjection(o: *Self, x: Tensor, streams: usize) !Tensor {
            return o.activate(x, streams, true);
        }
        fn activate(o: *Self, x: Tensor, streams: usize, injection: bool) !Tensor {
            if (streams != o.model.c.streams) return error.Qwen4HcGeometry;
            const out = try o.take(x.rows, x.width);
            try o.gpu.hcActivation(x, out, streams, injection);
            try o.note(o.trace_layer, o.trace_scope, if (injection) "injection" else "low", out);
            return out;
        }
        pub fn hcMix(o: *Self, up: Tensor, normed: Tensor, streams: usize) !Tensor {
            if (streams != o.model.c.streams or up.rows != normed.rows or up.width != normed.width) return error.Qwen4HcGeometry;
            const out = try o.take(up.rows, o.model.c.hidden);
            const sums = try o.scratch.take(up.rows, o.model.c.hidden / 32, .f32);
            try o.gpu.hcMix(up, normed, out, sums);
            try o.note(o.trace_layer, o.trace_scope, "mix", out);
            return out;
        }
        pub fn writeback(o: *Self, h: Tensor, branch: Tensor, injection: Tensor) !Tensor {
            // Fuse writeback with the immediately following boundary RMSNorm whenever nothing mutates `h` in between.
            if (@hasDecl(G, "writebackNormFused") and @hasDecl(G, "canFastHc")) {
                if (o.trace == null) if (o.next_norm_slot) |norm_dst| if (o.gpu.canFastHc(h.rows)) {
                    const next: ?struct { layer: usize, boundary: graph.Boundary } = switch (o.cur_boundary) {
                        .attention => .{ .layer = o.cur_layer, .boundary = .mlp },
                        .mlp => if (o.cur_layer + 1 < o.model.c.layers)
                            (if (!o.model.c.ple[o.cur_layer + 1]) .{ .layer = o.cur_layer + 1, .boundary = .attention } else null)
                        else
                            .{ .layer = 0, .boundary = .readout },
                        .readout => null,
                    };
                    if (next) |nx| {
                        try o.gpu.writebackNormFused(o.hc(nx.layer, nx.boundary).norm, h, branch, injection, h, norm_dst, o.model.c.eps);
                        o.prefused_norm = norm_dst;
                        o.prefused_layer = nx.layer;
                        o.prefused_boundary = nx.boundary;
                        return h;
                    }
                };
            }
            // The residual is the only live input after its boundary, so this is the declared exact in-place view.
            try o.gpu.writeback(h, branch, injection, h);
            try o.note(o.trace_layer, o.trace_scope, "residual", h);
            return h;
        }
        pub fn denseProject(o: *Self, layer: usize, p: graph.Projection, x: Tensor) !Tensor {
            const d = o.model.layers[layer].dense orelse return error.Qwen4ProjectionRole;
            const out = try o.project(switch (p) {
                .gate => d.gate,
                .value => d.up,
                .output => d.down,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(layer, "mlp", if (p == .value) "up" else @tagName(p), out);
            return out;
        }
        pub fn swiglu(o: *Self, gate: Tensor, up: Tensor) !Tensor {
            if (gate.rows != up.rows or gate.width != up.width) return error.Qwen4DenseShape;
            const out = try o.take(gate.rows, gate.width);
            try o.gpu.swiglu(gate, up, out);
            try o.note(o.trace_layer, "mlp", "act", out);
            return out;
        }
        /// Different quantization recipes project separately; CUDA uses fused/strided writes + single-launch GPU pack.
        pub fn pack(o: *Self, x: Tensor, matrices: []const Model.Matrix) !Tensor {
            var width: usize = 0;
            for (matrices) |m| width = try std.math.add(usize, width, @intCast(m.params.n));
            const out = try o.take(x.rows, width);
            if (@hasDecl(G, "packProject")) {
                try o.gpu.packProject(o.scratch, x, matrices, out);
                return out;
            }
            const mark = o.scratch.used;
            var col: usize = 0;
            for (matrices) |m| {
                const y = try o.project(m, x);
                for (0..x.rows) |r| try o.scratch.backend.copy(out.buffer, out.offset + (r * width + col) * 2, y.buffer, y.offset + r * y.width * 2, y.width * 2);
                col += y.width;
                try o.scratch.rewind(mark);
            }
            return out;
        }
        pub fn delta(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            const w = switch (o.model.layers[layer].mixer) {
                .linear => |w| w,
                else => return error.Qwen4LayerKind,
            };
            const input = try o.pack(x, &.{ w.qkv, w.z, w.b, w.a });
            if (o.replay) |rc| {
                const copy_rows = @min(rc.rows, input.rows);
                if (copy_rows > 0) {
                    try o.scratch.backend.copy(rc.buf, rc.gdn_offs[layer], input.buffer, input.offset, copy_rows * input.width * 2);
                }
            }
            try o.note(layer, "linear_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.valueWidth());
            const sums = try o.scratch.take(x.rows, o.model.c.valueWidth() / 32, .f32);
            const did_batched = if (comptime has_batched_cuda) blk: {
                if (o.batched) |bc| {
                    if (@hasDecl(@TypeOf(state.*), "segments")) {
                        if (bc.recording) {
                            bc.offs.gdn[layer] = .{ .proj_off = input.offset, .out_off = out.offset, .xs_off = sums.offset, .proj_width = input.width, .valid = true };
                            const segs = state.segments();
                            var lanes_host: [32]@import("cuda_gdn.zig").LaneDesc = undefined;
                            var off: usize = 0;
                            const proj_base = try input.buffer.at(input.offset);
                            const out_base = try out.buffer.at(out.offset);
                            const xs_base = try sums.buffer.at(sums.offset);
                            const val_w = o.model.c.valueWidth();
                            const xs_w = val_w / 32;
                            for (segs, 0..) |seg, i| {
                                const n = seg.tokens.len;
                                const l = seg.state.layout.layers[layer];
                                const cs = try seg.state.current(l.conv);
                                const sin = try seg.state.current(l.recurrent);
                                const sout = try seg.state.rowSpan(l.recurrent);
                                const cout = try seg.state.rowSpan(l.conv);
                                const fo = seg.state.final_only or seg.state.direct_end_frame;
                                const stride = seg.state.layout.state_bytes;
                                lanes_host[i] = .{
                                    .proj = proj_base + off * input.width * 2,
                                    .cs = try cs.buffer.at(cs.offset),
                                    .state_in = try sin.buffer.at(sin.offset),
                                    .out = out_base + off * val_w * 2,
                                    .xs = xs_base + off * xs_w * 4,
                                    .state_out = try sout.buffer.at(sout.offset),
                                    .conv_out = try cout.buffer.at(cout.offset),
                                    .state_stride_f32 = stride / 4,
                                    .conv_stride_bf16 = stride / 2,
                                    .rows = @intCast(n),
                                    .final_only = if (fo) 1 else 0,
                                };
                                off += n;
                            }
                            try bc.stage_dev.uploadAsync(bc.gdn_dev_off[layer], std.mem.sliceAsBytes(lanes_host[0..segs.len]), o.gpu.backend.stream.handle);
                        } else {
                            const rec = bc.offs.gdn[layer];
                            if (!rec.valid or rec.proj_off != input.offset or rec.out_off != out.offset or rec.xs_off != sums.offset) return error.Qwen4GraphScratchDrift;
                        }
                        try o.gpu.deltaBatched(w, bc.gdn_lanes_dev[layer], bc.num_lanes, bc.max_rows);
                        break :blk true;
                    }
                }
                break :blk false;
            } else false;
            if (!did_batched) {
                if (@hasDecl(@TypeOf(state.*), "segments")) {
                    var off: usize = 0;
                    for (state.segments()) |seg| {
                        const n = seg.tokens.len;
                        try o.gpu.delta(w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n), try sums.subRows(off, n));
                        off += n;
                    }
                } else try o.gpu.delta(w, state, layer, input, out, sums);
            }
            try state.captured(layer);
            try o.note(layer, "linear_attn", "gated", out);
            const y = try o.project(w.out, out);
            try o.note(layer, "linear_attn", "output", y);
            return y;
        }
        pub fn indexed(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            const w = switch (o.model.layers[layer].mixer) {
                .indexed => |w| w,
                else => return error.Qwen4LayerKind,
            };
            const input = try o.pack(x, &.{ w.q, w.k, w.v, w.index });
            try o.note(layer, "self_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.heads * o.model.c.head_dim);
            const did_batched = if (comptime has_batched_cuda) blk: {
                if (o.batched) |bc| {
                    if (@hasDecl(@TypeOf(state.*), "segments")) {
                        try o.gpu.indexedInt8Batched(o.scratch, w, bc.qsa_batch, bc.capacity, bc.qsa_lp6_dev[layer], bc.qsa_li_dev[layer], bc.num_lanes, input, out);
                        break :blk true;
                    }
                }
                break :blk false;
            } else false;
            if (!did_batched) {
                if (@hasDecl(@TypeOf(state.*), "segments")) {
                    var off: usize = 0;
                    for (state.segments()) |seg| {
                        const n = seg.tokens.len;
                        try o.gpu.indexed(o.scratch, w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n));
                        off += n;
                    }
                } else try o.gpu.indexed(o.scratch, w, state, layer, input, out);
            }
            try state.captured(layer);
            try o.note(layer, "self_attn", "gated", out);
            const y = try o.project(w.out, out);
            try o.note(layer, "self_attn", "output", y);
            return y;
        }
        pub fn ple(o: *Self, layer: usize, state: anytype, tokens: []const u32, h: Tensor) !Tensor {
            const w = o.model.layers[layer].ple orelse return error.Qwen4PleMissing;
            const c = o.model.c;
            const staged_ple: ?Tensor = if (comptime has_batched_cuda) (if (o.batched) |bc| bc.ple_tensors[layer] else null) else null;
            const embedding = if (staged_ple) |sp| sp else blk: {
                const emb = try o.take(tokens.len, c.ple_dim);
                if (tokens.len > 0) {
                    const host_emb = try o.host.alloc(u16, try std.math.mul(usize, tokens.len, c.ple_dim));
                    defer o.host.free(host_emb);
                    if (@hasDecl(@TypeOf(state.*), "segments")) {
                        var off: usize = 0;
                        for (state.segments()) |seg| {
                            try o.lexicalRowsInto(w, seg.state.history(), seg.tokens, host_emb[off * c.ple_dim ..][0 .. seg.tokens.len * c.ple_dim]);
                            off += seg.tokens.len;
                        }
                    } else try o.lexicalRowsInto(w, state.history(), tokens, host_emb);
                    try o.scratch.backend.write(emb.buffer, emb.offset, std.mem.sliceAsBytes(host_emb));
                }
                break :blk emb;
            };
            try o.note(layer, "ple", "embedding", embedding);
            const projections = try o.pack(embedding, &.{ w.key, w.value });
            try o.note(layer, "ple", "projections", projections);
            const gated = try o.take(h.rows, h.width);
            const normed = try o.take(h.rows, h.width);
            const tail_rows = (c.ple_conv - 1) * c.ngram;
            const did_batched = if (comptime has_batched_cuda) blk: {
                if (o.batched) |bc| {
                    if (@hasDecl(@TypeOf(state.*), "segments")) {
                        const sums = try o.scratch.take(h.rows, c.streams, .f32);
                        if (bc.recording) {
                            bc.offs.ple[layer] = .{
                                .proj_off = projections.offset,
                                .h_off = h.offset,
                                .gated_off = gated.offset,
                                .normed_off = normed.offset,
                                .pss_off = sums.offset,
                                .proj_width = projections.width,
                                .valid = true,
                            };
                            const segs = state.segments();
                            var lanes_host: [32]@import("cuda_ple.zig").LaneDesc = undefined;
                            var off: usize = 0;
                            const proj_base = try projections.buffer.at(projections.offset);
                            const h_base = try h.buffer.at(h.offset);
                            const g_base = try gated.buffer.at(gated.offset);
                            const n_base = try normed.buffer.at(normed.offset);
                            const pss_base = try sums.buffer.at(sums.offset);
                            for (segs, 0..) |seg, i| {
                                const n = seg.tokens.len;
                                const l = seg.state.layout.layers[layer];
                                const tail = try seg.state.current(l.ple);
                                const kept = try seg.state.rowSpan(l.ple);
                                const fo = seg.state.final_only or seg.state.direct_end_frame;
                                lanes_host[i] = .{
                                    .projections = proj_base + off * projections.width * 2,
                                    .h = h_base + off * h.width * 2,
                                    .gated = g_base + off * h.width * 2,
                                    .normed = n_base + off * h.width * 2,
                                    .pss = pss_base + off * c.streams * 4,
                                    .tail = try tail.buffer.at(tail.offset),
                                    .kept = try kept.buffer.at(kept.offset),
                                    .tail_stride_bf16 = seg.state.layout.state_bytes / 2,
                                    .rows = @intCast(n),
                                    .final_only = if (fo) 1 else 0,
                                };
                                off += n;
                            }
                            try bc.stage_dev.uploadAsync(bc.ple_dev_off[layer], std.mem.sliceAsBytes(lanes_host[0..segs.len]), o.gpu.backend.stream.handle);
                        } else {
                            const rec = bc.offs.ple[layer];
                            if (!rec.valid or rec.proj_off != projections.offset or rec.h_off != h.offset or rec.gated_off != gated.offset or rec.normed_off != normed.offset or rec.pss_off != sums.offset)
                                return error.Qwen4GraphScratchDrift;
                        }
                        try o.gpu.pleBatched(w, bc.ple_lanes_dev[layer], bc.num_lanes, bc.max_rows);
                        break :blk true;
                    }
                }
                break :blk false;
            } else false;
            if (!did_batched) {
                if (@hasDecl(@TypeOf(state.*), "segments")) {
                    var off: usize = 0;
                    for (state.segments()) |seg| {
                        const n = seg.tokens.len;
                        const fo = (@hasField(@TypeOf(seg.state.*), "final_only") and seg.state.final_only) and o.trace == null and G.kind == .cuda;
                        const cin = if (fo) try o.take(1, 1) else try o.take(tail_rows + n, h.width);
                        try o.gpu.ple(o.scratch, w, seg.state, layer, try projections.subRows(off, n), try h.subRows(off, n), try gated.subRows(off, n), try normed.subRows(off, n), cin);
                        off += n;
                    }
                } else {
                    const fo = (@hasField(@TypeOf(state.*), "final_only") and state.final_only) and o.trace == null and G.kind == .cuda;
                    const cin = if (fo) try o.take(1, 1) else try o.take(tail_rows + h.rows, h.width);
                    try o.gpu.ple(o.scratch, w, state, layer, projections, h, gated, normed, cin);
                }
            }
            if (o.replay) |rc| {
                const copy_rows = @min(rc.rows, normed.rows);
                if (copy_rows > 0) {
                    try o.scratch.backend.copy(rc.buf, rc.ple_offs[layer], normed.buffer, normed.offset, copy_rows * normed.width * 2);
                }
            }
            try o.note(layer, "ple", "gated", gated);
            try o.note(layer, "ple", "normed", normed);
            try o.note(layer, "ple", "residual", h);
            return h;
        }
        pub fn lexicalRowsInto(o: *Self, w: Model.Ple, history: []const u32, tokens: []const u32, out: []u16) !void {
            if (tokens.len == 0) return;
            const c = o.model.c;
            const heads = (c.ngram - 1) * c.ngram_heads;
            const width = c.ple_dim / heads;
            // decode steps (a token or a few) stay on the stack: no allocator round trips per token
            const n_ids = try std.math.mul(usize, tokens.len, heads);
            var ids_buf: [512]usize = undefined;
            var tail_buf: [16]u32 = undefined;
            const ids_small = n_ids <= ids_buf.len;
            const tail_small = c.ngram - 1 <= tail_buf.len;
            const all_ids = if (ids_small) ids_buf[0..n_ids] else try o.host.alloc(usize, n_ids);
            defer if (!ids_small) o.host.free(all_ids);
            const tail = if (tail_small) tail_buf[0 .. c.ngram - 1] else try o.host.alloc(u32, c.ngram - 1);
            defer if (!tail_small) o.host.free(tail);
            @memset(tail, @intCast(c.ple_eos));
            const kept = @min(tail.len, history.len);
            @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
            const tmx = PleTm.on();
            const t0 = if (tmx) PleTm.now() else 0;
            for (tokens, 0..) |token, r| {
                try w.policy.step(tail, token, all_ids[r * heads ..][0..heads]);
            }
            const t1 = if (tmx) PleTm.now() else 0;
            try o.model.weights.lookupNgramBatch(w.table, all_ids, width, out, o.problem);
            if (tmx) PleTm.add(t1 - t0, PleTm.now() - t1, all_ids.len, width);
        }
        pub fn head(o: *Self, x: Tensor) !Tensor {
            if (o.skip_head) return x;
            const in = if (o.last_row_only and x.rows > 1) try x.subRows(x.rows - 1, 1) else x;
            const y = try o.project(o.model.head, in);
            try o.note(null, "", "head", y);
            return y;
        }
        pub fn routed(o: *Self, layer: usize, x: Tensor) !Tensor {
            if (!@hasDecl(G, "expertsForward")) return error.Qwen4RoutedLayer;
            const l = o.model.layers[layer];
            const logits = try o.project(l.router orelse return error.Qwen4RoutedLayer, x);
            const shared_gate = try o.project(l.shared_router orelse return error.Qwen4RoutedLayer, x);
            const shared = if (l.dense) |dense| blk: {
                const gu = try o.swiglu(try o.project(dense.gate, x), try o.project(dense.up, x));
                break :blk try o.project(dense.down, gu);
            } else blk: {
                if (!@hasDecl(G, "sharedExpertForward")) return error.Qwen4RoutedLayer;
                const out = try o.take(x.rows, x.width);
                const act = try o.take(x.rows, o.model.c.intermediate);
                try o.gpu.sharedExpertForward(layer, x, act, out);
                break :blk out;
            };
            const y = try o.take(x.rows, x.width);
            const top = o.model.c.top_k;
            const picks = try o.scratch.take(x.rows, top, .i32);
            const weights = try o.take(x.rows, top);
            const expert_out = try o.take(x.rows, top * x.width);
            const acts = try o.take(x.rows, top * o.model.c.intermediate);
            const moe = @import("moe_quant.zig");
            try moe.geometry(o.model.c);
            try moe.shape(x, x.rows, o.model.c.hidden, .bf16);
            try moe.shape(logits, x.rows, moe.experts, .bf16);
            try moe.shape(shared_gate, x.rows, 1, .bf16);
            try moe.shape(shared, x.rows, x.width, .bf16);
            try o.gpu.expertsForward(layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            return y;
        }
        pub fn onAttentionMixed(o: *Self, layer: usize, mixed: Tensor) !void {
            if (!@hasDecl(G, "recordTap")) return;
            const tc = o.taps orelse return;
            if (tc.mode == .attn_next) {
                if (layer == 0) return;
                const prev: u32 = @intCast(layer - 1);
                for (tc.layers, 0..) |tl, idx| if (tl == prev) {
                    try o.gpu.recordTap(mixed, tc.dst, tc.layers.len, idx, null);
                };
            } else if (tc.mode == .attn_same) {
                const cur: u32 = @intCast(layer);
                for (tc.layers, 0..) |tl, idx| if (tl == cur) {
                    try o.gpu.recordTap(mixed, tc.dst, tc.layers.len, idx, null);
                };
            }
        }
        pub fn onMlpMixed(o: *Self, layer: usize, mixed: Tensor) !void {
            if (!@hasDecl(G, "recordTap")) return;
            const tc = o.taps orelse return;
            if (tc.mode != .mlp_same) return;
            const cur: u32 = @intCast(layer);
            for (tc.layers, 0..) |tl, idx| if (tl == cur) {
                try o.gpu.recordTap(mixed, tc.dst, tc.layers.len, idx, null);
            };
        }
        pub fn onLayerEnd(o: *Self, layer: usize, h: Tensor) !void {
            if (!@hasDecl(G, "recordTap")) return;
            const tc = o.taps orelse return;
            const mode_id: u32 = switch (tc.mode) {
                .hc_s0 => 0,
                .hc_mean => 1,
                .hc_sum => 2,
                .attn_next, .attn_same, .mlp_same => return,
            };
            const cur: u32 = @intCast(layer);
            for (tc.layers, 0..) |tl, idx| if (tl == cur) {
                try o.gpu.recordTap(h, tc.dst, tc.layers.len, idx, mode_id);
            };
        }
        /// Every boundary writes the persistent residual in place before temporary ranges can be reused.
        pub fn finishLayer(o: *Self, h: Tensor) !void {
            const live = o.hidden orelse return error.Qwen4ResidualMissing;
            if (h.offset != live.offset or h.width != live.width or h.rows != live.rows) return error.Qwen4ResidualMoved;
            try o.scratch.rewind(o.layer_mark);
        }
    };
}

const PleTm = struct {
    var a: i128 = 0;
    var b: i128 = 0;
    var n: u32 = 0;
    var en: i8 = -1;
    fn on() bool {
        if (en < 0) en = if (std.c.getenv("TF_STAGE_TIMING") != null) 1 else 0;
        return en == 1;
    }
    fn now() i128 {
        var t: @import("sys").c.timespec = undefined;
        _ = @import("sys").c.clock_gettime(@import("sys").c.CLOCK.MONOTONIC, &t);
        return @as(i128, t.sec) * std.time.ns_per_s + t.nsec;
    }
    fn add(x: i128, y: i128, ids: usize, width: usize) void {
        a += x;
        b += y;
        n += 1;
        if (n == 256) {
            std.debug.print("[ple] hash {d:.2} lookup {d:.2} us ({d} ids x {d})\n", .{ @as(f64, @floatFromInt(a)) / 256e3, @as(f64, @floatFromInt(b)) / 256e3, ids, width });
            a = 0;
            b = 0;
            n = 0;
        }
    }
};