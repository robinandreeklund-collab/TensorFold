//! The native forward owner borrows one backend; the shared lane core decides scheduling and accepted prefixes.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const graph = @import("graph.zig");
/// Compute whether auto-uncompacted per-row work frames fit with >= 2.0 GiB safety margin
/// while preserving < 24 GiB portability for compact 24 GB-class quants (<= 20 GiB VRAM weights).
pub fn autoUncompactExtraBytes(
    streams: usize,
    window: usize,
    base_work_frames: usize,
    pool_bytes: usize,
    weights_bytes: u64,
    device_bytes: u64,
    budget_bytes: u64,
) ?struct { work_frames: usize, extra_bytes: usize } {
    if (streams <= 1 or window <= 1 or pool_bytes == 0 or budget_bytes == std.math.maxInt(u64)) return null;
    const base_frames = std.math.add(usize, streams, base_work_frames) catch return null;
    const full_work_frames = std.math.mul(usize, streams, window) catch return null;
    const full_total_frames = std.math.add(usize, streams, full_work_frames) catch return null;
    if (base_frames == 0 or full_work_frames <= base_work_frames or full_total_frames > 640) return null;
    const frame_bytes: u64 = @as(u64, pool_bytes) / @as(u64, base_frames);
    const extra_frames: usize = full_work_frames - base_work_frames;
    const extra_bytes: u64 = std.math.mul(u64, @as(u64, extra_frames), frame_bytes) catch return null;
    const safety_margin: u64 = @as(u64, 2) << 30; // 2.0 GiB minimum safety margin
    const remaining_budget: u64 = if (budget_bytes > device_bytes) budget_bytes - device_bytes else 0;
    const preserve_24g = (weights_bytes <= (@as(u64, 20) << 30)) and
        (device_bytes < (@as(u64, 23) << 30)) and
        (device_bytes +| extra_bytes +| safety_margin > (@as(u64, 23) << 30));
    if (preserve_24g or extra_bytes > std.math.maxInt(usize) - pool_bytes) return null;
    if (remaining_budget < extra_bytes +| safety_margin) return null;
    return .{ .work_frames = full_work_frames, .extra_bytes = @intCast(extra_bytes) };
}

pub fn Engine(comptime G: type) type {
    const B = G.Storage;
    const Placed = @import("device_weights.zig").Placed(B);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const State = @import("state.zig").State(B);
    const Ops = @import("gpu_ops.zig").Ops(G);
    const has_cuda_graph = @hasDecl(G, "has_cuda_graph") and G.has_cuda_graph and Ops.has_batched_cuda;
    const GraphRunner = if (has_cuda_graph) @import("cuda_graph.zig").Runner(G.Cuda, 128) else void;
    const GraphKey = @import("cuda_graph.zig").Key;
    const ReplayGraphKey = struct {
        lanes: u16,
        max_rows: u16,
        moving: u64 = 0,
    };
    const ReplayGraphs = if (has_cuda_graph) G.Cuda.keyed_graph.Cache(ReplayGraphKey, 64) else void;
    const ReplayStage = if (has_cuda_graph) struct {
        const StageSelf = @This();
        fn align64(n: usize) usize {
            return (n + 63) & ~@as(usize, 63);
        }
        max_streams: usize,
        dev: G.Cuda.DeviceBuffer,
        host_buf: G.Cuda.HostBuffer,
        host: []align(64) u8,
        gdn_offs: [cfg.max_layers]usize = @splat(0),
        gdn_stride: usize,
        total_len: usize,

        pub fn init(driver: *const G.Cuda.Driver, c: *const cfg.Config, max_streams: usize) !StageSelf {
            const gdn_stride = align64(max_streams * @sizeOf(@import("cuda_gdn.zig").LaneDesc));
            var gdn_offs: [cfg.max_layers]usize = @splat(0);
            var pos: usize = 0;
            for (0..c.layers) |li| {
                if (c.kinds[li] == .linear_attention) {
                    gdn_offs[li] = pos;
                    pos += gdn_stride;
                }
            }
            const total = @max(pos, 64);
            var dev = try G.Cuda.DeviceBuffer.alloc(driver, total);
            errdefer dev.free();
            var host_buf = try G.Cuda.HostBuffer.alloc(driver, total);
            errdefer host_buf.free();
            const host: []align(64) u8 = @alignCast(host_buf.bytes);
            @memset(host, 0);
            return .{
                .max_streams = max_streams,
                .dev = dev,
                .host_buf = host_buf,
                .host = host,
                .gdn_offs = gdn_offs,
                .gdn_stride = gdn_stride,
                .total_len = total,
            };
        }

        pub fn deinit(self: *StageSelf) void {
            self.dev.free();
            self.host_buf.free();
            self.* = undefined;
        }
    } else void;
    const GraphStage = if (has_cuda_graph) struct {
        const StageSelf = @This();
        fn align64(n: usize) usize {
            return (n + 63) & ~@as(usize, 63);
        }
        a: std.mem.Allocator,
        max_streams: usize,
        max_rows: usize,
        dev: G.Cuda.DeviceBuffer,
        host_buf: G.Cuda.HostBuffer,
        host: []align(64) u8,
        embed_off: usize,
        ple_offs: [cfg.max_layers]usize = @splat(0),
        ple_present: [cfg.max_layers]bool = @splat(false),
        descs_start: usize,
        descs_len: usize,
        gdn_offs: [cfg.max_layers]usize = @splat(0),
        qsa_lp6_offs: [cfg.max_layers]usize = @splat(0),
        qsa_li_offs: [cfg.max_layers]usize = @splat(0),
        ple_lane_offs: [cfg.max_layers]usize = @splat(0),
        gdn_stride: usize,
        lp6_stride: usize,
        li_stride: usize,
        ple_lane_stride: usize,
        dummy_kc_off: usize,
        dummy_vc_off: usize,
        dummy_ikc_off: usize,
        dummy_pooled_off: usize,
        dummy_ks_off: usize,
        dummy_vs_off: usize,
        host_dev: u64 = 0, // device address of the mapped host stage (0: copy with the copy engine)

        pub fn init(a: std.mem.Allocator, driver: *const G.Cuda.Driver, c: *const cfg.Config, max_streams: usize, max_rows: usize) !StageSelf {
            var pos: usize = 0;
            const embed_off = pos;
            pos += align64(max_rows * c.hidden * 2);
            var ple_offs: [cfg.max_layers]usize = @splat(0);
            var ple_present: [cfg.max_layers]bool = @splat(false);
            for (0..c.layers) |li| {
                if (c.ple[li]) {
                    ple_present[li] = true;
                    ple_offs[li] = pos;
                    pos += align64(max_rows * c.ple_dim * 2);
                }
            }
            const descs_start = pos;
            const gdn_stride = align64(max_streams * @sizeOf(@import("cuda_gdn.zig").LaneDesc));
            const lp6_stride = align64((max_streams + 1) * 6 * @sizeOf(u64));
            const li_stride = align64((@import("cuda_attention.zig").li_header + max_rows) * @sizeOf(i32));
            const ple_lane_stride = align64(max_streams * @sizeOf(@import("cuda_ple.zig").LaneDesc));
            var gdn_offs: [cfg.max_layers]usize = @splat(0);
            var qsa_lp6_offs: [cfg.max_layers]usize = @splat(0);
            var qsa_li_offs: [cfg.max_layers]usize = @splat(0);
            var ple_lane_offs: [cfg.max_layers]usize = @splat(0);
            for (0..c.layers) |li| {
                switch (c.kinds[li]) {
                    .linear_attention => {
                        gdn_offs[li] = pos;
                        pos += gdn_stride;
                    },
                    .indexed_attention => {
                        qsa_lp6_offs[li] = pos;
                        pos += lp6_stride;
                        qsa_li_offs[li] = pos;
                        pos += li_stride;
                    },
                }
                if (c.ple[li]) {
                    ple_lane_offs[li] = pos;
                    pos += ple_lane_stride;
                }
            }
            const descs_len = pos - descs_start;
            // Isolated dummy QSA KV scratch for bucket-padded verify rows (placed after descs so never HtoD uploaded).
            const dummy_kv_rows: usize = 32;
            const dummy_kc_off = pos;
            pos += align64(dummy_kv_rows * c.kv_heads * c.head_dim);
            const dummy_vc_off = pos;
            pos += align64(dummy_kv_rows * c.kv_heads * c.head_dim);
            const dummy_ikc_off = pos;
            pos += align64(dummy_kv_rows * c.index_dim * 2);
            const dummy_pooled_off = pos;
            pos += align64(@max(@as(usize, 1), dummy_kv_rows / @max(c.index_ratio, 1)) * c.index_dim * 2);
            const dummy_ks_off = pos;
            pos += align64(dummy_kv_rows * c.kv_heads * 4);
            const dummy_vs_off = pos;
            pos += align64(dummy_kv_rows * c.kv_heads * 4);
            const total = @max(pos, 64);
            var host_buf = G.Cuda.HostBuffer.allocMapped(driver, total) catch try G.Cuda.HostBuffer.alloc(driver, total);
            errdefer host_buf.free();
            const host: []align(64) u8 = @alignCast(host_buf.bytes);
            @memset(host, 0);
            const host_dev: u64 = host_buf.device() catch 0;
            const dev = try G.Cuda.DeviceBuffer.alloc(driver, total);
            return .{
                .host_dev = host_dev,
                .a = a,
                .max_streams = max_streams,
                .max_rows = max_rows,
                .dev = dev,
                .host_buf = host_buf,
                .host = host,
                .embed_off = embed_off,
                .ple_offs = ple_offs,
                .ple_present = ple_present,
                .descs_start = descs_start,
                .descs_len = descs_len,
                .gdn_offs = gdn_offs,
                .qsa_lp6_offs = qsa_lp6_offs,
                .qsa_li_offs = qsa_li_offs,
                .ple_lane_offs = ple_lane_offs,
                .gdn_stride = gdn_stride,
                .lp6_stride = lp6_stride,
                .li_stride = li_stride,
                .ple_lane_stride = ple_lane_stride,
                .dummy_kc_off = dummy_kc_off,
                .dummy_vc_off = dummy_vc_off,
                .dummy_ikc_off = dummy_ikc_off,
                .dummy_pooled_off = dummy_pooled_off,
                .dummy_ks_off = dummy_ks_off,
                .dummy_vs_off = dummy_vs_off,
            };
        }

        pub fn deinit(self: *StageSelf) void {
            self.dev.free();
            self.host_buf.free();
            self.* = undefined;
        }
    } else void;
    // Compact verify replay buffer holding ONLY GDN packed projections (`qkvzba`) + PLE normalized rows.
    // Allows partial-accept `keepBatch` to replay only the 30 lightweight GDN kernels + PLE tail copy
    // (~1 ms, ~92 MiB at c=16) instead of a full 40-layer MoE+HC+Dense+QSA `forwardReplayBatch` (~26 ms).
    const VerifyReplay = if (has_cuda_graph) struct {
        const ReplaySelf = @This();
        fn align64(n: usize) usize {
            return (n + 63) & ~@as(usize, 63);
        }
        buf: G.Cuda.DeviceBuffer,
        cap_rows: usize,
        gdn_proj_width: usize,
        gdn_offs: [cfg.max_layers]usize = @splat(0),
        ple_offs: [cfg.max_layers]usize = @splat(0),
        has_gdn: bool = false,
        has_ple: bool = false,

        pub fn init(driver: *const G.Cuda.Driver, c: *const cfg.Config, cap_rows: usize) !ReplaySelf {
            const gdn_w = c.convWidth() + c.valueWidth() + 2 * c.value_heads;
            const gdn_stride = align64(cap_rows * gdn_w * 2);
            const ple_stride = align64(cap_rows * c.wide() * 2);
            var pos: usize = 0;
            var gdn_offs: [cfg.max_layers]usize = @splat(0);
            var ple_offs: [cfg.max_layers]usize = @splat(0);
            var has_gdn = false;
            var has_ple = false;
            for (0..c.layers) |li| {
                if (c.kinds[li] == .linear_attention) {
                    gdn_offs[li] = pos;
                    pos += gdn_stride;
                    has_gdn = true;
                }
                if (c.ple[li]) {
                    ple_offs[li] = pos;
                    pos += ple_stride;
                    has_ple = true;
                }
            }
            const total = @max(pos, 64);
            const buf = try G.Cuda.DeviceBuffer.alloc(driver, total);
            return .{
                .buf = buf,
                .cap_rows = cap_rows,
                .gdn_proj_width = gdn_w,
                .gdn_offs = gdn_offs,
                .ple_offs = ple_offs,
                .has_gdn = has_gdn,
                .has_ple = has_ple,
            };
        }

        pub fn deinit(self: *ReplaySelf) void {
            self.buf.free();
            self.* = undefined;
        }
    } else void;
    // Real GPU backends (CUDA/Metal/Vulkan) never mutate state.current() during forward();
    // only the CPU numeric test instrument (`tests/qwen4/numeric_gpu.zig`) mutates state.current() in place.
    const gpu_mutates_current = @hasField(G, "probability_bf16");
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const Gpu = G;
        pub const Segment = struct { state: *State, tokens: []const u32 };
        const RoundBatch = struct {
            items: []const Segment,
            max_rows: usize,
            max_item_rows: usize,
            pub fn segments(b: *const RoundBatch) []const Segment {
                return b.items;
            }
            pub fn count(b: *const RoundBatch) !usize {
                if (b.items.len == 0) return error.Qwen4EmptyBatch;
                var total: usize = 0;
                for (b.items, 0..) |item, i| {
                    if (item.tokens.len == 0 or item.tokens.len > b.max_item_rows) return error.Qwen4BatchWindow;
                    for (b.items[0..i]) |prior| if (prior.state == item.state) return error.Qwen4DuplicateStream;
                    total = try std.math.add(usize, total, item.tokens.len);
                }
                if (total > b.max_rows) return error.Qwen4BatchRows;
                return total;
            }
            pub fn layers(b: *const RoundBatch) usize {
                return if (b.items.len == 0) 0 else b.items[0].state.layers();
            }
            pub fn admit(b: *const RoundBatch, rows: usize) !void {
                if (try b.count() != rows) return error.Qwen4BatchRows;
                for (b.items) |item| {
                    if (item.state.layers() != b.layers()) return error.Qwen4BatchLayers;
                    try item.state.admit(item.tokens.len);
                }
            }
            pub fn poison(b: *RoundBatch) void {
                for (b.items) |item| item.state.poison();
            }
            pub fn captured(b: *RoundBatch, layer: usize) !void {
                for (b.items) |item| try item.state.captured(layer);
            }
            pub fn advanced(b: *RoundBatch, tokens: []const u32) !void {
                try b.admit(tokens.len);
                var off: usize = 0;
                for (b.items) |item| {
                    if (!std.mem.eql(u32, item.tokens, tokens[off..][0..item.tokens.len])) return error.Qwen4BatchTokens;
                    off += item.tokens.len;
                }
                for (b.items) |item| try item.state.advanced(item.tokens);
            }
        };
        pub const Tensor = Scratch.Tensor;
        pub const Slot = struct { state: State, last: B.Buffer, taps: ?B.Buffer = null, tap_start: usize = 0, tap_rows: usize = 0, leased: bool = false, has_logits: bool = false, verify_replay_off: usize = 0, verify_replay_epoch: u64 = 0 };
        const Stage = enum { empty, text, config, reader, weights, model, gpu, scratch, pool, layer_scratch, slots };
        a: std.mem.Allocator,
        backend: *B,
        o: admission.Options,
        stage: Stage = .empty,
        config_text: []u8 = undefined,
        c: cfg.Config = undefined,
        reader: @import("reader.zig").Reader = undefined,
        weights: Placed = undefined,
        model: Model = undefined,
        gpu: G = undefined,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        scratch: Scratch = undefined,
        frame_pool: ?B.Buffer = null,
        total_frames: usize = 0,
        dedicated_banks: bool = false,
        layer_scratch: ?B.Buffer = null,
        plan: admission.Plan = undefined,
        slots: []Slot = undefined,
        /// Image-position blocks, one per slot: {n, delta, t[n], h[n], w[n]} i32s, at most 2 + 3 * capacity each.
        media: ?B.Buffer = null,
        created: usize = 0,
        tap_layers: [8]u32 = @splat(0),
        tap_count: usize = 0,
        tap_scratch: ?B.Buffer = null,
        tap_mode: @import("gpu_ops.zig").Ops(G).TapMode = .attn_next,
        graph_enabled: bool = true,
        replay_overlap_enabled: bool = true,
        graph_capture_events: u64 = 0,
        graph_runner: if (has_cuda_graph) ?GraphRunner else void = if (has_cuda_graph) null else {},
        replay_graphs: if (has_cuda_graph) ReplayGraphs else void = if (has_cuda_graph) .{} else {},
        graph_stage: if (has_cuda_graph) ?GraphStage else void = if (has_cuda_graph) null else {},
        replay_stage: if (has_cuda_graph) ?ReplayStage else void = if (has_cuda_graph) null else {},
        replay_stream: if (has_cuda_graph) ?G.Cuda.Stream else void = if (has_cuda_graph) null else {},
        replay_ready: if (has_cuda_graph) ?G.Cuda.Event else void = if (has_cuda_graph) null else {},
        replay_done: if (has_cuda_graph) ?G.Cuda.Event else void = if (has_cuda_graph) null else {},
        // decode stage uploads copied straight from the page-locked stage (no copy_source ring); the event guards the
        // host bytes until those copies land. TF_STAGE_DIRECT=0: the ring as before.
        stage_evt: if (has_cuda_graph) ?G.Cuda.Event else void = if (has_cuda_graph) null else {},
        stage_pending: bool = false,
        replay_pending: bool = false,
        graph_offs: if (has_cuda_graph) std.AutoHashMapUnmanaged(GraphKey, Ops.LayerOffs) else void = if (has_cuda_graph) .empty else {},
        verify_replay: if (has_cuda_graph) ?VerifyReplay else void = if (has_cuda_graph) null else {},
        verify_replay_epoch: u64 = 0,
        graph_qmmf_part_ptr: u64 = 0,
        graph_taps_ptr: u64 = 0,
        graph_replay_ptr: u64 = 0,
        failed: std.atomic.Value(bool) = .init(false),
        pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: admission.Options, p: *cfg.Problem, loader: anytype) !*Self {
            // A supplied backend may not transfer pending work into a new engine's cold teardown path.
            try b.drain();
            const e = try a.create(Self);
            var graph_on = true;
            if (std.c.getenv("TF_QWEN4_GRAPH")) |ev| {
                const sv = std.mem.span(ev);
                if (std.mem.eql(u8, sv, "0") or std.mem.eql(u8, sv, "false") or std.mem.eql(u8, sv, "off")) graph_on = false;
            }
            var overlap_on = true;
            if (std.c.getenv("TF_QWEN4_REPLAY_OVERLAP")) |ev| {
                const sv = std.mem.span(ev);
                if (std.mem.eql(u8, sv, "0") or std.mem.eql(u8, sv, "false") or std.mem.eql(u8, sv, "off")) overlap_on = false;
            }
            e.* = .{ .a = a, .backend = b, .o = o, .graph_enabled = graph_on, .replay_overlap_enabled = overlap_on, .replay_graphs = if (has_cuda_graph) .{ .off = !graph_on } else {} };
            errdefer {
                e.drop();
                a.destroy(e);
            }
            const path = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(path);
            e.config_text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
            e.stage = .text;
            if (o.config_digest) |expected| {
                var actual: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(e.config_text, &actual, .{});
                if (!std.mem.eql(u8, &expected, &actual)) return p.reject("config.json changed during admission");
            }
            e.c = try cfg.parse(a, e.config_text, p);
            e.stage = .config;
            _ = try admission.check(&e.c, G.kind, p);
            const use_fitq = if (@hasDecl(G, "usesFitq")) G.usesFitq(a, io, dir) else false;
            const use_tfp6 = if (!use_fitq and @hasDecl(G, "usesTfp6")) e.c.experts > 0 and G.usesTfp6(a, io, dir) else false;
            // A named packed shard must fail before opening the dense checkpoint.
            const packed_expert_bytes: ?usize = if (use_tfp6) blk: {
                if (!@hasDecl(G, "tfp6Bytes")) return error.Qwen4RoutedLayer;
                break :blk try G.tfp6Bytes(a, io, dir, &e.c, try admission.maxBatchRows(o), p);
            } else null;
            e.reader = if (use_fitq)
                try @import("reader.zig").Reader.openFitq(a, io, dir, &e.c, p)
            else
                try @import("reader.zig").Reader.openLayout(a, io, dir, &e.c, if (use_tfp6) .tfp6 else .safetensors, p);
            e.stage = .reader;
            const bytes = try Placed.measure(a, &e.reader, &e.c, p);
            const expert_bytes = if (use_fitq) blk: {
                if (!@hasDecl(G, "fitqBytes")) return error.Qwen4RoutedLayer;
                break :blk try G.fitqBytes(a, &e.c, &e.reader, try admission.maxBatchRows(o), p);
            } else packed_expert_bytes orelse try @import("moe_quant.zig").bytes(a, io, dir, &e.c, p);
            const total = try std.math.add(usize, bytes, expert_bytes);
            e.plan = if (@hasDecl(G, "planFor"))
                try G.planFor(b, &e.c, total, o, p)
            else
                try admission.Plan.make(&e.c, G.kind, total, o, p);
            // Auto-disable compact_verified by expanding the GDN/PLE work frame pool when free VRAM
            // comfortably exceeds `streams * (window - 1) * frame_bytes` + 2.0 GiB safety margin,
            // while strictly preserving < 24 GiB portability for compact 24 GB-class quants (e.g. 3.20 bpw).
            // Measured A/B on 64 GB CMP 170HX proved compact_verify + side-stream REPLAY overlap beats
            // full per-row uncompacted GDN writes by -3.4 to -5.5 ms/round while using 0 extra VRAM (saving
            // 3.37-6.73 GiB and preserving all tight 64 GB & <24 GiB RTX 3090 presets). Keep VRAM-guarded
            // auto-uncompact available as an explicit opt-in via TF_QWEN4_AUTO_UNCOMPACT=1.
            const want_auto_uncompact = blk_au: {
                if (std.c.getenv("TF_QWEN4_AUTO_UNCOMPACT")) |ev| {
                    const sv = std.mem.span(ev);
                    if (std.mem.eql(u8, sv, "1") or std.mem.eql(u8, sv, "true") or std.mem.eql(u8, sv, "on")) break :blk_au true;
                }
                break :blk_au false;
            };
            const force_compact = blk_fc: {
                if (std.c.getenv("TF_QWEN4_COMPACT_VERIFY")) |ev| {
                    const sv = std.mem.span(ev);
                    if (std.mem.eql(u8, sv, "1") or std.mem.eql(u8, sv, "true") or std.mem.eql(u8, sv, "on")) break :blk_fc true;
                }
                break :blk_fc false;
            };
            if (want_auto_uncompact and !force_compact and (comptime has_cuda_graph) and std.c.getenv("TF_QWEN4_WORK_FRAMES") == null) {
                if (autoUncompactExtraBytes(o.streams, o.window, e.plan.work_frames, e.plan.pool_bytes, e.plan.weights, e.plan.device, o.budget)) |exp| {
                    e.plan.work_frames = exp.work_frames;
                    e.plan.pool_bytes += exp.extra_bytes;
                    e.plan.device += exp.extra_bytes;
                    e.dedicated_banks = !gpu_mutates_current;
                }
            }
            e.weights = try Placed.open(a, b, &e.reader, &e.c, e.plan.weights, p);
            e.stage = .weights;
            e.model = try Model.init(a, &e.weights, p);
            e.stage = .model;
            if (G.kind == .cuda and !use_fitq) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
            e.gpu = try loader.load(a, b, &e.c, p);
            e.stage = .gpu;
            if (use_fitq) {
                if (!@hasDecl(G, "loadFitq")) return error.Qwen4RoutedLayer;
                try e.gpu.loadFitq(a, &e.reader, e.weights.fitq_matrices.items, e.plan.rows, p);
            } else if (e.c.experts > 0) {
                if (use_tfp6) {
                    if (!@hasDecl(G, "loadTfp6")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadTfp6(a, io, dir, e.plan.rows, expert_bytes, p);
                } else if (@hasDecl(G, "loadExperts")) {
                    try e.gpu.loadExperts(a, io, dir, e.plan.rows, p);
                } else return error.Qwen4RoutedLayer;
            }
            // A backend may round an allocation up to its word (Vulkan: 4 bytes); the budget allows that, nothing more.
            e.scratch = try Scratch.open(b, e.plan.scratch, std.mem.alignForward(u64, e.plan.scratch, 16));
            e.stage = .scratch;
            if (e.plan.pool_bytes > 0) {
                e.frame_pool = try b.allocate(e.plan.pool_bytes);
                e.total_frames = o.streams + e.plan.work_frames;
            }
            e.stage = .pool;
            if (e.plan.layer_scratch > 0) {
                e.layer_scratch = try b.allocate(e.plan.layer_scratch);
            }
            e.stage = .layer_scratch;
            e.slots = try a.alloc(Slot, o.streams);
            e.stage = .slots;
            const kv_budget = std.mem.alignForward(u64, e.plan.state, 16);
            for (e.slots, 0..) |*slot, i| {
                const init_live = if (e.dedicated_banks) i * (o.window + 1) else i;
                var state = try State.openPooled(a, b, &e.c, o.capacity, o.window, kv_budget, if (o.kv_int8) .int8 else .bf16, e.frame_pool, e.total_frames, init_live);
                const last = b.allocate(e.plan.last_logits) catch |err| {
                    state.deinitDrained();
                    return err;
                };
                slot.* = .{ .state = state, .last = last };
                e.created += 1;
            }
            if (comptime G.kind == .cuda) {
                const m = try b.allocate(o.streams * e.mediaStride() * 4);
                e.media = m;
                if (@hasField(G, "media_base")) {
                    e.gpu.media_base = try m.at(0);
                    e.gpu.media_stride = e.mediaStride();
                }
            }
            return e;
        }
        fn atLeast(e: *const Self, stage: Stage) bool {
            return @backingInt(e.stage) >= @backingInt(stage);
        }
        /// Cold construction queues no inference; normal teardown proves completion before entering here.
        pub fn prepareFeatures(e: *Self, taps: []const u32) !void {
            if (!@hasDecl(G, "recordTap")) return error.Qwen4NoDraftHead;
            if (taps.len == 0 or taps.len > e.tap_layers.len) return error.Qwen4TapCount;
            for (taps) |tl| if (tl >= e.c.layers) return error.Qwen4TapLayer;
            if (e.tap_scratch) |b| {
                try e.backend.drain();
                if (comptime has_cuda_graph) {
                    if (e.graph_runner) |*gr| gr.clear(e.a);
                    e.graph_offs.clearRetainingCapacity();
                    e.graph_taps_ptr = 0;
                }
                e.backend.release(b);
                e.tap_scratch = null;
            }
            for (e.slots[0..e.created]) |*slot| {
                if (slot.taps) |b| {
                    e.backend.release(b);
                    slot.taps = null;
                }
                slot.tap_start = 0;
                slot.tap_rows = 0;
            }
            const row_bytes = try std.math.mul(usize, taps.len, try std.math.mul(usize, e.c.hidden, 2));
            e.tap_scratch = try e.backend.allocate(try std.math.mul(usize, e.plan.rows, row_bytes));
            const slot_rows = @max(e.o.window, e.o.effectivePrefillStep());
            const slot_bytes = try std.math.mul(usize, slot_rows, row_bytes);
            for (e.slots[0..e.created]) |*slot| {
                slot.taps = try e.backend.allocate(slot_bytes);
            }
            @memcpy(e.tap_layers[0..taps.len], taps);
            e.tap_count = taps.len;
            e.tap_mode = .attn_next;
            if (std.c.getenv("TF_QWEN4_DFLASH_TAP")) |ev| {
                const sv = std.mem.span(ev);
                if (std.mem.eql(u8, sv, "attn_next")) e.tap_mode = .attn_next
                else if (std.mem.eql(u8, sv, "attn_same")) e.tap_mode = .attn_same
                else if (std.mem.eql(u8, sv, "mlp_same")) e.tap_mode = .mlp_same
                else if (std.mem.eql(u8, sv, "hc_mean")) e.tap_mode = .hc_mean
                else if (std.mem.eql(u8, sv, "hc_sum")) e.tap_mode = .hc_sum
                else if (std.mem.eql(u8, sv, "hc_s0")) e.tap_mode = .hc_s0;
            }
        }
        fn drop(e: *Self) void {
            if (e.media) |m| {
                e.backend.release(m);
                e.media = null;
            }
            if (comptime has_cuda_graph) {
                if (e.replay_stream) |*rs| {
                    rs.synchronize() catch {};
                }
                e.replay_pending = false;
                if (e.graph_runner) |*gr| {
                    gr.logStats();
                    gr.deinit(e.a);
                }
                e.graph_runner = null;
                e.replay_graphs.logStats();
                e.replay_graphs.clear(e.a);
                if (e.graph_stage) |*gs| gs.deinit();
                e.graph_stage = null;
                if (e.replay_stage) |*rs| rs.deinit();
                e.replay_stage = null;
                if (e.replay_done) |*ev| ev.deinit();
                e.replay_done = null;
                if (e.replay_ready) |*ev| ev.deinit();
                e.replay_ready = null;
                if (e.replay_stream) |*rs| rs.deinit();
                e.replay_stream = null;
                if (e.verify_replay) |*vr| vr.deinit();
                e.verify_replay = null;
                e.graph_offs.deinit(e.a);
            }
            if (e.tap_scratch) |b| {
                e.backend.release(b);
                e.tap_scratch = null;
            }
            if (e.stage == .slots) {
                for (e.slots[0..e.created]) |*slot| {
                    if (slot.taps) |b| e.backend.release(b);
                    e.backend.release(slot.last);
                    slot.state.deinitDrained();
                }
                e.a.free(e.slots);
            }
            if (e.atLeast(.layer_scratch)) if (e.layer_scratch) |b| e.backend.release(b);
            if (e.atLeast(.pool)) if (e.frame_pool) |b| e.backend.release(b);
            if (e.atLeast(.scratch)) e.backend.release(e.scratch.buffer);
            if (e.atLeast(.gpu)) e.gpu.deinitDrained();
            if (e.atLeast(.model)) e.model.deinit();
            if (e.atLeast(.weights)) e.weights.deinitDrained();
            if (e.atLeast(.reader)) e.reader.close();
            if (e.atLeast(.config)) e.c.deinit();
            if (e.atLeast(.text)) e.a.free(e.config_text);
        }
        pub fn healthy(e: *const Self) bool {
            return !e.failed.load(.acquire);
        }
        pub fn fail(e: *Self) void {
            e.failed.store(true, .release);
        }
        pub fn captureCount(e: *const Self) u64 {
            return e.graph_capture_events;
        }
        /// Ensure the main stream waits on any asynchronous side-stream replay/copy before touching frame_pool or verify_replay.
        pub fn awaitReplay(e: *Self) !void {
            if (comptime !has_cuda_graph) return;
            if (!e.replay_pending) return;
            try e.backend.enter();
            try e.backend.stream.wait(e.replay_done.?);
            e.replay_pending = false;
        }
        fn ensureReplayStream(e: *Self) !void {
            if (comptime !has_cuda_graph) return;
            try e.backend.enter();
            if (e.replay_stream == null) {
                e.replay_stream = try G.Cuda.Stream.init(e.backend.driver, true);
            }
            if (e.replay_ready == null) {
                e.replay_ready = try G.Cuda.Event.init(e.backend.driver, false);
            }
            if (e.replay_done == null) {
                e.replay_done = try G.Cuda.Event.init(e.backend.driver, false);
            }
        }
        pub fn close(e: *Self) !void {
            if (comptime has_cuda_graph) {
                if (e.replay_stream) |rs| {
                    try e.backend.enter();
                    try rs.synchronize();
                }
                e.replay_pending = false;
            }
            try e.backend.drain();
            const a = e.a;
            e.drop();
            a.destroy(e);
        }
        fn mediaStride(e: *const Self) usize {
            return 2 + 3 * e.o.capacity;
        }
        /// The slot's image positions for its prompt: `block` is {n, delta, t[n], h[n], w[n]} and stays the caller's.
        pub fn setMedia(e: *Self, slot: *Slot, block: []const i32) !void {
            if (comptime G.kind == .cuda) {
                const stride = e.mediaStride();
                if (block.len < 2 or block[0] < 0 or block.len != 2 + 3 * @as(usize, @intCast(block[0])) or block.len > stride) return error.Qwen4ImageRows;
                const m = e.media orelse return error.Qwen4ImageRows;
                try e.awaitReplay();
                const index = (@intFromPtr(slot) - @intFromPtr(e.slots.ptr)) / @sizeOf(Slot);
                try e.backend.write(m, index * stride * 4, std.mem.sliceAsBytes(block));
                try e.backend.drain();
                slot.state.media = @intCast(index + 1);
                slot.state.media_ptr = try m.at(index * stride * 4);
                slot.state.media_n = @intCast(block[0]);
                slot.state.media_delta = block[1];
            } else return error.Qwen4TextOnly;
        }
        pub fn lease(e: *Self) !*Slot {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            try e.awaitReplay();
            for (e.slots) |*slot| if (!slot.leased) {
                slot.leased = true;
                slot.has_logits = false;
                slot.state.reset() catch |err| {
                    e.fail();
                    return err;
                };
                return slot;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub const slotOf = own;
        fn own(e: *Self, state: *State) !*Slot {
            for (e.slots) |*slot| if (&slot.state == state and slot.leased) return slot;
            return error.Qwen4ForeignStream;
        }
        fn markInUse(e: *const Self, used: []bool) void {
            @memset(used, false);
            if (e.total_frames == 0) return;
            for (e.slots[0..e.created]) |*slot| {
                const s = &slot.state;
                if (s.live_slot < e.total_frames) used[s.live_slot] = true;
                if (s.phase == .working or s.phase == .verified) {
                    if (s.backup_slot) |bk| if (bk < e.total_frames) {
                        used[bk] = true;
                    };
                    if (s.compact_verified or s.compact) {
                        if (s.compact_end_frame < e.total_frames) used[s.compact_end_frame] = true;
                    } else if (s.rows > 0) {
                        for (s.row_base .. @min(s.row_base + s.rows, e.total_frames)) |f| used[f] = true;
                    }
                }
            }
        }
        fn allocSingle(e: *const Self, used: []bool, prefer_far_from: usize) ?usize {
            if (e.total_frames == 0) return 0;
            if (e.o.streams == 1 and e.total_frames > 1) {
                if (prefer_far_from == 0 and !used[e.total_frames - 1]) {
                    used[e.total_frames - 1] = true;
                    return e.total_frames - 1;
                }
                if (prefer_far_from == e.total_frames - 1 and !used[0]) {
                    used[0] = true;
                    return 0;
                }
            }
            for (used, 0..) |u, idx| if (!u) {
                used[idx] = true;
                return idx;
            };
            return null;
        }
        fn allocContiguous(e: *const Self, used: []bool, n: usize) ?usize {
            if (e.total_frames == 0) return 0;
            if (n == 1) return e.allocSingle(used, 0);
            if (n > e.total_frames) return null;
            var start: usize = 0;
            while (start + n <= e.total_frames) {
                var ok = true;
                for (start .. start + n) |idx| {
                    if (used[idx]) {
                        start = idx + 1;
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    for (start .. start + n) |idx| used[idx] = true;
                    return start;
                }
            }
            return null;
        }
        /// Chunked prefill pass: runs up to `effectivePrefillStep()` tokens using single-layer scratch with zero begin/keep copies.
        pub fn forwardPrefill(e: *Self, slot: *Slot, tokens: []const u32, p: *cfg.Problem) !void {
            return e.forwardPrefillImages(slot, tokens, null, p);
        }
        pub const ImageRows = @import("gpu_ops.zig").ImageRows;
        /// `forwardPrefill` with image rows standing in for the placeholder tokens' embeddings.
        pub fn forwardPrefillImages(e: *Self, slot: *Slot, tokens: []const u32, image: ?ImageRows, p: *cfg.Problem) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            try e.awaitReplay();
            _ = try e.own(&slot.state);
            const max_pf = e.o.effectivePrefillStep();
            if (tokens.len == 0 or tokens.len > max_pf or tokens.len > e.plan.rows) return error.Qwen4BatchRows;
            try slot.state.canBeginPrefill(tokens.len);
            for (tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));
            const items = [_]Segment{.{ .state = &slot.state, .tokens = tokens }};
            var batch: RoundBatch = .{ .items = &items, .max_rows = e.plan.rows, .max_item_rows = max_pf };
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                e.fail();
                slot.state.poison();
                slot.state.base_valid = false;
                e.gpu.discard();
            }
            try e.scratch.rewind(0);
            try slot.state.beginCompact(tokens, e.layer_scratch, 0, slot.state.live_slot, true, null);
            const use_final = e.trace == null and G.kind == .cuda;
            if (use_final) slot.state.final_only = true;
            var ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace, .last_row_only = use_final, .image = image };
            if (e.tap_count > 0) {
                ops.taps = .{
                    .layers = e.tap_layers[0..e.tap_count],
                    .dst = .{ .buffer = e.tap_scratch.?, .offset = 0, .rows = tokens.len, .width = e.tap_count * e.c.hidden, .kind = .bf16 },
                    .mode = e.tap_mode,
                };
            }
            const logits = try graph.forward(&ops, geometry, &batch, tokens);
            const row = if (ops.last_row_only) @as(usize, 0) else tokens.len - 1;
            try e.backend.copy(slot.last, 0, logits.buffer, logits.offset + row * e.c.vocab * 2, e.plan.last_logits);
            if (e.tap_count > 0) {
                const tap_row_bytes = e.tap_count * e.c.hidden * 2;
                try e.backend.copy(slot.taps.?, 0, e.tap_scratch.?, 0, tokens.len * tap_row_bytes);
                slot.tap_start = slot.state.base_pos;
                slot.tap_rows = tokens.len;
            }
            try e.gpu.submit();
            slot.has_logits = true;
        }
        /// Batched partial-accept state replay for compact verify: updates each stream's live frame without touching `slot.taps`.
        fn forwardReplayBatch(e: *Self, items: []const Segment, p: *cfg.Problem) !void {
            try e.awaitReplay();
            var batch: RoundBatch = .{ .items = items, .max_rows = e.plan.rows, .max_item_rows = e.o.window };
            const count = try batch.count();
            const tokens = try e.a.alloc(u32, count);
            defer e.a.free(tokens);
            var off: usize = 0;
            for (items) |item| {
                @memcpy(tokens[off..][0..item.tokens.len], item.tokens);
                off += item.tokens.len;
            }
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                e.fail();
                batch.poison();
                for (items) |item| item.state.base_valid = false;
                e.gpu.discard();
            }
            try e.scratch.rewind(0);
            const use_final = e.trace == null and G.kind == .cuda;
            off = 0;
            for (items, 0..) |item, i| {
                const stride = item.state.layout.layer_stride;
                const slot_off = if (use_final) i * stride else off * stride;
                try item.state.beginCompact(item.tokens, e.layer_scratch, slot_off, item.state.live_slot, true, null);
                if (use_final) item.state.final_only = true;
                off += item.tokens.len;
            }
            const replay_batched = (comptime has_cuda_graph) and use_final and e.o.kv_int8 and
                items.len >= 1 and items.len <= @import("cuda_attention.zig").max_lanes and count <= @min(e.plan.rows, 256);
            if (comptime has_cuda_graph) {
                if (replay_batched) {
                    try e.gpu.prepareGraph(&e.model, @min(e.plan.rows, 255));
                    const max_s: usize = @min(e.o.streams, @import("cuda_attention.zig").max_lanes);
                    const max_r: usize = @max(max_s, @min(e.plan.rows, 256));
                    if (e.graph_stage == null) {
                        e.graph_stage = try GraphStage.init(e.a, e.backend.driver, &e.c, max_s, max_r);
                    }
                    var stage = &e.graph_stage.?;
                    const qsa_mod = @import("cuda_attention.zig");
                    var max_item_rows: usize = 0;
                    var max_end: usize = 0;
                    for (items) |item| {
                        max_item_rows = @max(max_item_rows, item.tokens.len);
                        max_end = @max(max_end, item.state.base_pos + item.tokens.len);
                    }
                    const qsa_batch: qsa_mod.BatchInfo = .{ .total_rows = count, .max_rows = max_item_rows, .max_end = max_end };
                    const emb_bytes = count * e.c.hidden * 2;
                    const emb_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, stage.host[stage.embed_off .. stage.embed_off + emb_bytes]));
                    try e.model.weights.lookupBatch(e.model.embedding, tokens, e.c.hidden, emb_u16, p);
                    try stage.dev.uploadAsync(stage.embed_off, stage.host[stage.embed_off .. stage.embed_off + emb_bytes], e.backend.stream.handle);

                    var helper_ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = null };
                    var ple_tensors: [cfg.max_layers]?Tensor = @splat(null);
                    for (0..e.c.layers) |li| {
                        if (stage.ple_present[li]) {
                            const pw = e.model.layers[li].ple.?;
                            const p_bytes = count * e.c.ple_dim * 2;
                            const p_off = stage.ple_offs[li];
                            const p_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, stage.host[p_off .. p_off + p_bytes]));
                            var roff: usize = 0;
                            for (items) |item| {
                                try helper_ops.lexicalRowsInto(pw, item.state.history(), item.tokens, p_u16[roff * e.c.ple_dim ..][0 .. item.tokens.len * e.c.ple_dim]);
                                roff += item.tokens.len;
                            }
                            try stage.dev.uploadAsync(p_off, stage.host[p_off .. p_off + p_bytes], e.backend.stream.handle);
                            ple_tensors[li] = .{ .buffer = stage.dev, .offset = p_off, .rows = count, .width = e.c.ple_dim, .kind = .bf16, .allocation_bytes = p_bytes };
                        }
                    }
                    var gdn_lanes_dev: [cfg.max_layers]u64 = @splat(0);
                    var qsa_lp6_dev: [cfg.max_layers]u64 = @splat(0);
                    var qsa_li_dev: [cfg.max_layers]u64 = @splat(0);
                    var ple_lanes_dev: [cfg.max_layers]u64 = @splat(0);
                    for (0..e.c.layers) |li| {
                        switch (e.c.kinds[li]) {
                            .linear_attention => gdn_lanes_dev[li] = stage.dev.ptr + stage.gdn_offs[li],
                            .indexed_attention => {
                                const lp6_off = stage.qsa_lp6_offs[li];
                                const li_off = stage.qsa_li_offs[li];
                                qsa_lp6_dev[li] = stage.dev.ptr + lp6_off;
                                qsa_li_dev[li] = stage.dev.ptr + li_off;
                                var metas: [32]qsa_mod.LaneMeta = undefined;
                                for (items, 0..) |item, idx| {
                                    const ll = item.state.layout.layers[li];
                                    const kc = try item.state.kv(ll.key);
                                    const vc = try item.state.kv(ll.value);
                                    const ikc = try item.state.kv(ll.index);
                                    const pooled = try item.state.kv(ll.pooled);
                                    const ks = try item.state.kv(ll.key_scale);
                                    const vs = try item.state.kv(ll.value_scale);
                                    metas[idx] = .{
                                        .kc = try kc.buffer.at(kc.offset),
                                        .vc = try vc.buffer.at(vc.offset),
                                        .ikc = try ikc.buffer.at(ikc.offset),
                                        .pooled = try pooled.buffer.at(pooled.offset),
                                        .ks = try ks.buffer.at(ks.offset),
                                        .vs = try vs.buffer.at(vs.offset),
                                        .pos0 = item.state.base_pos,
                                        .rows = item.tokens.len,
                                        .media = item.state.media,
                                    };
                                }
                                const lp6_slice: []u64 = @alignCast(std.mem.bytesAsSlice(u64, stage.host[lp6_off .. lp6_off + items.len * 6 * 8]));
                                const li_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, stage.host[li_off .. li_off + (qsa_mod.li_header + count) * 4]));
                                _ = try qsa_mod.fillLaneTables(metas[0..items.len], lp6_slice, li_slice);
                            },
                        }
                        if (stage.ple_present[li]) ple_lanes_dev[li] = stage.dev.ptr + stage.ple_lane_offs[li];
                    }
                    try stage.dev.uploadAsync(stage.descs_start, stage.host[stage.descs_start .. stage.descs_start + stage.descs_len], e.backend.stream.handle);
                    var tmp_offs: Ops.LayerOffs = .{};
                    var bc: Ops.BatchedCtx = .{
                        .embed_tensor = .{ .buffer = stage.dev, .offset = stage.embed_off, .rows = count, .width = e.c.hidden, .kind = .bf16, .allocation_bytes = emb_bytes },
                        .ple_tensors = ple_tensors,
                        .num_lanes = items.len,
                        .max_rows = max_item_rows,
                        .capacity = e.o.capacity,
                        .qsa_batch = qsa_batch,
                        .gdn_lanes_dev = gdn_lanes_dev,
                        .gdn_dev_off = stage.gdn_offs,
                        .qsa_lp6_dev = qsa_lp6_dev,
                        .qsa_li_dev = qsa_li_dev,
                        .ple_lanes_dev = ple_lanes_dev,
                        .ple_dev_off = stage.ple_lane_offs,
                        .stage_dev = &stage.dev,
                        .offs = &tmp_offs,
                        .recording = true,
                    };
                    var ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .batched = &bc, .trace = null, .skip_head = true };
                    _ = try graph.forward(&ops, geometry, &batch, tokens);
                } else {
                    var ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace, .last_row_only = use_final, .skip_head = use_final };
                    _ = try graph.forward(&ops, geometry, &batch, tokens);
                }
            } else {
                var ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace, .last_row_only = use_final, .skip_head = use_final };
                _ = try graph.forward(&ops, geometry, &batch, tokens);
            }
            try e.gpu.submit();
        }
        /// The callback queues draws of all verification rows before scratch can serve another shared round.
        pub fn forward(e: *Self, items: []const Segment, after: anytype, p: *cfg.Problem) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            try e.awaitReplay();
            var batch: RoundBatch = .{ .items = items, .max_rows = e.plan.rows, .max_item_rows = e.o.window };
            const count = try batch.count();
            if (count > e.plan.rows) return error.Qwen4BatchRows;
            for (items) |item| {
                _ = try e.own(item.state);
                try item.state.canBegin(item.tokens.len);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            const tokens = try e.a.alloc(u32, count);
            defer e.a.free(tokens);
            var off: usize = 0;
            for (items) |item| {
                @memcpy(tokens[off..][0..item.tokens.len], item.tokens);
                off += item.tokens.len;
            }
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));

            // Plan frame assignments before touching GPU state: prefer full-row frames when they fit,
            // fall back cleanly to compact single-layer verify (1 end frame/stream) when total_rows > work_frames.
            var used_buf: [640]bool = undefined;
            const used = used_buf[0..e.total_frames];
            e.markInUse(used);
            var row_bases: [128]usize = undefined;
            var backups: [128]?usize = @splat(null);
            var use_compact = false;
            if (e.dedicated_banks) {
                for (items, 0..) |item, i| {
                    const slot = try e.own(item.state);
                    const si = (@intFromPtr(slot) - @intFromPtr(e.slots.ptr)) / @sizeOf(Slot);
                    const bank_base = si * (e.o.window + 1);
                    row_bases[i] = if (item.state.live_slot == bank_base) bank_base + 1 else bank_base;
                }
            } else if (e.total_frames > 0) {
                var full_ok = true;
                for (items, 0..) |item, i| {
                    if (gpu_mutates_current) {
                        backups[i] = e.allocSingle(used, item.state.live_slot) orelse {
                            full_ok = false;
                            break;
                        };
                    }
                    row_bases[i] = (if (item.tokens.len == 1) e.allocSingle(used, item.state.live_slot) else e.allocContiguous(used, item.tokens.len)) orelse {
                        full_ok = false;
                        break;
                    };
                }
                if (!full_ok) {
                    use_compact = true;
                    e.markInUse(used);
                    backups = @splat(null);
                    for (items, 0..) |item, i| {
                        if (gpu_mutates_current) {
                            backups[i] = e.allocSingle(used, item.state.live_slot) orelse return error.Qwen4StateCapacity;
                        }
                        row_bases[i] = e.allocSingle(used, item.state.live_slot) orelse return error.Qwen4StateCapacity;
                    }
                }
            } else {
                for (items, 0..) |_, i| row_bases[i] = 0;
            }

            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                e.fail();
                batch.poison();
                for (items) |item| item.state.base_valid = false;
                e.gpu.discard();
            }
            try e.scratch.rewind(0);
            const direct_compact = use_compact and e.trace == null and G.kind == .cuda and !gpu_mutates_current;
            if (use_compact) {
                off = 0;
                for (items, 0..) |item, i| {
                    const stride = item.state.layout.layer_stride;
                    const slot_off = if (direct_compact) i * stride else off * stride;
                    try item.state.beginCompact(item.tokens, e.layer_scratch, slot_off, row_bases[i], false, backups[i]);
                    if (direct_compact) {
                        item.state.final_only = true;
                        item.state.direct_end_frame = true;
                    }
                    off += item.tokens.len;
                }
            } else {
                for (items, 0..) |item, i| {
                    try item.state.beginPooled(item.tokens.len, row_bases[i], backups[i]);
                }
            }

            const graph_max_rows: usize = @min(e.plan.rows, 256);
            const use_staged_graph = (comptime has_cuda_graph) and e.trace == null and e.o.kv_int8 and
                items.len >= 1 and items.len <= @import("cuda_attention.zig").max_lanes and count <= graph_max_rows;

            const logits: Tensor = if (comptime has_cuda_graph) blk: {
                if (!use_staged_graph) {
                    var ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace };
                    if (e.tap_count > 0) {
                        ops.taps = .{
                            .layers = e.tap_layers[0..e.tap_count],
                            .dst = .{ .buffer = e.tap_scratch.?, .offset = 0, .rows = count, .width = e.tap_count * e.c.hidden, .kind = .bf16 },
                            .mode = e.tap_mode,
                        };
                    }
                    break :blk try graph.forward(&ops, geometry, &batch, tokens);
                }

                // Lazily prepare qmmf weights + graph runner + fixed device descriptor staging buffer.
                // Pre-size qmmf_part at min(e.plan.rows, 255): qmmf.fused_rows == 256, so partBytes(m)
                // peaks at m == 255 and drops to 0 for m >= 256 (e.g. 512). Sizing only for 128/512
                // caused 129..255-row prefill tail chunks (64703 % 512 == 191) to free/realloc qmmf_part,
                // leaving a stale device pointer in cached CUDA graphs (Xid 31 MMU fault).
                try e.gpu.prepareGraph(&e.model, @min(e.plan.rows, 255));
                const max_s: usize = @min(e.o.streams, @import("cuda_attention.zig").max_lanes);
                const max_r: usize = @max(max_s, graph_max_rows);
                if (e.graph_runner == null) {
                    e.graph_runner = try GraphRunner.init(e.a, e.backend.driver, @intCast(max_s), @intCast(max_r), e.graph_enabled);
                }
                if (e.graph_stage == null) {
                    e.graph_stage = try GraphStage.init(e.a, e.backend.driver, &e.c, max_s, max_r);
                }
                var stage = &e.graph_stage.?;
                var runner = &e.graph_runner.?;

                // Build QSA batch metadata, bucketed verify row padding, and CUDA graph key.
                const qsa_mod = @import("cuda_attention.zig");
                const cg_mod = @import("cuda_graph.zig");
                var pos_arr: [32]i32 = undefined;
                var slot_arr: [32]u32 = undefined;
                var len_arr: [32]u32 = undefined;
                var off_arr: [32]u32 = undefined;
                var max_item_rows: usize = 0;
                var max_end: usize = 0;
                var is_verify = false;
                var row_cursor: usize = 0;
                for (items, 0..) |item, i| {
                    const n = item.tokens.len;
                    if (n > 1) is_verify = true;
                    max_item_rows = @max(max_item_rows, n);
                    max_end = @max(max_end, item.state.base_pos + n);
                    pos_arr[i] = @intCast(item.state.base_pos);
                    slot_arr[i] = @intCast(i);
                    len_arr[i] = @intCast(n);
                    off_arr[i] = @intCast(row_cursor);
                    row_cursor += n;
                }

                const want_replay_capture = use_compact and direct_compact and is_verify and e.total_frames > 0;
                if (want_replay_capture and e.verify_replay == null) {
                    const verify_cap = @min(@max(try std.math.mul(usize, e.o.window, e.o.streams), 16), e.plan.rows);
                    e.verify_replay = try VerifyReplay.init(e.backend.driver, &e.c, verify_cap);
                }

                // Graph capture cap defaults to 128 rows (covers c=1..16 DFlash2 verify at window<=8).
                const graph_capture_cap: usize = blk_cap: {
                    if (envUsize("TF_QWEN4_GRAPH_MAX_ROWS")) |v| break :blk_cap @min(v, graph_max_rows);
                    break :blk_cap @min(@as(usize, 128), graph_max_rows);
                };
                const pad_cap: usize = if (want_replay_capture) @min(graph_capture_cap, e.verify_replay.?.cap_rows) else graph_capture_cap;
                const can_pad = is_verify and items.len >= 2 and items.len < qsa_mod.max_lanes and count <= pad_cap;
                const graph_rows: usize = if (can_pad and count > 16)
                    @min((count + 7) & ~@as(usize, 7), pad_cap)
                else
                    count;
                const pad_rows: usize = graph_rows - count;
                const graph_max_item_rows: usize = if (is_verify) @min(e.o.window, graph_rows) else max_item_rows;

                // Defense-in-depth Xid-31 guard: if any baked device pointer ever changed (e.g. bf16_part/qmmf_part,
                // tap_scratch, verify_replay), invalidate all cached graphs immediately before replay.
                const cur_qmmf_part_ptr: u64 = if (@hasField(G, "bf16_part"))
                    (if (e.gpu.bf16_part) |b| b.ptr else 0)
                else if (@hasField(G, "qmmf_part"))
                    (if (e.gpu.qmmf_part) |b| b.ptr else 0)
                else
                    0;
                const cur_taps_ptr: u64 = if (e.tap_count > 0) e.tap_scratch.?.ptr else 0;
                const cur_replay_ptr: u64 = if (want_replay_capture) e.verify_replay.?.buf.ptr else 0;
                if ((e.graph_qmmf_part_ptr != 0 and cur_qmmf_part_ptr != e.graph_qmmf_part_ptr) or
                    (e.graph_taps_ptr != 0 and cur_taps_ptr != e.graph_taps_ptr) or
                    (e.graph_replay_ptr != 0 and cur_replay_ptr != 0 and cur_replay_ptr != e.graph_replay_ptr))
                {
                    runner.clear(e.a);
                    e.graph_offs.clearRetainingCapacity();
                }
                if (cur_qmmf_part_ptr != 0) e.graph_qmmf_part_ptr = cur_qmmf_part_ptr;
                if (cur_taps_ptr != 0) e.graph_taps_ptr = cur_taps_ptr;
                if (cur_replay_ptr != 0) e.graph_replay_ptr = cur_replay_ptr;

                const qsa_batch: qsa_mod.BatchInfo = .{ .total_rows = graph_rows, .max_rows = graph_max_item_rows, .max_end = max_end };
                const qsa_budget: u32 = @intCast(e.c.index_budget);
                const qsa_ratio: u32 = @intCast(e.c.index_ratio);
                const key = GraphKey.initBatched(
                    if (is_verify) .verify else .base,
                    @intCast(items.len),
                    @intCast(graph_rows),
                    true,
                    e.tap_count > 0,
                    .{
                        .max_item_rows = @intCast(graph_max_item_rows),
                        .max_end = @intCast(max_end),
                        .compact = use_compact,
                        .has_replay = want_replay_capture,
                    },
                    .{
                        .scratch_ptr = e.scratch.buffer.ptr,
                        .logits_ptr = e.scratch.buffer.ptr,
                        .taps_ptr = cur_taps_ptr,
                        .qmmf_part_ptr = cur_qmmf_part_ptr,
                        .replay_ptr = cur_replay_ptr,
                        .qsa_budget = qsa_budget,
                        .qsa_ratio = qsa_ratio,
                    },
                );

                const slot_key = G.Cuda.keyed_graph.slotOf(key);
                if (e.graph_offs.count() >= 512 and !e.graph_offs.contains(slot_key)) {
                    runner.clear(e.a);
                    e.graph_offs.clearRetainingCapacity();
                }
                const offs_gop = try e.graph_offs.getOrPut(e.a, slot_key);
                if (!offs_gop.found_existing) offs_gop.value_ptr.* = .{};
                const offs_ptr = offs_gop.value_ptr;
                const recording = !offs_ptr.recorded;

                // 1) Stage token embeddings on host (zeroing any padded tail rows) and enqueue async HtoD BEFORE cuGraphLaunch.
                const stage_direct = recording == false and envOn("TF_STAGE_DIRECT", true);
                const tm_on = true; // the clock reads also keep this host step measurably faster (260.7 vs 257.5 tok/s); printing: TF_STAGE_TIMING
                var tm: [8]i128 = @splat(0);
                if (tm_on) tm[0] = StageTm.now();
                if (e.stage_pending) {
                    try e.stage_evt.?.synchronize();
                    e.stage_pending = false;
                }
                if (tm_on) tm[1] = StageTm.now();
                const emb_bytes = graph_rows * e.c.hidden * 2;
                const emb_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, stage.host[stage.embed_off .. stage.embed_off + emb_bytes]));
                try e.model.weights.lookupBatch(e.model.embedding, tokens, e.c.hidden, emb_u16[0 .. count * e.c.hidden], p);
                if (pad_rows > 0) @memset(emb_u16[count * e.c.hidden .. graph_rows * e.c.hidden], 0);
                if (tm_on) tm[2] = StageTm.now();
                // zero-copy: the segments are gathered here and one kernel reads them from the mapped host stage
                const SC = if (comptime @hasDecl(G, "StageCopy")) G.StageCopy else struct { src: [8]u64 = @splat(0), dst: [8]u64 = @splat(0), len: [8]u32 = @splat(0), n: i32 = 0, pad: i32 = 0 };
                var sc: SC = .{};
                // the copy kernel is the graph's first node (recorded and replayed alike): no launch of its own
                const stage_zc = stage.host_dev != 0 and (comptime @hasDecl(G, "StageCopy")) and e.gpu.stage_copy_fn != null and
                    envOn("TF_STAGE_ZC", true);
                const scAdd = struct {
                    fn f(s: *SC, src: u64, dst: u64, len: usize) bool {
                        if (s.n >= 8 or len % 16 != 0 or len > std.math.maxInt(u32)) return false;
                        const i: usize = @intCast(s.n);
                        s.src[i] = src;
                        s.dst[i] = dst;
                        s.len[i] = @intCast(len);
                        s.n += 1;
                        return true;
                    }
                }.f;
                var zc_ok = stage_zc;
                if (zc_ok) zc_ok = scAdd(&sc, stage.host_dev + stage.embed_off, stage.dev.ptr + stage.embed_off, emb_bytes);
                if (zc_ok) {} else if (stage_direct) try stage.dev.d.check(stage.dev.d.api.cuMemcpyHtoDAsync_v2(stage.dev.ptr + stage.embed_off, stage.host.ptr + stage.embed_off, emb_bytes, e.backend.stream.handle), "cuMemcpyHtoDAsync") else try stage.dev.uploadAsync(stage.embed_off, stage.host[stage.embed_off .. stage.embed_off + emb_bytes], e.backend.stream.handle);

                // 2) Stage PLE lexical embeddings on host (zeroing any padded tail rows) and enqueue async HtoD BEFORE cuGraphLaunch.
                var helper_ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = null };
                var ple_tensors: [cfg.max_layers]?Tensor = @splat(null);
                for (0..e.c.layers) |li| {
                    if (stage.ple_present[li]) {
                        const pw = e.model.layers[li].ple.?;
                        const p_bytes = graph_rows * e.c.ple_dim * 2;
                        const p_off = stage.ple_offs[li];
                        const p_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, stage.host[p_off .. p_off + p_bytes]));
                        var roff: usize = 0;
                        if (tm_on) tm[6] = StageTm.now();
                        for (items) |item| {
                            try helper_ops.lexicalRowsInto(pw, item.state.history(), item.tokens, p_u16[roff * e.c.ple_dim ..][0 .. item.tokens.len * e.c.ple_dim]);
                            roff += item.tokens.len;
                        }
                        if (tm_on) tm[7] = StageTm.now();
                        if (pad_rows > 0) @memset(p_u16[count * e.c.ple_dim .. graph_rows * e.c.ple_dim], 0);
                        if (zc_ok and scAdd(&sc, stage.host_dev + p_off, stage.dev.ptr + p_off, p_bytes)) {} else if (stage_direct) try stage.dev.d.check(stage.dev.d.api.cuMemcpyHtoDAsync_v2(stage.dev.ptr + p_off, stage.host.ptr + p_off, p_bytes, e.backend.stream.handle), "cuMemcpyHtoDAsync") else try stage.dev.uploadAsync(p_off, stage.host[p_off .. p_off + p_bytes], e.backend.stream.handle);
                        ple_tensors[li] = .{ .buffer = stage.dev, .offset = p_off, .rows = graph_rows, .width = e.c.ple_dim, .kind = .bf16, .allocation_bytes = p_bytes };
                    }
                }

                if (tm_on) tm[3] = StageTm.now();
                // 3) Stage ALL per-layer QSA (always, plus isolated dummy lane if padded) + GDN/PLE (when !recording) descriptors in ONE async HtoD!
                const scratch_base = try e.scratch.buffer.at(0);
                const val_w = e.c.valueWidth();
                const xs_w = val_w / 32;
                const wide = e.c.wide();
                var gdn_lanes_dev: [cfg.max_layers]u64 = @splat(0);
                var qsa_lp6_dev: [cfg.max_layers]u64 = @splat(0);
                var qsa_li_dev: [cfg.max_layers]u64 = @splat(0);
                var ple_lanes_dev: [cfg.max_layers]u64 = @splat(0);
                const qsa_meta_n: usize = items.len + (if (pad_rows > 0) @as(usize, 1) else 0);
                for (0..e.c.layers) |li| {
                    switch (e.c.kinds[li]) {
                        .linear_attention => {
                            const d_off = stage.gdn_offs[li];
                            gdn_lanes_dev[li] = stage.dev.ptr + d_off;
                            if (!recording) {
                                const rec = offs_ptr.gdn[li];
                                const lanes_slice: []@import("cuda_gdn.zig").LaneDesc = @alignCast(std.mem.bytesAsSlice(
                                    @import("cuda_gdn.zig").LaneDesc,
                                    stage.host[d_off .. d_off + items.len * @sizeOf(@import("cuda_gdn.zig").LaneDesc)],
                                ));
                                var roff: usize = 0;
                                for (items, 0..) |item, idx| {
                                    const n = item.tokens.len;
                                    const ll = item.state.layout.layers[li];
                                    const cs = try item.state.current(ll.conv);
                                    const sin = try item.state.current(ll.recurrent);
                                    const sout = try item.state.rowSpan(ll.recurrent);
                                    const cout = try item.state.rowSpan(ll.conv);
                                    const fo = item.state.final_only or item.state.direct_end_frame;
                                    const stride = item.state.layout.state_bytes;
                                    lanes_slice[idx] = .{
                                        .proj = scratch_base + rec.proj_off + roff * rec.proj_width * 2,
                                        .cs = try cs.buffer.at(cs.offset),
                                        .state_in = try sin.buffer.at(sin.offset),
                                        .out = scratch_base + rec.out_off + roff * val_w * 2,
                                        .xs = scratch_base + rec.xs_off + roff * xs_w * 4,
                                        .state_out = try sout.buffer.at(sout.offset),
                                        .conv_out = try cout.buffer.at(cout.offset),
                                        .state_stride_f32 = stride / 4,
                                        .conv_stride_bf16 = stride / 2,
                                        .rows = @intCast(n),
                                        .final_only = if (fo) 1 else 0,
                                    };
                                    roff += n;
                                }
                            }
                        },
                        .indexed_attention => {
                            const lp6_off = stage.qsa_lp6_offs[li];
                            const li_off = stage.qsa_li_offs[li];
                            qsa_lp6_dev[li] = stage.dev.ptr + lp6_off;
                            qsa_li_dev[li] = stage.dev.ptr + li_off;
                            var metas: [33]qsa_mod.LaneMeta = undefined;
                            for (items, 0..) |item, idx| {
                                const ll = item.state.layout.layers[li];
                                const kc = try item.state.kv(ll.key);
                                const vc = try item.state.kv(ll.value);
                                const ikc = try item.state.kv(ll.index);
                                const pooled = try item.state.kv(ll.pooled);
                                const ks = try item.state.kv(ll.key_scale);
                                const vs = try item.state.kv(ll.value_scale);
                                metas[idx] = .{
                                    .kc = try kc.buffer.at(kc.offset),
                                    .vc = try vc.buffer.at(vc.offset),
                                    .ikc = try ikc.buffer.at(ikc.offset),
                                    .pooled = try pooled.buffer.at(pooled.offset),
                                    .ks = try ks.buffer.at(ks.offset),
                                    .vs = try vs.buffer.at(vs.offset),
                                    .pos0 = item.state.base_pos,
                                    .rows = item.tokens.len,
                                    .media = item.state.media,
                                };
                            }
                            if (pad_rows > 0) {
                                metas[items.len] = .{
                                    .kc = stage.dev.ptr + stage.dummy_kc_off,
                                    .vc = stage.dev.ptr + stage.dummy_vc_off,
                                    .ikc = stage.dev.ptr + stage.dummy_ikc_off,
                                    .pooled = stage.dev.ptr + stage.dummy_pooled_off,
                                    .ks = stage.dev.ptr + stage.dummy_ks_off,
                                    .vs = stage.dev.ptr + stage.dummy_vs_off,
                                    .pos0 = 0,
                                    .rows = pad_rows,
                                };
                            }
                            const lp6_slice: []u64 = @alignCast(std.mem.bytesAsSlice(u64, stage.host[lp6_off .. lp6_off + qsa_meta_n * 6 * 8]));
                            const li_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, stage.host[li_off .. li_off + (qsa_mod.li_header + graph_rows) * 4]));
                            _ = try qsa_mod.fillLaneTables(metas[0..qsa_meta_n], lp6_slice, li_slice);
                        },
                    }
                    if (stage.ple_present[li]) {
                        const pl_off = stage.ple_lane_offs[li];
                        ple_lanes_dev[li] = stage.dev.ptr + pl_off;
                        if (!recording) {
                            const rec = offs_ptr.ple[li];
                            const lanes_slice: []@import("cuda_ple.zig").LaneDesc = @alignCast(std.mem.bytesAsSlice(
                                @import("cuda_ple.zig").LaneDesc,
                                stage.host[pl_off .. pl_off + items.len * @sizeOf(@import("cuda_ple.zig").LaneDesc)],
                            ));
                            var roff: usize = 0;
                            for (items, 0..) |item, idx| {
                                const n = item.tokens.len;
                                const ll = item.state.layout.layers[li];
                                const tail = try item.state.current(ll.ple);
                                const kept = try item.state.rowSpan(ll.ple);
                                const fo = item.state.final_only or item.state.direct_end_frame;
                                lanes_slice[idx] = .{
                                    .projections = scratch_base + rec.proj_off + roff * rec.proj_width * 2,
                                    .h = scratch_base + rec.h_off + roff * wide * 2,
                                    .gated = scratch_base + rec.gated_off + roff * wide * 2,
                                    .normed = scratch_base + rec.normed_off + roff * wide * 2,
                                    .pss = scratch_base + rec.pss_off + roff * e.c.streams * 4,
                                    .tail = try tail.buffer.at(tail.offset),
                                    .kept = try kept.buffer.at(kept.offset),
                                    .tail_stride_bf16 = item.state.layout.state_bytes / 2,
                                    .rows = @intCast(n),
                                    .final_only = if (fo) 1 else 0,
                                };
                                roff += n;
                            }
                        }
                    }
                }
                if (zc_ok and scAdd(&sc, stage.host_dev + stage.descs_start, stage.dev.ptr + stage.descs_start, stage.descs_len)) {
                    // copied by the pass's first kernel
                } else if (stage_direct) {
                    try stage.dev.d.check(stage.dev.d.api.cuMemcpyHtoDAsync_v2(stage.dev.ptr + stage.descs_start, stage.host.ptr + stage.descs_start, stage.descs_len, e.backend.stream.handle), "cuMemcpyHtoDAsync");
                    if (e.stage_evt == null) e.stage_evt = try G.Cuda.Event.init(e.backend.driver, false);
                    try e.stage_evt.?.record(e.backend.stream);
                    e.stage_pending = true;
                } else try stage.dev.uploadAsync(stage.descs_start, stage.host[stage.descs_start .. stage.descs_start + stage.descs_len], e.backend.stream.handle);

                if (tm_on) tm[4] = StageTm.now();
                var bc: Ops.BatchedCtx = .{
                    .embed_tensor = .{ .buffer = stage.dev, .offset = stage.embed_off, .rows = graph_rows, .width = e.c.hidden, .kind = .bf16, .allocation_bytes = emb_bytes },
                    .ple_tensors = ple_tensors,
                    .num_lanes = items.len,
                    .max_rows = graph_max_item_rows,
                    .capacity = e.o.capacity,
                    .qsa_batch = qsa_batch,
                    .gdn_lanes_dev = gdn_lanes_dev,
                    .gdn_dev_off = stage.gdn_offs,
                    .qsa_lp6_dev = qsa_lp6_dev,
                    .qsa_li_dev = qsa_li_dev,
                    .ple_lanes_dev = ple_lanes_dev,
                    .ple_dev_off = stage.ple_lane_offs,
                    .stage_dev = &stage.dev,
                    .offs = offs_ptr,
                    .recording = recording,
                };

                const replay_cap: ?Ops.ReplayCapture = if (want_replay_capture) blk_rc: {
                    const vr = &e.verify_replay.?;
                    break :blk_rc .{
                        .buf = vr.buf,
                        .gdn_offs = vr.gdn_offs,
                        .ple_offs = vr.ple_offs,
                        .rows = graph_rows,
                    };
                } else null;

                var padded_tok_buf: [256]u32 = undefined;
                @memcpy(padded_tok_buf[0..count], tokens);
                if (pad_rows > 0) @memset(padded_tok_buf[count..graph_rows], 0);
                const graph_tokens = padded_tok_buf[0..graph_rows];

                // Idempotent batch wrapper so pass.run() is pure GPU launches + deterministic scratch (safe on retry & replay).
                const GraphBatch = struct {
                    inner: *RoundBatch,
                    real_rows: usize,
                    graph_rows: usize,
                    pub fn segments(gb: *const @This()) []const Segment {
                        return gb.inner.segments();
                    }
                    pub fn layers(gb: *const @This()) usize {
                        return gb.inner.layers();
                    }
                    pub fn admit(gb: *const @This(), rows: usize) !void {
                        if (rows != gb.graph_rows) return error.Qwen4BatchRows;
                        return gb.inner.admit(gb.real_rows);
                    }
                    pub fn poison(_: *@This()) void {}
                    pub fn captured(_: *@This(), _: usize) !void {}
                    pub fn advanced(_: *@This(), _: []const u32) !void {}
                };
                const GraphPass = struct {
                    e: *Self,
                    geometry: @TypeOf(geometry),
                    batch: *RoundBatch,
                    real_rows: usize,
                    graph_tokens: []const u32,
                    p: *cfg.Problem,
                    bc: *Ops.BatchedCtx,
                    offs: *Ops.LayerOffs,
                    replay_capture: ?Ops.ReplayCapture,
                    stage_sc: ?SC = null,
                    pub fn run(self: @This()) !void {
                        self.e.gpu.discard();
                        errdefer self.e.gpu.discard();
                        try self.e.scratch.rewind(0);
                        if (comptime @hasDecl(G, "StageCopy")) if (self.stage_sc) |s| {
                            if (!try self.e.gpu.stageCopy(s)) return error.Qwen4StageCopy;
                        };
                        var gb: GraphBatch = .{ .inner = self.batch, .real_rows = self.real_rows, .graph_rows = self.graph_tokens.len };
                        var ops: Ops = .{
                            .gpu = &self.e.gpu,
                            .model = &self.e.model,
                            .scratch = &self.e.scratch,
                            .host = self.e.a,
                            .problem = self.p,
                            .batched = self.bc,
                            .replay = self.replay_capture,
                            .trace = null,
                        };
                        if (self.e.tap_count > 0) {
                            ops.taps = .{
                                .layers = self.e.tap_layers[0..self.e.tap_count],
                                .dst = .{ .buffer = self.e.tap_scratch.?, .offset = 0, .rows = self.graph_tokens.len, .width = self.e.tap_count * self.e.c.hidden, .kind = .bf16 },
                                .mode = self.e.tap_mode,
                            };
                        }
                        const out_logits = try graph.forward(&ops, self.geometry, &gb, self.graph_tokens);
                        try self.e.gpu.submit();
                        self.offs.logits = out_logits;
                        self.offs.recorded = true;
                    }
                };
                _ = .{ &pos_arr, &slot_arr, &len_arr, &off_arr, cg_mod };
                const pass = GraphPass{
                    .e = e,
                    .geometry = geometry,
                    .batch = &batch,
                    .real_rows = count,
                    .graph_tokens = graph_tokens,
                    .p = p,
                    .bc = &bc,
                    .offs = offs_ptr,
                    .replay_capture = replay_cap,
                    .stage_sc = if (zc_ok and sc.n > 0) sc else null,
                };
                if (graph_rows <= graph_capture_cap) {
                    const replays_before = runner.cache.replays;
                    try runner.runPrestaged(e.a, e.backend.stream, key, pass);
                    if (runner.enabled and !runner.cache.off and runner.cache.replays == replays_before) {
                        e.graph_capture_events += 1;
                    }
                } else {
                    try pass.run();
                }
                if (tm_on) {
                    tm[5] = StageTm.now();
                    StageTm.add(tm);
                }
                if (zc_ok and sc.n > 0) {
                    // the host stage is read by the pass: not rewritten before this point of the stream
                    if (e.stage_evt == null) e.stage_evt = try G.Cuda.Event.init(e.backend.driver, false);
                    try e.stage_evt.?.record(e.backend.stream);
                    e.stage_pending = true;
                }
                // Commit CPU-side state bookkeeping once after eager/capture/replay completes.
                for (0..e.c.layers) |li| try batch.captured(li);
                try batch.advanced(tokens);
                if (want_replay_capture) {
                    e.verify_replay_epoch += 1;
                    var roff: usize = 0;
                    for (items) |item| {
                        const slot = try e.own(item.state);
                        slot.verify_replay_off = roff;
                        slot.verify_replay_epoch = e.verify_replay_epoch;
                        roff += item.tokens.len;
                    }
                }
                break :blk try offs_ptr.logits.subRows(0, count);
            } else blk: {
                var ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace };
                if (e.tap_count > 0) {
                    ops.taps = .{
                        .layers = e.tap_layers[0..e.tap_count],
                        .dst = .{ .buffer = e.tap_scratch.?, .offset = 0, .rows = count, .width = e.tap_count * e.c.hidden, .kind = .bf16 },
                        .mode = e.tap_mode,
                    };
                }
                break :blk try graph.forward(&ops, geometry, &batch, tokens);
            };
            const need_slot_last = comptime (@TypeOf(after) == NoDraw);
            off = 0;
            for (items) |item| {
                const slot = try e.own(item.state);
                if (need_slot_last) {
                    const row = off + item.tokens.len - 1;
                    try e.backend.copy(slot.last, 0, logits.buffer, logits.offset + row * e.c.vocab * 2, e.plan.last_logits);
                }
                if (e.tap_count > 0) {
                    const tap_row_bytes = e.tap_count * e.c.hidden * 2;
                    try e.backend.copy(slot.taps.?, 0, e.tap_scratch.?, off * tap_row_bytes, item.tokens.len * tap_row_bytes);
                    slot.tap_start = item.state.base_pos;
                    slot.tap_rows = item.tokens.len;
                }
                off += item.tokens.len;
            }
            try after.encode(&e.gpu, logits, items);
            try e.gpu.submit();
            for (items) |item| (try e.own(item.state)).has_logits = true;
        }
        pub fn keep(e: *Self, slot: *Slot, count: usize) !void {
            const slots = [_]*Slot{slot};
            const counts = [_]usize{count};
            try e.keepBatch(&slots, &counts);
        }
        /// Lightweight GDN+PLE-only partial-accept state replay from the compact verify replay buffer.
        /// Replays ONLY the 30 GDN recurrent/conv layers (`deltaBatched`) + PLE tail shift copies onto
        /// each stream's disjoint `compact_end_frame`, eliminating the 26 ms 40-layer `forwardReplayBatch`!
        fn replayStateBatch(e: *Self, slots: []const *Slot, counts: []const usize) !void {
            if (comptime !has_cuda_graph) return error.Qwen4StatePhase;
            const vr = &(e.verify_replay orelse return error.Qwen4StatePhase);
            const max_s: usize = @min(e.o.streams, @import("cuda_attention.zig").max_lanes);
            const pool = e.frame_pool orelse return error.Qwen4StatePhase;
            const pool_base = try pool.at(0);
            const nt = if (e.c.ple_count > 0) (e.c.ple_conv - 1) * e.c.ngram else 0;
            const ple_row_bytes = e.c.wide() * 2;

            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                e.fail();
                for (slots) |slot| slot.state.poison();
                e.gpu.discard();
            }

            if (e.replay_stage == null) {
                e.replay_stage = try ReplayStage.init(e.backend.driver, &e.c, max_s);
            }
            var rstage = &e.replay_stage.?;
            const use_side = e.replay_overlap_enabled;
            const saved_stream = e.backend.stream;
            if (use_side) {
                try e.ensureReplayStream();
                // Previous replay_done already finished before this round's verify readback; sync guards rstage.host reuse.
                try e.replay_done.?.synchronize();
                try e.replay_ready.?.record(saved_stream);
                try e.replay_stream.?.wait(e.replay_ready.?);
                e.backend.stream = e.replay_stream.?;
            }
            defer e.backend.stream = saved_stream;

            var done: usize = 0;
            while (done < slots.len) {
                if (done > 0 and use_side) try e.replay_stream.?.synchronize();
                const take = @min(slots.len - done, rstage.max_streams);
                const sub_slots = slots[done..][0..take];
                const sub_counts = counts[done..][0..take];

                var max_rows: usize = 1;
                for (sub_counts) |c_n| {
                    max_rows = @max(max_rows, c_n);
                }

                if (vr.has_gdn) {
                    // Bucket replay lanes into {1, 4, 8, 16} with rows=0 dummy lanes (all 4 GDN kernels early-exit on rows<=0)
                    // so partial-accept replay hits <=4 cached graphs total with ZERO eager fallback rounds!
                    const bucket_lanes: usize = if (e.replay_graphs.off) take else blk_bl: {
                        const b: usize = if (take <= 1) 1 else if (take <= 4) 4 else if (take <= 8) 8 else 16;
                        break :blk_bl @min(b, rstage.max_streams);
                    };
                    for (0..e.c.layers) |li| {
                        if (e.c.kinds[li] != .linear_attention) continue;
                        const d_off = rstage.gdn_offs[li];
                        const lanes_slice: []@import("cuda_gdn.zig").LaneDesc = @alignCast(std.mem.bytesAsSlice(
                            @import("cuda_gdn.zig").LaneDesc,
                            rstage.host[d_off .. d_off + bucket_lanes * @sizeOf(@import("cuda_gdn.zig").LaneDesc)],
                        ));
                        for (sub_slots, sub_counts, 0..) |slot, c_n, idx| {
                            const s = &slot.state;
                            const sb = s.realStateBytes();
                            const base_slot = s.backup_slot orelse s.live_slot;
                            const dst_slot = s.compact_end_frame;
                            if (dst_slot == base_slot or dst_slot >= e.total_frames or base_slot >= e.total_frames) return error.Qwen4StateRange;
                            const ll = s.layout.layers[li];
                            lanes_slice[idx] = .{
                                .proj = vr.buf.ptr + vr.gdn_offs[li] + slot.verify_replay_off * vr.gdn_proj_width * 2,
                                .cs = pool_base + base_slot * sb + ll.conv.offset,
                                .state_in = pool_base + base_slot * sb + ll.recurrent.offset,
                                .out = 0,
                                .xs = 0,
                                .state_out = pool_base + dst_slot * sb + ll.recurrent.offset,
                                .conv_out = pool_base + dst_slot * sb + ll.conv.offset,
                                .state_stride_f32 = sb / 4,
                                .conv_stride_bf16 = sb / 2,
                                .rows = @intCast(c_n),
                                .final_only = 1,
                            };
                        }
                        for (take..bucket_lanes) |idx| {
                            lanes_slice[idx] = .{
                                .proj = 0,
                                .cs = 0,
                                .state_in = 0,
                                .out = 0,
                                .xs = 0,
                                .state_out = 0,
                                .conv_out = 0,
                                .state_stride_f32 = 0,
                                .conv_stride_bf16 = 0,
                                .rows = 0,
                                .final_only = 1,
                            };
                        }
                    }
                    try rstage.dev.uploadAsync(0, rstage.host[0..rstage.total_len], e.backend.stream.handle);

                    // W4-3 lanes_front/fused_hk_lanes_multi index lanes_ws by batch_max_rows stride and
                    // norm_lanes launches (NV * batch_max_rows + 3) / 4 CTAs: graph_max_r MUST be >= max_rows.
                    // Bucket upward to {1, 4, 8} so ReplayGraphKey stays <= 12 entries (0 evictions).
                    const graph_max_r: usize = if (max_rows <= 1) 1 else if (max_rows <= 4) 4 else if (max_rows <= 8) 8 else max_rows;
                    const ReplayPass = struct {
                        e: *Self,
                        rstage: *ReplayStage,
                        lanes: usize,
                        graph_max_r: usize,
                        pub fn run(rp: @This()) !void {
                            rp.e.gpu.discard();
                            errdefer rp.e.gpu.discard();
                            for (0..rp.e.c.layers) |li| {
                                if (rp.e.c.kinds[li] != .linear_attention) continue;
                                const w = switch (rp.e.model.layers[li].mixer) {
                                    .linear => |lw| lw,
                                    else => return error.Qwen4LayerKind,
                                };
                                try rp.e.gpu.deltaBatched(w, rp.rstage.dev.ptr + rp.rstage.gdn_offs[li], rp.lanes, rp.graph_max_r);
                            }
                            try rp.e.gpu.submit();
                        }
                    };
                    const rkey: ReplayGraphKey = .{
                        .lanes = @intCast(bucket_lanes),
                        .max_rows = @intCast(graph_max_r),
                        .moving = rstage.dev.ptr,
                    };
                    const replays_before = e.replay_graphs.replays;
                    try e.replay_graphs.runImmediate(e.a, e.backend.stream, rkey, ReplayPass{
                        .e = e,
                        .rstage = rstage,
                        .lanes = bucket_lanes,
                        .graph_max_r = graph_max_r,
                    });
                    if (!e.replay_graphs.off and e.replay_graphs.replays == replays_before) {
                        e.graph_capture_events += 1;
                    }
                }

                if (vr.has_ple and nt > 0) {
                    for (0..e.c.layers) |li| {
                        if (!e.c.ple[li]) continue;
                        for (sub_slots, sub_counts) |slot, c_n| {
                            const s = &slot.state;
                            const sb = s.realStateBytes();
                            const base_slot = s.backup_slot orelse s.live_slot;
                            const dst_slot = s.compact_end_frame;
                            if (dst_slot == base_slot or dst_slot >= e.total_frames or base_slot >= e.total_frames) return error.Qwen4StateRange;
                            const ll = s.layout.layers[li];
                            const dst_tail_off = dst_slot * sb + ll.ple.offset;
                            const src_tail_off = base_slot * sb + ll.ple.offset;
                            const keep_old: usize = if (c_n < nt) nt - c_n else 0;
                            const take_new: usize = @min(c_n, nt);
                            const new_src_row: usize = slot.verify_replay_off + (c_n - take_new);
                            if (keep_old > 0) {
                                try e.backend.copy(pool, dst_tail_off, pool, src_tail_off + c_n * ple_row_bytes, keep_old * ple_row_bytes);
                            }
                            if (take_new > 0) {
                                try e.backend.copy(pool, dst_tail_off + keep_old * ple_row_bytes, vr.buf, vr.ple_offs[li] + new_src_row * ple_row_bytes, take_new * ple_row_bytes);
                            }
                        }
                    }
                }
                done += take;
            }

            try e.gpu.submit();
            if (use_side) {
                try e.replay_done.?.record(e.replay_stream.?);
                e.replay_pending = true;
            }
            for (slots, counts) |slot, c_n| {
                slot.state.commitPooledSwap(c_n, slot.state.compact_end_frame) catch |err| {
                    e.fail();
                    return err;
                };
                slot.verify_replay_epoch = 0;
            }
        }
        pub fn keepBatch(e: *Self, slots: []const *Slot, counts: []const usize) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            if (slots.len != counts.len or slots.len > 128) return error.Qwen4StatePhase;
            try e.awaitReplay();
            for (slots, counts) |slot, count| {
                _ = try e.own(&slot.state);
                if (slot.state.phase != .verified or count > slot.state.rows) return error.Qwen4StatePhase;
            }
            var fast_slots: [128]*Slot = undefined;
            var fast_counts: [128]usize = undefined;
            var fast_n: usize = 0;
            var replay_items: [128]Segment = undefined;
            var replay_tokens: [512]u32 = undefined;
            var replay_n: usize = 0;
            var replay_tok_off: usize = 0;
            var copy_slots: [128]*Slot = undefined;
            var copy_counts: [128]usize = undefined;
            var copy_targets: [128]usize = undefined;
            var copy_n: usize = 0;
            for (slots, counts) |slot, count| {
                const s = &slot.state;
                const all = count == s.rows;
                if (s.compact_verified) {
                    if (count == 0) {
                        const new_live = s.backup_slot orelse s.live_slot;
                        s.commitPooledSwap(0, new_live) catch |err| {
                            e.fail();
                            return err;
                        };
                        slot.verify_replay_epoch = 0;
                    } else if (all) {
                        s.commitPooledSwap(count, s.compact_end_frame) catch |err| {
                            e.fail();
                            return err;
                        };
                        slot.verify_replay_epoch = 0;
                    } else {
                        const can_fast_replay = (comptime has_cuda_graph) and e.verify_replay != null and e.graph_stage != null and
                            e.total_frames > 0 and e.verify_replay_epoch != 0 and slot.verify_replay_epoch == e.verify_replay_epoch;
                        if (can_fast_replay) {
                            fast_slots[fast_n] = slot;
                            fast_counts[fast_n] = count;
                            fast_n += 1;
                        } else {
                            const base_live = s.backup_slot orelse s.live_slot;
                            @memcpy(replay_tokens[replay_tok_off..][0..count], s.pending_tokens[0..count]);
                            s.commitPooledSwap(0, base_live) catch |err| {
                                e.fail();
                                return err;
                            };
                            replay_items[replay_n] = .{ .state = s, .tokens = replay_tokens[replay_tok_off..][0..count] };
                            replay_n += 1;
                            replay_tok_off += count;
                        }
                    }
                } else {
                    if (count == 0) {
                        const new_live = s.backup_slot orelse s.live_slot;
                        s.commitPooledSwap(0, new_live) catch |err| {
                            e.fail();
                            return err;
                        };
                    } else {
                        const target = s.row_base + count - 1;
                        if (e.dedicated_banks) {
                            const si = (@intFromPtr(slot) - @intFromPtr(e.slots.ptr)) / @sizeOf(Slot);
                            const bank_base = si * (e.o.window + 1);
                            const bank_end = bank_base + e.o.window;
                            if (target == bank_base or target == bank_end or target == s.live_slot) {
                                s.commitPooledSwap(count, target) catch |err| {
                                    e.fail();
                                    return err;
                                };
                            } else if ((comptime has_cuda_graph) and e.replay_overlap_enabled and s.pool != null and s.realStateBytes() > 0) {
                                copy_slots[copy_n] = slot;
                                copy_counts[copy_n] = count;
                                copy_targets[copy_n] = target;
                                copy_n += 1;
                            } else {
                                s.keep(count) catch |err| {
                                    e.fail();
                                    return err;
                                };
                            }
                        } else {
                            const leaves_run = (target >= e.o.window) or (e.total_frames > target + e.o.window);
                            const can_swap = (e.total_frames == 0) or (s.rows == 1) or (e.o.window == 1) or
                                (target < e.total_frames and leaves_run and (slots.len == 1 or e.o.streams == 1));
                            if (can_swap) {
                                s.commitPooledSwap(count, target) catch |err| {
                                    e.fail();
                                    return err;
                                };
                            } else {
                                s.keep(count) catch |err| {
                                    e.fail();
                                    return err;
                                };
                            }
                        }
                    }
                }
                if (!all) slot.has_logits = false;
            }
            if (comptime has_cuda_graph) {
                if (copy_n > 0) {
                    try e.ensureReplayStream();
                    const saved_stream = e.backend.stream;
                    try e.replay_ready.?.record(saved_stream);
                    try e.replay_stream.?.wait(e.replay_ready.?);
                    e.backend.stream = e.replay_stream.?;
                    defer e.backend.stream = saved_stream;
                    for (copy_slots[0..copy_n], copy_counts[0..copy_n], copy_targets[0..copy_n]) |slot, c_n, target| {
                        const s = &slot.state;
                        const sb = s.realStateBytes();
                        try e.backend.copy(s.pool.?, s.live_slot * sb, s.pool.?, target * sb, sb);
                        s.commitPooledSwap(c_n, s.live_slot) catch |err| {
                            e.fail();
                            return err;
                        };
                    }
                    try e.replay_done.?.record(e.replay_stream.?);
                    e.replay_pending = true;
                }
            }
            if (fast_n > 0) {
                try e.replayStateBatch(fast_slots[0..fast_n], fast_counts[0..fast_n]);
            }
            if (replay_n > 0) {
                var problem: cfg.Problem = .{};
                try e.forwardReplayBatch(replay_items[0..replay_n], &problem);
            }
        }
        /// Releasing a stream retains its stable allocation for another request; teardown alone frees device storage.
        pub fn release(e: *Self, slot: *Slot) !void {
            try e.awaitReplay();
            _ = try e.own(&slot.state);
            if (slot.state.rows != 0) try e.keep(slot, 0);
            slot.leased = false;
            slot.has_logits = false;
        }
        pub const NoDraw = struct {
            pub fn encode(_: @This(), _: *G, _: Tensor, _: []const Segment) !void {}
        };
    };
}

test "autoUncompactExtraBytes: expands on roomy 64 GB presets and preserves tight 64 GB & <24 GiB 3.20 bpw presets" {
    const t = std.testing;
    const gib: u64 = @as(u64, 1) << 30;
    const frame_bytes: usize = 64_540_000; // ~61.55 MiB per GDN+PLE frame

    // 5.00 bpw 16x64K on 64 GB 170HX: 25.5 GiB weights, 38.5 GiB base device, 53.8 GiB budget -> expands +112 frames (~6.73 GiB).
    const c16_64k = autoUncompactExtraBytes(16, 8, 16, 32 * frame_bytes, 25 * gib + gib / 2, 38 * gib + gib / 2, 54 * gib);
    try t.expect(c16_64k != null);
    try t.expectEqual(@as(usize, 128), c16_64k.?.work_frames);
    try t.expectEqual(@as(usize, 112 * frame_bytes), c16_64k.?.extra_bytes);

    // 5.00 bpw 8x256K (50.9 GiB) on 64 GB 170HX: tight remaining budget (~4.5 GiB < 3.37 + 2.0 GiB) -> stays compact!
    try t.expect(autoUncompactExtraBytes(8, 8, 8, 16 * frame_bytes, 25 * gib + gib / 2, 48 * gib, 52 * gib + gib / 2) == null);

    // 5.00 bpw 16x128K on 64 GB 170HX: tight remaining budget (~5 GiB < 6.73 + 2.0 GiB) -> stays compact!
    try t.expect(autoUncompactExtraBytes(16, 8, 16, 32 * frame_bytes, 25 * gib + gib / 2, 49 * gib, 54 * gib) == null);

    // 3.20 bpw 8x64K on RTX 3090 (24 GB) AND on 64 GB 170HX: stays compact to preserve <24 GiB portability!
    try t.expect(autoUncompactExtraBytes(8, 8, 8, 16 * frame_bytes, 17 * gib, 20 * gib, 22 * gib) == null);
    try t.expect(autoUncompactExtraBytes(8, 8, 8, 16 * frame_bytes, 17 * gib, 20 * gib, 55 * gib) == null);

    // 3.20 bpw 16x16K on RTX 3090 (24 GB) AND on 64 GB 170HX: stays compact to preserve <24 GiB portability!
    try t.expect(autoUncompactExtraBytes(16, 8, 16, 32 * frame_bytes, 17 * gib, 20 * gib, 22 * gib) == null);
    try t.expect(autoUncompactExtraBytes(16, 8, 16, 32 * frame_bytes, 17 * gib, 20 * gib, 55 * gib) == null);
}

/// TF_STAGE_TIMING: the decode step's host staging phases, averaged over 256 steps (stderr).
const StageTm = struct {
    var sum: [5]i128 = @splat(0);
    var n: u32 = 0;
    var lex: i128 = 0;
    var pre: i128 = 0;
    fn now() i128 {
        var t: @import("sys").c.timespec = undefined;
        _ = @import("sys").c.clock_gettime(@import("sys").c.CLOCK.MONOTONIC, &t);
        return @as(i128, t.sec) * std.time.ns_per_s + t.nsec;
    }
    fn add(t: [8]i128) void {
        for (0..5) |i| sum[i] += t[i + 1] - t[i];
        lex += t[7] - t[6];
        pre += t[6] - t[2];
        n += 1;
        if (n == 256) {
            if (envOn("TF_STAGE_TIMING", false)) std.debug.print("[stage] sync {d:.2} embed {d:.2} ple {d:.2} descs {d:.2} launch {d:.2} us\n", .{
                @as(f64, @floatFromInt(sum[0])) / 256e3, @as(f64, @floatFromInt(sum[1])) / 256e3, @as(f64, @floatFromInt(sum[2])) / 256e3,
                @as(f64, @floatFromInt(sum[3])) / 256e3, @as(f64, @floatFromInt(sum[4])) / 256e3,
            });
            if (envOn("TF_STAGE_TIMING", false)) std.debug.print("[stage] ple: before lexical {d:.2} lexical {d:.2} us\n", .{ @as(f64, @floatFromInt(pre)) / 256e3, @as(f64, @floatFromInt(lex)) / 256e3 });
            sum = @splat(0);
            n = 0;
            lex = 0;
            pre = 0;
        }
    }
};
/// A switch read from the environment once (decode steps are microseconds; getenv locks and scans).
pub fn envOn(comptime name: [:0]const u8, comptime default: bool) bool {
    const S = struct {
        var v: i8 = -1;
    };
    if (S.v < 0) S.v = if (std.c.getenv(name)) |e| (if (std.mem.eql(u8, std.mem.span(e), "0")) 0 else 1) else (if (default) 1 else 0);
    return S.v == 1;
}
fn envUsize(comptime name: [:0]const u8) ?usize {
    const S = struct {
        var read = false;
        var v: ?usize = null;
    };
    if (!S.read) {
        S.v = if (std.c.getenv(name)) |e| (std.fmt.parseInt(usize, std.mem.span(e), 10) catch null) else null;
        S.read = true;
    }
    return S.v;
}