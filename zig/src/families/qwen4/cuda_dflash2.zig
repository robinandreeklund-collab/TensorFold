//! CUDA FITQ 1.0 DFlash2 speculative drafter for Qwen4-35B-A3B (`drafter.fitq`).
//! Batched multi-stream absorb + hold (`c = 1..16`, `rows <= 128`), pooled stream KV rings
//! (zero per-request device alloc/free stalls), keyed CUDA Graph capture/replay,
//! split-vocab vectorized top-16, and live EMA hold-cost calibration.
const std = @import("std");
const core = @import("core");
const fitq_file = core.fitq;
const dfc = @import("dflash2_config.zig");
const cfg = @import("config.zig");

const max_batch_streams: usize = dfc.max_batch_streams; // 16
const max_absorb_rows: usize = dfc.max_absorb_rows; // 128
const max_draft_rows: usize = dfc.max_draft_rows; // 128
const max_draft_slots: usize = dfc.max_draft_slots; // 112
const chunk_size: usize = dfc.attend_chunk_size; // 128
const part_stride: usize = 132;
const max_chunks: usize = dfc.max_attend_chunks; // 17
const max_part_stream_chunks: usize = max_batch_streams * max_chunks; // 272 stream-chunks
const max_topk_parts: usize = dfc.max_topk_parts; // 256
const lmh_warm_blocks_cap: u32 = 128;
const lmh_cand_cap: u32 = 8192;
const seq_probs_stride: usize = 512; // >= max_draft_slots * 4 (448), aligned to 256 B in both Scratch & HostStage

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

/// Bucket active HOLD stream count upward to `{1, 2, 4, 8, 12, 16}` so steady-state HOLD is 100% graphed with 0 evictions.
pub const ChancesMode = enum { off, single, all };

fn parseChancesMode(raw: ?[]const u8) ChancesMode {
    const sv = raw orelse return .single;
    if (std.mem.eql(u8, sv, "0")) return .off;
    if (std.mem.eql(u8, sv, "all")) return .all;
    if (std.mem.eql(u8, sv, "1")) return .single;
    return .single;
}

fn chancesEnabledFor(mode: ChancesMode, active_streams: usize) bool {
    return switch (mode) {
        .off => false,
        .single => active_streams <= 1,
        .all => true,
    };
}

fn holdStreamBucket(streams: u32) u32 {
    if (streams <= 1) return 1;
    if (streams <= 2) return 2;
    if (streams <= 4) return 4;
    if (streams <= 8) return 8;
    if (streams <= 12) return 12;
    return max_batch_streams;
}

/// Coarse absorb-row bucket paired with `hold_bucket` for merged `ABSORB + HOLD` graphs.
/// Collapses the `absorb_rows x hold_streams` cross-product from 48 to 8 keys per context tier
/// so steady-state decode incurs zero mid-run CUDA Graph captures.
pub fn roundAbsorbBucket(n_rows: usize, hold_bucket: u32) usize {
    if (hold_bucket <= 1 and n_rows <= 8) return 8;
    if (hold_bucket <= 4 and n_rows <= 32) return 32;
    if (n_rows <= 64) return 64;
    return max_absorb_rows;
}

pub const AttendPlan = struct {
    chunk_len: u32,
    launch_chunks: u32,
};

/// Dynamic Split-KV plan for the 8x-less-KV WMMA `q4_df2_attend_batched` kernel (`grid.y = 1`).
/// Scales across GPU SM counts (`74..188+` SMs) with 3 coarse context tiers (`256 / 1024 / 2176`)
/// so graph cache keys stay compact (`<= 18` HoldGraphKeys) and `bucket_streams * launch_chunks <= 272`.
pub fn attendPlanFor(bucket_streams: u32, max_keys: u32, sm_count: u32) AttendPlan {
    const tier_keys: u32 = if (max_keys <= 256) 256 else if (max_keys <= 1024) 1024 else 2176;
    const bs = @max(bucket_streams, 1);
    const max_part_chunks: u32 = @intCast(max_part_stream_chunks / bs);
    const sms = @max(sm_count, 16);
    const target_ctas = sms * 2;
    const base_ctas = @as(u32, dfc.kv_heads) * bs;
    const want_chunks = @min(max_part_chunks, @max(@as(u32, 1), (target_ctas + base_ctas - 1) / base_ctas));
    const candidates = [_]u32{ 512, 256, 128, 64, 32 };
    var chosen_cl: u32 = 512;
    for (candidates) |cl| {
        const ch = (tier_keys + cl - 1) / cl;
        if (ch <= max_part_chunks) {
            chosen_cl = cl;
            if (ch >= want_chunks) break;
        }
    }
    const launch_chunks = @max(@as(u32, 1), @min(max_part_chunks, (tier_keys + chosen_cl - 1) / chosen_cl));
    return .{ .chunk_len = chosen_cl, .launch_chunks = launch_chunks };
}

const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32 };
const CtxArgs = extern struct { rows: u32, pos0: u32, ring: u32, eps: f32, theta: f32 };
const CtxBatchArgs = extern struct { rows: u32, layer: u32, ring: u32, eps: f32, theta: f32 };
const BlockQkvBatchArgs = extern struct { streams: u32, block: u32, eps: f32, theta: f32 };
const AttendBatchArgs = extern struct {
    streams: u32,
    block: u32,
    layer: u32,
    window: u32,
    ring: u32,
    chunk_len: u32,
    launch_chunks: u32,
    causal: u32,
    scale: f32,
};
const TopkSplitArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32, splits: u32 };
const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, softcap: f32 };
const FusedHeadArgs = extern struct {
    rows: u32,
    vocab: u32,
    kt: u32,
    ldx: u32,
    cand_cap: u32,
    g: f32,
    c: f32,
};

comptime {
    std.debug.assert(@sizeOf(FusedHeadArgs) == 28);
    std.debug.assert(seq_probs_stride >= max_draft_slots * @sizeOf(u32));
    std.debug.assert(seq_probs_stride % 256 == 0);
}

const HoldGraphKey = struct {
    streams: u32,
    launch_chunks: u32,
    chunk_len: u32,
    moving: u64 = 0,
};

const AbsorbGraphKey = struct {
    rows: u32,
    moving: u64 = 0,
};

const RoundGraphKey = struct {
    absorb_rows: u32,
    hold_streams: u32,
    launch_chunks: u32,
    chunk_len: u32,
    moving: u64 = 0,
};

const draft_prior = [_]f64{ 0.88, 0.78, 0.68, 0.58, 0.48, 0.38, 0.30 };

pub fn Drafter(comptime C: type, comptime E: type, comptime L: type) type {
    const fq = C.fitq;
    const fdense = fq.dense;
    const DeviceBuffer = C.DeviceBuffer;
    const HostBuffer = C.HostBuffer;
    const dr = L.drafter;
    const Stream = L.Stream;
    const HoldCost = @typeInfo(@FieldType(dr.Facts, "hold_costs")).pointer.child;
    const HoldGraphs = C.keyed_graph.Cache(HoldGraphKey, 64);
    const AbsorbGraphs = C.keyed_graph.Cache(AbsorbGraphKey, 32);
    const RoundGraphs = C.keyed_graph.Cache(RoundGraphKey, 192);

    return struct {
        const Self = @This();

        const Kernels = struct {
            mod: C.Module,
            build_resid: C.Function,
            gather_taps: C.Function,
            norm16: C.Function,
            norm: C.Function,
            final_norm_draft: C.Function,
            conv: C.Function,
            ctx_kv: C.Function,
            ctx_kv_batched: C.Function,
            block_qkv_batched: C.Function,
            attend_batched: C.Function,
            attend_merge_batched: C.Function,
            silu_mul_gu: C.Function,
            topk16_part: C.Function,
            topk16_merge: C.Function,
            walk_batched: C.Function,
            lmhead_warm_m8: C.Function,
            lmhead_warm_m16: C.Function,
            lmhead_warm_m32: C.Function,
            lmhead_warm_m112: C.Function,
            lmhead_seed_thr: C.Function,
            lmhead_regdirect_m8: C.Function,
            lmhead_regdirect_m16: C.Function,
            lmhead_regdirect_m32: C.Function,
            lmhead_regdirect_m112: C.Function,
            lmhead_reduce: C.Function,

            fn load(d: *const C.Driver, img: []const u8) !Kernels {
                if (img.len == 0) return error.BuiltWithoutKernels;
                var mod = try C.Module.load(d, img);
                errdefer mod.unload();
                return .{
                    .mod = mod,
                    .build_resid = try mod.function("q4_df2_build_resid"),
                    .gather_taps = try mod.function("q4_df2_gather_taps"),
                    .norm16 = try mod.function("q4_df2_norm16"),
                    .norm = try mod.function("q4_df2_norm"),
                    .final_norm_draft = try mod.function("q4_df2_final_norm_draft"),
                    .conv = try mod.function("q4_df2_conv"),
                    .ctx_kv = try mod.function("q4_df2_ctx_kv"),
                    .ctx_kv_batched = try mod.function("q4_df2_ctx_kv_batched"),
                    .block_qkv_batched = try mod.function("q4_df2_block_qkv_batched"),
                    .attend_batched = try mod.function("q4_df2_attend_batched"),
                    .attend_merge_batched = try mod.function("q4_df2_attend_merge_batched"),
                    .silu_mul_gu = try mod.function("q4_df2_silu_mul_gu"),
                    .topk16_part = try mod.function("q4_df2_topk16_part"),
                    .topk16_merge = try mod.function("q4_df2_topk16_merge"),
                    .walk_batched = try mod.function("q4_df2_walk_batched"),
                    .lmhead_warm_m8 = try mod.function("q4_df2_lmhead_warm_m8"),
                    .lmhead_warm_m16 = try mod.function("q4_df2_lmhead_warm_m16"),
                    .lmhead_warm_m32 = try mod.function("q4_df2_lmhead_warm_m32"),
                    .lmhead_warm_m112 = try mod.function("q4_df2_lmhead_warm_m112"),
                    .lmhead_seed_thr = try mod.function("q4_df2_lmhead_seed_thr"),
                    .lmhead_regdirect_m8 = try mod.function("q4_df2_lmhead_regdirect_m8"),
                    .lmhead_regdirect_m16 = try mod.function("q4_df2_lmhead_regdirect_m16"),
                    .lmhead_regdirect_m32 = try mod.function("q4_df2_lmhead_regdirect_m32"),
                    .lmhead_regdirect_m112 = try mod.function("q4_df2_lmhead_regdirect_m112"),
                    .lmhead_reduce = try mod.function("q4_df2_lmhead_reduce"),
                };
            }

            fn unload(k: *Kernels) void {
                k.mod.unload();
                k.* = undefined;
            }
        };

        const LayerTbl = struct {
            in_norm: u64,
            post_norm: u64,
            q_norm: u64,
            k_norm: u64,
            attn_conv_base: u64,
            mlp_conv_base: u64,
            ctx_kv_tbl: usize,
            qkv_tbl: usize,
            o_tbl: usize,
            gu_tbl: usize,
            down_tbl: usize,
            attn_conv_proj_tbl: usize,
            mlp_conv_proj_tbl: usize,
        };

        const HeadPrompt = struct {
            mat: fdense.Mat,
            seg_buf: DeviceBuffer,
            blocks: u32,

            fn deinit(h: *HeadPrompt) void {
                h.seg_buf.free();
                h.* = undefined;
            }
        };

        const Scratch = struct {
            buf: DeviceBuffer,
            taps_gather: u64,
            fcx: u64,
            hctx: u64,
            ckv: u64,
            anc_emb: u64,
            mask_emb: u64,
            resid: u64,
            x: u64,
            x_draft: u64,
            x_draft_off: usize,
            xc: u64,
            dyn: u64,
            qkv: u64,
            q: u64,
            kb: u64,
            vb: u64,
            part: u64,
            attn: u64,
            y: u64,
            yc: u64,
            gu: u64,
            act: u64,
            logits: u64,
            logits_off: usize,
            part_uv: u64,
            part_ui: u64,
            warm_logits: u64,
            lmh_cand: u64,
            lmh_thr64: u64,
            lmh_cnt: u64,
            lmh_nf: u64,
            uv: u64,
            ui: u64,
            hid: u64,
            seq: u64,
            probs: u64,
            hold_desc: u64,
            ctx_ptrs: u64,
            ctx_rows: u64,
            ctx_streams: u64,

            fn init(d: *const C.Driver, vocab: usize, use_fused_head: bool) !Scratch {
                var off: usize = 0;
                const take = struct {
                    fn at(cur: *usize, bytes: usize) usize {
                        const p = alignUp(cur.*, 256);
                        cur.* = p + bytes;
                        return p;
                    }
                }.at;
                const o_taps = take(&off, max_absorb_rows * dfc.taps_n * dfc.hidden_dim * 2);
                const o_fcx = take(&off, max_absorb_rows * dfc.hidden_dim * 2);
                const o_hctx = take(&off, max_absorb_rows * dfc.hidden_dim * 2);
                const o_ckv = take(&off, max_absorb_rows * 2 * dfc.kv_width * 2);
                const o_anc = take(&off, max_batch_streams * dfc.hidden_dim * 2);
                const o_mask = take(&off, dfc.hidden_dim * 2);
                const o_resid = take(&off, max_draft_rows * dfc.hidden_dim * 4);
                const o_x = take(&off, max_draft_rows * dfc.hidden_dim * 2);
                const o_x_draft = take(&off, max_draft_slots * dfc.hidden_dim * 2);
                const o_xc = take(&off, max_draft_rows * dfc.hidden_dim * 2);
                const o_dyn = take(&off, max_draft_rows * dfc.dyn_width * 2);
                const o_qkv = take(&off, max_draft_rows * (dfc.query_width + 2 * dfc.kv_width) * 2);
                const o_q = take(&off, max_draft_rows * dfc.query_width * 2);
                const o_kb = take(&off, max_draft_rows * dfc.kv_width * 2);
                const o_vb = take(&off, max_draft_rows * dfc.kv_width * 2);
                const o_part = take(&off, max_draft_rows * dfc.kv_heads * max_chunks * (dfc.q_heads / dfc.kv_heads) * part_stride * 4);
                const o_attn = take(&off, max_draft_rows * dfc.query_width * 2);
                const o_y = take(&off, max_draft_rows * dfc.hidden_dim * 2);
                const o_yc = take(&off, max_draft_rows * dfc.hidden_dim * 2);
                const o_gu = take(&off, max_draft_rows * 2 * dfc.intermediate_dim * 2);
                const o_act = take(&off, max_draft_rows * dfc.intermediate_dim * 2);
                // When fused plain8 lm_head -> topk16 is active, skip the 55.6 MB full logits buffer
                // and allocate only 11.0 MB of L2-resident warmup + candidate staging (~44.6 MB VRAM saved).
                const o_logits = if (use_fused_head) 0 else take(&off, max_draft_slots * vocab * 2);
                const o_part_uv = if (use_fused_head) 0 else take(&off, max_topk_parts * dfc.top_k * 4);
                const o_part_ui = if (use_fused_head) 0 else take(&off, max_topk_parts * dfc.top_k * 4);
                const o_warm_logits = if (use_fused_head) take(&off, max_draft_slots * @as(usize, lmh_warm_blocks_cap) * 128 * 2) else 0;
                const o_lmh_cand = if (use_fused_head) take(&off, max_draft_slots * @as(usize, lmh_cand_cap) * @sizeOf(u64)) else 0;
                const o_lmh_thr64 = if (use_fused_head) take(&off, max_draft_slots * @sizeOf(u64)) else 0;
                const o_lmh_cnt = if (use_fused_head) take(&off, max_draft_slots * @sizeOf(u32)) else 0;
                const o_lmh_nf = if (use_fused_head) take(&off, max_draft_slots * @sizeOf(u32)) else 0;
                const o_uv = take(&off, max_draft_slots * dfc.top_k * 4);
                const o_ui = take(&off, max_draft_slots * dfc.top_k * 4);
                const o_hid = take(&off, max_draft_slots * dfc.rank * 2);
                // Place `probs` at exactly `o_seq + seq_probs_stride` (matching HostStage) for a single DtoH DMA.
                const o_seq = take(&off, seq_probs_stride + max_draft_slots * @sizeOf(f32));
                const o_probs = o_seq + seq_probs_stride;
                const o_hold_desc = take(&off, max_batch_streams * @sizeOf(dfc.HoldStreamDesc));
                const o_ctx_ptrs = take(&off, max_absorb_rows * @sizeOf(u64));
                const o_ctx_rows = take(&off, max_absorb_rows * @sizeOf(dfc.CtxRowDesc));
                const o_ctx_streams = take(&off, max_batch_streams * @sizeOf(dfc.CtxStreamDesc));

                var buf = try DeviceBuffer.alloc(d, alignUp(off, 256));
                errdefer buf.free();
                const base = buf.ptr;
                return .{
                    .buf = buf,
                    .taps_gather = base + o_taps,
                    .fcx = base + o_fcx,
                    .hctx = base + o_hctx,
                    .ckv = base + o_ckv,
                    .anc_emb = base + o_anc,
                    .mask_emb = base + o_mask,
                    .resid = base + o_resid,
                    .x = base + o_x,
                    .x_draft = base + o_x_draft,
                    .x_draft_off = o_x_draft,
                    .xc = base + o_xc,
                    .dyn = base + o_dyn,
                    .qkv = base + o_qkv,
                    .q = base + o_q,
                    .kb = base + o_kb,
                    .vb = base + o_vb,
                    .part = base + o_part,
                    .attn = base + o_attn,
                    .y = base + o_y,
                    .yc = base + o_yc,
                    .gu = base + o_gu,
                    .act = base + o_act,
                    .logits = if (use_fused_head) 0 else base + o_logits,
                    .logits_off = o_logits,
                    .part_uv = if (use_fused_head) 0 else base + o_part_uv,
                    .part_ui = if (use_fused_head) 0 else base + o_part_ui,
                    .warm_logits = if (use_fused_head) base + o_warm_logits else 0,
                    .lmh_cand = if (use_fused_head) base + o_lmh_cand else 0,
                    .lmh_thr64 = if (use_fused_head) base + o_lmh_thr64 else 0,
                    .lmh_cnt = if (use_fused_head) base + o_lmh_cnt else 0,
                    .lmh_nf = if (use_fused_head) base + o_lmh_nf else 0,
                    .uv = base + o_uv,
                    .ui = base + o_ui,
                    .hid = base + o_hid,
                    .seq = base + o_seq,
                    .probs = base + o_probs,
                    .hold_desc = base + o_hold_desc,
                    .ctx_ptrs = base + o_ctx_ptrs,
                    .ctx_rows = base + o_ctx_rows,
                    .ctx_streams = base + o_ctx_streams,
                };
            }

            fn deinit(s: *Scratch) void {
                s.buf.free();
                s.* = undefined;
            }
        };

        /// Pinned host staging for truly async HtoD/DtoH descriptor, anchor embedding, and draft token/prob transfers.
        const HostStage = struct {
            buf: HostBuffer,
            anc_off: usize,
            hold_desc_off: usize,
            seq_off: usize,
            probs_off: usize,
            ctx_ptrs_off: usize,
            ctx_rows_off: usize,
            ctx_streams_off: usize,

            fn init(d: *const C.Driver) !HostStage {
                var off: usize = 0;
                const take = struct {
                    fn at(cur: *usize, bytes: usize) usize {
                        const p = alignUp(cur.*, 64);
                        cur.* = p + bytes;
                        return p;
                    }
                }.at;
                const o_anc = take(&off, max_batch_streams * dfc.hidden_dim * @sizeOf(u16));
                const o_hdesc = take(&off, max_batch_streams * @sizeOf(dfc.HoldStreamDesc));
                // Match Scratch's `probs - seq == seq_probs_stride` for one combined DtoH DMA.
                const o_seq = take(&off, seq_probs_stride + max_draft_slots * @sizeOf(f32));
                const o_probs = o_seq + seq_probs_stride;
                off = alignUp(off, 256);
                const o_cptrs = off;
                off += alignUp(max_absorb_rows * @sizeOf(u64), 256);
                const o_crows = off;
                off += alignUp(max_absorb_rows * @sizeOf(dfc.CtxRowDesc), 256);
                const o_cstreams = off;
                off += alignUp(max_batch_streams * @sizeOf(dfc.CtxStreamDesc), 256);
                const buf = try HostBuffer.alloc(d, alignUp(off, 256));
                return .{
                    .buf = buf,
                    .anc_off = o_anc,
                    .hold_desc_off = o_hdesc,
                    .seq_off = o_seq,
                    .probs_off = o_probs,
                    .ctx_ptrs_off = o_cptrs,
                    .ctx_rows_off = o_crows,
                    .ctx_streams_off = o_cstreams,
                };
            }

            fn deinit(h: *HostStage) void {
                h.buf.free();
                h.* = undefined;
            }

            fn ancEmb(h: *const HostStage) []u16 {
                return std.mem.bytesAsSlice(u16, @as([]align(64) u8, @alignCast(h.buf.bytes[h.anc_off..][0 .. max_batch_streams * dfc.hidden_dim * @sizeOf(u16)])));
            }

            fn holdDescs(h: *const HostStage) []dfc.HoldStreamDesc {
                return std.mem.bytesAsSlice(dfc.HoldStreamDesc, @as([]align(64) u8, @alignCast(h.buf.bytes[h.hold_desc_off..][0 .. max_batch_streams * @sizeOf(dfc.HoldStreamDesc)])));
            }

            fn seqOut(h: *const HostStage) []u32 {
                return std.mem.bytesAsSlice(u32, @as([]align(64) u8, @alignCast(h.buf.bytes[h.seq_off..][0 .. max_draft_slots * @sizeOf(u32)])));
            }

            fn probsOut(h: *const HostStage) []f32 {
                return std.mem.bytesAsSlice(f32, @as([]align(64) u8, @alignCast(h.buf.bytes[h.probs_off..][0 .. max_draft_slots * @sizeOf(f32)])));
            }

            fn ctxPtrs(h: *const HostStage) []u64 {
                return std.mem.bytesAsSlice(u64, @as([]align(64) u8, @alignCast(h.buf.bytes[h.ctx_ptrs_off..][0 .. max_absorb_rows * @sizeOf(u64)])));
            }

            fn ctxRows(h: *const HostStage) []dfc.CtxRowDesc {
                return std.mem.bytesAsSlice(dfc.CtxRowDesc, @as([]align(64) u8, @alignCast(h.buf.bytes[h.ctx_rows_off..][0 .. max_absorb_rows * @sizeOf(dfc.CtxRowDesc)])));
            }

            fn ctxStreams(h: *const HostStage) []dfc.CtxStreamDesc {
                return std.mem.bytesAsSlice(dfc.CtxStreamDesc, @as([]align(64) u8, @alignCast(h.buf.bytes[h.ctx_streams_off..][0 .. max_batch_streams * @sizeOf(dfc.CtxStreamDesc)])));
            }
        };

        /// One contiguous KV ring allocation per stream (reused across requests via freelist pool).
        const Entry = struct {
            buf: DeviceBuffer,
            k: [dfc.layers_n]u64,
            v: [dfc.layers_n]u64,
            started: bool = false,
            from: u64 = 0,
            end: u64 = 0,
            held: [dfc.block_size]u32 = @splat(0),
            probs: [dfc.max_depth]f32 = @splat(0),
            probs_valid: bool = false,
            count: u32 = 0,

            fn init(d: *const C.Driver, ring_len: usize) !Entry {
                const layer_bytes = alignUp(ring_len * dfc.kv_width * 2, 256);
                const total = dfc.layers_n * 2 * layer_bytes;
                var buf = try DeviceBuffer.alloc(d, total);
                errdefer buf.free();
                var k_ptrs: [dfc.layers_n]u64 = undefined;
                var v_ptrs: [dfc.layers_n]u64 = undefined;
                for (0..dfc.layers_n) |i| {
                    k_ptrs[i] = buf.ptr + (2 * i) * layer_bytes;
                    v_ptrs[i] = buf.ptr + (2 * i + 1) * layer_bytes;
                }
                return .{ .buf = buf, .k = k_ptrs, .v = v_ptrs };
            }

            fn reset(e: *Entry) void {
                e.started = false;
                e.from = 0;
                e.end = 0;
                e.held = @splat(0);
                e.probs = @splat(0);
                e.probs_valid = false;
                e.count = 0;
            }

            fn deinit(e: *Entry) void {
                e.buf.free();
                e.* = undefined;
            }
        };

        gpa: std.mem.Allocator,
        io: std.Io,
        target: *E,
        config: dfc.Config,
        kernels: Kernels,
        buffers: std.ArrayList(DeviceBuffer),
        kit: fdense.Kit,
        scratch: Scratch,
        host_stage: HostStage,
        fused_head: ?fdense.Mat = null,
        head_prompt: ?HeadPrompt = null,
        fc_tbl: usize,
        hidden_norm: u64,
        norm: u64,
        hidden_proj_tbl: usize,
        pred_cb: u64,
        succ_cb: u64,
        layers: [dfc.layers_n]LayerTbl,
        entries: std.AutoHashMapUnmanaged(*Stream, *Entry) = .empty,
        free_entries: std.ArrayList(*Entry) = .empty,
        hold_graphs: HoldGraphs = .{},
        absorb_graphs: AbsorbGraphs = .{},
        round_graphs: RoundGraphs = .{},
        last_was_capture: bool = false,
        merged_off: bool = false,
        chances_mode: ChancesMode = .single,
        causal_mode: u32,
        step_ms: f64 = 0.80 / @as(f64, dfc.max_depth),
        hold_costs: [4]HoldCost = default_hold_costs,
        hold_bucket_calls: [4]u64 = @splat(0),

        pub fn lastWasCapture(self: *const Self) bool {
            return self.last_was_capture;
        }

        pub fn captureCount(self: *const Self) u64 {
            return self.hold_graphs.captures + self.hold_graphs.updates +
                self.absorb_graphs.captures + self.absorb_graphs.updates +
                self.round_graphs.captures + self.round_graphs.updates;
        }

        fn cast(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }

        fn fqKernels(self: *const Self) *const fq.Kernels {
            return &self.target.gpu.fitq.?.kernels;
        }

        fn recordCode(r: *const fitq_file.Record) !fq.Code {
            return switch (r.kind) {
                .@"packed" => switch (r.code orelse return error.DrafterCodeUnexpected) {
                    .t2 => .t2,
                    .t2p5 => .t2p5,
                    .t3 => .t3,
                    .t3p5 => .t3p5,
                    .t4 => .t4,
                    .t5 => .t5,
                    .t6 => .t6,
                },
                .plain8 => .plain8,
                else => error.DrafterCodeUnexpected,
            };
        }

        const Uploader = struct {
            gpa: std.mem.Allocator,
            d: *const C.Driver,
            s: C.Stream,
            fk: *const fq.Kernels,
            f: *const fitq_file.File,
            buffers: *std.ArrayList(DeviceBuffer),
            stage: ?DeviceBuffer = null,
            ones: ?DeviceBuffer = null,
            signs: std.StringHashMapUnmanaged(u64) = .empty,

            fn deinit(u: *Uploader) void {
                if (u.ones) |*b| b.free();
                if (u.stage) |*b| b.free();
                u.signs.deinit(u.gpa);
            }

            fn allocBuf(u: *Uploader, len: usize) !u64 {
                var b = try DeviceBuffer.alloc(u.d, @max(len, 256));
                errdefer b.free();
                try u.buffers.append(u.gpa, b);
                return b.ptr;
            }

            fn uploadBytes(u: *Uploader, bytes: []const u8) !u64 {
                var b = try DeviceBuffer.alloc(u.d, @max(bytes.len, 256));
                errdefer b.free();
                if (bytes.len > 0) try b.upload(0, bytes);
                try u.buffers.append(u.gpa, b);
                return b.ptr;
            }

            fn raw(u: *Uploader, name: []const u8, dims: []const usize) !u64 {
                const r = u.f.record(name) orelse return error.DrafterTensorMissing;
                const t = r.tensor() orelse return error.DFlash2TensorShape;
                if (t.dtype != .bf16 or r.rank != dims.len) return error.DFlash2TensorShape;
                for (dims, 0..) |n, i| if (r.shape[i] != n) return error.DFlash2TensorShape;
                return u.uploadBytes(t.bytes);
            }

            fn uploadSign(u: *Uploader, name: []const u8) !u64 {
                if (u.signs.get(name)) |ptr| return ptr;
                const r = u.f.record(name) orelse return error.DrafterTensorMissing;
                if (r.kind != .signs or r.parts.bits.len == 0) return error.DFlash2TensorShape;
                const ptr = try u.uploadBytes(r.parts.bits);
                try u.signs.put(u.gpa, name, ptr);
                return ptr;
            }

            fn matrix(u: *Uploader, name: []const u8, n: usize, k: usize) !fdense.Mat {
                const r = u.f.record(name) orelse return error.DrafterTensorMissing;
                if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.DFlash2TensorShape;
                const code = try recordCode(r);
                const raw_bytes = switch (r.kind) {
                    .@"packed" => r.parts.streams,
                    .plain8 => r.parts.u8,
                    else => return error.DrafterCodeUnexpected,
                };
                if (raw_bytes.len == 0 or r.parts.s_row.len == 0) return error.DFlash2TensorShape;
                if (u.stage == null or u.stage.?.len < raw_bytes.len) {
                    if (u.stage) |*old| {
                        try u.s.synchronize();
                        old.free();
                    }
                    u.stage = try DeviceBuffer.alloc(u.d, @max(alignUp(raw_bytes.len, 256), 256));
                }
                try u.stage.?.upload(0, raw_bytes);
                const w_bytes = try fq.layout(code, @intCast(n), @intCast(k));
                const w_ptr = try u.allocBuf(w_bytes);
                try u.fk.repack(u.s, code, u.stage.?.ptr, @intCast(n), @intCast(k), w_ptr);
                try u.s.synchronize();
                const srow_ptr = try u.uploadBytes(r.parts.s_row);
                const osign_ptr: u64 = if (r.rot_out > 1 and r.parts.out_signs.len > 0)
                    try u.uploadBytes(r.parts.out_signs)
                else
                    0;
                const isign_ptr: u64 = if (r.sign_in) |sn| try u.uploadSign(sn) else 0;
                var m: fq.Matrix = .{
                    .code = code,
                    .w = w_ptr,
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .srow = srow_ptr,
                    .osign = osign_ptr,
                    .unit = if (r.kind == .@"packed") r.unit else 1.0,
                    .rot_in = @intCast(r.rot_in),
                    .rot_out = @intCast(r.rot_out),
                    .vsum = 0,
                };
                if (code.hasVsum()) {
                    const pitch = fq.rowPitch(@intCast(k));
                    if (u.ones == null or u.ones.?.len < pitch) {
                        if (u.ones) |*old| old.free();
                        u.ones = try DeviceBuffer.alloc(u.d, @max(pitch, 256));
                        try u.ones.?.fill8(1, u.s.handle);
                    }
                    const vsum_ptr = try u.allocBuf(fq.host.rows128(@intCast(n)) * 4);
                    try fdense.rowSumsInto(u.s, u.fk, u.ones.?.ptr, m, vsum_ptr);
                    try u.s.synchronize();
                    m.vsum = vsum_ptr;
                }
                return .{ .m = m, .isign = isign_ptr };
            }
        };

        pub fn open(gpa: std.mem.Allocator, io: std.Io, dir_or_file: []const u8, target: *E, img: []const u8) !*Self {
            if (target.gpu.fitq == null) return error.Qwen4DrafterNeedsFitq;
            try target.backend.enter();
            const d = target.backend.driver;
            const s = target.backend.stream;
            const fk = &target.gpu.fitq.?.kernels;

            const fitq_path = try dfc.resolveFitqPath(gpa, io, dir_or_file);
            defer gpa.free(fitq_path);

            var f = try fitq_file.File.open(gpa, io, fitq_path, .{});
            defer f.close(io);
            if (f.partial != null) return error.DrafterFitqPartial;

            const config = if (try dfc.Config.parseFitqHeader(gpa, f.header, &target.c)) |c| c else blk: {
                const cfg_path = try std.fs.path.join(gpa, &.{ dir_or_file, "config.json" });
                defer gpa.free(cfg_path);
                const text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
                defer gpa.free(text);
                break :blk try dfc.Config.parse(gpa, text, &target.c);
            };

            var kernels = try Kernels.load(d, img);
            errdefer kernels.unload();

            var fused_head_opt = true;
            if (std.c.getenv("TF_QWEN4_DFLASH2_FUSED_HEAD")) |ev| {
                if (std.mem.eql(u8, std.mem.span(ev), "0")) fused_head_opt = false;
            }
            var fused_head: ?fdense.Mat = null;
            if (fused_head_opt) {
                if (target.model.head.fitq_index) |head_idx| {
                    const fq_eng = &target.gpu.fitq.?;
                    const head_tbl = fq_eng.kit.at(head_idx);
                    if (head_tbl.call.n > 0) {
                        const hmat = head_tbl.call.ms[0];
                        if (hmat.m.code == .plain8 and hmat.m.rot_out <= 1 and hmat.m.osign == 0 and
                            hmat.m.k % 64 == 0 and hmat.m.n == config.vocab and config.vocab >= dfc.top_k)
                        {
                            fused_head = hmat;
                        }
                    }
                }
            }

            var scratch = try Scratch.init(d, config.vocab, fused_head != null);
            errdefer scratch.deinit();

            var host_stage = try HostStage.init(d);
            errdefer host_stage.deinit();

            var buffers: std.ArrayList(DeviceBuffer) = .empty;
            errdefer {
                for (buffers.items) |*b| b.free();
                buffers.deinit(gpa);
            }

            var calls: std.ArrayList(fdense.Call) = .empty;
            defer calls.deinit(gpa);
            const pushCall = struct {
                fn go(a: std.mem.Allocator, list: *std.ArrayList(fdense.Call), c: fdense.Call) !usize {
                    const idx = list.items.len;
                    try list.append(a, c);
                    return idx;
                }
            }.go;

            var u: Uploader = .{ .gpa = gpa, .d = d, .s = s, .fk = fk, .f = &f, .buffers = &buffers };
            defer u.deinit();

            const fc_m = try u.matrix("fc.weight", dfc.hidden_dim, dfc.taps_n * dfc.hidden_dim);
            const fc_tbl = try pushCall(gpa, &calls, try fdense.Call.of(fc_m, scratch.fcx, dfc.hidden_dim));
            const hidden_norm = try u.raw("hidden_norm.weight", &.{dfc.hidden_dim});
            const norm = try u.raw("norm.weight", &.{dfc.hidden_dim});
            const hp_m = try u.matrix("candidate_selector.hidden_projection.weight", dfc.rank, dfc.hidden_dim);
            const hidden_proj_tbl = try pushCall(gpa, &calls, try fdense.Call.of(hp_m, scratch.hid, dfc.rank));
            const pred_cb = try u.raw("candidate_selector.predecessor_codebook", &.{ config.vocab, dfc.rank });
            const succ_cb = try u.raw("candidate_selector.successor_codebook", &.{ config.vocab, dfc.rank });

            var layers: [dfc.layers_n]LayerTbl = undefined;
            var nb: [128]u8 = undefined;
            const nm = struct {
                fn at(buf: []u8, layer: usize, suf: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, suf });
                }
            }.at;

            for (0..dfc.layers_n) |i| {
                const qm = try u.matrix(try nm(&nb, i, "self_attn.q_proj.weight"), dfc.query_width, dfc.hidden_dim);
                const km = try u.matrix(try nm(&nb, i, "self_attn.k_proj.weight"), dfc.kv_width, dfc.hidden_dim);
                const vm = try u.matrix(try nm(&nb, i, "self_attn.v_proj.weight"), dfc.kv_width, dfc.hidden_dim);
                const om = try u.matrix(try nm(&nb, i, "self_attn.o_proj.weight"), dfc.hidden_dim, dfc.query_width);
                const gm = try u.matrix(try nm(&nb, i, "mlp.gate_proj.weight"), dfc.intermediate_dim, dfc.hidden_dim);
                const um = try u.matrix(try nm(&nb, i, "mlp.up_proj.weight"), dfc.intermediate_dim, dfc.hidden_dim);
                const dm = try u.matrix(try nm(&nb, i, "mlp.down_proj.weight"), dfc.hidden_dim, dfc.intermediate_dim);
                const acm = try u.matrix(try nm(&nb, i, "attention_conv.kernel_projection.weight"), dfc.dyn_width, dfc.hidden_dim);
                const mcm = try u.matrix(try nm(&nb, i, "mlp_conv.kernel_projection.weight"), dfc.dyn_width, dfc.hidden_dim);

                var ckv_call: fdense.Call = .{};
                try ckv_call.add(km, scratch.ckv, 2 * dfc.kv_width);
                try ckv_call.add(vm, scratch.ckv + dfc.kv_width * 2, 2 * dfc.kv_width);

                const qkv_w: u32 = dfc.query_width + 2 * dfc.kv_width;
                var qkv_call: fdense.Call = .{};
                try qkv_call.add(qm, scratch.qkv, qkv_w);
                try qkv_call.add(km, scratch.qkv + dfc.query_width * 2, qkv_w);
                try qkv_call.add(vm, scratch.qkv + (dfc.query_width + dfc.kv_width) * 2, qkv_w);

                var gu_call: fdense.Call = .{};
                try gu_call.add(gm, scratch.gu, 2 * dfc.intermediate_dim);
                try gu_call.add(um, scratch.gu + dfc.intermediate_dim * 2, 2 * dfc.intermediate_dim);

                layers[i] = .{
                    .in_norm = try u.raw(try nm(&nb, i, "input_layernorm.weight"), &.{dfc.hidden_dim}),
                    .post_norm = try u.raw(try nm(&nb, i, "post_attention_layernorm.weight"), &.{dfc.hidden_dim}),
                    .q_norm = try u.raw(try nm(&nb, i, "self_attn.q_norm.weight"), &.{dfc.head_dim}),
                    .k_norm = try u.raw(try nm(&nb, i, "self_attn.k_norm.weight"), &.{dfc.head_dim}),
                    .attn_conv_base = try u.raw(try nm(&nb, i, "attention_conv.base_kernel"), &.{ 2, 2, dfc.hidden_dim }),
                    .mlp_conv_base = try u.raw(try nm(&nb, i, "mlp_conv.base_kernel"), &.{ 2, 2, dfc.hidden_dim }),
                    .ctx_kv_tbl = try pushCall(gpa, &calls, ckv_call),
                    .qkv_tbl = try pushCall(gpa, &calls, qkv_call),
                    .o_tbl = try pushCall(gpa, &calls, try fdense.Call.of(om, scratch.y, dfc.hidden_dim)),
                    .gu_tbl = try pushCall(gpa, &calls, gu_call),
                    .down_tbl = try pushCall(gpa, &calls, try fdense.Call.of(dm, scratch.y, dfc.hidden_dim)),
                    .attn_conv_proj_tbl = try pushCall(gpa, &calls, try fdense.Call.of(acm, scratch.dyn, dfc.dyn_width)),
                    .mlp_conv_proj_tbl = try pushCall(gpa, &calls, try fdense.Call.of(mcm, scratch.dyn, dfc.dyn_width)),
                };
            }

            var kit = try fdense.Kit.init(gpa, d, fk, max_absorb_rows, calls.items);
            errdefer kit.deinit();

            // Fallback prompt segment targeting scratch.logits when fused plain8 lm_head -> topk16 is not active.
            var head_prompt: ?HeadPrompt = null;
            errdefer if (head_prompt) |*hp| hp.deinit();
            if (fused_head == null) {
                if (target.model.head.fitq_index) |head_idx| {
                    const fq_eng = &target.gpu.fitq.?;
                    const head_tbl = fq_eng.kit.at(head_idx);
                    if (head_tbl.call.n > 0) {
                        const hmat = head_tbl.call.ms[0];
                        var seg = [1]fq.Seg{try fq.host.segment(hmat.m, kit.x, .{
                            .y = scratch.logits,
                            .ldo = config.vocab,
                            .acc = fq_eng.kit.acc0,
                            .cnt = fq_eng.kit.cnt0,
                        })};
                        const plan = fq.host.plan(&seg, fk.sms, 0);
                        var seg_buf = try DeviceBuffer.alloc(d, 256);
                        errdefer seg_buf.free();
                        try seg_buf.upload(0, std.mem.sliceAsBytes(&seg));
                        head_prompt = .{ .mat = hmat, .seg_buf = seg_buf, .blocks = plan.blocks };
                    }
                }
            }

            // Upload mask token embedding once to GPU (eliminating 7x redundant CPU memcpy/HtoD per stream).
            var mask_emb: [dfc.hidden_dim]u16 = undefined;
            var prob: cfg.Problem = .{};
            try target.model.weights.lookup(target.model.embedding, config.mask, &mask_emb, &prob);
            try d.check(d.api.cuMemcpyHtoD_v2(scratch.mask_emb, @ptrCast(&mask_emb[0]), dfc.hidden_dim * @sizeOf(u16)), "dflash2 mask emb");

            var causal_mode: u32 = if (config.is_causal) 1 else 0;
            if (std.c.getenv("TF_QWEN4_DFLASH_CAUSAL")) |ev| {
                const sv = std.mem.span(ev);
                if (std.mem.eql(u8, sv, "0")) causal_mode = 0 else if (std.mem.eql(u8, sv, "1")) causal_mode = 1;
            }

            var graph_off = false;
            if (std.c.getenv("TF_QWEN4_DFLASH2_GRAPH")) |ev| {
                const sv = std.mem.span(ev);
                if (std.mem.eql(u8, sv, "0")) graph_off = true;
            }

            var merged_off = false;
            if (std.c.getenv("TF_QWEN4_DFLASH2_MERGED")) |ev| {
                if (std.mem.eql(u8, std.mem.span(ev), "0")) merged_off = true;
            }

            const chances_mode = parseChancesMode(if (std.c.getenv("TF_QWEN4_DFLASH2_CHANCES")) |ev| std.mem.span(ev) else null);

            const self = try gpa.create(Self);
            self.* = .{
                .gpa = gpa,
                .io = io,
                .target = target,
                .config = config,
                .kernels = kernels,
                .buffers = buffers,
                .kit = kit,
                .scratch = scratch,
                .host_stage = host_stage,
                .fused_head = fused_head,
                .head_prompt = head_prompt,
                .fc_tbl = fc_tbl,
                .hidden_norm = hidden_norm,
                .norm = norm,
                .hidden_proj_tbl = hidden_proj_tbl,
                .pred_cb = pred_cb,
                .succ_cb = succ_cb,
                .layers = layers,
                .hold_graphs = .{ .off = graph_off },
                .absorb_graphs = .{ .off = graph_off },
                .round_graphs = .{ .off = graph_off },
                .merged_off = merged_off,
                .chances_mode = chances_mode,
                .causal_mode = causal_mode,
            };
            std.log.info("qwen4 dflash2: loaded {s} (layers={d}, block={d}, causal={d}, batched=1, graph={d}, fused_head={d}, merged={d}, chances={s}, max_rows={d}, taps={any}, mask={d})", .{
                fitq_path, config.layers, config.block, causal_mode, @intFromBool(!graph_off), @intFromBool(fused_head != null), @intFromBool(!merged_off), @tagName(chances_mode), max_absorb_rows, config.taps, config.mask,
            });
            return self;
        }

        pub fn close(self: *Self) void {
            self.target.backend.drain() catch {};
            self.hold_graphs.logStats();
            self.hold_graphs.clear(self.gpa);
            self.absorb_graphs.logStats();
            self.absorb_graphs.clear(self.gpa);
            self.round_graphs.logStats();
            self.round_graphs.clear(self.gpa);
            var it = self.entries.valueIterator();
            while (it.next()) |ep| {
                ep.*.deinit();
                self.gpa.destroy(ep.*);
            }
            self.entries.deinit(self.gpa);
            for (self.free_entries.items) |ep| {
                ep.deinit();
                self.gpa.destroy(ep);
            }
            self.free_entries.deinit(self.gpa);
            if (self.head_prompt) |*hp| hp.deinit();
            self.host_stage.deinit();
            self.kit.deinit();
            self.scratch.deinit();
            for (self.buffers.items) |*b| b.free();
            self.buffers.deinit(self.gpa);
            self.kernels.unload();
            const gpa = self.gpa;
            gpa.destroy(self);
        }

        pub fn drafter(self: *Self) dr.Drafter {
            return .{
                .kind = "Qwen4 DFlash2 FITQ",
                .ptr = self,
                .vtable = &.{
                    .taps = tapsFn,
                    .facts = factsFn,
                    .open = openFn,
                    .absorb = absorbFn,
                    .hold = holdFn,
                    .draft_round = draftRoundFn,
                    .held = heldFn,
                    .release = releaseFn,
                    .chances = chancesFn,
                    .capture_count = captureCountFn,
                },
            };
        }

        fn captureCountFn(ptr: *anyopaque) u64 {
            return cast(ptr).captureCount();
        }

        fn tapsFn(ptr: *anyopaque) []const u32 {
            return &cast(ptr).config.taps;
        }

        // Calibrated post-optimization verify window costs covering c=1..16 (1..128 rows).
        const default_window_costs = [_]L.config.Cost{
            .{ .width = 1, .ms = 3.3 },
            .{ .width = 2, .ms = 3.7 },
            .{ .width = 3, .ms = 4.1 },
            .{ .width = 4, .ms = 4.6 },
            .{ .width = 5, .ms = 5.0 },
            .{ .width = 6, .ms = 5.3 },
            .{ .width = 7, .ms = 5.7 },
            .{ .width = 8, .ms = 6.0 },
            .{ .width = 16, .ms = 8.6 },
            .{ .width = 32, .ms = 11.8 },
            .{ .width = 64, .ms = 16.8 },
            .{ .width = 128, .ms = 21.5 },
        };

        // Initial batched graphed DFlash2 hold pass costs by active stream count (updated live via EMA).
        const default_hold_costs = [4]HoldCost{
            .{ .streams = 1, .depth = dfc.max_depth, .ms = 0.80 },
            .{ .streams = 4, .depth = dfc.max_depth, .ms = 0.95 },
            .{ .streams = 8, .depth = dfc.max_depth, .ms = 1.15 },
            .{ .streams = 16, .depth = dfc.max_depth, .ms = 1.55 },
        };

        fn factsFn(ptr: *anyopaque) dr.Facts {
            const self = cast(ptr);
            return .{
                .fixed_block = true,
                .depth = dfc.max_depth,
                .step_ms = self.step_ms,
                .prior = &draft_prior,
                .plain_guard = false,
                .batched = true,
                .stream_bytes = self.config.streamBytes(),
                .window_costs = &default_window_costs,
                .chances = self.chances_mode != .off,
                .hold_costs = &self.hold_costs,
                .prefill_warm_last_row = true,
            };
        }

        fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
            const self = cast(ptr);
            if (self.entries.contains(stream)) return error.DraftStreamOpen;
            try self.target.backend.enter();
            const entry = if (self.free_entries.items.len > 0) blk: {
                const reused = self.free_entries.pop().?;
                reused.reset();
                break :blk reused;
            } else blk: {
                const fresh = try self.gpa.create(Entry);
                errdefer self.gpa.destroy(fresh);
                fresh.* = try Entry.init(self.target.backend.driver, self.config.ring());
                break :blk fresh;
            };
            errdefer {
                if (self.free_entries.items.len < max_batch_streams) {
                    self.free_entries.append(self.gpa, entry) catch {
                        entry.deinit();
                        self.gpa.destroy(entry);
                    };
                } else {
                    entry.deinit();
                    self.gpa.destroy(entry);
                }
            }
            try self.entries.put(self.gpa, stream, entry);
        }

        fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
            const self = cast(ptr);
            if (self.entries.fetchRemove(stream)) |kv| {
                // Return KV ring buffer to the pool instead of cuMemFree + drain stalling the pipeline.
                if (self.free_entries.items.len < max_batch_streams) {
                    self.free_entries.append(self.gpa, kv.value) catch {
                        self.target.backend.drain() catch {};
                        kv.value.deinit();
                        self.gpa.destroy(kv.value);
                    };
                } else {
                    self.target.backend.drain() catch {};
                    kv.value.deinit();
                    self.gpa.destroy(kv.value);
                }
            }
        }

        fn go(f: C.Function, s: C.Stream, grid: C.Dim3, threads: u32, args: *C.Args) !void {
            try C.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, args);
        }

        /// Fast zero-copy single-stream contiguous absorb (up to 128 rows per pass).
        fn absorbSlice(self: *Self, entry: *Entry, taps_ptr: u64, start: u64, rows: usize) !void {
            const s = self.target.backend.stream;
            const fk = self.fqKernels();
            const k = &self.kernels;
            const c = &self.config;
            const sc = &self.scratch;
            const row_bytes = dfc.taps_n * dfc.hidden_dim * 2;
            var done: usize = 0;
            while (done < rows) {
                const n = @min(max_absorb_rows, rows - done);
                const src = taps_ptr + done * row_bytes;
                try self.kit.run(s, fk, self.kit.at(self.fc_tbl), src, @intCast(n));
                {
                    var a: C.Args = .{};
                    a.add(sc.fcx);
                    a.add(self.hidden_norm);
                    a.add(NormArgs{ .rows = @intCast(n), .width = dfc.hidden_dim, .eps = c.eps, .add = 0 });
                    a.add(sc.hctx);
                    try go(k.norm16, s, .{ .x = @intCast(n) }, 256, &a);
                }
                for (self.layers, 0..) |lt, i| {
                    try self.kit.run(s, fk, self.kit.at(lt.ctx_kv_tbl), sc.hctx, @intCast(n));
                    var a: C.Args = .{};
                    a.add(sc.ckv);
                    a.add(lt.k_norm);
                    a.add(CtxArgs{ .rows = @intCast(n), .pos0 = @intCast(start + done), .ring = c.ring(), .eps = c.eps, .theta = c.theta });
                    a.add(entry.k[i]);
                    a.add(entry.v[i]);
                    try go(k.ctx_kv, s, .{ .x = dfc.kv_heads, .y = @intCast(n) }, 32, &a);
                }
                done += n;
            }
            if (!entry.started or start < entry.from) {
                entry.from = start;
                entry.started = true;
            }
            entry.end = start + rows;
        }

        /// Pure GPU kernel sequence for a graphed batched absorb pass of `bucket_rows` rows.
        fn runAbsorbBatch(self: *Self, bucket_rows: u32) !void {
            const s = self.target.backend.stream;
            const fk = self.fqKernels();
            const k = &self.kernels;
            const c = &self.config;
            const sc = &self.scratch;
            const row_elems: u32 = dfc.taps_n * dfc.hidden_dim;

            {
                var a: C.Args = .{};
                a.add(sc.ctx_ptrs);
                a.add(sc.taps_gather);
                a.add(bucket_rows);
                a.add(row_elems);
                const vecs = (row_elems + 7) / 8;
                try go(k.gather_taps, s, .{ .x = (vecs + 255) / 256, .y = bucket_rows }, 256, &a);
            }
            try self.kit.run(s, fk, self.kit.at(self.fc_tbl), sc.taps_gather, bucket_rows);
            {
                var a: C.Args = .{};
                a.add(sc.fcx);
                a.add(self.hidden_norm);
                a.add(NormArgs{ .rows = bucket_rows, .width = dfc.hidden_dim, .eps = c.eps, .add = 0 });
                a.add(sc.hctx);
                try go(k.norm16, s, .{ .x = bucket_rows }, 256, &a);
            }
            for (self.layers, 0..) |lt, i| {
                try self.kit.run(s, fk, self.kit.at(lt.ctx_kv_tbl), sc.hctx, bucket_rows);
                var a: C.Args = .{};
                a.add(sc.ckv);
                a.add(lt.k_norm);
                a.add(sc.ctx_streams);
                a.add(sc.ctx_rows);
                a.add(CtxBatchArgs{ .rows = bucket_rows, .layer = @intCast(i), .ring = c.ring(), .eps = c.eps, .theta = c.theta });
                try go(k.ctx_kv_batched, s, .{ .x = dfc.kv_heads, .y = bucket_rows }, 32, &a);
            }
        }

        /// Flush one batched multi-stream absorb chunk (up to 128 rows across up to 16 streams)
        /// via a coarsely bucketed CUDA Graph, reading fc.weight + 5x ctx k_proj/v_proj ONCE across all streams.
        fn flushAbsorbBatch(self: *Self, n_streams: usize, n_rows: usize) !void {
            if (n_rows == 0) return;
            const d = self.target.backend.driver;
            const s = self.target.backend.stream;
            const sc = &self.scratch;
            const hs = &self.host_stage;
            const bucket_rows = if (self.absorb_graphs.off) n_rows else dfc.absorbRowBucket(n_rows);
            if (bucket_rows > n_rows) {
                const ctx_ptrs = hs.ctxPtrs();
                const ctx_rows = hs.ctxRows();
                for (n_rows..bucket_rows) |r| {
                    ctx_ptrs[r] = 0;
                    ctx_rows[r] = .{ .stream_idx = 0xffffffff, .pos = 0 };
                }
            }

            const ctx_span = (hs.ctx_streams_off - hs.ctx_ptrs_off) + n_streams * @sizeOf(dfc.CtxStreamDesc);
            try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.ctx_ptrs, @ptrCast(hs.buf.bytes.ptr + hs.ctx_ptrs_off), ctx_span, s.handle), "dflash2 ctx_descs");

            const Pass = struct {
                self: *Self,
                rows: u32,
                pub fn run(p: @This()) !void {
                    return p.self.runAbsorbBatch(p.rows);
                }
            };
            const akey: AbsorbGraphKey = .{ .rows = @intCast(bucket_rows) };
            try self.absorb_graphs.runImmediate(self.gpa, s, akey, Pass{ .self = self, .rows = @intCast(bucket_rows) });
        }

        fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
            const self = cast(ptr);
            if (items.len == 0) return;
            try self.target.backend.enter();
            const s = self.target.backend.stream;
            const row_bytes = dfc.taps_n * dfc.hidden_dim * 2;

            // Fast zero-copy path for large single-stream contiguous prefill absorbs (> block_size rows).
            // Small single-stream decode absorbs (<= block_size) use graphed `flushAbsorbBatch` to avoid 20 eager launches.
            if (items.len == 1) {
                const item = items[0];
                const entry = self.entries.get(item.stream) orelse return error.DraftStreamUnknown;
                if (item.features.space != .device or item.features.dtype != .bf16 or item.features.row_bytes != row_bytes)
                    return error.DFlash2FeatureFormat;
                const base = item.features.buffer + item.features.offset;
                if (item.rows) |rows| {
                    if (rows.len == 0) return;
                    if (rows.len > dfc.block_size or self.absorb_graphs.off) {
                        var prefix = true;
                        for (rows, 0..) |r, idx| prefix = prefix and r == idx;
                        if (prefix) {
                            return self.absorbSlice(entry, base, item.start, rows.len);
                        }
                    }
                } else {
                    if (item.features.rows == 0) return;
                    if (item.features.rows > dfc.block_size or self.absorb_graphs.off) {
                        return self.absorbSlice(entry, base, item.start, item.features.rows);
                    }
                }
            }

            // Batched multi-stream (or gathered non-prefix) absorb path.
            const hs = &self.host_stage;
            const ctx_ptrs = hs.ctxPtrs();
            const ctx_rows = hs.ctxRows();
            const ctx_streams = hs.ctxStreams();
            var n_streams: usize = 0;
            var n_rows: usize = 0;

            for (items) |item| {
                const entry = self.entries.get(item.stream) orelse return error.DraftStreamUnknown;
                if (item.features.space != .device or item.features.dtype != .bf16 or item.features.row_bytes != row_bytes)
                    return error.DFlash2FeatureFormat;
                const count: usize = if (item.rows) |r| r.len else item.features.rows;
                if (count == 0) continue;
                const base = item.features.buffer + item.features.offset;

                var done: usize = 0;
                while (done < count) {
                    if (n_streams == max_batch_streams or n_rows == max_absorb_rows) {
                        try self.flushAbsorbBatch(n_streams, n_rows);
                        try s.synchronize(); // safe before reusing pinned staging for overflow chunk
                        n_streams = 0;
                        n_rows = 0;
                    }
                    const s_idx: u32 = @intCast(n_streams);
                    ctx_streams[n_streams] = .{ .k_ring = entry.k, .v_ring = entry.v };
                    n_streams += 1;

                    const take = @min(max_absorb_rows - n_rows, count - done);
                    for (0..take) |j| {
                        const src_row: u64 = if (item.rows) |rows| rows[done + j] else (done + j);
                        ctx_ptrs[n_rows] = base + src_row * row_bytes;
                        ctx_rows[n_rows] = .{
                            .stream_idx = s_idx,
                            .pos = @intCast(item.start + done + j),
                        };
                        n_rows += 1;
                    }
                    done += take;
                }
                if (!entry.started or item.start < entry.from) {
                    entry.from = item.start;
                    entry.started = true;
                }
                entry.end = item.start + count;
            }
            if (n_rows > 0) {
                try self.flushAbsorbBatch(n_streams, n_rows);
            }
        }

        /// Target lm_head projection on `total_slots` draft rows (100% CUDA Graph safe for c=1..16).
        fn projectHead(self: *Self, total_slots: u32) !void {
            const s = self.target.backend.stream;
            const fk = self.fqKernels();
            const c = &self.config;
            const sc = &self.scratch;
            const fitq_eng = &self.target.gpu.fitq.?;

            if (self.head_prompt) |*hp| {
                if ((total_slots > fdense.decode_chunk_rows or total_slots > fitq_eng.rows) and
                    (fk.promptCompactFits() or fk.promptFits()))
                {
                    try fk.produce(s, sc.x_draft, hp.mat.m.k, hp.mat.m.k, hp.mat.m.rot_in, hp.mat.isign, 0, 0, self.kit.x, total_slots, self.kit.rot_spread);
                    if (fk.promptCompactFits()) {
                        return fk.promptCompact(s, hp.mat.m.code, hp.seg_buf.ptr, 1, hp.blocks, total_slots);
                    }
                    return fk.prompt(s, hp.mat.m.code, hp.seg_buf.ptr, 1, hp.blocks, total_slots);
                }
            }

            // Decode-path projection (<= 64 rows and <= fitq_eng.rows -> 0 copy_source.enqueue, graph safe).
            const chunk_cap: u32 = @intCast(@min(@as(usize, fdense.decode_chunk_rows), fitq_eng.rows));
            var done: u32 = 0;
            while (done < total_slots) {
                const take = @min(chunk_cap, total_slots - done);
                const x_off = sc.x_draft_off + @as(usize, done) * dfc.hidden_dim * 2;
                const y_off = sc.logits_off + @as(usize, done) * c.vocab * 2;
                const x_t: E.Tensor = .{ .buffer = sc.buf, .offset = x_off, .rows = take, .width = dfc.hidden_dim, .kind = .bf16 };
                const y_t: E.Tensor = .{ .buffer = sc.buf, .offset = y_off, .rows = take, .width = c.vocab, .kind = .bf16 };
                try self.target.gpu.project(self.target.model.head, x_t, y_t);
                done += take;
            }
        }

        /// Fused plain8 `lm_head -> topk16` (eliminates 111 MB HBM logit round-trip & 44.6 MB VRAM)
        /// with exact fallback to `projectHead + topk16_part + topk16_merge` for non-plain8 heads.
        fn projectHeadAndTopk(self: *Self, total_slots: u32) !void {
            const s = self.target.backend.stream;
            const fk = self.fqKernels();
            const k = &self.kernels;
            const c = &self.config;
            const sc = &self.scratch;

            if (self.fused_head) |fh| {
                try fk.produce(s, sc.x_draft, fh.m.k, fh.m.k, fh.m.rot_in, fh.isign, 0, 0, self.kit.x, total_slots, self.kit.rot_spread);
                const nblocks: u32 = (c.vocab + 127) / 128;
                const warm_blocks: u32 = @min(lmh_warm_blocks_cap, nblocks);
                const main_blocks: u32 = nblocks - warm_blocks;
                const fargs: FusedHeadArgs = .{
                    .rows = total_slots,
                    .vocab = c.vocab,
                    .kt = (fh.m.k + 63) / 64,
                    .ldx = self.kit.x.ldx,
                    .cand_cap = lmh_cand_cap,
                    .g = fq.host.scale(fh.m.unit, fh.m.rot_in, fh.m.rot_out),
                    .c = fh.m.code.centre(),
                };
                const warm_fn, const reg_fn, const threads: u32 = if (total_slots <= 8)
                    .{ k.lmhead_warm_m8, k.lmhead_regdirect_m8, 128 }
                else if (total_slots <= 16)
                    .{ k.lmhead_warm_m16, k.lmhead_regdirect_m16, 128 }
                else if (total_slots <= 32)
                    .{ k.lmhead_warm_m32, k.lmhead_regdirect_m32, 128 }
                else
                    .{ k.lmhead_warm_m112, k.lmhead_regdirect_m112, 256 };

                {
                    var a: C.Args = .{};
                    a.add(fh.m.w);
                    a.add(self.kit.x.xq);
                    a.add(self.kit.x.amax);
                    a.add(self.kit.x.sum);
                    a.add(fh.m.srow);
                    a.add(fargs);
                    a.add(sc.warm_logits);
                    a.add(warm_blocks);
                    try go(warm_fn, s, .{ .x = warm_blocks }, threads, &a);
                }
                {
                    var a: C.Args = .{};
                    a.add(sc.warm_logits);
                    a.add(total_slots);
                    a.add(warm_blocks);
                    a.add(c.vocab);
                    a.add(lmh_cand_cap);
                    a.add(sc.lmh_thr64);
                    a.add(sc.lmh_cnt);
                    a.add(sc.lmh_nf);
                    a.add(sc.lmh_cand);
                    try go(k.lmhead_seed_thr, s, .{ .x = total_slots }, 256, &a);
                }
                if (main_blocks > 0) {
                    var a: C.Args = .{};
                    a.add(fh.m.w);
                    a.add(self.kit.x.xq);
                    a.add(self.kit.x.amax);
                    a.add(self.kit.x.sum);
                    a.add(fh.m.srow);
                    a.add(fargs);
                    a.add(warm_blocks);
                    a.add(main_blocks);
                    a.add(sc.lmh_thr64);
                    a.add(sc.lmh_cnt);
                    a.add(sc.lmh_nf);
                    a.add(sc.lmh_cand);
                    try go(reg_fn, s, .{ .x = main_blocks }, threads, &a);
                }
                {
                    var a: C.Args = .{};
                    a.add(sc.lmh_cand);
                    a.add(sc.lmh_thr64);
                    a.add(sc.lmh_cnt);
                    a.add(sc.lmh_nf);
                    a.add(total_slots);
                    a.add(lmh_cand_cap);
                    a.add(sc.uv);
                    a.add(sc.ui);
                    try go(k.lmhead_reduce, s, .{ .x = total_slots }, 256, &a);
                }
                return;
            }

            try self.projectHead(total_slots);
            const splits: u32 = dfc.topkSplitsFor(total_slots, self.target.gpu.bf16_sm_count);
            const tk_args: TopkSplitArgs = .{ .rows = total_slots, .vocab = c.vocab, .k = dfc.top_k, .stride = c.vocab, .splits = splits };
            {
                var a: C.Args = .{};
                a.add(sc.logits);
                a.add(tk_args);
                a.add(sc.part_uv);
                a.add(sc.part_ui);
                try go(k.topk16_part, s, .{ .x = splits, .y = total_slots }, 256, &a);
            }
            {
                var a: C.Args = .{};
                a.add(sc.part_uv);
                a.add(sc.part_ui);
                a.add(tk_args);
                a.add(sc.uv);
                a.add(sc.ui);
                try go(k.topk16_merge, s, .{ .x = total_slots }, 32, &a);
            }
        }

        /// Pure GPU kernel sequence for a batched hold of `streams` streams (100% CUDA Graph capturable).
        fn runHoldBatch(self: *Self, streams: u32, launch_chunks: u32, chunk_len: u32) !void {
            const s = self.target.backend.stream;
            const fk = self.fqKernels();
            const k = &self.kernels;
            const c = &self.config;
            const sc = &self.scratch;
            const block_eff: u32 = dfc.block_size;
            const slots: u32 = dfc.max_depth;
            const total_rows: u32 = streams * block_eff;
            const total_slots: u32 = streams * slots;

            // 1. Assemble [anchor_emb, mask_emb * 7] per stream directly into FP32 residual.
            {
                var a: C.Args = .{};
                a.add(sc.anc_emb);
                a.add(sc.mask_emb);
                a.add(sc.resid);
                a.add(streams);
                a.add(block_eff);
                a.add(@as(u32, dfc.hidden_dim));
                try go(k.build_resid, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = block_eff, .z = streams }, 256, &a);
            }

            // 2. 5 DFlash2 layers batched across all `streams` (total_rows = streams * 8).
            for (self.layers, 0..) |lt, i| {
                {
                    var a: C.Args = .{};
                    a.add(sc.resid);
                    a.add(sc.yc);
                    a.add(lt.in_norm);
                    a.add(NormArgs{ .rows = total_rows, .width = dfc.hidden_dim, .eps = c.eps, .add = if (i > 0) 1 else 0 });
                    a.add(sc.x);
                    try go(k.norm, s, .{ .x = total_rows }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.attn_conv_proj_tbl), sc.x, total_rows);
                {
                    var a: C.Args = .{};
                    a.add(sc.x);
                    a.add(sc.dyn);
                    a.add(lt.attn_conv_base);
                    a.add(ConvArgs{ .rows = total_rows, .width = dfc.hidden_dim, .block = block_eff, .groups = dfc.conv_groups, .side = 0 });
                    a.add(sc.xc);
                    try go(k.conv, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = total_rows }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.qkv_tbl), sc.xc, total_rows);
                {
                    var a: C.Args = .{};
                    a.add(sc.qkv);
                    a.add(lt.q_norm);
                    a.add(lt.k_norm);
                    a.add(sc.hold_desc);
                    a.add(BlockQkvBatchArgs{ .streams = streams, .block = block_eff, .eps = c.eps, .theta = c.theta });
                    a.add(sc.q);
                    a.add(sc.kb);
                    a.add(sc.vb);
                    try go(k.block_qkv_batched, s, .{ .x = dfc.q_heads + dfc.kv_heads, .y = block_eff, .z = streams }, 32, &a);
                }
                const attn_args: AttendBatchArgs = .{
                    .streams = streams,
                    .block = block_eff,
                    .layer = @intCast(i),
                    .window = c.window,
                    .ring = c.ring(),
                    .chunk_len = chunk_len,
                    .launch_chunks = launch_chunks,
                    .causal = self.causal_mode,
                    .scale = 1.0 / @sqrt(@as(f32, dfc.head_dim)),
                };
                {
                    var a: C.Args = .{};
                    a.add(sc.q);
                    a.add(sc.kb);
                    a.add(sc.vb);
                    a.add(sc.hold_desc);
                    a.add(attn_args);
                    a.add(sc.part);
                    // 8x-less-KV WMMA FlashDecoding: grid.y = 1 processes all 8 block rows x 8 GQA heads together.
                    try go(k.attend_batched, s, .{ .x = @as(u32, dfc.kv_heads) * launch_chunks, .y = 1, .z = streams }, 128, &a);
                }
                {
                    var a: C.Args = .{};
                    a.add(sc.part);
                    a.add(sc.hold_desc);
                    a.add(attn_args);
                    a.add(sc.attn);
                    try go(k.attend_merge_batched, s, .{ .x = dfc.q_heads, .y = block_eff, .z = streams }, 32, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.o_tbl), sc.attn, total_rows);
                {
                    var a: C.Args = .{};
                    a.add(sc.y);
                    a.add(sc.dyn);
                    a.add(lt.attn_conv_base);
                    a.add(ConvArgs{ .rows = total_rows, .width = dfc.hidden_dim, .block = block_eff, .groups = dfc.conv_groups, .side = 1 });
                    a.add(sc.yc);
                    try go(k.conv, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = total_rows }, 256, &a);
                }
                {
                    var a: C.Args = .{};
                    a.add(sc.resid);
                    a.add(sc.yc);
                    a.add(lt.post_norm);
                    a.add(NormArgs{ .rows = total_rows, .width = dfc.hidden_dim, .eps = c.eps, .add = 1 });
                    a.add(sc.x);
                    try go(k.norm, s, .{ .x = total_rows }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.mlp_conv_proj_tbl), sc.x, total_rows);
                {
                    var a: C.Args = .{};
                    a.add(sc.x);
                    a.add(sc.dyn);
                    a.add(lt.mlp_conv_base);
                    a.add(ConvArgs{ .rows = total_rows, .width = dfc.hidden_dim, .block = block_eff, .groups = dfc.conv_groups, .side = 0 });
                    a.add(sc.xc);
                    try go(k.conv, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = total_rows }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.gu_tbl), sc.xc, total_rows);
                {
                    var a: C.Args = .{};
                    a.add(sc.gu);
                    a.add(sc.act);
                    a.add(total_rows);
                    a.add(@as(u32, dfc.intermediate_dim));
                    try go(k.silu_mul_gu, s, .{ .x = (dfc.intermediate_dim + 255) / 256, .y = total_rows }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.down_tbl), sc.act, total_rows);
                {
                    var a: C.Args = .{};
                    a.add(sc.y);
                    a.add(sc.dyn);
                    a.add(lt.mlp_conv_base);
                    a.add(ConvArgs{ .rows = total_rows, .width = dfc.hidden_dim, .block = block_eff, .groups = dfc.conv_groups, .side = 1 });
                    a.add(sc.yc);
                    try go(k.conv, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = total_rows }, 256, &a);
                }
            }

            // 3. Fused final RMSNorm + contiguous packing of draft rows 1..7 for all streams.
            {
                var a: C.Args = .{};
                a.add(sc.resid);
                a.add(sc.yc);
                a.add(self.norm);
                a.add(streams);
                a.add(block_eff);
                a.add(@as(u32, dfc.hidden_dim));
                a.add(c.eps);
                a.add(sc.x_draft);
                try go(k.final_norm_draft, s, .{ .x = slots, .y = streams }, 256, &a);
            }

            // 4-5. Fused plain8 lm_head -> top-16 (or fallback projectHead + split top-16).
            try self.projectHeadAndTopk(total_slots);

            // 6. Batched candidate selector hidden_projection + bilinear path walk (+ 16-way softmax confidence p_hat).
            try self.kit.run(s, fk, self.kit.at(self.hidden_proj_tbl), sc.x_draft, total_slots);
            {
                var a: C.Args = .{};
                a.add(sc.uv);
                a.add(sc.ui);
                a.add(sc.hid);
                a.add(self.pred_cb);
                a.add(self.succ_cb);
                a.add(sc.hold_desc);
                a.add(WalkArgs{ .slots = slots, .rank = dfc.rank, .top = dfc.top_k, .vocab = c.vocab, .softcap = c.softcap });
                a.add(streams);
                a.add(sc.seq);
                a.add(sc.probs);
                try go(k.walk_batched, s, .{ .x = streams }, 256, &a);
            }
        }

        const StagedHold = struct {
            entries: [max_batch_streams]*Entry,
            bucket_streams: u32,
            plan: AttendPlan,
        };

        /// Stage per-stream anchor embeddings + hold descriptors into pinned host staging,
        /// bucketing active streams to `{1, 2, 4, 8, 12, 16}` with safe padded inactive lanes.
        fn stageHoldBatch(self: *Self, items: []const dr.Hold, bucket: bool) !StagedHold {
            const streams: u32 = @intCast(items.len);
            const bucket_streams: u32 = if (bucket) holdStreamBucket(streams) else streams;
            const c = &self.config;
            const hs = &self.host_stage;
            const anc_emb = hs.ancEmb();
            const descs = hs.holdDescs();
            const block_eff: u32 = dfc.block_size;

            var entries_buf: [max_batch_streams]*Entry = undefined;
            var max_keys: u32 = block_eff;
            var prob: cfg.Problem = .{};
            for (items, 0..) |item, idx| {
                if (item.depth == 0 or item.depth > dfc.max_depth) return error.DFlash2Depth;
                const entry = self.entries.get(item.stream) orelse return error.DraftStreamUnknown;
                entries_buf[idx] = entry;

                try self.target.model.weights.lookup(
                    self.target.model.embedding,
                    item.pending,
                    anc_emb[idx * dfc.hidden_dim ..][0..dfc.hidden_dim],
                    &prob,
                );

                const ctx_end: u64 = @min(entry.end, item.position);
                const win_lo: u64 = if (ctx_end > c.window) ctx_end - c.window else 0;
                const lo: u64 = @max(entry.from, win_lo);
                const retained: u32 = if (ctx_end > lo) @intCast(ctx_end - lo) else 0;
                const keys: u32 = retained + block_eff;
                if (keys > max_keys) max_keys = keys;

                descs[idx] = .{
                    .k_ring = entry.k,
                    .v_ring = entry.v,
                    .anchor_pos = @intCast(item.position),
                    .from = @intCast(entry.from),
                    .lo = @intCast(lo),
                    .retained = retained,
                    .keys = keys,
                    .chunks = 0, // filled once chunk_len is selected below
                    .anchor_tok = item.pending,
                };
            }

            const plan = attendPlanFor(bucket_streams, max_keys, self.target.gpu.bf16_sm_count);
            for (0..items.len) |idx| {
                descs[idx].chunks = (descs[idx].keys + plan.chunk_len - 1) / plan.chunk_len;
            }
            // Safely pad inactive lanes `[items.len .. bucket_streams)`:
            // zero embeddings, chunks = 0 (attend returns immediately), anchor_tok = vocab (walk skips).
            for (items.len..bucket_streams) |idx| {
                @memset(anc_emb[idx * dfc.hidden_dim ..][0..dfc.hidden_dim], 0);
                descs[idx] = .{
                    .k_ring = descs[0].k_ring,
                    .v_ring = descs[0].v_ring,
                    .anchor_pos = 0,
                    .from = 0,
                    .lo = 0,
                    .retained = 0,
                    .keys = 0,
                    .chunks = 0,
                    .anchor_tok = c.vocab,
                };
            }
            return .{ .entries = entries_buf, .bucket_streams = bucket_streams, .plan = plan };
        }

        fn finishHoldReadback(
            self: *Self,
            items: []const dr.Hold,
            entries_buf: *const [max_batch_streams]*Entry,
            t0: std.Io.Timestamp,
            captured: bool,
        ) !void {
            const d = self.target.backend.driver;
            const s = self.target.backend.stream;
            const c = &self.config;
            const sc = &self.scratch;
            const hs = &self.host_stage;
            const seq_out = hs.seqOut();
            const probs_out = hs.probsOut();
            const slots: usize = dfc.max_depth;

            // Single async DtoH copy covering contiguous [seq (512 B stride) + probs] + ONE synchronize.
            const total_slots = items.len * slots;
            const read_bytes = seq_probs_stride + total_slots * @sizeOf(f32);
            try d.check(d.api.cuMemcpyDtoHAsync_v2(@ptrCast(seq_out.ptr), sc.seq, read_bytes, s.handle), "dflash2 seq+probs out");
            try s.synchronize();

            self.last_was_capture = captured;

            // Update live EMA hold-cost calibration only on steady-state non-capture passes.
            const t1 = std.Io.Timestamp.now(self.io, .awake);
            const bucket = dfc.holdBucket(items.len);
            self.hold_bucket_calls[bucket] += 1;
            if (!captured and self.hold_bucket_calls[bucket] > 2 and t1.nanoseconds > t0.nanoseconds) {
                const obs_ms = @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e6;
                if (obs_ms <= 8.0) {
                    self.hold_costs[bucket].ms = dfc.emaUpdate(self.hold_costs[bucket].ms, obs_ms, 0.20);
                    if (bucket == 0) {
                        self.step_ms = self.hold_costs[0].ms / @as(f64, dfc.max_depth);
                    }
                }
            }

            for (items, 0..) |item, idx| {
                const entry = entries_buf[idx];
                const base = idx * slots;
                for (0..item.depth) |j| {
                    const tok = seq_out[base + j];
                    if (tok >= c.vocab) return error.DraftNonfinite;
                    entry.held[j] = tok;
                    entry.probs[j] = probs_out[base + j];
                }
                entry.probs_valid = true;
                entry.count = item.depth;
            }
        }

        fn holdBatch(self: *Self, items: []const dr.Hold) !void {
            const d = self.target.backend.driver;
            const s = self.target.backend.stream;
            const sc = &self.scratch;
            const hs = &self.host_stage;
            const anc_emb = hs.ancEmb();
            const descs = hs.holdDescs();

            const t0 = std.Io.Timestamp.now(self.io, .awake);
            const staged = try self.stageHoldBatch(items, !self.hold_graphs.off);
            const bs: usize = staged.bucket_streams;

            // Upload per-stream anchor embeddings + descriptors (including padded lanes) before graph launch.
            try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.anc_emb, @ptrCast(anc_emb.ptr), bs * dfc.hidden_dim * @sizeOf(u16), s.handle), "dflash2 anc_emb");
            try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.hold_desc, @ptrCast(descs.ptr), bs * @sizeOf(dfc.HoldStreamDesc), s.handle), "dflash2 hold_desc");

            const Pass = struct {
                self: *Self,
                streams: u32,
                launch_chunks: u32,
                chunk_len: u32,
                pub fn run(p: @This()) !void {
                    return p.self.runHoldBatch(p.streams, p.launch_chunks, p.chunk_len);
                }
            };
            const hold_caps_before = self.hold_graphs.captures;
            const absorb_caps_before = self.absorb_graphs.captures;
            const key: HoldGraphKey = .{
                .streams = staged.bucket_streams,
                .launch_chunks = staged.plan.launch_chunks,
                .chunk_len = staged.plan.chunk_len,
            };
            try self.hold_graphs.runImmediate(self.gpa, s, key, Pass{
                .self = self,
                .streams = staged.bucket_streams,
                .launch_chunks = staged.plan.launch_chunks,
                .chunk_len = staged.plan.chunk_len,
            });

            const captured = self.hold_graphs.captures != hold_caps_before or self.absorb_graphs.captures != absorb_caps_before;
            try self.finishHoldReadback(items, &staged.entries, t0, captured);
        }

        /// Merged `ABSORB + HOLD` executed inside ONE single CUDA Graph launch (eliminating the inter-graph gap).
        /// Falls back cleanly to separate `absorbFn` + `holdFn` if batch bounds overflow or either side is empty.
        pub fn draftRoundBatch(self: *Self, absorbs: []const dr.Absorb, holds: []const dr.Hold) !void {
            if (self.merged_off or absorbs.len == 0 or holds.len == 0 or
                absorbs.len > max_batch_streams or holds.len > max_batch_streams)
            {
                if (absorbs.len > 0) try absorbFn(self, absorbs);
                if (holds.len > 0) try holdFn(self, holds);
                return;
            }

            const row_bytes = dfc.taps_n * dfc.hidden_dim * 2;
            var total_absorb_rows: usize = 0;
            var absorb_entries: [max_batch_streams]*Entry = undefined;
            var absorb_counts: [max_batch_streams]usize = undefined;
            var n_absorb_streams: usize = 0;
            for (absorbs) |item| {
                const entry = self.entries.get(item.stream) orelse return error.DraftStreamUnknown;
                if (item.features.space != .device or item.features.dtype != .bf16 or item.features.row_bytes != row_bytes)
                    return error.DFlash2FeatureFormat;
                const count: usize = if (item.rows) |rows| rows.len else item.features.rows;
                if (count == 0) continue;
                total_absorb_rows += count;
                if (total_absorb_rows > max_absorb_rows or n_absorb_streams >= max_batch_streams) {
                    try absorbFn(self, absorbs);
                    try holdFn(self, holds);
                    return;
                }
                absorb_entries[n_absorb_streams] = entry;
                absorb_counts[n_absorb_streams] = count;
                n_absorb_streams += 1;
            }
            if (total_absorb_rows == 0) {
                try self.target.backend.enter();
                return self.holdBatch(holds);
            }

            try self.target.backend.enter();
            const d = self.target.backend.driver;
            const s = self.target.backend.stream;
            const sc = &self.scratch;
            const hs = &self.host_stage;
            const ctx_ptrs = hs.ctxPtrs();
            const ctx_rows = hs.ctxRows();
            const ctx_streams = hs.ctxStreams();
            const anc_emb = hs.ancEmb();
            const descs = hs.holdDescs();

            const t0 = std.Io.Timestamp.now(self.io, .awake);

            // 1. Stage absorb descriptors & update `entry.from/end` BEFORE staging holds so holds see post-absorb KV length.
            var n_rows: usize = 0;
            var s_idx: usize = 0;
            for (absorbs) |item| {
                const count: usize = if (item.rows) |rows| rows.len else item.features.rows;
                if (count == 0) continue;
                const entry = absorb_entries[s_idx];
                const base = item.features.buffer + item.features.offset;
                ctx_streams[s_idx] = .{ .k_ring = entry.k, .v_ring = entry.v };
                for (0..count) |j| {
                    const src_row: u64 = if (item.rows) |rows| rows[j] else j;
                    ctx_ptrs[n_rows] = base + src_row * row_bytes;
                    ctx_rows[n_rows] = .{
                        .stream_idx = @intCast(s_idx),
                        .pos = @intCast(item.start + j),
                    };
                    n_rows += 1;
                }
                if (!entry.started or item.start < entry.from) {
                    entry.from = item.start;
                    entry.started = true;
                }
                entry.end = item.start + count;
                s_idx += 1;
            }

            // 2. Stage hold embeddings + descriptors (seeing updated `entry.end`).
            const staged = try self.stageHoldBatch(holds, !self.round_graphs.off);

            const bucket_absorb_rows = if (self.round_graphs.off) n_rows else roundAbsorbBucket(n_rows, staged.bucket_streams);
            for (n_rows..bucket_absorb_rows) |r| {
                ctx_ptrs[r] = 0;
                ctx_rows[r] = .{ .stream_idx = 0xffffffff, .pos = 0 };
            }
            const bs: usize = staged.bucket_streams;

            // 3. Queue async HtoD descriptor + embedding uploads before single merged graph launch.
            const ctx_span = (hs.ctx_streams_off - hs.ctx_ptrs_off) + s_idx * @sizeOf(dfc.CtxStreamDesc);
            try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.ctx_ptrs, @ptrCast(hs.buf.bytes.ptr + hs.ctx_ptrs_off), ctx_span, s.handle), "dflash2 round ctx_descs");
            try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.anc_emb, @ptrCast(anc_emb.ptr), bs * dfc.hidden_dim * @sizeOf(u16), s.handle), "dflash2 round anc_emb");
            try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.hold_desc, @ptrCast(descs.ptr), bs * @sizeOf(dfc.HoldStreamDesc), s.handle), "dflash2 round hold_desc");

            const Pass = struct {
                self: *Self,
                absorb_rows: u32,
                hold_streams: u32,
                launch_chunks: u32,
                chunk_len: u32,
                pub fn run(p: @This()) !void {
                    try p.self.runAbsorbBatch(p.absorb_rows);
                    try p.self.runHoldBatch(p.hold_streams, p.launch_chunks, p.chunk_len);
                }
            };
            const round_caps_before = self.round_graphs.captures;
            const rkey: RoundGraphKey = .{
                .absorb_rows = @intCast(bucket_absorb_rows),
                .hold_streams = staged.bucket_streams,
                .launch_chunks = staged.plan.launch_chunks,
                .chunk_len = staged.plan.chunk_len,
            };
            try self.round_graphs.runImmediate(self.gpa, s, rkey, Pass{
                .self = self,
                .absorb_rows = @intCast(bucket_absorb_rows),
                .hold_streams = staged.bucket_streams,
                .launch_chunks = staged.plan.launch_chunks,
                .chunk_len = staged.plan.chunk_len,
            });

            const captured = self.round_graphs.captures != round_caps_before;
            try self.finishHoldReadback(holds, &staged.entries, t0, captured);
        }

        fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!void {
            return cast(ptr).draftRoundBatch(absorbs, holds);
        }

        fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
            const self = cast(ptr);
            if (items.len == 0) return;
            try self.target.backend.enter();
            var done: usize = 0;
            while (done < items.len) {
                const take = @min(max_batch_streams, items.len - done);
                try self.holdBatch(items[done..][0..take]);
                done += take;
            }
        }

        fn heldFn(ptr: *anyopaque, streams: []const *Stream, destinations: []const []u32) anyerror!void {
            const self = cast(ptr);
            if (streams.len != destinations.len) return error.DraftHeldCount;
            for (streams, destinations) |stream, dest| {
                const entry = self.entries.get(stream) orelse return error.DraftStreamUnknown;
                if (dest.len > entry.count) return error.DraftHeldFewer;
                @memcpy(dest, entry.held[0..dest.len]);
            }
        }

        /// Cumulative survival probability `reach[j] = prod_{i<=j} p_hat[i]` from `q4_df2_walk_batched`.
        fn chancesFn(ptr: *anyopaque, stream: *Stream, out: []f64) anyerror!bool {
            const self = cast(ptr);
            if (!chancesEnabledFor(self.chances_mode, self.entries.count())) return false;
            const entry = self.entries.get(stream) orelse return error.DraftStreamUnknown;
            if (!entry.probs_valid or out.len > entry.count or out.len > dfc.max_depth) return false;
            var reach: f64 = 1.0;
            for (0..out.len) |j| {
                const p: f64 = @floatCast(entry.probs[j]);
                if (!std.math.isFinite(p) or p < 0.0) return false;
                reach *= std.math.clamp(p, 0.0, 1.0);
                out[j] = reach;
            }
            return true;
        }
    };
}


test "roundAbsorbBucket keeps cross-product tiny while always >= n_rows" {
    try std.testing.expectEqual(@as(usize, 8), roundAbsorbBucket(1, 1));
    try std.testing.expectEqual(@as(usize, 8), roundAbsorbBucket(8, 1));
    try std.testing.expectEqual(@as(usize, 32), roundAbsorbBucket(5, 2));
    try std.testing.expectEqual(@as(usize, 32), roundAbsorbBucket(32, 4));
    try std.testing.expectEqual(@as(usize, 64), roundAbsorbBucket(17, 8));
    try std.testing.expectEqual(@as(usize, 64), roundAbsorbBucket(64, 16));
    try std.testing.expectEqual(@as(usize, 128), roundAbsorbBucket(65, 16));
    try std.testing.expectEqual(@as(usize, 128), roundAbsorbBucket(128, 16));
}

test "holdStreamBucket maps 1..16 into {1,2,4,8,12,16}" {
    const expected = [_]u32{ 1, 1, 2, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 16, 16, 16, 16 };
    for (expected, 0..) |want, n| {
        try std.testing.expectEqual(want, holdStreamBucket(@intCast(n)));
    }
}

test "attendPlanFor scales dynamically across SM counts within part budget" {
    const sms_list = [_]u32{ 74, 82, 108, 128, 188 };
    const buckets = [_]u32{ 1, 2, 4, 8, 12, 16 };
    const keys_list = [_]u32{ 16, 130, 256, 512, 1024, 2048, 2056 };
    for (sms_list) |sms| {
        for (buckets) |bs| {
            for (keys_list) |keys| {
                const plan = attendPlanFor(bs, keys, sms);
                try std.testing.expect(plan.chunk_len >= 32 and plan.chunk_len <= 512 and plan.chunk_len % 16 == 0);
                try std.testing.expect(plan.launch_chunks >= 1);
                try std.testing.expect(@as(usize, bs) * @as(usize, plan.launch_chunks) <= max_part_stream_chunks);
                const needed = (keys + plan.chunk_len - 1) / plan.chunk_len;
                try std.testing.expect(plan.launch_chunks >= needed);
            }
        }
    }
}

test "DFlash2 chances mode defaults to single-stream and honors 0|1|all overrides" {
    try std.testing.expectEqual(ChancesMode.single, parseChancesMode(null));
    try std.testing.expectEqual(ChancesMode.off, parseChancesMode("0"));
    try std.testing.expectEqual(ChancesMode.single, parseChancesMode("1"));
    try std.testing.expectEqual(ChancesMode.all, parseChancesMode("all"));
    try std.testing.expect(!chancesEnabledFor(.off, 1));
    try std.testing.expect(chancesEnabledFor(.single, 1));
    try std.testing.expect(!chancesEnabledFor(.single, 2));
    try std.testing.expect(!chancesEnabledFor(.single, 8));
    try std.testing.expect(!chancesEnabledFor(.single, 16));
    try std.testing.expect(chancesEnabledFor(.all, 1));
    try std.testing.expect(chancesEnabledFor(.all, 16));
}
