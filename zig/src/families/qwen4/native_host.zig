//! Both device factories serve one native forward owner through the existing lane host and prompt-cache store.
const std = @import("std");
const cfg = @import("config.zig");
pub const formats: []const []const u8 = &.{ "bf16", "fitq", "mlx-q4g32", "mlx-q4g64", "mlx-q4g128", "mlx-q8g32", "mlx-q8g64", "mlx-q8g128", "modelopt-fp8", "modelopt-nvfp4" };
pub fn refusal(o: anytype) ?[]const u8 {
    return refusalFor(o, .metal);
}
pub fn refusalFor(o: anytype, backend: @import("native_admission.zig").Backend) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "Qwen4: --tp and --rank need the single-device path (1 and 0)";
    if (o.vision != null and backend != .cuda) return "Qwen4: --vision is supported on CUDA only";
    if (o.kv8) return "Qwen4: --kv-cache fp8 is unsupported; the exact cache stores bf16";
    if (@hasField(@TypeOf(o), "kv_int8") and o.kv_int8 and backend != .cuda) return "Qwen4: --kv-cache int8 is supported on CUDA only";
    if (o.prompt_int8) return "Qwen4: --prompt-precision int8 is unsupported; activations stay bf16";
    if (o.precision) |p| if (p != .full) return "Qwen4: --precision checkpoint is unsupported; use full for bf16 activations";
    if (o.mtp_drafts != null or o.mtp_confidence != null) return "Qwen4: --mtp-* need a published dense draft-head schema";
    if (o.drafter != null and backend != .cuda) return "Qwen4: --drafter is supported on CUDA FITQ only";
    if (o.slide) return "Qwen4: --slide is unsupported";
    if (o.learn != null or o.learn_conversations) return "Qwen4: --learn and --learn-conversations are unsupported";
    if (o.recall or o.record != null) return "Qwen4: --recall and --record are unsupported";
    if (o.speed_up != null or o.policy.len != 0) return "Qwen4: --speed-up and --policy are unsupported";
    if (o.segments) |n| if (n != 1) return "Qwen4: --segments must be 1; shared windows already pack independent streams";
    if (o.keep) |n| if (n < 0) return "Qwen4: --checkpoint-slots must be nonnegative";
    if (o.lanes == 0 or o.lanes > 128) return "Qwen4: --parallel must be 1 through 128";
    if (o.prompt_cache_gib) |g| if (!std.math.isFinite(g) or g < 0 or g >= 0x1p34) return "Qwen4: --prompt-cache-gib must be a finite nonnegative budget";
    return null;
}
/// Honest GPU memory reserve for the standalone DFlash2 drafter + per-stream KV rings + engine tap buffers.
/// Matches cuda_dflash2.zig (weights + Scratch + Entry KV rings at 10.625 MiB/stream) and engine.zig prepareFeatures
/// (`(streams + 1) * max(window, prefill_step) * 5 * hidden * 2` BF16 tap rows).
pub fn dflash2ReserveBytes(streams: usize, prefill_step: usize, window: usize, hidden: usize, drafter_file_bytes: u64) u64 {
    const weights_bytes: u64 = if (drafter_file_bytes > 0) drafter_file_bytes else (@as(u64, 512) << 20);
    const scratch_bytes: u64 = @as(u64, 64) << 20;
    const rings_bytes: u64 = @as(u64, streams) * (@as(u64, 11) << 20);
    const taps_bytes: u64 = (@as(u64, streams) + 1) * @as(u64, @max(window, prefill_step)) * @as(u64, 5 * hidden * 2);
    return weights_bytes +| scratch_bytes +| rings_bytes +| taps_bytes;
}

/// Automatic GPU prompt-cache budget when `--prompt-cache-gib` is omitted: claims leftover room after
/// engine weights/KV/scratch, drawer, drafter reserve, and CUDA graph headroom, capped at 8 GiB.
pub fn autoPromptCacheBytes(room: u64, device_bytes: u64, draw_bytes: u64, draft_reserve: u64, graph_headroom: u64) u64 {
    const max_auto_cache: u64 = @as(u64, 8) << 30;
    const used = device_bytes +| draw_bytes +| draft_reserve +| graph_headroom;
    if (room <= used) return 0;
    return @min(max_auto_cache, room - used);
}

pub fn Host(comptime P: type, comptime Api: type, comptime L: type) type {
    const E = P.Engine;
    const D = P.Drawer;
    const has_drafter = @hasDecl(P, "Drafter") and @hasDecl(P, "openDrafter");
    const DrafterPtr = if (has_drafter) ?*P.Drafter else ?*anyopaque;
    const has_vision = @hasDecl(P, "Vision") and @hasDecl(P, "openVision");
    const VisionPtr = if (has_vision) ?*P.Vision else ?*anyopaque;
    const A = @import("lanes_adapter.zig").Adapter(E, D, L);
    const Hooks = @import("lane_snapshots.zig").Hooks(A, Api.prompt_cache);
    const cuda_prefill_cap: usize = @import("native_admission.zig").max_rows;
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        p: ?*P = null,
        e: ?*E = null,
        d: D = undefined,
        adapter: A = undefined,
        drafter: DrafterPtr = null,
        vision: VisionPtr = null,
        drafted: L.drafted.Drafted = undefined,
        hooks: Hooks = undefined,
        store: Api.prompt_cache.Store = undefined,
        config: L.Config = undefined,
        clock: L.backend.WallClock = undefined,
        core: L.Engine = undefined,
        host: Api.LaneHost = undefined,
        drawer_ready: bool = false,
        adapter_ready: bool = false,
        drafted_ready: bool = false,
        store_ready: bool = false,
        config_ready: bool = false,
        core_ready: bool = false,
        started: bool = false,
        next: ?*Self = null,
        var retained: ?*Self = null;
        var mutex: std.atomic.Mutex = .unlocked;
        fn lock() void {
            while (!mutex.tryLock()) std.Thread.yield() catch {};
        }
        fn retain(h: *Self) void {
            lock();
            defer mutex.unlock();
            h.next = retained;
            retained = h;
        }
        /// A failed completion keeps the entire parent chain, and blocks a new load until recovery proves it idle.
        pub fn recover() bool {
            lock();
            defer mutex.unlock();
            var at = retained;
            retained = null;
            while (at) |h| {
                at = h.next;
                h.next = null;
                h.finish() catch {
                    h.next = retained;
                    retained = h;
                };
            }
            return retained == null;
        }
        fn explicitPrefillStep(cap: usize) ?usize {
            if (E.Gpu.kind != .cuda) return @max(@as(usize, 1), @min(cap, @as(usize, 16)));
            if (std.c.getenv("TF_QWEN4_PREFILL_STEP")) |ev| {
                if (std.fmt.parseInt(usize, std.mem.span(ev), 10)) |parsed| {
                    if (parsed > 0) return @max(@as(usize, 1), @min(cap, @min(parsed, cuda_prefill_cap)));
                } else |_| {}
            }
            return null;
        }
        fn fileSizeIn(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) u64 {
            const fp = std.fs.path.join(a, &.{ dir, name }) catch return 0;
            defer a.free(fp);
            const st = std.Io.Dir.cwd().statFile(io, fp, .{}) catch return 0;
            return st.size;
        }
        fn fitqFileBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) u64 {
            return fileSizeIn(a, io, dir, "model.fitq");
        }
        fn drafterFileBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) u64 {
            const direct = fileSizeIn(a, io, dir, "drafter.fitq");
            if (direct > 0) return direct;
            const st = std.Io.Dir.cwd().statFile(io, dir, .{}) catch return 0;
            return if (st.kind == .file) st.size else 0;
        }
        fn prefillStepCandidates(cap: usize, room: u64, streams: usize, drafter_on: bool, fitq_bytes: u64, out: *[4]usize) usize {
            const limit = @max(@as(usize, 1), @min(cap, cuda_prefill_cap));
            // Preserve 24 GiB headroom and prompt-cache room on multi-stream DFlash2 configs for compact (<= 36 GiB file) FITQ models.
            const compact_24g = fitq_bytes > 0 and fitq_bytes <= (@as(u64, 36) << 30);
            var max_auto: usize = if (room >= (@as(u64, 32) << 30)) 2048 else 1024;
            if (compact_24g and drafter_on and streams >= 4 and room < (@as(u64, 32) << 30)) {
                max_auto = @min(max_auto, @as(usize, 512));
            }
            const raw = [_]usize{
                @min(limit, max_auto),
                @min(limit, @as(usize, 1024)),
                @min(limit, @as(usize, 512)),
                @min(limit, @as(usize, 256)),
            };
            var n: usize = 0;
            for (raw) |cand| {
                const v = @max(@as(usize, 1), cand);
                var dup = false;
                for (out[0..n]) |prev| if (prev == v) {
                    dup = true;
                    break;
                };
                if (!dup) {
                    out[n] = v;
                    n += 1;
                }
            }
            return n;
        }
        fn stepHeadroom(step: usize, explicit: bool) u64 {
            if (explicit or step <= 512) return 0;
            if (step > 1024) return @as(u64, 6) << 30;
            return (@as(u64, 3) << 29); // 1.5 GiB headroom for 1024
        }
        pub fn open(a: std.mem.Allocator, io: std.Io, o: Api.Open, p: *cfg.Problem) !Api.Opened {
            if (!recover()) return error.Qwen4RetainedOwner;
            const h = try a.create(Self);
            h.* = .{ .a = a };
            errdefer h.finish() catch {
                retain(h);
            };
            const path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
            defer a.free(path);
            const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
            defer a.free(text);
            var c = try cfg.parse(a, text, p);
            defer c.deinit();
            const default_context = if (@hasDecl(P, "defaultContext") and o.context == null)
                P.defaultContext(a, io, o.dir, &c)
            else
                c.context;
            const cap = try @import("serve_context.zig").choose(o.context, c.context, default_context, p);
            _ = try @import("native_admission.zig").check(&c, E.Gpu.kind, p);
            h.p = try P.open(a, io, o);
            const platform = h.p.?;
            const room = try platform.room(a, io);
            const explicit_cache: ?u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * 0x1p30) else null;
            if (explicit_cache) |ec| if (ec > room) return error.Qwen4PathDoesNotFit;
            var cache: u64 = explicit_cache orelse 0;
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
            // DFlash2 uses block_size = 8 (7 drafts + 1 anchor); base mode without drafts needs only window = 1.
            const window: usize = if (o.drafter != null or o.drafts) 8 else 1;
            const forced_step = explicitPrefillStep(cap);
            const fitq_bytes = if (E.Gpu.kind == .cuda and forced_step == null) fitqFileBytes(a, io, o.dir) else 0;
            const drafter_bytes: u64 = if (o.drafter) |ddir| drafterFileBytes(a, io, ddir) else 0;
            var streams: usize = o.lanes;
            while (streams > 0) : (streams -= 1) {
                var step_cands: [4]usize = undefined;
                const n_steps: usize = if (forced_step) |fs| blk: {
                    step_cands[0] = fs;
                    break :blk 1;
                } else prefillStepCandidates(cap, room, streams, o.drafter != null, fitq_bytes, &step_cands);
                const try_cache: u64 = explicit_cache orelse 0;
                var opened_e: ?*E = null;
                var last_err: anyerror = error.Qwen4PathDoesNotFit;
                for (step_cands[0..n_steps]) |try_step| {
                    const probe_opts: @import("native_admission.zig").Options = .{ .capacity = cap, .window = window, .prefill_step = try_step, .streams = streams, .budget = std.math.maxInt(u64) };
                    const rows = try @import("native_admission.zig").maxBatchRows(probe_opts);
                    const draw_cap: usize = if (E.Gpu.kind == .cuda) 512 else 128;
                    const draw_rows = @max(@as(usize, 1), @min(rows, @min(draw_cap, try std.math.mul(usize, window, streams))));
                    const draw = try D.bytes(c.vocab, draw_rows, streams);
                    const draft_reserve: u64 = if (o.drafter != null)
                        dflash2ReserveBytes(streams, try_step, window, c.hidden, drafter_bytes)
                    else
                        0;
                    const headroom = stepHeadroom(try_step, forced_step != null);
                    const overhead = try std.math.add(u64, try std.math.add(u64, draw, draft_reserve), headroom);
                    if (overhead > room - try_cache) {
                        last_err = error.Qwen4PathDoesNotFit;
                        continue;
                    }
                    const options: @import("native_admission.zig").Options = .{
                        .capacity = cap,
                        .window = window,
                        .prefill_step = try_step,
                        .streams = streams,
                        .budget = room - try_cache - overhead,
                        .config_digest = digest,
                        .kv_int8 = if (@hasField(@TypeOf(o), "kv_int8")) o.kv_int8 else false,
                    };
                    if (E.open(a, io, o.dir, &platform.storage, options, p, platform.loader())) |eng| {
                        opened_e = eng;
                        if (explicit_cache) |ec| {
                            cache = ec;
                        } else {
                            const graph_headroom: u64 = if (E.Gpu.kind == .cuda)
                                (@as(u64, 192) << 20) + @as(u64, streams) * (@as(u64, 16) << 20)
                            else
                                0;
                            cache = autoPromptCacheBytes(room, eng.plan.device, draw, draft_reserve, graph_headroom);
                        }
                        break;
                    } else |err| {
                        last_err = err;
                        if (err != error.Qwen4PathDoesNotFit) return err;
                    }
                }
                if (opened_e) |eng| {
                    h.e = eng;
                    break;
                }
                if (o.lanes_fixed) return last_err;
            }
            const e = h.e orelse return error.Qwen4PathDoesNotFit;
            if (E.Gpu.kind == .cuda) {
                const compact_verify = !e.dedicated_banks and e.o.streams > 1 and e.o.window > 1;
                std.log.info("qwen4: opened native engine (prefill_step={d}, plan_rows={d}, streams={d}, context={d}, kv_int8={}, work_frames={d}, compact_verify={}, prompt_cache_mib={d})", .{
                    e.o.effectivePrefillStep(), e.plan.rows, e.o.streams, cap, e.o.kv_int8, e.plan.work_frames, compact_verify, cache >> 20,
                });
            }
            const draw_cap: usize = if (E.Gpu.kind == .cuda) 512 else 128;
            const draw_rows = @max(@as(usize, 1), @min(e.plan.rows, @min(draw_cap, try std.math.mul(usize, e.o.window, e.o.streams))));
            h.d = try platform.drawer(a, e.c.vocab, draw_rows, e.o.streams);
            h.drawer_ready = true;
            h.adapter = try A.init(a, e, &h.d);
            h.adapter_ready = true;
            h.hooks = .{ .adapter = &h.adapter };
            if (has_vision) if (o.vision) |vo| {
                const v = try platform.openVision(a, io, o.dir, e.c.hidden, vo);
                h.vision = v;
                h.adapter.images = .{ .ctx = v, .make = Glue.rows };
                std.log.info("qwen4: opened the image tower (image_tokens={d}, max_images={d})", .{ vo.image_tokens, vo.max_images });
            };
            h.store = Api.prompt_cache.Store.init(a, h.hooks.snapshots(), .{ .lookahead = 0, .chunk = 16, .warm = .on }, cache);
            h.store_ready = true;
            if (o.keep) |n| h.store.most = @intCast(n);
            var facts = h.adapter.facts();
            facts.copy_drafts = o.drafts;
            var serve_backend = h.adapter.backend();
            if (has_drafter) {
                if (o.drafter) |ddir| {
                    const dr = try platform.openDrafter(a, io, ddir, e);
                    h.drafter = dr;
                    const dfc = @import("dflash2_config.zig");
                    const calibrated_window_costs = dfc.windowCosts(L.config.Cost);
                    h.drafted = try L.drafted.Drafted.init(a, serve_backend, dr.drafter());
                    h.drafted_ready = true;
                    facts = h.drafted.facts(facts);
                    facts.window_costs = &calibrated_window_costs;
                    facts.draft_prior = &dfc.default_draft_prior;
                    serve_backend = h.drafted.backend();
                }
            }
            h.config = try L.Config.init(a, facts, @intCast(e.o.window), @intCast(e.o.window - 1));
            h.config_ready = true;
            h.clock = .{ .io = io };
            h.core = L.Engine.init(a, &h.config, serve_backend, h.clock.clock());
            h.core_ready = true;
            var state = e.slots[0].state;
            state.pos = 1;
            h.host = Api.LaneHost.init(a, io, &h.core, .{ .name = "qwen4", .lanes = @intCast(e.o.streams), .context_window = @intCast(cap), .structures = true, .prefill_step = @intCast(e.o.effectivePrefillStep()), .prompt_cache = cache > 0, .warm_turns = cache > 0, .plain_only = !o.drafts, .prompt_cache_capacity = .{ .budget_bytes = cache, .minimum_state_bytes = try A.Snap.charge(&state) }, .policy = if (e.reader.fitq != null) (if (e.o.kv_int8) "Qwen4 MoE, FITQ 1.0 A8 weights, int8 KV" else "Qwen4 MoE, FITQ 1.0 A8 weights") else if (e.reader.stats.shared_expert == .tfp6) "Qwen4 MoE, TFP6 routed and shared experts with checkpoint-flagged A8" else if (c.experts > 0) "Qwen4 MoE, TFQ5 routed weights with bf16 activations" else "Qwen4 dense, stored weights with bf16 activations" });
            h.host.health = .{ .ctx = h, .read = healthy };
            if (has_vision) if (h.vision) |v| {
                h.host.info_.vision = P.offerVision(v, o.vision.?);
            };
            h.host.explain = .{ .ctx = h, .text = explain };
            h.host.cache = if (cache > 0) &h.store else null;
            try h.host.start();
            h.started = true;
            return .{ .engine = h.host.engine(), .ctx = h, .close = close, .halt = halt };
        }
        const Glue = if (has_vision) struct {
            fn rows(ctx: *anyopaque, a: std.mem.Allocator, ids: []const u32, images: @FieldType(L.Stream, "images"), from: usize) anyerror!A.Held {
                const v: *P.Vision = @ptrCast(@alignCast(ctx));
                var r = try v.rows(a, ids, images, from);
                errdefer r.deinit();
                const media = try a.alloc(i32, 2 + r.pos.len);
                media[0] = @intCast(ids.len);
                media[1] = r.delta;
                @memcpy(media[2..], r.pos);
                a.free(r.pos);
                // TF_QWEN4_FLAT_POS=1: plain row positions for image rows (a diagnostic; the model is trained on M-RoPE)
                const flat = if (std.c.getenv("TF_QWEN4_FLAT_POS")) |x| x[0] == '1' else false;
                return .{ .feats = r.feats, .src = r.src, .width = r.width, .media = if (flat) blk: {
                    media[0] = 0;
                    media[1] = 0;
                    break :blk a.realloc(media, 2) catch media[0..2];
                } else media };
            }
        } else struct {};
        fn healthy(p: *anyopaque) bool {
            const h: *Self = @ptrCast(@alignCast(p));
            return h.e.?.healthy() and h.p.?.healthy();
        }
        fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
            return switch (err) {
                error.Qwen4Context => "the prompt and reply exceed --context",
                error.Qwen4TextOnly => "Qwen4 serves text only unless started with --vision",
                error.Qwen4ImageRows => "Qwen4 image rows do not match the prompt chunk",
                error.Qwen4LogprobsUnsupported => "Qwen4 logprobs are not available",
                error.Qwen4EngineFailed => "Qwen4 stopped after a device failure; restart the engine",
                else => if (has_vision) P.Vision.explain(err) else null,
            };
        }
        fn halt(p: *anyopaque, why: []const u8) void {
            const h: *Self = @ptrCast(@alignCast(p));
            h.host.halt(why);
        }
        fn close(p: *anyopaque) void {
            const h: *Self = @ptrCast(@alignCast(p));
            h.finish() catch {
                retain(h);
            };
        }
        fn finish(h: *Self) !void {
            if (h.started) {
                h.host.stop();
                h.started = false;
            }
            if (h.p) |p| try p.storage.drain();
            if (h.core_ready) {
                h.core.deinit();
                h.core_ready = false;
            }
            if (h.drafted_ready) {
                h.drafted.deinit();
                h.drafted_ready = false;
            }
            if (has_drafter) {
                if (h.drafter) |dr| {
                    dr.close();
                    h.drafter = null;
                }
            }
            if (h.config_ready) {
                h.config.deinit(h.a);
                h.config_ready = false;
            }
            if (h.store_ready) {
                h.store.deinit();
                h.store_ready = false;
            }
            if (h.p) |p| try p.storage.drain();
            if (h.adapter_ready) {
                h.hooks.reclaimDrained();
                h.adapter.deinitDrained();
                h.adapter_ready = false;
            }
            if (h.drawer_ready) {
                h.d.deinitDrained();
                h.drawer_ready = false;
            }
            if (has_vision) if (h.vision) |v| {
                v.deinit();
                h.vision = null;
            };
            if (h.e) |e| {
                try e.close();
                h.e = null;
            }
            if (h.p) |p| {
                try p.close();
                h.p = null;
            }
            const a = h.a;
            a.destroy(h);
        }
    };
}
