//! The shared lane core schedules native forwards; this adapter owns only stable stream slots and draw handles.
const std = @import("std");
const cfg = @import("config.zig");
const max_batch_rows: usize = @import("native_admission.zig").max_rows;
pub fn Adapter(comptime E: type, comptime D: type, comptime L: type) type {
    const be = L.backend;
    const B = E.Storage;
    return struct {
        const Self = @This();
        pub const Stream = L.Stream;
        pub const Snap = @import("snapshot.zig").Snapshot(B);
        /// A prompt's image rows on the host, owned by its lane until release.
        pub const Held = struct { feats: []u16, src: []i32, width: usize, media: []i32 };
        /// The platform's image tower: `make` encodes the images that end after `from` into rows allocated in `a`.
        pub const Images = struct {
            ctx: *anyopaque,
            make: *const fn (ctx: *anyopaque, a: std.mem.Allocator, ids: []const u32, images: @FieldType(L.Stream, "images"), from: usize) anyerror!Held,
        };
        pub const Lane = struct { stream: ?*L.Stream = null, slot: ?*E.Slot = null, filled: usize = 0, handle: u64 = 0, value: ?u32 = null, held: ?Held = null };
        a: std.mem.Allocator,
        e: *E,
        d: *D,
        lanes: []Lane,
        next_handle: u64 = 1,
        key: [32]u8,
        images: ?Images = null,
        pub fn init(a: std.mem.Allocator, e: *E, d: *D) !Self {
            const lanes = try a.alloc(Lane, e.o.streams);
            @memset(lanes, .{});
            var h: std.crypto.hash.sha2.Sha256 = .init(.{});
            h.update(if (e.o.kv_int8) "qwen4-i8kv-hf-v1\x00" else "qwen4-bf16-hf-v1\x00");
            h.update(e.config_text);
            return .{ .a = a, .e = e, .d = d, .lanes = lanes, .key = h.finalResult() };
        }
        pub fn deinitDrained(l: *Self) void {
            l.a.free(l.lanes);
            l.* = undefined;
        }
        pub fn facts(l: *const Self) L.Model {
            return .{
                .exact_width = @intCast(l.e.o.window),
                .hidden_rows = true,
                .plain_share = true,
                .batch_rows = @intCast(l.d.rows),
                .max_streams = @intCast(l.lanes.len),
                .streams_exact = true,
                .copy_drafts = true,
            };
        }
        pub fn backend(l: *Self) be.Backend {
            const has_taps = @hasDecl(E.Gpu, "recordTap");
            return .{ .ptr = l, .keep_before_shared_draft = (E.Gpu.kind == .cuda), .vtable = &.{
                .prefill = prefill,
                .prefill_step = step,
                .cancel_prefill = cancelPrefill,
                .first = first,
                .first_masked = firstMasked,
                .queue = queue,
                .read = read,
                .verify = verify,
                .keep = keep,
                .draft = draft,
                .release = release,
                .prepare_features = if (has_taps) prepareFeatures else null,
                .features = if (has_taps) featuresFn else null,
                .reports_fill = true,
                .capture_count = captureCount,
            } };
        }
        fn self(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        pub fn find(l: *Self, s: *L.Stream) !*Lane {
            for (l.lanes) |*lane| if (lane.stream == s) return lane;
            return error.Qwen4ForeignStream;
        }
        pub fn last(l: *Self, lane: *Lane) E.Tensor {
            return .{ .buffer = lane.slot.?.last, .offset = 0, .rows = 1, .width = l.e.c.vocab, .kind = .bf16 };
        }
        pub fn acquire(l: *Self, s: *L.Stream) !*Lane {
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (s.prompt_len == 0 or s.prompt_len > l.e.o.capacity or s.max_new > l.e.o.capacity - s.prompt_len) return error.Qwen4Context;
            if (s.embedding != null or (s.images.len > 0 and l.images == null)) return error.Qwen4TextOnly;
            if (s.logprobs != null or s.prompt_logprobs != null) return error.Qwen4LogprobsUnsupported;
            for (s.prompt()) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
            for (l.lanes) |*lane| if (lane.stream == null) {
                const slot = try l.e.lease();
                lane.* = .{ .stream = s, .slot = slot };
                if (s.reuse.saved) |ptr| {
                    const snap: *Snap = @ptrCast(@alignCast(ptr));
                    l.restore(lane, snap) catch |err| {
                        if (!l.e.healthy()) return err;
                        s.reuse_failed = true;
                        s.reuse_error = err;
                        try slot.state.reset();
                        slot.has_logits = false;
                    };
                }
                lane.filled = slot.state.pos;
                s.cached = @intCast(lane.filled);
                s.fill_at.store(@intCast(lane.filled), .release);
                return lane;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub fn restore(l: *Self, lane: *Lane, snap: *Snap) !void {
            const slot = lane.slot.?;
            const s = lane.stream.?;
            try snap.admitRestore(&slot.state, l.key);
            if (!snap.last_valid or snap.at != s.reuse.at or snap.at > s.prompt_len or !std.mem.eql(u32, snap.tokens, s.prompt()[0..snap.at])) return error.Qwen4SnapshotPrefix;
            try l.e.awaitReplay();
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                slot.state.poison();
                l.e.gpu.discard();
            }
            try snap.restoreWithLogits(&slot.state, l.key, l.last(lane));
            try l.e.gpu.submit();
            slot.has_logits = true;
        }
        fn prefill(p: *anyopaque, s: *L.Stream) !void {
            while (!try step(p, s, 0)) {}
        }
        /// One prompt-pass chunk of up to `effectivePrefillStep()` tokens, pipelined without inter-chunk GPU drains.
        fn step(p: *anyopaque, s: *L.Stream, _: u32) !bool {
            const l = self(p);
            const lane = l.find(s) catch try l.acquire(s);
            if (s.isCancelled()) {
                s.keepInterruptedPrefill(@intCast(lane.filled));
                return error.Cancelled;
            }
            if (lane.filled == s.prompt_len) return true;
            const chunk = l.e.o.effectivePrefillStep();
            var end = @min(s.prompt_len, lane.filled + chunk);
            for (s.chunks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            for (s.reuse.marks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            var problem: cfg.Problem = .{};
            if (s.images.len > 0 and lane.held == null) {
                const im = l.images orelse return error.Qwen4TextOnly;
                try l.e.awaitReplay();
                lane.held = try im.make(im.ctx, l.a, s.prompt(), s.images, lane.filled);
                try l.e.setMedia(lane.slot.?, lane.held.?.media);
            }
            const image: ?E.ImageRows = if (lane.held) |h| .{ .feats = h.feats, .src = h.src[lane.filled..end], .width = h.width } else null;
            try l.e.forwardPrefillImages(lane.slot.?, s.prompt()[lane.filled..end], image, &problem);
            if (comptime E.Gpu.kind == .metal) L.prefill_widths.completed(l.a, s, end - lane.filled);
            lane.filled = end;
            s.fill_at.store(@intCast(end), .release);
            for (s.reuse.marks) |cut| if (cut == end) {
                if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
                break;
            };
            return end == s.prompt_len;
        }
        fn cancelPrefill(p: *anyopaque, s: *L.Stream) !void {
            const l = self(p);
            const lane = try l.find(s);
            s.keepInterruptedPrefill(@intCast(lane.filled));
        }
        fn allocateHandle(l: *Self, lane: *Lane) !u64 {
            if (l.next_handle == std.math.maxInt(u64)) return error.Qwen4DrawHandleExhausted;
            lane.handle = l.next_handle;
            l.next_handle += 1;
            lane.value = null;
            return lane.handle;
        }
        fn outputOffset(l: *Self, lane: *Lane) usize {
            return (l.d.rows + (@intFromPtr(lane) - @intFromPtr(l.lanes.ptr)) / @sizeOf(Lane)) * 4;
        }
        fn first(p: *anyopaque, s: *L.Stream, pos: u64) !u64 {
            return firstMasked(p, s, pos, &.{});
        }
        fn firstMasked(p: *anyopaque, s: *L.Stream, pos: u64, bits: []const u32) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const slot = lane.slot.?;
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (!slot.has_logits or slot.state.pos != s.prompt_len or pos != s.prompt_len) return error.Qwen4FirstPosition;
            try @import("draw_inputs.zig").check(l.e.c.vocab, &.{pos}, s.sampling, bits);
            const handle = try l.allocateHandle(lane);
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                l.e.gpu.discard();
            }
            try l.e.scratch.rewind(0);
            const x = try l.e.scratch.take(1, l.e.c.vocab, .bf16);
            try l.e.backend.copy(x.buffer, x.offset, slot.last, 0, try x.bytes());
            try l.d.draw(x, l.outputOffset(lane), &.{pos}, s.sampling, bits);
            try l.e.gpu.submit();
            return handle;
        }
        fn queue(p: *anyopaque, s: *L.Stream, feed: be.Feed, pos: u64) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const value = switch (feed) {
                .value => |v| v,
                .handle => |h| try read(p, h),
            };
            const tokens = [_]u32{value};
            var problem: cfg.Problem = .{};
            if (pos != lane.slot.?.state.pos + 1) return error.Qwen4DrawPosition;
            const handle = try l.allocateHandle(lane);
            const Draw = struct {
                l: *Self,
                lane: *Lane,
                position: u64,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    try c.l.d.draw(x, c.l.outputOffset(c.lane), &.{c.position}, c.lane.stream.?.sampling, &.{});
                }
            };
            try l.e.forward(&.{.{ .state = &lane.slot.?.state, .tokens = &tokens }}, Draw{ .l = l, .lane = lane, .position = pos }, &problem);
            try l.e.keep(lane.slot.?, 1);
            return handle;
        }
        fn read(p: *anyopaque, h: u64) !u32 {
            const l = self(p);
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            for (l.lanes) |*lane| if (lane.stream != null and lane.handle == h and h != 0) {
                if (lane.value) |v| return v;
                var out: [1]u32 = undefined;
                l.d.read(l.outputOffset(lane), &out) catch |err| {
                    l.e.fail();
                    return err;
                };
                lane.value = out[0];
                return out[0];
            };
            return error.Qwen4StaleDrawHandle;
        }
        fn isGreedy(s: ?L.Sampling) bool {
            if (@hasDecl(D, "ruleFor")) return D.ruleFor(s) == null;
            return s == null;
        }
        fn verify(p: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
            const l = self(p);
            if (windows.len == 0 or windows.len != out.len or windows.len > l.lanes.len) return error.Qwen4VerifyShape;
            var segments: [128]E.Segment = undefined;
            var tokens: [max_batch_rows]u32 = undefined;
            var count: usize = 0;
            for (windows, out, 0..) |w, result, i| {
                const lane = try l.find(w.stream);
                const n = w.rows();
                for (windows[0..i]) |prior| if (prior.stream == w.stream) return error.Qwen4DuplicateStream;
                const state = &lane.slot.?.state;
                if (state.phase != .ready and state.phase != .verified) return error.Qwen4StatePhase;
                if (n > state.layout.capacity - state.pos) return error.Qwen4StateCapacity;
                if (w.pending >= l.e.c.vocab) return error.TokenOutOfRange;
                for (w.tokens) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
                if (w.held != 0 or w.early) return error.Qwen4NoDraftHead;
                if (n > l.e.o.window or n > tokens.len - count or w.positions.len != n or result.sampled.len != n or result.drafts.len != w.tokens.len or result.rows.len != 0) return error.Qwen4VerifyShape;
                if (w.parents) |parents| {
                    if (parents.len != n) return error.Qwen4VerifyShape;
                    for (parents, 0..) |parent, r| if (parent != @as(i32, @intCast(r)) - 1) return error.Qwen4TreeUnsupported;
                }
                for (w.positions, 0..) |pos, r| if (pos != lane.slot.?.state.pos + r + 1) return error.Qwen4DrawPosition;
                try @import("draw_inputs.zig").check(l.e.c.vocab, w.positions, w.stream.sampling, w.masks);
                tokens[count] = w.pending;
                @memcpy(tokens[count + 1 ..][0..w.tokens.len], w.tokens);
                segments[i] = .{ .state = &lane.slot.?.state, .tokens = tokens[count..][0..n] };
                count += n;
            }
            const Draw = struct {
                l: *Self,
                windows: []const be.Window,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    var pos_buf: [max_batch_rows]u64 = undefined;
                    var wi: usize = 0;
                    var off: usize = 0;
                    while (wi < c.windows.len) {
                        const w = c.windows[wi];
                        if (w.masks.len > 0) {
                            try c.l.d.draw(try x.subRows(off, w.rows()), off * 4, w.positions, w.stream.sampling, w.masks);
                            off += w.rows();
                            wi += 1;
                            continue;
                        }
                        if (isGreedy(w.stream.sampling)) {
                            // Coalesce contiguous unmasked greedy windows into ONE argmax kernel launch.
                            const run_off = off;
                            var run_n: usize = 0;
                            while (wi < c.windows.len and c.windows[wi].masks.len == 0 and isGreedy(c.windows[wi].stream.sampling)) : (wi += 1) {
                                const wn = c.windows[wi].rows();
                                @memcpy(pos_buf[run_n..][0..wn], c.windows[wi].positions);
                                run_n += wn;
                            }
                            try c.l.d.draw(try x.subRows(run_off, run_n), run_off * 4, pos_buf[0..run_n], null, &.{});
                            off += run_n;
                            continue;
                        }
                        if (@hasDecl(D, "drawRules") and @hasDecl(D, "ruleFor")) {
                            // Coalesce contiguous unmasked sampled windows into ONE drawRows kernel launch.
                            var rule_buf: [max_batch_rows]D.Rule = undefined;
                            const run_off = off;
                            var run_n: usize = 0;
                            while (wi < c.windows.len and c.windows[wi].masks.len == 0 and !isGreedy(c.windows[wi].stream.sampling)) : (wi += 1) {
                                const wn = c.windows[wi].rows();
                                const rule = D.ruleFor(c.windows[wi].stream.sampling).?;
                                @memcpy(pos_buf[run_n..][0..wn], c.windows[wi].positions);
                                @memset(rule_buf[run_n..][0..wn], rule);
                                run_n += wn;
                            }
                            try c.l.d.drawRules(try x.subRows(run_off, run_n), run_off * 4, pos_buf[0..run_n], rule_buf[0..run_n]);
                            off += run_n;
                            continue;
                        }
                        try c.l.d.draw(try x.subRows(off, w.rows()), off * 4, w.positions, w.stream.sampling, &.{});
                        off += w.rows();
                        wi += 1;
                    }
                }
            };
            // A lone fully accepted window needs no keep callback; settle it before reusing its saved row frames.
            for (segments[0..windows.len]) |seg| if (seg.state.phase == .verified) try l.e.keep((try l.e.slotOf(seg.state)), seg.state.rows);
            var problem: cfg.Problem = .{};
            try l.e.forward(segments[0..windows.len], Draw{ .l = l, .windows = windows }, &problem);
            var sampled: [max_batch_rows]u32 = undefined;
            l.d.read(0, sampled[0..count]) catch |err| {
                l.e.fail();
                return err;
            };
            var off: usize = 0;
            for (windows, out) |w, result| {
                @memcpy(result.sampled, sampled[off..][0..w.rows()]);
                @memcpy(result.drafts, w.tokens);
                off += w.rows();
            }
        }
        fn keep(p: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
            const l = self(p);
            if (windows.len != paths.len or windows.len > 128) return error.Qwen4VerifyShape;
            var slots: [128]*E.Slot = undefined;
            var counts: [128]usize = undefined;
            for (windows, paths, 0..) |w, path, i| {
                if (path.len > w.rows()) return error.Qwen4KeepPath;
                for (path, 0..) |row, r| if (row != r) return error.Qwen4KeepPath;
                slots[i] = (try l.find(w.stream)).slot.?;
                counts[i] = path.len;
            }
            try l.e.keepBatch(slots[0..windows.len], counts[0..windows.len]);
        }
        fn prepareFeatures(p: *anyopaque, taps: []const u32) !void {
            const l = self(p);
            try l.e.prepareFeatures(taps);
        }
        fn featuresFn(p: *anyopaque, s: *L.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
            const l = self(p);
            const lane = try l.find(s);
            const slot = lane.slot.?;
            if (l.e.tap_count == 0 or l.e.tap_count != taps.len or slot.taps == null) return error.Qwen4NoDraftHead;
            if (start < slot.tap_start or start + count > slot.tap_start + slot.tap_rows) return error.Qwen4TapRange;
            const row_bytes: u32 = @intCast(taps.len * l.e.c.hidden * 2);
            const buf = slot.taps.?;
            const ptr: u64 = if (@hasField(@TypeOf(buf), "ptr")) @intCast(buf.ptr) else 0;
            return .{
                .buffer = ptr,
                .offset = (start - slot.tap_start) * row_bytes,
                .rows = count,
                .row_bytes = row_bytes,
                .space = .device,
                .dtype = .bf16,
            };
        }
        fn draft(_: *anyopaque, requests: []const be.DraftRequest) !void {
            for (requests) |r| if (r.depth != 0 or r.lanes != null or r.early) return error.Qwen4NoDraftHead;
        }
        fn release(p: *anyopaque, s: *L.Stream) void {
            const l = self(p);
            const lane = l.find(s) catch return;
            l.e.release(lane.slot.?) catch {
                l.e.fail();
            };
            if (lane.held) |h| {
                l.a.free(h.feats);
                l.a.free(h.src);
                l.a.free(h.media);
            }
            lane.* = .{};
        }
        fn captureCount(p: *anyopaque) u64 {
            return self(p).e.captureCount();
        }
    };
}
