//! Shared FITQ 1.0 dense projection planner and dispatcher: coalescing, narrow/wide/wave split-K, u4v, IMMA prefill.
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const copy_source = @import("copy_source.zig");
const capture_scope = @import("copy_source_capture.zig");
const host = @import("fitq_plan.zig");
const fitq = @import("fitq.zig");

const Kernels = fitq.Kernels;
const Code = host.Code;
const Seg = host.Seg;

/// Maximum matrices grouped into one dense Call (each GPU launch holds at most host.seg_tab = 5 segments).
pub const most: usize = 8;
/// Decode rows at most that take wideSplit.
pub const wide_rows: u32 = 4;
/// Rows at most a launch takes a single decode kernel before switching to IMMA prompt / promptOnce.
pub const decode_chunk_rows: u32 = 4 * host.decode_rows;
/// Rows from which a launch may pre-decode weights once via Kernels.promptOnce.
pub const once_rows: u32 = 1024;
/// Maximum 128-row output blocks eligible for wideSplit / waveSplit.
const narrow_blocks_cap: u32 = 24;

/// A repacked FITQ 1.0 matrix paired with its input sign vector (0 when rot_in == 1).
pub const Mat = struct { m: host.Matrix, isign: u64 = 0 };
/// A group of same-input dense projections into bf16 outputs; `max_rows` caps promptOnce sizing (0: kit.cap).
pub const Call = struct {
    ms: [most]Mat = undefined,
    outs: [most]u64 = undefined,
    ldo: [most]u32 = undefined,
    n: usize = 0,
    max_rows: u32 = 0,
    pub fn add(c: *Call, mat: Mat, out: u64, ldo: u32) !void {
        if (c.n == most) return error.FitqShape;
        c.ms[c.n] = mat;
        c.outs[c.n] = out;
        c.ldo[c.n] = ldo;
        c.n += 1;
    }
    pub fn of(mat: Mat, out: u64, ldo: u32) !Call {
        var c: Call = .{};
        try c.add(mat, out, ldo);
        return c;
    }
};
/// Members [at, end) of a Call's sorted order belonging to one launch (<= host.seg_tab); `produce`: run producer first.
pub const Span = struct { at: usize, end: usize, produce: bool };
fn sameInput(a: Mat, b: Mat) bool {
    return a.m.k == b.m.k and a.isign == b.isign and a.m.rot_in == b.m.rot_in;
}
fn sameLaunch(a: Mat, b: Mat) bool {
    return sameInput(a, b) and a.m.code == b.m.code;
}

fn lessMember(c: Call, i: usize, j: usize) bool {
    const a = c.ms[i];
    const b = c.ms[j];
    if (a.m.k != b.m.k) return a.m.k < b.m.k;
    if (a.isign != b.isign) return a.isign < b.isign;
    if (a.m.rot_in != b.m.rot_in) return a.m.rot_in < b.m.rot_in;
    if (a.m.code != b.m.code) return @intFromEnum(a.m.code) < @intFromEnum(b.m.code);
    return i < j;
}

/// Group `c`'s members by input group (k, isign, rot_in) then code, splitting runs longer than host.seg_tab.
pub fn spans(c: Call, order: *[most]usize, out: *[most]Span) usize {
    for (order[0..c.n], 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order[0..c.n], c, lessMember);
    var count: usize = 0;
    var at: usize = 0;
    while (at < c.n) : (count += 1) {
        const f = c.ms[order[at]];
        var end = at + 1;
        while (end < c.n and end - at < host.seg_tab and sameLaunch(f, c.ms[order[end]])) end += 1;
        out[count] = .{ .at = at, .end = end, .produce = at == 0 or !sameInput(f, c.ms[order[at - 1]]) };
        at = end;
    }
    return count;
}

pub fn aligned(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// Coalesced/narrow/u4v/IMMA-prompt dense dispatch.
pub fn optOn() bool {
    return true;
}

pub fn preOptOn() bool {
    return true;
}

/// Compact dense 8u/16u wave/occ decode and compact PreOnce128 prefill.
pub fn p4On() bool {
    return true;
}

/// Rows from which compact 48 KiB decode-once prefill beats on-the-fly decode.
pub fn onceCompactFits(blocks: u32, rows: u32) bool {
    return rows >= 384 and blocks >= 8;
}

/// Whether `blocks` 128-row blocks benefit from Kernels.promptOnce at `rows` rows on `sms` SMs.
pub fn onceFits(blocks: u32, rows: u32, sms: u32) bool {
    if (rows < once_rows or blocks == 0 or sms == 0) return false;
    const w256 = (@as(u64, blocks) * ((rows + 255) / 256) + sms - 1) / sms;
    const w128 = (@as(u64, blocks) * ((rows + 127) / 128) + sms - 1) / sms;
    return 3 * w256 < 2 * w128;
}

/// Narrow-driver segment for plain8 at 5..16 rows where whole-CTA splitting differs from 1..4 rows, else null.
pub fn narrowRows(seg: Seg, code: Code, sms: u32) ?Seg {
    if (code != .plain8) return null;
    const kt: u32 = @intCast(seg.kt);
    const nb: u32 = @intCast(@divExact(seg.n128, 128));
    const whole = @max(1, kt / host.narrow_cta_kts);
    var s = seg;
    _ = host.planNarrowSplits((&s)[0..1], host.narrowSplitsUpTo(kt, nb, sms, code, @min(whole, host.narrowSplitsMost(kt, nb, sms))));
    return if (s.nks == seg.nks and s.kts == seg.kts) null else s;
}

fn narrowBlocks(segs: []const Seg) u32 {
    if (segs.len != 1) return 0;
    const nb: u32 = @intCast(@divExact(segs[0].n128, 128));
    return if (nb > narrow_blocks_cap) 0 else nb;
}

/// One-wave split count for narrow single-segment launches on `ntx` decode instance (0: keep default plan).
pub fn waveSplit(k: *const Kernels, segs: []const Seg, code: Code, ntx: u32) u32 {
    const nb = narrowBlocks(segs);
    if (nb == 0) return 0;
    const sh = k.splitShape(code, ntx);
    const f = @min(sh.slots / nb, @as(u32, @intCast(segs[0].kt)) / sh.min_kts);
    return if (f > @as(u32, @intCast(segs[0].nks))) f else 0;
}

/// Forced split count for 1..4 row wideSplit on narrow single-segment launches (0: keep default plan).
pub fn wideSplit(segs: []const Seg, sms: u32) u32 {
    const nb = narrowBlocks(segs);
    if (nb == 0) return 0;
    return (2 * sms + nb - 1) / nb;
}

/// Compute per-row value sums (int32 [rows128(m.n)]) into `dst` using all-ones int8 row `ones` (pitch rowPitch(m.k)).
pub fn rowSumsInto(s: Stream, k: *const Kernels, ones: u64, m: host.Matrix, dst: u64) !void {
    if (!m.code.hasVsum()) return error.FitqShape;
    const ldx = host.rowPitch(m.k);
    var seg = [1]Seg{try host.segment(m, .{ .xq = ones, .ldx = ldx, .amax = dst, .sum = dst }, .{ .y = dst, .ldo = m.n, .acc = dst, .cnt = dst })};
    _ = host.plan(&seg, k.sms, 1);
    try k.decodeSums(s, m.code, &seg, 1);
}

/// Allocate and compute a standalone vsum DeviceBuffer for matrix `m` (caller owns the returned buffer).
pub fn rowSums(d: *const Driver, s: Stream, k: *const Kernels, m: host.Matrix) !DeviceBuffer {
    var v = try DeviceBuffer.alloc(d, host.rows128(m.n) * 4);
    errdefer v.free();
    var ones = try DeviceBuffer.alloc(d, host.rowPitch(m.k));
    defer ones.free();
    try ones.fill8(1, s.handle);
    try rowSumsInto(s, k, ones.ptr, m, v.ptr);
    try s.synchronize();
    return v;
}

const Tab = [host.seg_tab]Seg;

/// One planned launch inside a Table.
pub const Launch = struct {
    segs_dev: u64,
    nseg: u32,
    blocks: u32,
    code: Code,
    k: u32,
    k_most: u32,
    rot_in: u32,
    isign: u64,
    produce: bool,
    tab: u32,
    wide: ?u32 = null,
    mid: ?u32 = null,
    wide16: ?u32 = null,
    p4_mid: ?u32 = null,
    p4_wide16: ?u32 = null,
    narrow: bool = false,
    narrow_seg: Seg = undefined,
    narrow_from: u32 = 1,
    narrow_seg5: ?Seg = null,
    vs: ?[host.seg_tab]u64 = null,
    /// Original member indices in Table.call for each segment slot (used by dynamic-output overrides).
    member_idx: [host.seg_tab]u8 = @splat(0),

    pub fn decodeTab(l: *const Launch, rows: u32) u32 {
        if (rows <= wide_rows) return l.wide orelse l.tab;
        if (rows <= 8) return (if (p4On()) l.p4_mid else null) orelse l.mid orelse l.tab;
        return (if (p4On()) l.p4_wide16 else null) orelse l.wide16 orelse l.tab;
    }
};

/// A planned dense projection call: up to `most` launches plus the original Call for baseline A/B mode.
pub const Table = struct {
    l: [most]Launch = undefined,
    count: u8 = 0,
    call: Call = .{},

    /// Returns the sole Launch when a fused producer (e.g. fitq_fuse.norm/act) can feed `d` at `rot_in` directly.
    pub fn fedLaunch(t: *const Table, d: u32, rot_in: u32) ?Launch {
        if (t.count != 1 or !t.l[0].produce or t.l[0].k != d or t.l[0].rot_in != rot_in) return null;
        return t.l[0];
    }
};

const Key = struct { w: u64, out: u64 };

/// Reusable FITQ dense projection scratch and pre-planned segment tables (100% CUDA-graph-safe on decode).
pub const Kit = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    cap: u32,
    work: ?DeviceBuffer = null,
    once: ?DeviceBuffer = null,
    x: host.Rows = .{ .xq = 0, .ldx = 0, .amax = 0, .sum = 0 },
    acc0: u64 = 0,
    cnt0: u64 = 0,
    rot_spread: u64 = 0,
    tail_done: u64 = 0, // ActRot arrival counter (zero between launches)
    tabs: std.ArrayList(Tab) = .empty,
    tables: std.ArrayList(Table) = .empty,
    map: std.AutoHashMapUnmanaged(Key, usize) = .empty,

    /// Plan all `calls` for passes up to `cap` rows, allocating one zeroed work buffer and optional promptOnce scratch.
    pub fn init(gpa: std.mem.Allocator, d: *const Driver, k: *const Kernels, cap: u32, calls: []const Call) !Kit {
        var kit: Kit = .{ .gpa = gpa, .d = d, .cap = cap };
        errdefer kit.deinit();
        if (calls.len == 0 or cap == 0) return kit;

        var k_most: u32 = 0;
        var acc_most: usize = 0;
        var cnt_most: usize = 0;
        var nacc_most: usize = 0;
        var seg_bytes: usize = 0;
        const sms = k.sms;
        for (calls) |c| {
            var acc: usize = 0;
            var cnt: usize = 0;
            var nacc: usize = 0;
            for (c.ms[0..c.n]) |mat| {
                k_most = @max(k_most, mat.m.k);
                acc += aligned(host.accBytes(mat.m.n));
                cnt += aligned(host.countBytes(mat.m.n));
                const nb = host.rows128(mat.m.n) / 128;
                if (k.narrowFits(nb, 1) and host.narrowFrom(mat.m.code) != null) {
                    nacc += aligned(host.narrowAccBytes(mat.m.n, host.narrowSplitsMost((mat.m.k + 63) / 64, nb, sms)));
                }
            }
            acc_most = @max(acc_most, acc);
            cnt_most = @max(cnt_most, cnt);
            nacc_most = @max(nacc_most, nacc);
            seg_bytes += aligned(c.n * @sizeOf(Seg));
        }
        if (k_most == 0) return kit;

        const rows_bytes = aligned(fitq.rowsBytes(cap, k_most));
        const total = rows_bytes + acc_most + cnt_most + aligned(host.rot_spread_bytes) + nacc_most + seg_bytes + 256;
        const work = try DeviceBuffer.alloc(d, @max(total, 256));
        kit.work = work;
        try work.fill8(0, null);

        const ldx = host.rowPitch(k_most);
        kit.x = .{ .xq = work.ptr, .ldx = ldx, .amax = work.ptr + @as(usize, cap) * ldx, .sum = work.ptr + @as(usize, cap) * ldx + @as(usize, cap) * 4 };
        kit.acc0 = work.ptr + rows_bytes;
        kit.cnt0 = kit.acc0 + acc_most;
        kit.rot_spread = kit.cnt0 + cnt_most;
        const nacc0 = kit.rot_spread + aligned(host.rot_spread_bytes);
        var seg_at = nacc0 + nacc_most;
        kit.tail_done = nacc0 + nacc_most + seg_bytes;

        var once_most: usize = 0;
        try kit.tables.ensureTotalCapacity(gpa, calls.len);
        for (calls) |c| {
            const t = try kit.planCall(k, c, work, kit.acc0, kit.cnt0, nacc0, &seg_at);
            const call_cap = if (c.max_rows > 0) @min(c.max_rows, cap) else cap;
            if (call_cap >= 384) for (t.l[0..t.count]) |l| {
                if (l.code != .plain8 and (onceFits(l.blocks, call_cap, sms) or (p4On() and onceCompactFits(l.blocks, call_cap))))
                    once_most = @max(once_most, host.onceBytes(l.blocks, l.k_most));
            };
            const idx = kit.tables.items.len;
            kit.tables.appendAssumeCapacity(t);
            if (c.n > 0) {
                const key: Key = .{ .w = c.ms[0].m.w, .out = c.outs[0] };
                if (!kit.map.contains(key)) try kit.map.put(gpa, key, idx);
            }
        }
        if (once_most > 0) kit.once = try DeviceBuffer.alloc(d, once_most);
        return kit;
    }

    pub fn deinit(kit: *Kit) void {
        if (kit.once) |*b| b.free();
        if (kit.work) |*b| b.free();
        kit.map.deinit(kit.gpa);
        kit.tables.deinit(kit.gpa);
        kit.tabs.deinit(kit.gpa);
        kit.* = undefined;
    }

    /// Look up a planned Table by its first matrix pointer and planned output pointer.
    pub fn table(kit: *const Kit, w: u64, out: u64) !*const Table {
        const idx = kit.map.get(.{ .w = w, .out = out }) orelse return error.FitqShape;
        return &kit.tables.items[idx];
    }

    /// Direct handle to planned table `index` (same order as `calls` passed to `init`).
    pub fn at(kit: *const Kit, index: usize) *const Table {
        return &kit.tables.items[index];
    }

    /// Execute `t` using its planned output pointers and strides.
    pub fn run(kit: *const Kit, s: Stream, k: *const Kernels, t: *const Table, in: u64, rows: u32) !void {
        return kit.runInto(s, k, t, in, null, null, rows);
    }

    /// Execute `t`, optionally overriding output pointers `outs[0..t.call.n]` and/or `ldo[0..t.call.n]`.
    pub fn runInto(kit: *const Kit, s: Stream, k: *const Kernels, t: *const Table, in: u64, outs: ?[]const u64, ldo: ?[]const u32, rows: u32) !void {
        if (rows == 0) return;
        if (rows > kit.cap) return error.FitqShape;
        if (outs) |o| if (o.len != t.call.n) return error.FitqShape;
        if (ldo) |l| if (l.len != t.call.n) return error.FitqShape;
        if (!optOn()) return kit.runBaseline(s, k, t, in, outs, ldo, rows);
        for (t.l[0..t.count], 0..) |*l, li| {
            if (l.produce) {
                const shared_next = (li + 1 < t.count and !t.l[li + 1].produce);
                if (rows == 1 and !shared_next and l.rot_in == 2048 and (l.k == 2048 or l.k == 4096) and l.isign != 0) {
                    if (try kit.tryExecRotDecodeM1(s, k, l, in, outs, ldo)) continue;
                }
                if (rows == 1 and !shared_next and l.rot_in == 256 and l.k == 256 and l.code == .plain8 and l.isign != 0 and l.narrow and 1 >= l.narrow_from) {
                    var ns = l.narrow_seg;
                    const mi = l.member_idx[0];
                    if (outs) |o| ns.out = o[mi];
                    if (ldo) |ld| ns.ldo = @intCast(ld[mi]);
                    if (try k.p5k.tryLaunchRot256NarrowPlain8(s, ns, in, l.isign)) continue;
                }
                if (l.rot_in == 2048 and l.k == 4096 and l.isign != 0) {
                    try k.p5k.produce2048_4k(s, in, l.k, l.isign, kit.x, rows);
                } else {
                    try k.produce(s, in, l.k, l.k, l.rot_in, l.isign, 0, 0, kit.x, rows, kit.rot_spread);
                }
            }
            try kit.execLaunch(s, k, l, outs, ldo, rows);
        }
    }

    /// One token: hyper-connection down-projection `down` (into `out`) whose last CTA also applies the S = 4 HC
    /// activation (into `low`) and rot_256_8's rotation and quantization into `kit.x`, the row `up`'s launch reads
    /// (runFed). False (nothing launched) when the shapes or kernels do not fit.
    pub fn runDownActRot(kit: *const Kit, s: Stream, k: *const Kernels, down: *const Table, in: u64, out: u64, ldo: u32, up: *const Table, low: u64) !bool {
        const mode = k.p5k.actRotMode();
        if (!optOn() or kit.tail_done == 0 or mode == 0) return false;
        if (down.count != 1 or up.count != 1 or down.call.n != 1 or up.call.n != 1) return false;
        const l = &down.l[0];
        const lu = &up.l[0];
        if (!l.produce or l.code != .plain8 or !l.narrow or l.narrow_from > 1 or l.narrow_seg.n != 256 or l.narrow_seg.tok_in != 0) return false;
        if (l.rot_in == 2048 or l.rot_in == 256 or l.isign == 0) return false; // runInto's own fused producers
        if (!lu.produce or lu.code != .plain8 or lu.rot_in != 256 or lu.k != 256 or lu.isign == 0 or low % 16 != 0 or out % 16 != 0) return false;
        try k.produce(s, in, l.k, l.k, l.rot_in, l.isign, 0, 0, kit.x, 1, kit.rot_spread);
        var ns = l.narrow_seg;
        ns.out = out;
        ns.ldo = @intCast(ldo);
        const ar: fitq.p5.Kernels.ActRot = .{ .isign = lu.isign, .xq = kit.x.xq, .xamax = kit.x.amax, .xsum = kit.x.sum, .done = kit.tail_done, .y = low, .nblk = @divExact(ns.n128, 128) };
        if (mode == 1) {
            try k.p5k.launchNarrowActRot(s, ns, ar);
        } else {
            try kit.execLaunch(s, k, l, &.{out}, &.{ldo}, 1);
            try k.p5k.launchActRot256(s, out, ar);
        }
        return true;
    }

    /// Execute a single launch whose producer rows were already written into `kit.x` (e.g. by fitq_fuse.norm/act).
    pub fn runFed(kit: *const Kit, s: Stream, k: *const Kernels, l: *const Launch, outs: ?[]const u64, ldo: ?[]const u32, rows: u32) !void {
        if (rows == 0) return;
        if (rows > kit.cap) return error.FitqShape;
        try kit.execLaunch(s, k, l, outs, ldo, rows);
    }

    fn patchSegs(base: []const Seg, l: *const Launch, outs: ?[]const u64, ldo: ?[]const u32, dst: *Tab) []const Seg {
        if (outs == null and ldo == null) return base;
        for (base, 0..) |sg, i| {
            var patched = sg;
            const mi = l.member_idx[i];
            if (outs) |o| patched.out = o[mi];
            if (ldo) |ld| patched.ldo = @intCast(ld[mi]);
            dst[i] = patched;
        }
        return dst[0..base.len];
    }

    fn tryExecRotDecodeM1(kit: *const Kit, s: Stream, k: *const Kernels, l: *const Launch, in: u64, outs: ?[]const u64, ldo: ?[]const u32) !bool {
        var tmp: Tab = undefined;
        const p5_skip_narrow = fitq.p5.on() and (l.code == .t5 or l.code == .t6);
        const skip_narrow = p5_skip_narrow or (p4On() and l.blocks > narrow_blocks_cap and l.code.fq10());
        if (l.narrow and !skip_narrow and 1 >= l.narrow_from) {
            if (l.code == .plain8 and l.k == 4096) {
                var ns = l.narrow_seg;
                const mi = l.member_idx[0];
                if (outs) |o| ns.out = o[mi];
                if (ldo) |ld| ns.ldo = @intCast(ld[mi]);
                return k.p5k.tryLaunchRotNarrowPlain8M1(s, ns, in, l.isign);
            }
            if (!(l.code == .plain8 and l.k == 2048)) return false;
        }
        const segs = patchSegs(kit.tabs.items[l.decodeTab(1)][0..l.nseg], l, outs, ldo, &tmp);
        if (l.code == .plain8 and l.k == 2048) {
            return k.p5k.tryLaunchRotSkPlain8M1(s, segs, in, l.isign);
        }
        if (l.code == .t4 or l.code == .t5 or l.code == .t6) {
            return k.p5k.tryLaunchRotSkT56M1(s, l.code, segs, in, l.isign);
        }
        return false;
    }

    fn execLaunch(kit: *const Kit, s: Stream, k: *const Kernels, l: *const Launch, outs: ?[]const u64, ldo: ?[]const u32, r: u32) !void {
        var tmp: Tab = undefined;
        if (r > decode_chunk_rows) {
            const segs = patchSegs(kit.tabs.items[l.tab][0..l.nseg], l, outs, ldo, &tmp);
            const capturing = (outs != null or ldo != null) and capture_scope.active(kit.d, copy_source.current());
            if (k.promptCompactFits()) {
                // For long prompts (rows >= 384) outside CUDA graph capture, pre-decoded promptOnce reuses decoded weights across >= 3 token tiles.
                const want_once = onceFits(l.blocks, r, k.sms) or (p4On() and onceCompactFits(l.blocks, r));
                if (!capturing and l.code != .plain8 and want_once) if (kit.once) |tab| {
                    if (host.onceBytes(l.blocks, l.k_most) <= tab.len) {
                        if (outs != null or ldo != null) try copy_source.enqueue(kit.d, l.segs_dev, std.mem.sliceAsBytes(segs), s);
                        return k.promptOnce(s, l.code, l.segs_dev, l.nseg, l.blocks, r, tab.ptr, l.k_most);
                    }
                };
                // 4-warp 128x64 Direct/Split-K for 65..128 rows (100% CUDA-graph safe, 0 HtoD, 1.13x-1.72x faster).
                if (try k.p5k.tryLaunchPre4w64(s, l.code, segs, l.blocks, l.k_most, r)) return;
                // Direct-from-sW Split-K and 8w 2x4 IMMA taking SegTab by value: 100% CUDA-graph capturable, 0 HtoD, 0 predec1w!
                if (fitq.p5.rf.preDirectSkOk(l.blocks, l.k_most, r, k.sms)) {
                    if (try k.p5k.rfk.tryLaunchPreDirectSkW3(s, l.code, segs, l.blocks, l.k_most, r)) return;
                }
                return k.p5k.rfk.launchPreDirectW3(s, l.code, 0, segs, l.blocks, r);
            }
            if (!capturing and k.promptFits()) {
                if (outs != null or ldo != null) try copy_source.enqueue(kit.d, l.segs_dev, std.mem.sliceAsBytes(segs), s);
                if (onceFits(l.blocks, r, k.sms)) if (kit.once) |tab| {
                    if (host.onceBytes(l.blocks, l.k_most) <= tab.len)
                        return k.promptOnce(s, l.code, l.segs_dev, l.nseg, l.blocks, r, tab.ptr, l.k_most);
                };
                return k.prompt(s, l.code, l.segs_dev, l.nseg, l.blocks, r);
            }
            // Fallback for GPUs without 66/144 KiB opt-in shared memory: chunked decode in <= verify_rows steps.
            return kit.decodeChunked(s, k, l, outs, ldo, r);
        }
        if (r > host.decode_rows) {
            const segs = patchSegs(kit.tabs.items[l.tab][0..l.nseg], l, outs, ldo, &tmp);
            if (r > 32) {
                if (try k.p5k.tryLaunchPre4w64(s, l.code, segs, l.blocks, l.k_most, r)) return;
            } else {
                if (try k.p5k.tryLaunchPre4w32(s, l.code, segs, l.blocks, l.k_most, r)) return;
            }
            return k.decode(s, l.code, segs, r);
        }
        if (r >= 2 and (l.code == .t5 or l.code == .t6)) {
            const segs_tab = patchSegs(kit.tabs.items[l.tab][0..l.nseg], l, outs, ldo, &tmp);
            if (try k.p5k.tryLaunchPre4w16(s, l.code, segs_tab, l.blocks, l.k_most, r)) return;
        }
        const p5_skip_narrow = fitq.p5.on() and (l.code == .t5 or l.code == .t6) and r <= 8;
        const skip_narrow = p5_skip_narrow or (p4On() and l.blocks > narrow_blocks_cap and l.code.fq10());
        if (l.narrow and !skip_narrow and r >= l.narrow_from) {
            var ns = if (r > wide_rows) l.narrow_seg5 orelse l.narrow_seg else l.narrow_seg;
            const mi = l.member_idx[0];
            if (outs) |o| ns.out = o[mi];
            if (ldo) |ld| ns.ldo = @intCast(ld[mi]);
            return k.decodeNarrow(s, l.code, ns, r);
        }
        const segs = patchSegs(kit.tabs.items[l.decodeTab(r)][0..l.nseg], l, outs, ldo, &tmp);
        if (l.vs) |*vs| {
            const p4_u4v = if (p4On())
                (l.code.fq10() and r <= 4) or (l.code == .t4 and r <= 8 and l.blocks <= narrow_blocks_cap)
            else
                ((l.code == .t4 or l.code == .t3p5) and r <= 8) or (l.code.fq10() and r <= 4);
            if (p4_u4v) return k.decode4(s, l.code, segs, r, vs[0..l.nseg]);
        }
        try k.decode(s, l.code, segs, r);
    }

    fn decodeChunked(kit: *const Kit, s: Stream, k: *const Kernels, l: *const Launch, outs: ?[]const u64, ldo: ?[]const u32, r: u32) !void {
        const base = kit.tabs.items[l.tab][0..l.nseg];
        var done: u32 = 0;
        while (done < r) {
            const take: u32 = @min(r - done, fitq.verify_rows);
            var segs: Tab = undefined;
            for (base, 0..) |sg, i| {
                var sub = sg;
                const mi = l.member_idx[i];
                const out0 = if (outs) |o| o[mi] else sg.out;
                const ldo0: u32 = if (ldo) |ld| ld[mi] else @intCast(sg.ldo);
                sub.xq = sg.xq + @as(u64, done) * @as(u64, @intCast(sg.ldx));
                sub.xamax = sg.xamax + @as(u64, done) * 4;
                sub.xsum = sg.xsum + @as(u64, done) * 4;
                sub.out = out0 + @as(u64, done) * ldo0 * 2;
                sub.ldo = @intCast(ldo0);
                segs[i] = sub;
            }
            try k.decode(s, l.code, segs[0..l.nseg], take);
            done += take;
        }
    }

    /// Single-segment fallback for shapes outside the coalesced dense dispatch table.
    fn runBaseline(kit: *const Kit, s: Stream, k: *const Kernels, t: *const Table, in: u64, outs: ?[]const u64, ldo: ?[]const u32, rows: u32) !void {
        const c = t.call;
        for (0..c.n) |i| {
            const mat = c.ms[i];
            const out0 = if (outs) |o| o[i] else c.outs[i];
            const ldo0 = if (ldo) |ld| ld[i] else c.ldo[i];
            const pitch = host.rowPitch(mat.m.k);
            const xrows: host.Rows = .{ .xq = kit.x.xq, .ldx = pitch, .amax = kit.x.amax, .sum = kit.x.sum };
            try k.produce(s, in, mat.m.k, mat.m.k, mat.m.rot_in, mat.isign, 0, 0, xrows, rows, 0);
            var done: u32 = 0;
            while (done < rows) {
                const take: u32 = @min(rows - done, fitq.verify_rows);
                const sub: host.Rows = .{ .xq = xrows.xq + @as(u64, done) * pitch, .ldx = pitch, .amax = xrows.amax + @as(u64, done) * 4, .sum = xrows.sum + @as(u64, done) * 4 };
                var segs = [1]Seg{try host.segment(mat.m, sub, .{ .y = out0 + @as(u64, done) * ldo0 * 2, .ldo = ldo0, .acc = kit.acc0, .cnt = kit.cnt0 })};
                _ = host.plan(&segs, k.sms, 0);
                try k.decode(s, mat.m.code, &segs, take);
                done += take;
            }
        }
    }

    fn planCall(kit: *Kit, k: *const Kernels, c: Call, work: DeviceBuffer, acc0: u64, cnt0: u64, nacc0: u64, seg_at: *u64) !Table {
        var order: [most]usize = undefined;
        var sp: [most]Span = undefined;
        const count = spans(c, &order, &sp);
        var segs: [most]Seg = undefined;
        var acc = acc0;
        var cnt = cnt0;
        for (order[0..c.n], segs[0..c.n]) |i, *sg| {
            const m = c.ms[i].m;
            sg.* = try host.segment(m, kit.x, .{ .y = c.outs[i], .ldo = c.ldo[i], .acc = acc, .cnt = cnt });
            acc += aligned(host.accBytes(m.n));
            cnt += aligned(host.countBytes(m.n));
        }
        var vs: [most]u64 = undefined;
        for (order[0..c.n], vs[0..c.n]) |i, *v| v.* = c.ms[i].m.vsum;

        var nacc = nacc0;
        var t: Table = .{ .count = @intCast(count), .call = c };
        for (sp[0..count], t.l[0..count]) |s_span, *l| {
            const f = c.ms[order[s_span.at]];
            const own = segs[s_span.at..s_span.end];
            const p = host.plan(own, k.sms, 0);
            l.* = .{
                .segs_dev = seg_at.* + s_span.at * @sizeOf(Seg),
                .nseg = @intCast(own.len),
                .blocks = p.blocks,
                .code = f.m.code,
                .k = f.m.k,
                .k_most = f.m.k,
                .rot_in = f.m.rot_in,
                .isign = f.isign,
                .produce = s_span.produce,
                .tab = try kit.addTab(own),
            };
            for (order[s_span.at..s_span.end], 0..) |mi, j| {
                l.k_most = @max(l.k_most, c.ms[mi].m.k);
                l.member_idx[j] = @intCast(mi);
            }
            if (f.m.code.hasVsum() and std.mem.indexOfScalar(u64, vs[s_span.at..s_span.end], 0) == null) {
                var lv: [host.seg_tab]u64 = @splat(0);
                @memcpy(lv[0..own.len], vs[s_span.at..s_span.end]);
                l.vs = lv;
            }
            if (p.blocks > narrow_blocks_cap and p.blocks <= k.sms) {
                const kt: u32 = @intCast(own[0].kt);
                const s8: u32 = if (f.m.code == .t3p5 or f.m.code == .t4 or f.m.code == .t5) 3 * k.sms else 2 * k.sms;
                const s16: u32 = if (f.m.code == .plain8) 3 * k.sms else 2 * k.sms;
                if (host.bestWaveSplit(p.blocks, kt, s8)) |k8| l.p4_mid = try kit.addSplitTab(own, k.sms, k8);
                if (host.bestWaveSplit(p.blocks, kt, s16)) |k16| l.p4_wide16 = try kit.addSplitTab(own, k.sms, k16);
            }
            if (k.narrowFits(p.blocks, own.len) and host.narrowFrom(f.m.code) != null) {
                l.narrow_seg = own[0];
                _ = k.planNarrow((&l.narrow_seg)[0..1], f.m.code);
                const upgrade_p8_nks4 = (f.m.code == .plain8 and l.narrow_seg.kt == 64 and p.blocks * 4 <= k.sms and l.narrow_seg.nks < 4);
                if (upgrade_p8_nks4) _ = host.planNarrowSplits((&l.narrow_seg)[0..1], 4);
                l.narrow_seg.acc = nacc;
                nacc += aligned(host.narrowAccBytes(@intCast(l.narrow_seg.n), @intCast(l.narrow_seg.nks)));
                l.narrow_seg5 = if (upgrade_p8_nks4) null else narrowRows(l.narrow_seg, f.m.code, k.sms);
                l.narrow = true;
                l.narrow_from = host.narrowFrom(f.m.code).?;
                if (l.narrow_from == 1) continue;
            }
            for ([_]u32{ 1, 2 }) |ntx| {
                const fw = waveSplit(k, own, f.m.code, ntx);
                if (fw == 0) continue;
                const idx = try kit.addSplitTab(own, k.sms, fw);
                if (ntx == 1) l.mid = idx else l.wide16 = idx;
            }
            const force = wideSplit(own, k.sms);
            if (force == 0) continue;
            l.wide = try kit.addSplitTab(own, k.sms, force);
        }
        if (c.n > 0) {
            try work.upload(seg_at.* - work.ptr, std.mem.sliceAsBytes(segs[0..c.n]));
            seg_at.* += aligned(c.n * @sizeOf(Seg));
        }
        return t;
    }

    fn addSplitTab(kit: *Kit, own: []const Seg, sms: u32, force: u32) !u32 {
        var w: Tab = undefined;
        @memcpy(w[0..own.len], own);
        _ = host.plan(w[0..own.len], sms, force);
        return kit.addTab(w[0..own.len]);
    }

    fn addTab(kit: *Kit, segs: []const Seg) !u32 {
        var t: Tab = undefined;
        @memcpy(t[0..segs.len], segs);
        try kit.tabs.append(kit.gpa, t);
        return @intCast(kit.tabs.items.len - 1);
    }
};

fn testMat(code: Code, n: u32, k: u32, rot_in: u32, isign: u64, w: u64) Mat {
    return .{ .m = .{ .code = code, .w = w, .n = n, .k = k, .srow = 0x100, .rot_in = rot_in, .unit = 1.0 }, .isign = isign };
}

test "fitq_dense: Inkling 5-projection attention group shares 1 produce and fits in 1 launch at seg_tab=5" {
    const t = std.testing;
    var c: Call = .{};
    for ([_]u32{ 3072, 1024, 1024, 384, 3072 }, 0..) |n, i| {
        try c.add(testMat(.plain8, n, 2304, 256, 0x200, 0x1000 * (i + 1)), 0x8000 * (i + 1), n);
    }
    var order: [most]usize = undefined;
    var sp: [most]Span = undefined;
    try t.expectEqual(@as(usize, 1), spans(c, &order, &sp));
    try t.expectEqual(Span{ .at = 0, .end = 5, .produce = true }, sp[0]);
    try t.expectEqualSlices(usize, &.{ 0, 1, 2, 3, 4 }, order[0..5]);
    try c.add(testMat(.plain8, 256, 2304, 256, 0x200, 0x6000), 0x30000, 256);
    try t.expectEqual(@as(usize, 2), spans(c, &order, &sp));
    try t.expectEqual(Span{ .at = 5, .end = 6, .produce = false }, sp[1]);
}

test "fitq_dense: Nanbeige QKV and gate/up coalesce into 1 produce and 1 launch; distinct signs split produce" {
    const t = std.testing;
    var qkv: Call = .{};
    try qkv.add(testMat(.t6, 7168, 7168, 256, 0x400, 0x1000), 0x10000, 7168);
    try qkv.add(testMat(.t6, 1024, 7168, 256, 0x400, 0x2000), 0x20000, 1024);
    try qkv.add(testMat(.t6, 1024, 7168, 256, 0x400, 0x3000), 0x30000, 1024);
    var order: [most]usize = undefined;
    var sp: [most]Span = undefined;
    try t.expectEqual(@as(usize, 1), spans(qkv, &order, &sp));
    try t.expectEqual(Span{ .at = 0, .end = 3, .produce = true }, sp[0]);

    // Mixed signs (Inkling core layer: wq has sign A, wr+gate share sign B)
    var core: Call = .{};
    try core.add(testMat(.plain8, 3072, 2304, 256, 0x500, 0x1000), 0x10000, 3072);
    try core.add(testMat(.plain8, 384, 2304, 256, 0x600, 0x2000), 0x20000, 384);
    try core.add(testMat(.plain8, 3072, 2304, 256, 0x600, 0x3000), 0x30000, 3072);
    try t.expectEqual(@as(usize, 2), spans(core, &order, &sp));
    try t.expectEqual(Span{ .at = 0, .end = 1, .produce = true }, sp[0]);
    try t.expectEqual(Span{ .at = 1, .end = 3, .produce = true }, sp[1]);
}

test "fitq_dense: onceFits and wideSplit match 74-SM CMP 170HX rules" {
    const t = std.testing;
    try t.expect(!onceFits(344, 1023, 74) and onceFits(344, 1024, 74)); // Nanbeige gate+up (344 blocks)
    try t.expect(onceFits(56, 1024, 74) and onceFits(18, 1024, 74) and !onceFits(20, 1024, 74));
    var seg = [1]Seg{try host.segment(testMat(.plain8, 2304, 3072, 1024, 0x100, 0x1000).m, .{ .xq = 0x1000, .ldx = 3072, .amax = 0x2000, .sum = 0x3000 }, .{ .y = 0x4000, .ldo = 2304, .acc = 0x5000, .cnt = 0x6000 })};
    _ = host.plan(&seg, 74, 0);
    try t.expect(seg[0].units > 0 and wideSplit(&seg, 74) == 9 and narrowRows(seg[0], .t4, 74) == null);
}
