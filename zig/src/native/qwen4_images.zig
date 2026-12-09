//! Qwen4's images through the shared Qwen-VL tower: rows encoded on the device, handed to the prompt pass on the host.
const std = @import("std");
const C = @import("cuda");
const L = @import("lanes");
const shared = @import("qwen_vision");
pub const Limits = shared.media.Limits;

/// One prompt's image rows as the Qwen4 prompt pass reads them: `src[row]` names a feature row or -1 for text.
pub const Rows = struct {
    a: std.mem.Allocator,
    feats: []u16,
    src: []i32,
    pos: []i32,
    delta: i32,
    width: usize,
    pub fn deinit(r: *Rows) void {
        r.a.free(r.feats);
        r.a.free(r.src);
        r.a.free(r.pos);
    }
};

pub const Vision = struct {
    pub const template_wraps = true;
    a: std.mem.Allocator,
    io: std.Io,
    d: *const C.Driver,
    s: C.Stream,
    tower: *shared.Tower,
    settings: shared.Settings,
    limits: Limits,
    marks: struct { open: u32, image: u32, close: u32 },
    mark_ids: [3]u32,

    /// `dir` holds config.json and the processor files; `weights` the tower's safetensors (names under model.visual.).
    pub fn open(a: std.mem.Allocator, io: std.Io, d: *const C.Driver, s: C.Stream, dir: []const u8, weights: []const u8, width: usize, limits: Limits) !*Vision {
        try shared.media.checkLimits(limits);
        const settings = (try shared.Settings.read(a, io, dir)) orelse return error.NoVisionTower;
        const c = settings.tower;
        if (c.out_hidden != width) return error.BadVisionWidth;
        const v = try a.create(Vision);
        errdefer a.destroy(v);
        const t = try shared.Tower.load(a, io, d, s, weights, c);
        v.* = .{ .a = a, .io = io, .d = d, .s = s, .tower = t, .settings = settings, .limits = limits, .marks = .{ .open = c.vision_start, .image = c.image_token, .close = c.vision_end }, .mark_ids = .{ c.vision_start, c.image_token, c.vision_end } };
        return v;
    }
    pub fn deinit(v: *Vision) void {
        v.tower.deinit();
        v.a.destroy(v);
    }
    pub fn prepare(v: *Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !struct {
        pixels: []f32,
        gh: u32,
        gw: u32,
        tokens: u32,
        hash: u64,
    } {
        if (max_tokens == 0 or max_tokens > v.limits.image_tokens) return error.BadImageLimits;
        const p = try v.settings.prepare(v.io, a, bytes, max_tokens);
        return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
    }
    /// The prompt's image rows on the host; images ending by `from` are rows a kept state already holds.
    pub fn rows(v: *Vision, a: std.mem.Allocator, ids: []const u32, images: []const L.stream.Image, from: usize) !Rows {
        var plan = try shared.media.placeholders(a, v.settings.tower, ids, images, v.limits);
        defer plan.deinit();
        const width = v.settings.tower.out_hidden;
        const feats = try a.alloc(u16, plan.rows * width);
        errdefer a.free(feats);
        @memset(feats, 0);
        var dev = try C.DeviceBuffer.alloc(v.d, plan.rows * width * 2);
        defer dev.free();
        var row: usize = 0;
        for (images) |im| {
            if (@as(usize, im.at) + im.tokens > from) try v.tower.encode(im.pixels, &.{.{ .h = im.gh, .w = im.gw }}, dev.ptr + row * width * 2);
            row += im.tokens;
        }
        try v.s.synchronize();
        try dev.download(0, std.mem.sliceAsBytes(feats));
        // TF_QWEN4_DUMP_IMAGE=<base>: the first image's patches, grid and rows, for checking the tower against a reference.
        if (std.c.getenv("TF_QWEN4_DUMP_IMAGE")) |z| if (images.len > 0) {
            const base = std.mem.span(z);
            var name: [512]u8 = undefined;
            const im = images[0];
            const cwd = std.Io.Dir.cwd();
            cwd.writeFile(v.io, .{ .sub_path = std.fmt.bufPrint(&name, "{s}.pix", .{base}) catch base, .data = std.mem.sliceAsBytes(im.pixels) }) catch {};
            cwd.writeFile(v.io, .{ .sub_path = std.fmt.bufPrint(&name, "{s}.feat", .{base}) catch base, .data = std.mem.sliceAsBytes(feats[0 .. @as(usize, im.tokens) * width]) }) catch {};
            var text: [64]u8 = undefined;
            cwd.writeFile(v.io, .{ .sub_path = std.fmt.bufPrint(&name, "{s}.txt", .{base}) catch base, .data = std.fmt.bufPrint(&text, "{d} {d} {d}", .{ im.gh, im.gw, im.tokens }) catch "" }) catch {};
        };
        const src = try a.dupe(i32, plan.src);
        errdefer a.free(src);
        const pos = try a.dupe(i32, plan.pos);
        return .{ .a = a, .feats = feats, .src = src, .pos = pos, .delta = plan.delta, .width = width };
    }
    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.BadImageLimits, error.BadImageCount => "image count or row budget exceeds the configured limits",
            error.BadImageGrid, error.BadImagePatches, error.BadImagePlaceholders => "image rows do not match the prompt placeholders",
            error.NoVisionTower => "this Qwen4 checkpoint has no vision tower beside it",
            error.BadVisionWidth, error.UnsupportedQwenVision => "unsupported Qwen4 Qwen-VL tower configuration",
            else => null,
        };
    }
};
