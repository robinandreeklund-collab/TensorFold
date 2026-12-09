//! tensorfold-native som DLL (tvillingen): samma server som tensorfold-native.exe, men startad i en annan process
//! (Python), så att hjärnan delar CUDA-kontext med röst och ansikte i stället för att Windows tidsdelar kortet.
//!   tf_main(L"tensorfold-native serve <modell> --port 1234 ...")  blockerar tills servern stängs; kör i en tråd.
//! Miljövariablerna läses ur processens miljö (os.environ i Python före anropet).
const std = @import("std");
const server = @import("main.zig");

pub const serves = server.serves;
pub const std_options = server.std_options;
pub const tf_metal4 = server.tf_metal4;

/// Kommandoraden som i Windows (WTF-16, första ordet = programnamnet). Returnerar serverns slutkod.
export fn tf_main(cmdline: [*:0]const u16) callconv(.c) c_int {
    const args: std.process.Args.Vector = std.mem.span(cmdline);
    const gpa = std.heap.c_allocator;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var threaded: std.Io.Threaded = .init(gpa, .{
        .argv0 = .init(.{ .vector = args }),
        .environ = .{ .block = .global },
    });
    defer threaded.deinit();
    var environ_map = std.process.Environ.createMap(.{ .block = .global }, gpa) catch return 70;
    defer environ_map.deinit();
    const preopens = std.process.Preopens.init(arena.allocator()) catch return 71;
    const rc = server.main(.{
        .minimal = .{ .args = .{ .vector = args }, .environ = .{ .block = .global } },
        .arena = &arena,
        .gpa = gpa,
        .io = threaded.io(),
        .environ_map = &environ_map,
        .preopens = preopens,
    }) catch |e| {
        std.log.err("tf_main: {t}", .{e});
        return 1;
    };
    return rc;
}

/// Lever DLL:en? (för ctypes-test)
export fn tf_version() callconv(.c) c_int {
    return 1;
}
