//! Non-blocking socket write fast path (B7) and single-binary TF_RUNTIME_OPT toggle for server paths.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const posix = platform.posix;

/// Whether runtime serving optimizations (B4/B5/B6/B7) are enabled; unset or non-"0" defaults on.
pub fn enabled() bool {
    const raw = platform.environment.rawText("TF_RUNTIME_OPT") orelse return true;
    return !std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "0");
}

/// Writes `data` trying non-blocking sendto first, polling only when the send buffer is full (or non-socket fd).
pub fn writeAll(fd: posix.socket_t, write_ms: i32, data: []const u8) error{Closed}!void {
    if (comptime platform.windows) return writePolled(fd, write_ms, data);
    const nosig: u32 = if (comptime builtin.os.tag == .linux) posix.MSG.NOSIGNAL else 0;
    const flags: u32 = posix.MSG.DONTWAIT | nosig;
    var sent: usize = 0;
    while (sent < data.len) {
        const rc = posix.system.sendto(fd, data[sent..].ptr, data.len - sent, flags, null, 0);
        switch (posix.errno(rc)) {
            .SUCCESS => {
                if (rc == 0) return error.Closed;
                sent += @intCast(rc);
            },
            .AGAIN => {
                var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.OUT, .revents = 0 }};
                const ready = posix.poll(&fds, write_ms) catch return error.Closed;
                if (ready == 0) return error.Closed;
            },
            .INTR => {},
            .NOTSOCK => return writePolled(fd, write_ms, data[sent..]),
            else => return error.Closed,
        }
    }
}

fn writePolled(fd: posix.socket_t, write_ms: i32, data: []const u8) error{Closed}!void {
    var sent: usize = 0;
    while (sent < data.len) {
        var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.OUT, .revents = 0 }};
        const ready = posix.poll(&fds, write_ms) catch return error.Closed;
        if (ready == 0) return error.Closed;
        const rc = posix.system.write(fd, data[sent..].ptr, data.len - sent);
        switch (posix.errno(rc)) {
            .SUCCESS => {
                if (rc == 0) return error.Closed;
                sent += @intCast(rc);
            },
            .AGAIN, .INTR => {},
            else => return error.Closed,
        }
    }
}
