//! Single-binary toggle TF_RUNTIME_OPT (unset or 1: enabled; 0: baseline) for runtime serving optimizations.
const std = @import("std");

/// Whether runtime serving optimizations (B4/B5/B6/B7) are enabled; unset or non-"0" defaults on.
pub fn enabled() bool {
    const raw = @import("sys").environment.rawText("TF_RUNTIME_OPT") orelse return true;
    return !std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "0");
}
