//! Python-compatible SSE: the head, data frames, typed event frames and [DONE].
const std = @import("std");
const json = @import("json");
const Conn = @import("http_conn.zig").Conn;
const output = @import("confidential_output.zig");
const Allocator = std.mem.Allocator;

/// 200 with text/event-stream; the connection closes after the stream.
pub fn open(conn: *Conn) error{Closed}!void {
    conn.startResponse(200, null) catch return error.Closed;
    conn.addHeader("Content-Type", "text/event-stream") catch return error.Closed;
    conn.addHeader("Cache-Control", "no-cache") catch return error.Closed;
    conn.addHeader("Connection", "close") catch return error.Closed;
    return conn.finish("");
}

/// ``data: {json}`` and a blank line, sent at once.
pub fn data(conn: *Conn, _: Allocator, payload: json.Value) error{Closed}!void {
    if (!conn.runtime_opt) {
        var frame = std.heap.ArenaAllocator.init(conn.gpa);
        defer frame.deinit();
        const a = frame.allocator();
        const text = json.stringify(a, try fixed(conn, a, payload), .{}) catch return error.Closed;
        return conn.writeAll(std.mem.concat(a, u8, &.{ "data: ", text, "\n\n" }) catch return error.Closed);
    }
    var buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&buf, conn.gpa);
    var frame = std.heap.ArenaAllocator.init(bfa.allocator());
    defer frame.deinit();
    const a = frame.allocator();
    const value = try fixed(conn, a, payload);
    var out: std.Io.Writer.Allocating = .init(a);
    out.writer.writeAll("data: ") catch return error.Closed;
    json.write(&out.writer, value, .{}) catch return error.Closed;
    out.writer.writeAll("\n\n") catch return error.Closed;
    return conn.writeAll(out.written());
}

/// An SSE comment line, which clients skip: it keeps a stream alive while nothing else is sent.
pub fn comment(conn: *Conn) error{Closed}!void {
    return conn.writeAll(": keepalive\n\n");
}

pub fn done(conn: *Conn) error{Closed}!void {
    return conn.writeAll("data: [DONE]\n\n");
}

/// ``event: KIND`` then its data line (Responses and Messages events).
pub fn event(conn: *Conn, _: Allocator, kind: []const u8, payload: json.Value) error{Closed}!void {
    if (!conn.runtime_opt) {
        var frame = std.heap.ArenaAllocator.init(conn.gpa);
        defer frame.deinit();
        const a = frame.allocator();
        const text = json.stringify(a, try fixed(conn, a, payload), .{}) catch return error.Closed;
        return conn.writeAll(std.fmt.allocPrint(a, "event: {s}\ndata: {s}\n\n", .{ kind, text }) catch return error.Closed);
    }
    var buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&buf, conn.gpa);
    var frame = std.heap.ArenaAllocator.init(bfa.allocator());
    defer frame.deinit();
    const a = frame.allocator();
    const value = try fixed(conn, a, payload);
    var out: std.Io.Writer.Allocating = .init(a);
    out.writer.print("event: {s}\ndata: ", .{kind}) catch return error.Closed;
    json.write(&out.writer, value, .{}) catch return error.Closed;
    out.writer.writeAll("\n\n") catch return error.Closed;
    return conn.writeAll(out.written());
}

/// Under --confidential, an error event's fixed parts and the request id (confidential_output.zig); others as given.
fn fixed(conn: *Conn, a: Allocator, payload: json.Value) error{Closed}!json.Value {
    var buf: [32]u8 = undefined;
    return output.event(a, payload, output.requestId(conn, &buf)) catch error.Closed;
}
