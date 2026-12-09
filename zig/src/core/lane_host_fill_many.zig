//! Several filling prompts' chunks in one backend call (TENSORFOLD_PREFILL_TOGETHER, lane_host_fill.zig).
const std = @import("std");
const lanes = @import("lanes");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const fill = @import("lane_host_fill.zig");
const load = @import("lane_host_load.zig");
const ends = @import("lane_host_end.zig");
const lane_trace = @import("lane_trace.zig");
const Engine = lanes.Engine;

/// Whether the lead's step may take other prompts' chunks along in one backend call.
pub fn wanted(h: *const LaneHost) bool {
    return h.share.together and h.core.fillsTogether() and h.filling.items.len > 1;
}

/// Gathers `lead` plus others of its size class (short with short, long with long) in fill preference order.
fn gather(h: *const LaneHost, lead: usize, out: *[Engine.max_together]*Job) usize {
    out[0] = h.filling.items[lead];
    var n: usize = 1;
    while (n < out.len) : (n += 1) {
        var best: ?*Job = null;
        for (h.filling.items) |j| {
            if (isIn(out[0..n], j) or fill.short(j) != fill.short(out[0])) continue;
            if (best == null or fill.better(h, j, best.?)) best = j;
        }
        out[n] = best orelse break;
    }
    return n;
}

fn isIn(jobs: []const *Job, job: *const Job) bool {
    for (jobs) |j| if (j == job) return true;
    return false;
}

/// After the call: a job that went through rows (or ended) starts its wait over, every other one's grows.
fn took(h: *const LaneHost, jobs: []const *Job, res: []const Engine.FillResult) void {
    for (h.filling.items) |j| {
        const stepped = for (jobs, res) |x, r| {
            if (x == j) break r.rows > 0 or r.done or r.err != null;
        } else false;
        j.fill_wait = if (stepped) 0 else j.fill_wait +| 1;
    }
}

/// One shared call over the lead's chunk and others: true when >=2 prompts ran, false falls back to solo fill.
pub fn step(h: *LaneHost, lead: usize) bool {
    var jobs: [Engine.max_together]*Job = undefined;
    const n = gather(h, lead, &jobs);
    if (n < 2) return false;
    var streams: [Engine.max_together]*lanes.Stream = undefined;
    var firsts: [Engine.max_together]bool = undefined;
    var hooks: [Engine.max_together]?lanes.backend.Committed = undefined;
    var res: [Engine.max_together]Engine.FillResult = undefined;
    var lines: [Engine.max_together]lane_trace.Event = undefined;
    for (jobs[0..n], 0..) |job, i| {
        job.reborrow();
        streams[i] = &job.stream;
        firsts[i] = !job.fill_began;
        hooks[i] = .{ .ptr = job, .call = LaneHost.firstCommitted };
        if (h.trace) |t| lines[i] = .fill(t, job.id, job.seq, if (firsts[i]) job.stream.cached else job.stream.fill_at.load(.monotonic));
    }
    // the call's time goes to the lead alone: the others' pending time would count the same pass again
    load.calling(h, jobs[0]);
    for (jobs[1..n]) |job| load.joined(job);
    h.core.fillStreamsCommitted(streams[0..n], firsts[0..n], hooks[0..n], fill.capRows(h, fill.remaining(h, jobs[0])), res[0..n]);
    took(h, jobs[0..n], res[0..n]); // before any job can end: a finished one is gone
    const batch_pub = h.runtime_opt;
    const prev_pub = h.defer_publish;
    if (batch_pub) h.defer_publish = true;
    defer h.defer_publish = prev_pub;
    var total_tokens: usize = 0;
    var decode_tokens: usize = 0;
    var need_pub = false;
    for (jobs[0..n], res[0..n], 0..) |job, r, i| {
        defer if (h.trace) |t| t.end(&lines[i]); // written last, after any completion
        if (r.rows > 0 or r.err != null or r.done) job.fill_began = true;
        if (r.err) |e| {
            if (h.trace != null) lines[i].failed(job.stream.fill_at.load(.monotonic));
            _ = switch (e) {
                error.Cancelled => h.cancel(job),
                error.LaneMemory => blk: {
                    fill.unfill(h, job);
                    break :blk ends.requeue(h, job);
                },
                else => ends.dropFailed(h, job, e),
            };
            continue;
        }
        if (r.rows == 0 and !r.done) continue; // the call's rows were spent before it
        if (firsts[i] and fill.restoreSettled(&job.stream)) job.reported();
        load.progress(h, job);
        if (batch_pub) need_pub = true else @import("lane_host_status.zig").publish(h);
        if (h.trace != null) lines[i].rows_to = if (r.done) job.stream.prompt_len else job.stream.fill_at.load(.monotonic);
        if (!r.done) continue;
        fill.unfill(h, job);
        h.prefilled(job, job.began);
        if (job.request.promptOnly()) {
            _ = @import("lane_prompt_only.zig").complete(h, job, if (h.trace != null) &lines[i].ok else null);
            continue;
        }
        if (!batch_pub) {
            _ = h.deliver(job);
            continue;
        }
        const d = h.sendDeferred(job);
        total_tokens += d.total;
        decode_tokens += d.decode;
        if (job.stream.finished) {
            h.remove(job);
            @import("lane_host_status.zig").noteDecodedBatch(h, total_tokens, decode_tokens, true);
            total_tokens = 0;
            decode_tokens = 0;
            need_pub = false;
            h.finishStream(job);
        }
    }
    if (batch_pub and (total_tokens > 0 or need_pub)) @import("lane_host_status.zig").noteDecodedBatch(h, total_tokens, decode_tokens, true);
    return true;
}
