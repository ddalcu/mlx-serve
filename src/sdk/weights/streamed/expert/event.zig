//! MLX side of the streamer's event gate, through the process's `HostGpu` (`sdk/host_process.zig`).
//! A gated wave reads slot arrays through `wait` aliases: on a GPU stream the
//! command buffer waits for the pool to hand the event the gate's value, so the
//! waves are committed before their bytes land; on a CPU stream a host event
//! holds the evaluating thread. Inference thread only, like every MLX call.
//! A refusal's reason is in the host's log.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const host = @import("../../../host.zig");
const abi = host.abi;

fn gpu() ?*const abi.HostGpu {
    return (host.Host.process() catch return null).gpu();
}

/// An event the pool signals: `id` names it to `wait`, `object` is what the
/// pool's event class is armed with (the id<MTLSharedEvent>, or the word).
pub const Event = struct { id: i32, object: u64 };

/// An MTLSharedEvent on MLX's GPU device, at value 0. Creates the Metal device.
pub fn createMetal() !Event {
    const g = gpu() orelse return error.EventUnavailable;
    var ev: abi.Event = .{};
    if (!g.event_metal(g.ctx, 0, &ev).isOk()) return error.EventUnavailable;
    return .{ .id = ev.id, .object = ev.object };
}

/// A host event over the stream's word (Stream.eventWord), for CPU streams.
pub fn createHost(word: *i64, timeout_ns: i64) !Event {
    const g = gpu() orelse return error.EventUnavailable;
    var ev: abi.Event = .{};
    if (!g.event_host(g.ctx, word, timeout_ns, &ev).isOk()) return error.EventUnavailable;
    return .{ .id = ev.id, .object = ev.object };
}

/// `outs[i]` alias `xs[i]`; nothing reads them before the event reaches
/// `value`. `deps` only order the wait (after them); `track_inputs` orders it
/// after the producers of `xs` (only for GPU-produced inputs). `outs` are fresh
/// handles (`mlx_array_new`): the shim assigns each alias into its handle.
pub fn wait(xs: []const mlx.mlx_array, event: Event, value: u64, deps: []const mlx.mlx_array, track_inputs: bool, stream: mlx.mlx_stream, outs: []mlx.mlx_array) !void {
    std.debug.assert(xs.len == outs.len and xs.len > 0);
    if (std.debug.runtime_safety) std.debug.assert(allFresh(outs));
    const g = gpu() orelse return error.EventWaitRefused;
    if (!g.wait(g.ctx, @ptrCast(xs.ptr), xs.len, event.id, value, @ptrCast(deps.ptr), deps.len, track_inputs, .{ .ctx = stream.ctx }, @ptrCast(outs.ptr)).isOk()) return error.EventWaitRefused;
}

/// `outs` alias `xs` (fresh handles, as `wait`'s); the GPU hands `value` to a
/// metal event after every pass encoded before it (probes).
pub fn signal(xs: []const mlx.mlx_array, event: Event, value: u64, stream: mlx.mlx_stream, outs: []mlx.mlx_array) !void {
    if (std.debug.runtime_safety) std.debug.assert(allFresh(outs));
    const g = gpu() orelse return error.EventSignalRefused;
    if (!g.signal(g.ctx, @ptrCast(xs.ptr), xs.len, event.id, value, .{ .ctx = stream.ctx }, @ptrCast(outs.ptr)).isOk()) return error.EventSignalRefused;
}

/// Handles the shim may assign into: none holds an array (an `undefined` one is stack garbage, which the
/// shim's move-assign would dereference).
pub fn allFresh(outs: []const mlx.mlx_array) bool {
    for (outs) |o| if (o.ctx != null) return false;
    return true;
}

pub fn signaledValue(event: Event) u64 {
    const g = gpu() orelse return 0;
    return g.event_value(g.ctx, event.id);
}

pub const Stats = struct { gpu_waits: i64, gpu_signals: i64, host_ready: i64, host_blocked: i64, host_timeouts: i64, host_wait_ns: i64, cpu_passthrough: i64, events: i64 };

pub fn stats() Stats {
    var w: abi.EventStats = .{};
    if (gpu()) |g| g.event_stats(g.ctx, &w);
    return .{ .gpu_waits = w.gpu_waits, .gpu_signals = w.gpu_signals, .host_ready = w.host_ready, .host_blocked = w.host_blocked, .host_timeouts = w.host_timeouts, .host_wait_ns = w.host_wait_ns, .cpu_passthrough = w.cpu_passthrough, .events = w.events };
}
