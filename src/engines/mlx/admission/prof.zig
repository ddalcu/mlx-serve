//! A profile of the accounts' per-tick costs on the decode path, off by default: with MLX_SERVE_ACCOUNTS_PROF=1 each
//! timed part accumulates its nanoseconds and calls, and a request's finish logs the totals and resets them; with
//! MLX_SERVE_ACCOUNTS_PROF_SKIP=<parts> (a comma list of `step`, `sweep`, `settle`) those parts do not run, so a serve
//! can measure what each one costs end to end. Skipping errs only on the counted side (bytes stay in the account that
//! allocated them, where they still count). For profiles, never for a served default.

const std = @import("std");
const env = @import("../../../env.zig");

pub const Part = enum(u8) { step, sweep, settle, grows, read, observed };

var on_cached: ?bool = null;
var skip_mask: u8 = 0;
var ns: [6]u64 = @splat(0);
var calls: [6]u64 = @splat(0);
var ticks: u64 = 0;
var allocs0: u64 = 0;
var frees0: u64 = 0;

pub fn enabled() bool {
    if (on_cached) |v| return v;
    const v = env.on(.MLX_SERVE_ACCOUNTS_PROF);
    if (env.span(.MLX_SERVE_ACCOUNTS_PROF_SKIP)) |s| {
        var it = std.mem.splitScalar(u8, s, ',');
        while (it.next()) |w| {
            const name = std.mem.trim(u8, w, " ");
            if (std.meta.stringToEnum(Part, name)) |part| skip_mask |= bit(part);
        }
    }
    on_cached = v;
    return v;
}

fn bit(p: Part) u8 {
    return @as(u8, 1) << @as(u3, @intCast(@intFromEnum(p)));
}

/// Whether `p` is skipped for the profile.
pub fn skip(p: Part) bool {
    if (!enabled()) return false;
    return skip_mask & bit(p) != 0;
}

/// A monotonic reading in ns, 0 when the profile is off.
pub fn start() u64 {
    if (!enabled()) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC_RAW, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn stop(p: Part, t0: u64) void {
    if (t0 == 0) return;
    const t1 = start();
    ns[@intFromEnum(p)] +%= t1 -| t0;
    calls[@intFromEnum(p)] +%= 1;
}

pub fn tick() void {
    if (enabled()) ticks += 1;
}

/// At a request's finish: one line of the totals, then reset.
pub fn report() void {
    if (!enabled()) return;
    const c = @import("../../../mlx/accounts.zig").counts();
    const da = c.allocs -| allocs0;
    const df = c.frees -| frees0;
    allocs0 = c.allocs;
    frees0 = c.frees;
    std.log.info("[accounts-prof] allocs={d} frees={d} per_tick={d} recorder_off={}", .{ da, df, if (ticks > 0) da / ticks else 0, @import("../../../mlx/accounts.zig").off() });
    std.log.info("[accounts-prof] ticks={d} step={d}us/{d} sweep={d}us/{d} settle={d}us/{d} grows={d}us/{d} read={d}us/{d} observed={d}us/{d} skip=0x{x}", .{
        ticks,
        ns[0] / 1000, calls[0], ns[1] / 1000, calls[1], ns[2] / 1000, calls[2],
        ns[3] / 1000, calls[3], ns[4] / 1000, calls[4], ns[5] / 1000, calls[5], skip_mask,
    });
    ns = @splat(0);
    calls = @splat(0);
    ticks = 0;
}
