//! The recorder in the engine: MLX's allocator accounts (`mlx/accounts.zig`, over
//! `patches/macos/mlx-allocator-accounts.patch`) behind the `accounts.Recorder` interface. With the recorder off its
//! scope, move and close calls return at once (`mlx/accounts.zig`), so the interface records nothing.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const accounts = @import("accounts.zig");

const rec = @import("../../../mlx/accounts.zig");

comptime {
    std.debug.assert(@sizeOf(rec.Stat) == @sizeOf(accounts.Stat));
    std.debug.assert(rec.max == accounts.max_accounts);
    // An `mlx_array` is one pointer (its ctx): the opaque handles are its layout.
    std.debug.assert(@sizeOf(ops.Array) == @sizeOf(accounts.Recorder.Array));
}

pub fn recorder() accounts.Recorder {
    return .{ .ctx = null, .vt = &vt };
}

const vt: accounts.Recorder.VTable = .{
    .scope_set = scopeSet,
    .scope_get = scopeGet,
    .move_arrays = moveArrays,
    .close = close,
    .snapshot = snapshot,
    .reset_peak = resetPeak,
    .sized_bytes = sizedBytes,
    .owner = ownerArr,
};

fn scopeSet(_: ?*anyopaque, id: u32) u32 {
    return rec.enter(id);
}
fn scopeGet(_: ?*anyopaque) u32 {
    return rec.current();
}
fn moveArrays(_: ?*anyopaque, arrays: []const accounts.Recorder.Array, to: u32) u64 {
    const arrs: [*]const ops.Array = @ptrCast(arrays.ptr);
    return rec.moveArrays(arrs[0..arrays.len], to) catch 0;
}
fn close(_: ?*anyopaque, id: u32, heir: u32) u64 {
    return rec.close(id, heir);
}
fn snapshot(_: ?*anyopaque, out: []accounts.Stat) void {
    rec.snapshot(@ptrCast(out));
}
fn resetPeak(_: ?*anyopaque, id: u32) void {
    rec.resetPeak(id);
}
fn sizedBytes(_: ?*anyopaque, bytes: u64) u64 {
    return rec.sizedBytes(bytes);
}
fn ownerArr(_: ?*anyopaque, a: accounts.Recorder.Array) ?u32 {
    if (a == null) return null;
    return rec.owner(.{ .ctx = a });
}

/// The account a buffer behind an evaluated array is tagged with; null if it is in none.
pub fn ownerOf(a: ops.Array) ?u32 {
    return rec.owner(a);
}

/// Σ over accounts of their bytes, and MLX's active memory, read together.
pub fn totals() rec.Totals {
    return rec.totals();
}

/// An `mlx_array` as the recorder's opaque array.
pub fn arr(a: ops.Array) accounts.Recorder.Array {
    return a.ctx;
}

test "mlx accounts: the engine's recorder counts what a scope allocates in its account, and nothing while off" {
    if (comptime !rec.available) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    const r = recorder();
    const id: u32 = 160;
    _ = r.close(id, accounts.unscoped);
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const n = 5 << 14;
    const s = accounts.Scope.enterId(r, id);
    const x = g.zeros(&.{n}, .uint8);
    const ev = if (x) |v| ops.eval(v) else |e| e;
    s.leave();
    const a = try x;
    try ev;
    var snap: [id + 1]accounts.Stat = undefined;
    r.snapshot(&snap);
    if (rec.on()) {
        try testing.expectEqual(@as(?u32, id), r.owner(arr(a)));
        try testing.expect(snap[id].sized >= r.sizedBytes(n));
    } else {
        try testing.expectEqual(@as(?u32, null), r.owner(arr(a)));
        try testing.expectEqual(@as(u64, 0), snap[id].held());
    }
}
