//! The recorder in the engine: MLX's allocator accounts (`mlx/accounts.zig`, over
//! `patches/macos/mlx-allocator-accounts.patch`) behind the `accounts.Recorder` interface, whose writes take the
//! ledger's `Right` (`ledger.zig`). With the recorder off its scope, move and close calls return at once, so the
//! interface records nothing.

const std = @import("std");
const ops = @import("../../../mlx/ops.zig");
const accounts = @import("accounts.zig");

const rec = @import("../../../mlx/accounts.zig");

// The recorder's writes, declared here for the interface alone (`mlx/accounts.zig` keeps them to its tests).
extern "c" fn mlx_account_scope_set(id: u32) u32;
extern "c" fn mlx_account_move_arrays(arrs: [*]const ops.Array, n: usize, to: u32, moved: ?*u64) c_int;
extern "c" fn mlx_account_close(id: u32, heir: u32) u64;
extern "c" fn mlx_account_reset_peak(id: u32) void;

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
    .stat = statOf,
};

fn scopeSet(_: ?*anyopaque, id: u32) u32 {
    if (!rec.on()) return accounts.unscoped;
    return mlx_account_scope_set(id);
}
fn scopeGet(_: ?*anyopaque) u32 {
    return rec.current();
}
fn moveArrays(_: ?*anyopaque, arrays: []const accounts.Recorder.Array, to: u32) u64 {
    if (!rec.on() or arrays.len == 0) return 0;
    const arrs: [*]const ops.Array = @ptrCast(arrays.ptr);
    var moved: u64 = 0;
    if (mlx_account_move_arrays(arrs, arrays.len, to, &moved) != 0) return 0;
    return moved;
}
fn close(_: ?*anyopaque, id: u32, heir: u32) u64 {
    if (!rec.on()) return 0;
    return mlx_account_close(id, heir);
}
fn snapshot(_: ?*anyopaque, out: []accounts.Stat) void {
    rec.snapshot(@ptrCast(out));
}
fn resetPeak(_: ?*anyopaque, id: u32) void {
    if (!rec.on()) return;
    mlx_account_reset_peak(id);
}
fn sizedBytes(_: ?*anyopaque, bytes: u64) u64 {
    return rec.sizedBytes(bytes);
}
fn ownerArr(_: ?*anyopaque, a: accounts.Recorder.Array) ?u32 {
    if (a == null) return null;
    return rec.owner(.{ .ctx = a });
}
fn statOf(_: ?*anyopaque, id: u32) accounts.Stat {
    return @bitCast(rec.stat(id));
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
