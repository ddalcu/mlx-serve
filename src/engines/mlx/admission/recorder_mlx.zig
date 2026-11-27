//! The recorder in the engine: MLX's allocator accounts (`patches/mlx-allocator-accounts.patch`, C API in
//! `src/sdk/mlx/csrc/mlx_account_shim.h`) behind the reserve's `accounts.Recorder` interface.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const accounts = @import("accounts.zig");

extern "c" fn mlx_account_scope_set(id: u32) u32;
extern "c" fn mlx_account_scope_get() u32;
extern "c" fn mlx_account_move_arrays(arrs: [*]const mlx.mlx_array, n: usize, to: u32, moved: ?*u64) c_int;
extern "c" fn mlx_account_close(id: u32, heir: u32) u64;
extern "c" fn mlx_account_snapshot(out: [*]accounts.Stat, n: usize) usize;
extern "c" fn mlx_account_reset_peak(id: u32) void;
extern "c" fn mlx_account_owner(a: mlx.mlx_array, out: *u32) c_int;
extern "c" fn mlx_account_totals(accts: *u64, active: *u64) void;
extern "c" fn mlx_account_sized_bytes(bytes: u64) u64;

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
};

fn scopeSet(_: ?*anyopaque, id: u32) u32 {
    return mlx_account_scope_set(id);
}
fn scopeGet(_: ?*anyopaque) u32 {
    return mlx_account_scope_get();
}
fn moveArrays(_: ?*anyopaque, arrays: []const accounts.Recorder.Array, to: u32) u64 {
    if (arrays.len == 0) return 0;
    var moved: u64 = 0;
    // An `mlx_array` is one pointer (its ctx): the opaque handles are its layout.
    const arrs: [*]const mlx.mlx_array = @ptrCast(arrays.ptr);
    _ = mlx_account_move_arrays(arrs, arrays.len, to, &moved);
    return moved;
}
fn close(_: ?*anyopaque, id: u32, heir: u32) u64 {
    return mlx_account_close(id, heir);
}
fn snapshot(_: ?*anyopaque, out: []accounts.Stat) void {
    _ = mlx_account_snapshot(out.ptr, out.len);
}
fn resetPeak(_: ?*anyopaque, id: u32) void {
    mlx_account_reset_peak(id);
}
fn sizedBytes(_: ?*anyopaque, bytes: u64) u64 {
    return mlx_account_sized_bytes(bytes);
}

/// The account a buffer behind an evaluated array is tagged with; null if it is in none.
pub fn ownerOf(a: mlx.mlx_array) ?u32 {
    var out: u32 = 0;
    return if (mlx_account_owner(a, &out) == 0) out else null;
}

/// Σ over accounts of their bytes, and MLX's active memory, read together.
pub fn totals() struct { accounts: u64, active: u64 } {
    var a: u64 = 0;
    var b: u64 = 0;
    mlx_account_totals(&a, &b);
    return .{ .accounts = a, .active = b };
}

/// An `mlx_array` as the recorder's opaque array.
pub fn arr(a: mlx.mlx_array) accounts.Recorder.Array {
    return a.ctx;
}

comptime {
    std.debug.assert(@sizeOf(mlx.mlx_array) == @sizeOf(accounts.Recorder.Array));
}
