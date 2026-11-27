//! Per-owner accounts over MLX's allocator (`patches/mlx-allocator-accounts.patch`, C API in
//! `sdk/mlx/csrc/mlx_account_shim.h`). The allocator tags every buffer it hands out with the calling thread's account
//! and counts it there until it is freed, on any thread. Each buffer has two figures: `sized`, the bytes a fresh
//! allocation of the request takes, and `slack`, the extra length of a reused pool buffer. The sum of sized + slack
//! over all accounts is MLX's active memory. The recorder only counts; the owner of the accounts decides.
//!
//! A scope: `const prev = accounts.enter(id); defer accounts.leave(prev);`.

const std = @import("std");
const ffi = @import("ffi.zig");

/// The fixed number of account slots.
pub const max: u32 = 4096;
/// Bytes allocated outside any account: every thread starts here.
pub const unscoped: u32 = 0;
/// Bytes that live as long as the process.
pub const process: u32 = 1;

/// One account's slot.
pub const Stat = extern struct {
    sized: u64 = 0,
    slack: u64 = 0,
    /// The highest sized + slack since the slot was opened or its peak was reset.
    peak: u64 = 0,
    /// Live buffers.
    buffers: u64 = 0,

    pub fn held(s: Stat) u64 {
        return s.sized + s.slack;
    }
};

pub extern "c" fn mlx_account_scope_set(id: u32) u32;
pub extern "c" fn mlx_account_scope_get() u32;
pub extern "c" fn mlx_account_move_arrays(arrs: [*]const ffi.mlx_array, n: usize, to: u32, moved: ?*u64) c_int;
pub extern "c" fn mlx_account_close(id: u32, heir: u32) u64;
pub extern "c" fn mlx_account_snapshot(out: [*]Stat, n: usize) usize;
pub extern "c" fn mlx_account_reset_peak(id: u32) void;
pub extern "c" fn mlx_account_owner(a: ffi.mlx_array, out: *u32) c_int;
pub extern "c" fn mlx_account_totals(accounts: ?*u64, active: ?*u64) void;
pub extern "c" fn mlx_account_sized_bytes(bytes: u64) u64;
pub extern "c" fn mlx_account_stat_of(id: u32) Stat;
pub extern "c" fn mlx_account_misses() u64;
pub extern "c" fn mlx_account_counts(allocs: *u64, frees: *u64) void;
pub extern "c" fn mlx_account_off() c_int;

/// Sets the calling thread's account to `id` and returns the previous one, for `leave`.
pub fn enter(id: u32) u32 {
    std.debug.assert(id < max);
    return mlx_account_scope_set(id);
}

/// Restores the account `enter` returned.
pub fn leave(prev: u32) void {
    _ = mlx_account_scope_set(prev);
}

/// The calling thread's account.
pub fn current() u32 {
    return mlx_account_scope_get();
}

/// Moves the buffers behind evaluated arrays to account `to` (each array's data buffer only; arrays not evaluated and
/// buffers MLX's allocator did not make are skipped). Returns the sized + slack that changed account.
pub fn moveArrays(arrs: []const ffi.mlx_array, to: u32) error{AccountMove}!u64 {
    var moved: u64 = 0;
    if (mlx_account_move_arrays(arrs.ptr, arrs.len, to, &moved) != 0) return error.AccountMove;
    return moved;
}

/// Moves every buffer of `id` to `heir` and empties `id`'s slot. Returns the moved sized + slack.
pub fn close(id: u32, heir: u32) u64 {
    return mlx_account_close(id, heir);
}

/// The account the buffer behind an evaluated array is tagged with; null when it has none.
pub fn owner(a: ffi.mlx_array) ?u32 {
    var id: u32 = 0;
    return if (mlx_account_owner(a, &id) == 0) id else null;
}

pub fn stat(id: u32) Stat {
    return mlx_account_stat_of(id);
}

pub fn resetPeak(id: u32) void {
    mlx_account_reset_peak(id);
}

/// The sum over all accounts and MLX's active memory, read together. They are equal unless an allocator path is not
/// recorded.
pub const Totals = struct { accounts: u64, active: u64 };

pub fn totals() Totals {
    var t: Totals = .{ .accounts = 0, .active = 0 };
    mlx_account_totals(&t.accounts, &t.active);
    return t;
}

/// The backend's fresh-allocation size for a request of `bytes`.
pub fn sizedBytes(bytes: u64) u64 {
    return mlx_account_sized_bytes(bytes);
}

/// Allocations and frees MLX's allocator has seen since the process started.
pub fn counts() struct { allocs: u64, frees: u64 } {
    var a: u64 = 0;
    var f: u64 = 0;
    mlx_account_counts(&a, &f);
    return .{ .allocs = a, .frees = f };
}

/// Whether the profile switch MLX_SERVE_ACCOUNTS_OFF=1 left the table off.
pub fn off() bool {
    return mlx_account_off() != 0;
}

/// Frees of buffers the table did not hold: zero unless an allocator path is not recorded.
pub fn misses() u64 {
    return mlx_account_misses();
}
