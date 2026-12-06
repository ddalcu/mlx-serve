//! Per-owner accounts over MLX's allocator (`patches/macos/mlx-allocator-accounts.patch`, C API in
//! `mlx/csrc/mlx_account_shim.h`). The allocator tags every buffer it hands out with the calling thread's account
//! and counts it there until it is freed, on any thread. Each buffer has two figures: `sized`, the bytes a fresh
//! allocation of the request takes, and `slack`, the extra length of a reused pool buffer. The sum of sized + slack
//! over all accounts is MLX's active memory. The recorder only counts and reads here; its writes (scopes, moves,
//! closes) belong to the engine's ledger (`engines/mlx/admission/ledger.zig`), which declares them for itself.
//!
//! On with `MLX_SERVE_ACCOUNTS` or the memv4 admission lever (`MLX_SERVE_MEMV4`, on unless `=0`), at process start
//! (`applyLever`). Off, the allocator's hooks return at one branch, so nothing is recorded.

const std = @import("std");
const builtin = @import("builtin");
const env = @import("../env.zig");
const ffi = @import("ffi.zig");
const log = @import("../sdk/util/log.zig");

/// The fixed number of account slots.
pub const max: u32 = 4096;
/// Bytes allocated outside any account: every thread starts here.
pub const unscoped: u32 = 0;
/// Bytes that live as long as the process.
pub const process: u32 = 1;

/// Only the macOS graph links the shim and applies the patch to its MLX.
pub const available = builtin.os.tag == .macos;

/// Whether the recorder is on: set once by `applyLever`, before any thread allocates.
pub const on_shared = @import("../sdk/util/shared.zig").Shared(bool, "mlx_accounts", false, @This());

pub fn on() bool {
    return on_shared.get().*;
}

/// Turns the recorder on when a lever asks for it. Called first in `main()` and in each test process, before the first
/// MLX buffer: a buffer allocated before recording starts would free as a miss.
pub fn applyLever() void {
    const asked = env.on(.MLX_SERVE_ACCOUNTS);
    if (!asked and !env.notOff(.MLX_SERVE_MEMV4)) return;
    if (comptime !available) {
        if (asked) log.warn("[accounts] the allocator accounts lever is set, but this build has no recorder: it stays off\n", .{});
        return;
    }
    if (shim.mlx_account_enable() != 0) {
        log.err("[accounts] the allocator accounts are asked for, but MLX buffers are already live: the recorder stays off\n", .{});
        return;
    }
    on_shared.get().* = true;
    log.info("[accounts] MLX's allocator records every buffer in its thread's account\n", .{});
}

/// One account's slot.
/// The layout of the shim's `mlx_account_stat` (which static_asserts it against the patch's): its one Zig definition.
pub const Stat = extern struct {
    sized: u64 = 0,
    slack: u64 = 0,
    /// The highest sized + slack since the slot was opened or its peak was reset.
    peak: u64 = 0,
    /// Live buffers.
    buffers: u64 = 0,

    pub fn held(s: Stat) u64 {
        return s.sized +| s.slack;
    }
};

/// The shim's C entry points, the one place they are declared. Only the macOS graph links the shim, so every other
/// build gets stand-ins that answer as a recorder that is off: no reference to a symbol those builds do not have
/// reaches their link. The writes (scope_set, move_arrays, close, reset_peak) are for the engine's recorder
/// (`engines/mlx/admission/recorder_mlx.zig`) and the tests of the patch (`raw`).
pub const shim = if (available) struct {
    pub extern "c" fn mlx_account_enable() c_int;
    pub extern "c" fn mlx_account_enabled() c_int;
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
} else struct {
    pub fn mlx_account_enable() c_int {
        return -1;
    }
    pub fn mlx_account_enabled() c_int {
        return 0;
    }
    pub fn mlx_account_scope_set(_: u32) u32 {
        return unscoped;
    }
    pub fn mlx_account_scope_get() u32 {
        return unscoped;
    }
    pub fn mlx_account_move_arrays(_: [*]const ffi.mlx_array, _: usize, _: u32, moved: ?*u64) c_int {
        if (moved) |m| m.* = 0;
        return 0;
    }
    pub fn mlx_account_close(_: u32, _: u32) u64 {
        return 0;
    }
    pub fn mlx_account_snapshot(out: [*]Stat, n: usize) usize {
        @memset(out[0..@min(n, max)], .{});
        return max;
    }
    pub fn mlx_account_reset_peak(_: u32) void {}
    pub fn mlx_account_owner(_: ffi.mlx_array, _: *u32) c_int {
        return -1;
    }
    pub fn mlx_account_totals(accounts: ?*u64, active: ?*u64) void {
        if (accounts) |a| a.* = 0;
        if (active) |a| a.* = 0;
    }
    pub fn mlx_account_sized_bytes(bytes: u64) u64 {
        return bytes;
    }
    pub fn mlx_account_stat_of(_: u32) Stat {
        return .{};
    }
    pub fn mlx_account_misses() u64 {
        return 0;
    }
};

/// The calling thread's account.
pub fn current() u32 {
    return shim.mlx_account_scope_get();
}

/// The account the buffer behind an evaluated array is tagged with; null when it has none.
pub fn owner(a: ffi.mlx_array) ?u32 {
    var id: u32 = 0;
    return if (shim.mlx_account_owner(a, &id) == 0) id else null;
}

/// Copies the slots [0, out.len).
pub fn snapshot(out: []Stat) void {
    _ = shim.mlx_account_snapshot(out.ptr, out.len);
}

pub fn stat(id: u32) Stat {
    return shim.mlx_account_stat_of(id);
}

/// The sum over all accounts and MLX's active memory less the wide reserve's idle buffers (active since the arming, in
/// no account until a request takes one), read together. With the recorder on they are equal unless an allocator path
/// is not recorded.
pub const Totals = struct { accounts: u64, active: u64 };

pub fn totals() Totals {
    var t: Totals = .{ .accounts = 0, .active = 0 };
    shim.mlx_account_totals(&t.accounts, &t.active);
    return t;
}

/// The backend's fresh-allocation size for a request of `bytes`.
pub fn sizedBytes(bytes: u64) u64 {
    return shim.mlx_account_sized_bytes(bytes);
}

/// Frees of buffers the table did not hold: zero unless an allocator path is not recorded.
pub fn misses() u64 {
    return shim.mlx_account_misses();
}

/// The recorder's writes, for the tests of the patch itself; the engine writes through its ledger alone.
pub const raw = if (builtin.is_test) struct {
    /// Sets the calling thread's account to `id` and returns the previous one, for `leave`.
    pub fn enter(id: u32) u32 {
        if (!on()) return unscoped;
        std.debug.assert(id < max);
        return shim.mlx_account_scope_set(id);
    }

    /// Restores the account `enter` returned.
    pub fn leave(prev: u32) void {
        if (!on()) return;
        _ = shim.mlx_account_scope_set(prev);
    }

    /// Moves the buffers behind evaluated arrays to account `to`. Returns the sized + slack that changed account.
    pub fn moveArrays(arrs: []const ffi.mlx_array, to: u32) error{AccountMove}!u64 {
        if (!on()) return 0;
        var moved: u64 = 0;
        if (shim.mlx_account_move_arrays(arrs.ptr, arrs.len, to, &moved) != 0) return error.AccountMove;
        return moved;
    }

    /// Moves every buffer of `id` to `heir` and empties `id`'s slot. Returns the moved sized + slack.
    pub fn close(id: u32, heir: u32) u64 {
        if (!on()) return 0;
        return shim.mlx_account_close(id, heir);
    }

    pub fn resetPeak(id: u32) void {
        shim.mlx_account_reset_peak(id);
    }
} else @compileError("the recorder's writes outside its tests go through engines/mlx/admission/ledger.zig");
