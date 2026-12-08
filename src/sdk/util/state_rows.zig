//! `CacheOps.state_rows` / `set_state_rows` over a cache's per-slot `state` / `set_state`: the rows concatenated on
//! the batch axis, and split back one cache at a time. For a `CacheOps` that keeps no merged group.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");

/// Caches one call takes (the engine's `MAX_BATCH_ROWS`).
pub const MAX_ROWS = 32;

/// The batch axis of `slot`'s arrays: the per-row state sequence is `[S, B, ...]`.
pub fn axis(slot: abi.StateSlot) c_int {
    return if (slot == .state_seq) 1 else 0;
}

pub fn Rows(
    comptime get: fn (abi.Handle, u32, abi.StateSlot) callconv(.c) abi.Array,
    comptime set: fn (abi.Handle, u32, abi.StateSlot, abi.Array) callconv(.c) abi.Verdict,
) type {
    return struct {
        pub fn stateRows(caches: [*]const abi.Handle, n: u32, layer: u32, slot: abi.StateSlot, s: abi.Stream) callconv(.c) abi.Array {
            if (n == 0 or n > MAX_ROWS) return .{};
            var parts: [MAX_ROWS]mlx.mlx_array = undefined;
            for (caches[0..n], 0..) |h, i| {
                const a = get(h, layer, slot);
                if (a.ctx == null) return .{};
                parts[i] = .{ .ctx = a.ctx };
            }
            const v = mlx.mlx_vector_array_new_data(&parts, n);
            defer _ = mlx.mlx_vector_array_free(v);
            var out: mlx.mlx_array = .{};
            if (mlx.mlx_concatenate_axis(&out, v, axis(slot), .{ .ctx = s.ctx }) != 0) {
                if (out.ctx != null) _ = mlx.mlx_array_free(out);
                return .{};
            }
            return .{ .ctx = out.ctx };
        }

        pub fn setStateRows(caches: [*]const abi.Handle, n: u32, layer: u32, slot: abi.StateSlot, value: abi.Array, s: abi.Stream) callconv(.c) abi.Verdict {
            const x: mlx.mlx_array = .{ .ctx = value.ctx };
            const sh = mlx.getShape(x);
            if (sh.len > 8) return abi.Verdict.refuse(.failed, "state rank above 8");
            const ax: usize = @intCast(axis(slot));
            // Rewrite under measurement (one-op state split): a value exactly `n` rows deep splits in one op; elsewhere a
            // slice a row. Kept ungated or dropped by its own A/B; until then a NAX Mac only.
            if (n > 1 and sh.len > ax and sh[ax] == @as(c_int, @intCast(n)) and @import("../../mlx/device.zig").device().nax) {
                var vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                if (mlx.mlx_split(&vec, x, @intCast(n), @intCast(ax), .{ .ctx = s.ctx }) != 0)
                    return abi.Verdict.refuse(.failed, "state row split");
                if (mlx.mlx_vector_array_size(vec) == n) {
                    for (caches[0..n], 0..) |h, i| {
                        var row: mlx.mlx_array = .{};
                        defer if (row.ctx != null) {
                            _ = mlx.mlx_array_free(row);
                        };
                        if (mlx.mlx_vector_array_get(&row, vec, i) != 0)
                            return abi.Verdict.refuse(.failed, "state row split get");
                        const v = set(h, layer, slot, .{ .ctx = row.ctx });
                        if (!v.isOk()) return v;
                    }
                    return .ok;
                }
            }
            var start: [8]c_int = @splat(0);
            var stop: [8]c_int = @splat(0);
            const strides: [8]c_int = @splat(1);
            for (sh, 0..) |d, i| stop[i] = d;
            for (caches[0..n], 0..) |h, i| {
                start[ax] = @intCast(i);
                stop[ax] = @intCast(i + 1);
                var row: mlx.mlx_array = .{};
                defer if (row.ctx != null) {
                    _ = mlx.mlx_array_free(row);
                };
                if (mlx.mlx_slice(&row, x, &start, sh.len, &stop, sh.len, &strides, sh.len, .{ .ctx = s.ctx }) != 0)
                    return abi.Verdict.refuse(.failed, "state row slice");
                const v = set(h, layer, slot, .{ .ctx = row.ctx });
                if (!v.isOk()) return v;
            }
            return .ok;
        }
    };
}

const TestSlot = struct {
    conv: mlx.mlx_array = .{},
    ssm: mlx.mlx_array = .{},
    state_seq: mlx.mlx_array = .{},

    fn slotPtr(self: *TestSlot, which: abi.StateSlot) *mlx.mlx_array {
        return switch (which) {
            .conv => &self.conv,
            .ssm => &self.ssm,
            .state_seq => &self.state_seq,
            else => unreachable,
        };
    }

    fn deinit(self: *TestSlot) void {
        for ([_]mlx.mlx_array{ self.conv, self.ssm, self.state_seq }) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
        }
    }

    fn getFn(h: abi.Handle, _: u32, which: abi.StateSlot) callconv(.c) abi.Array {
        const st: *TestSlot = @ptrCast(@alignCast(h.?));
        return .{ .ctx = st.slotPtr(which).ctx };
    }

    fn setFn(h: abi.Handle, _: u32, which: abi.StateSlot, value: abi.Array) callconv(.c) abi.Verdict {
        const st: *TestSlot = @ptrCast(@alignCast(h.?));
        const dst = st.slotPtr(which);
        if (value.ctx != null) {
            _ = mlx.mlx_array_set(dst, .{ .ctx = value.ctx });
        } else if (dst.ctx != null) {
            _ = mlx.mlx_array_free(dst.*);
            dst.* = .{};
        }
        return .ok;
    }
};

fn testIota(s: mlx.mlx_stream, base: f32, sh: []const c_int) !mlx.mlx_array {
    var count: c_int = 1;
    for (sh) |d| count *= d;
    var range: mlx.mlx_array = .{};
    defer if (range.ctx != null) {
        _ = mlx.mlx_array_free(range);
    };
    try mlx.check(mlx.mlx_arange(&range, base, base + @as(f64, @floatFromInt(count)), 1, .float32, s));
    var out: mlx.mlx_array = .{};
    try mlx.check(mlx.mlx_reshape(&out, range, sh.ptr, sh.len, s));
    return out;
}

fn expectBitEqual(s: mlx.mlx_stream, got: mlx.mlx_array, want: mlx.mlx_array) !void {
    try std.testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    var eq: mlx.mlx_array = .{};
    defer if (eq.ctx != null) {
        _ = mlx.mlx_array_free(eq);
    };
    try mlx.check(mlx.mlx_array_equal(&eq, got, want, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var ok = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
    try std.testing.expect(ok);
}

// Bar: the split (NAX) and the per-row slices (no NAX) hand each cache the same bytes.
test "Rows.setStateRows and stateRows round-trip bit-exactly on axis 0 and axis 1 for n=1 and n=8" {
    const dev = @import("../../mlx/device.zig");
    const saved = dev.device_override;
    defer dev.device_override = saved;
    for ([_]bool{ true, false }) |nax| {
        dev.device_override = dev.deviceFrom(.{ .arch = if (nax) "applegpu_g17s" else "applegpu_g16s", .os_ver = "26.2", .nax = nax });
        try roundTrip();
    }
}

fn roundTrip() !void {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const as: abi.Stream = .{ .ctx = s.ctx };
    const TestRows = Rows(TestSlot.getFn, TestSlot.setFn);

    for ([_]usize{ 1, 8 }) |n| {
        var slots: [8]TestSlot = @splat(.{});
        defer for (&slots) |*sl| sl.deinit();
        var handles: [8]abi.Handle = undefined;
        for (0..n) |i| handles[i] = @ptrCast(&slots[i]);

        for ([_]abi.StateSlot{ .conv, .ssm, .state_seq }) |which| {
            const ax: usize = @intCast(axis(which));
            var sh = if (which == .ssm) [_]c_int{ 1, 3, 4, 2 } else [_]c_int{ 3, 1, 4, 1 };
            const rank: usize = if (which == .ssm) 4 else 3;
            sh[ax] = @intCast(n);
            const stacked = try testIota(s, 10.0, sh[0..rank]);
            defer _ = mlx.mlx_array_free(stacked);

            try std.testing.expect(TestRows.setStateRows(&handles, @intCast(n), 0, which, .{ .ctx = stacked.ctx }, as).isOk());

            var start: [4]c_int = @splat(0);
            var stop = sh;
            const strides = [_]c_int{ 1, 1, 1, 1 };
            for (0..n) |i| {
                start[ax] = @intCast(i);
                stop[ax] = @intCast(i + 1);
                var want_row: mlx.mlx_array = .{};
                defer if (want_row.ctx != null) {
                    _ = mlx.mlx_array_free(want_row);
                };
                try mlx.check(mlx.mlx_slice(&want_row, stacked, &start, rank, &stop, rank, &strides, rank, s));
                const got_row = TestSlot.getFn(handles[i], 0, which);
                try expectBitEqual(s, .{ .ctx = got_row.ctx }, want_row);
            }

            const back = TestRows.stateRows(&handles, @intCast(n), 0, which, as);
            try std.testing.expect(back.ctx != null);
            defer _ = mlx.mlx_array_free(.{ .ctx = back.ctx });
            try expectBitEqual(s, .{ .ctx = back.ctx }, stacked);
        }
    }

    // Fallback mlx_slice path when sh[ax] != n (n = 8, sh[ax] = 10).
    var slots_fb: [8]TestSlot = @splat(.{});
    defer for (&slots_fb) |*sl| sl.deinit();
    var handles_fb: [8]abi.Handle = undefined;
    for (0..8) |i| handles_fb[i] = @ptrCast(&slots_fb[i]);
    const big = try testIota(s, 1.0, &.{ 10, 2, 4 });
    defer _ = mlx.mlx_array_free(big);
    try std.testing.expect(TestRows.setStateRows(&handles_fb, 8, 0, .conv, .{ .ctx = big.ctx }, as).isOk());
    var want_prefix: mlx.mlx_array = .{};
    defer if (want_prefix.ctx != null) {
        _ = mlx.mlx_array_free(want_prefix);
    };
    try mlx.check(mlx.mlx_slice(&want_prefix, big, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 8, 2, 4 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    const back_fb = TestRows.stateRows(&handles_fb, 8, 0, .conv, as);
    try std.testing.expect(back_fb.ctx != null);
    defer _ = mlx.mlx_array_free(.{ .ctx = back_fb.ctx });
    try expectBitEqual(s, .{ .ctx = back_fb.ctx }, want_prefix);
}
