//! Test helpers for the env-gated reference oracles (`tests/dump_acemusic_fixtures.py` writes the fixtures): the
//! fixture paths, raw f32/i32 reads and the cosine bar. Unset, a test skips.

const std = @import("std");
const env = @import("../../env.zig");
const testing = std.testing;

pub fn path(comptime name: @EnumLiteral()) ![]const u8 {
    return std.mem.span(env.get(name) orelse return error.SkipZigTest);
}

/// The fixture's bytes (caller frees).
pub fn bytes(a: std.mem.Allocator, comptime name: @EnumLiteral()) ![]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    return std.Io.Dir.cwd().readFileAlloc(io, try path(name), a, .limited(1 << 31));
}

/// A raw little-endian array of `T` (caller frees).
pub fn raw(comptime T: type, a: std.mem.Allocator, comptime name: @EnumLiteral()) ![]T {
    const b = try bytes(a, name);
    defer a.free(b);
    const out = try a.alloc(T, b.len / @sizeOf(T));
    @memcpy(std.mem.sliceAsBytes(out), b[0 .. out.len * @sizeOf(T)]);
    return out;
}

/// A pack part's directory under ACEMUSIC_TEST_MODEL (caller frees).
pub fn part(a: std.mem.Allocator, name: []const u8) ![]u8 {
    return std.fs.path.join(a, &.{ try path(.ACEMUSIC_TEST_MODEL), name });
}

/// Cosine at least `min_cos` and the rms within `rms_tol` (relative) of the reference's; prints both.
pub fn expectClose(got: []const f32, want: []const f32, min_cos: f64, rms_tol: f64, label: []const u8) !void {
    try testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var max_err: f64 = 0;
    for (want, got) |r, p| {
        if (!std.math.isFinite(r)) continue; // a masked logit
        try testing.expect(std.math.isFinite(p));
        dot += @as(f64, r) * p;
        na += @as(f64, p) * p;
        nb += @as(f64, r) * r;
        max_err = @max(max_err, @abs(@as(f64, r) - p));
    }
    const cos = dot / (@sqrt(na) * @sqrt(nb));
    std.debug.print("[acemusic-test] {s}: cos {d:.7} rms_ratio {d:.5} max_err {e:.3}\n", .{ label, cos, @sqrt(na / nb), max_err });
    try testing.expect(cos >= min_cos);
    try testing.expectApproxEqRel(@as(f64, 1), @sqrt(na / nb), rms_tol);
}

/// The index of the largest value.
pub fn argmax(x: []const f32) usize {
    var best: usize = 0;
    for (x, 0..) |v, i| if (v > x[best]) {
        best = i;
    };
    return best;
}
