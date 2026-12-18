//! The server's own foreign formats, in the order a weight is tried. The plugin kit stages an empty list in place of this
//! file (build/kit.zig), so the blocks it exposes reach none of these formats' code.

const mlx = @import("../../mlx/ffi.zig");
const gguf = @import("gguf/root.zig");
const fp8_block128 = @import("fp8_block128.zig");
const fp8_rows = @import("fp8_rows.zig");
const dynamic = @import("fp8_dynamic.zig");
const Format = @import("foreign.zig").Format;

const Gguf = struct {
    fn claims(w: mlx.mlx_array, sc: mlx.mlx_array) bool {
        return gguf.kernels.infoOf(w, sc) != null;
    }
    fn linear(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        return gguf.kernels.linear(gguf.kernels.infoOf(w, sc).?, x, w, s);
    }
    fn gather(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, lhs: mlx.mlx_array, rhs: mlx.mlx_array, sorted: bool, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        return gguf.kernels.gatherLinear(gguf.kernels.infoOf(w, sc).?, x, w, lhs, rhs, sorted, s);
    }
};

const Fp8Block128 = struct {
    fn linear(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        return fp8_block128.linear(x, w, sc, s);
    }
};

const Fp8Rows = struct {
    // The standalone row reader checks only dtypes, which both block formats share.
    fn claims(w: mlx.mlx_array, sc: mlx.mlx_array) bool {
        return fp8_rows.isRowScaledFp8(w, sc) and !fp8_block128.isBlockScaled(w, sc) and !dynamic.claims(w, sc);
    }

    fn linear(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        return fp8_rows.fp8Linear(x, w, sc, s);
    }
};

pub const formats = [_]Format{
    .{ .name = "gguf", .claims = &Gguf.claims, .linear = &Gguf.linear, .gather = &Gguf.gather },
    .{ .name = "fp8_block128", .claims = &fp8_block128.isBlockScaled, .linear = &Fp8Block128.linear },
    .{ .name = "fp8_dynamic", .claims = &dynamic.claims, .linear = &dynamic.linear },
    .{ .name = "fp8_rows", .claims = &Fp8Rows.claims, .linear = &Fp8Rows.linear },
};

test "fp8 dynamic: the format table claims each FP8 grid exactly once" {
    const std = @import("std");
    const codes: [128 * 128]u8 = @splat(0);
    const scales: [128]f32 = @splat(1);
    const w = mlx.mlx_array_new_data(&codes, &.{ 128, 128 }, 2, .uint8);
    defer _ = mlx.mlx_array_free(w);
    for ([_]c_int{ 2, 1, 128 }, [_][]const u8{ "fp8_block128", "fp8_dynamic", "fp8_rows" }) |rows, name| {
        const sc = mlx.mlx_array_new_data(&scales, &.{ rows, 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(sc);
        var matches: usize = 0;
        for (formats) |f| {
            if (f.claims(w, sc)) {
                try std.testing.expectEqualStrings(name, f.name);
                matches += 1;
            }
        }
        try std.testing.expectEqual(1, matches);
    }
}
