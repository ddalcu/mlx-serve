//! Map independent output-column bands of the grouped prompt GEMM onto MLX's batch axes.
const std = @import("std");

pub fn count(groups: usize, rows: usize, cols: usize, k: usize) usize {
    return if ((groups == 4 or groups == 8) and rows == 256 and cols == 1024 and k == 4096) 4 else 1;
}

test "dsv41 dense bands apply only to full release spans on a rank or the whole model" {
    for ([_]usize{ 4, 8 }) |g| try std.testing.expectEqual(4, count(g, 256, 1024, 4096));
    try std.testing.expectEqual(1, count(1, 256, 1024, 4096));
    try std.testing.expectEqual(1, count(4, 255, 1024, 4096));
    try std.testing.expectEqual(1, count(4, 256, 512, 4096));
    try std.testing.expectEqual(1, count(4, 256, 1024, 2048));
}
