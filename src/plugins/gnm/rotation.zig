//! Convert the regressor's 6D orientation to a rotation vector.
const std = @import("std");
const V = @Vector(3, f64);
const Q = @Vector(4, f64);
fn scale(x: anytype, v: f64) @TypeOf(x) {
    return x * @as(@TypeOf(x), @splat(v));
}
fn unit(x: anytype) @TypeOf(x) {
    return scale(x, 1 / @sqrt(@reduce(.Add, x * x)));
}
fn cross(a: V, b: V) V {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
fn xyz(q: Q) V {
    return .{ q[0], q[1], q[2] };
}
fn log(q: Q) V {
    const v = xyz(q);
    const n = @sqrt(@reduce(.Add, v * v));
    const gain = if (n < 1e-12) 2 else 2 * std.math.atan2(n, @abs(q[3])) / n;
    return scale(v, if (q[3] < 0) -gain else gain);
}
pub fn axis(r: [6]f32) ![3]f32 {
    const x = unit(V{ r[0], r[1], r[2] });
    const z = unit(cross(x, .{ r[3], r[4], r[5] }));
    const y = cross(z, x);
    const trace = x[0] + y[1] + z[2];
    const q: Q = if (trace > 0) .{ y[2] - z[1], z[0] - x[2], x[1] - y[0], 1 + trace } else if (x[0] >= y[1] and x[0] >= z[2]) .{ 1 + 2 * x[0] - trace, x[1] + y[0], z[0] + x[2], y[2] - z[1] } else if (y[1] >= z[2]) .{ x[1] + y[0], 1 + 2 * y[1] - trace, y[2] + z[1], z[0] - x[2] } else .{ x[2] + z[0], y[2] + z[1], 1 + 2 * z[2] - trace, x[1] - y[0] };
    if (!std.math.isFinite(@reduce(.Add, q))) return error.BadRotation;
    return @as(@Vector(3, f32), @floatCast(log(unit(q))));
}

test "gnm fit: 6D rotations include a half turn and reject collinear axes" {
    const r = try axis(.{ 1, 0, 0, 0, -1, 0 });
    try std.testing.expectApproxEqAbs(@as(f32, std.math.pi), r[0], 1e-6);
    try std.testing.expectError(error.BadRotation, axis(.{ 1, 0, 0, 1, 0, 0 }));
}
