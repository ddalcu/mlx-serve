//! GNM image-space ROIs with OpenCV 5 area prefiltering and bilinear sampling.
const std = @import("std");

pub const Vec = @Vector(2, f32);
pub const Box = struct {
    origin: Vec = @splat(0),
    size: Vec,

    pub fn square(b: Box, expansion: f32) Box {
        const side: Vec = @splat(@reduce(.Max, b.size));
        const half: Vec = @splat(0.5);
        const origin = b.origin + b.size * half - side * half;
        const size = side * @as(Vec, @splat(expansion));
        return .{ .origin = origin + side * half - size * half, .size = size };
    }

    pub fn iou(a: Box, b: Box) f32 {
        const dim = @max(@as(Vec, @splat(0)), @min(a.origin + a.size, b.origin + b.size) - @max(a.origin, b.origin));
        const area = dim[0] * dim[1];
        return area / (a.size[0] * a.size[1] + b.size[0] * b.size[1] - area);
    }
};

pub const Image = struct {
    data: []const u8,
    width: usize,
    height: usize,

    pub fn box(im: Image) Box {
        return .{ .size = .{ @floatFromInt(im.width), @floatFromInt(im.height) } };
    }

    pub fn extract(im: Image, a: std.mem.Allocator, roi: Box, comptime n: usize, dst: []u8) !void {
        // GNM prefilters at twice the target resolution before warpAffine.
        const scale: f32 = n / roi.size[0];
        const pre: f64 = @min(1, scale * 2);
        const src = if (pre < 1) try im.area(a, pre) else im;
        defer if (pre < 1) a.free(src.data);
        const inv = pre / scale;
        const tx = -@as(f64, -roi.origin[0] * scale) * inv;
        const ty = -@as(f64, -roi.origin[1] * scale) * inv;
        const F = @Vector(3, f32);
        const step: f32 = @floatCast(inv);
        var xx: [n]f32 = undefined;
        for (&xx, 0..) |*x, i| x.* = @mulAdd(f32, step, @floatFromInt(i), @floatCast(tx));
        for (0..n) |row| {
            const y = @mulAdd(f32, step, @floatFromInt(row), @floatCast(ty));
            const fy: F = @splat(y - @floor(y));
            const v: i32 = @intFromFloat(@floor(y));
            for (xx, 0..) |x, col| {
                const fx: F = @splat(x - @floor(x));
                const u: i32 = @intFromFloat(@floor(x));
                const tl = src.pixel(u, v, n == 448);
                const bl = src.pixel(u, v + 1, n == 448);
                const one = @mulAdd(F, fx, src.pixel(u + 1, v, n == 448) - tl, tl);
                const two = @mulAdd(F, fx, src.pixel(u + 1, v + 1, n == 448) - bl, bl);
                const rgb = @mulAdd(F, fy, two - one, one);
                // Round to nearest even, matching the reference's vector conversion.
                const bias: F = @splat(0x1.8p23);
                dst[(row * n + col) * 3 ..][0..3].* = @as(@Vector(3, u8), @intFromFloat((rgb + bias) - bias));
            }
        }
    }

    fn pixel(im: Image, x: i32, y: i32, comptime zero: bool) @Vector(3, f32) {
        if (zero and (x < 0 or y < 0 or x >= im.width or y >= im.height)) return @splat(0);
        const col = @min(im.width - 1, @as(usize, @intCast(@max(0, x))));
        const row = @min(im.height - 1, @as(usize, @intCast(@max(0, y))));
        return @floatFromInt(@as(@Vector(3, u8), im.data[(row * im.width + col) * 3 ..][0..3].*));
    }

    fn num(i: usize) f64 {
        return @floatFromInt(i);
    }
    fn nearest(v: f64) i32 {
        const base: i32 = @intFromFloat(@floor(v));
        const t = v - @floor(v);
        return base + @as(i32, @intFromBool(t > 0.5 or (t == 0.5 and base & 1 != 0)));
    }

    const Span = struct {
        start: usize,
        end: usize,
        lo: f64,
        hi: f64,
        den: f64,
        fn init(i: usize, max: usize, step: f64) Span {
            const lo = num(i) * step;
            const hi = @min(num(max), lo + step);
            const first: usize = @intFromFloat(@ceil(lo));
            const last: usize = @intFromFloat(@floor(hi));
            return .{ .start = first - @as(usize, @intFromBool(num(first) - lo > 1e-3)), .end = last + @as(usize, @intFromBool(hi - num(last) > 1e-3)), .lo = lo, .hi = hi, .den = hi - lo };
        }
        fn weight(r: Span, i: usize) f32 {
            return @floatCast((@min(r.hi, num(i + 1)) - @max(r.lo, num(i))) / r.den);
        }
    };

    fn area(im: Image, a: std.mem.Allocator, scale: f64) !Image {
        const w: usize = @intCast(nearest(num(im.width) * scale));
        const h: usize = @intCast(nearest(num(im.height) * scale));
        if (w == 0 or h == 0) return error.NoFace;
        const dest = try a.alloc(u8, w * h * 3);
        errdefer a.free(dest);
        const spans = try a.alloc(Span, w);
        defer a.free(spans);
        for (spans, 0..) |*v, i| v.* = Span.init(i, im.width, 1 / scale);
        const F = @Vector(3, f32);
        for (0..h) |y| {
            const ys = Span.init(y, im.height, 1 / scale);
            for (spans, 0..) |xs, x| {
                var sum: F = @splat(0);
                for (ys.start..ys.end) |yy| {
                    var row: F = @splat(0);
                    for (xs.start..xs.end) |xx| {
                        const p: @Vector(3, u8) = im.data[(yy * im.width + xx) * 3 ..][0..3].*;
                        row = @mulAdd(F, @floatFromInt(p), @splat(xs.weight(xx)), row);
                    }
                    sum += row * @as(F, @splat(ys.weight(yy)));
                }
                inline for (0..3) |j| dest[(y * w + x) * 3 + j] = @intCast(nearest(sum[j]));
            }
        }
        return .{ .width = w, .height = h, .data = dest };
    }
};

test "gnm fit: replicate padding and half-pixel interpolation" {
    const im = Image{ .data = &.{ 10, 20, 30, 30, 40, 50 }, .width = 2, .height = 1 };
    var out: [12]u8 = undefined;
    try im.extract(std.testing.allocator, .{ .origin = .{ -0.5, 0 }, .size = .{ 2, 2 } }, 2, &out);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30, 20, 30, 40, 10, 20, 30, 20, 30, 40 }, &out);
}
