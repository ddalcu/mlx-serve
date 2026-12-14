//! The input mesh's look carried onto the refined surface: each texel of the refined mesh's new atlas takes the base
//! colour and metallic-roughness at the nearest point of the input surface (its UVs into its own textures).

const std = @import("std");
const glb = @import("../../sdk/mesh/glb.zig");
const atlas = @import("../../sdk/mesh/atlas.zig");
const parallel = @import("../../sdk/mesh/parallel.zig");
const image_pixels = @import("../../sdk/media/image_pixels.zig");

/// One input material with its images decoded.
pub const Material = struct {
    base_color: [4]f32,
    base: ?image_pixels.Rgba,
    metallic: f32,
    roughness: f32,
    mr: ?image_pixels.Rgba,
};

/// The input surface: `scene`'s triangles and its decoded materials.
pub const Source = struct {
    scene: *const glb.Scene,
    materials: []Material,
    grid: Grid,

    pub fn init(gpa: std.mem.Allocator, scene: *const glb.Scene) !Source {
        const mats = try gpa.alloc(Material, scene.materials.len);
        errdefer gpa.free(mats);
        for (scene.materials, mats) |m, *o| o.* = .{
            .base_color = m.base_color,
            .base = if (m.base_image) |b| image_pixels.decodeRgba(gpa, b) else null,
            .metallic = m.metallic,
            .roughness = m.roughness,
            .mr = if (m.mr_image) |b| image_pixels.decodeRgba(gpa, b) else null,
        };
        return .{ .scene = scene, .materials = mats, .grid = try Grid.init(gpa, scene.positions, scene.indices) };
    }

    pub fn deinit(self: *Source, gpa: std.mem.Allocator) void {
        for (self.materials) |m| {
            if (m.base) |b| b.deinit(gpa);
            if (m.mr) |b| b.deinit(gpa);
        }
        gpa.free(self.materials);
        self.grid.deinit(gpa);
    }

    /// Whether any material carries an image or a colour other than white (otherwise there is nothing to carry).
    pub fn textured(self: *const Source) bool {
        for (self.materials) |m| {
            if (m.base != null or m.mr != null) return true;
            if (m.base_color[0] != 1 or m.base_color[1] != 1 or m.base_color[2] != 1) return true;
        }
        return false;
    }
};

/// Base colour (sRGB, 0..1) and glTF metallic-roughness (0, roughness, metallic) per covered texel of `texels`.
pub const Baked = struct {
    albedo: []f32,
    mr: []f32,

    pub fn deinit(self: *Baked, gpa: std.mem.Allocator) void {
        gpa.free(self.albedo);
        gpa.free(self.mr);
    }
};

pub fn bake(gpa: std.mem.Allocator, src: *const Source, texels: *const atlas.Texels) !Baked {
    const n = texels.mask.len;
    const albedo = try gpa.alloc(f32, n * 3);
    errdefer gpa.free(albedo);
    const mr = try gpa.alloc(f32, n * 3);
    @memset(albedo, 0);
    @memset(mr, 0);
    const Ctx = struct { src: *const Source, t: *const atlas.Texels, albedo: []f32, mr: []f32 };
    const body = struct {
        fn run(c: Ctx, lo: usize, hi: usize) void {
            const s = c.src.scene;
            for (lo..hi) |i| {
                if (c.t.mask[i] == 0) continue;
                const hit = c.src.grid.nearest(s.positions, s.indices, c.t.pos[i * 3 ..][0..3].*) orelse continue;
                var uv = [2]f32{ 0, 0 };
                for (0..3) |k| {
                    const v = s.indices[hit.tri * 3 + k];
                    uv[0] += hit.bary[k] * s.uvs[v * 2];
                    uv[1] += hit.bary[k] * s.uvs[v * 2 + 1];
                }
                const m = c.src.materials[s.tri_material[hit.tri]];
                const base = if (m.base) |img| sample(img, uv) else [4]f32{ 1, 1, 1, 1 };
                for (0..3) |k| c.albedo[i * 3 + k] = base[k] * m.base_color[k];
                const t = if (m.mr) |img| sample(img, uv) else [4]f32{ 1, 1, 1, 1 };
                c.mr[i * 3 + 1] = t[1] * m.roughness;
                c.mr[i * 3 + 2] = t[2] * m.metallic;
            }
        }
    }.run;
    parallel.parallelRange(Ctx, .{ .src = src, .t = texels, .albedo = albedo, .mr = mr }, n, body);
    return .{ .albedo = albedo, .mr = mr };
}

/// Bilinear sample of `img` at glTF `uv` (v down), repeating, 0..1 per channel.
fn sample(img: image_pixels.Rgba, uv: [2]f32) [4]f32 {
    const w: f32 = @floatFromInt(img.w);
    const h: f32 = @floatFromInt(img.h);
    const x = (uv[0] - @floor(uv[0])) * w - 0.5;
    const y = (uv[1] - @floor(uv[1])) * h - 0.5;
    const x0 = @floor(x);
    const y0 = @floor(y);
    const fx = x - x0;
    const fy = y - y0;
    var out = [4]f32{ 0, 0, 0, 0 };
    for (0..2) |dy| for (0..2) |dx| {
        const px = wrap(@as(i64, @intFromFloat(x0)) + @as(i64, @intCast(dx)), img.w);
        const py = wrap(@as(i64, @intFromFloat(y0)) + @as(i64, @intCast(dy)), img.h);
        const wgt = (if (dx == 1) fx else 1 - fx) * (if (dy == 1) fy else 1 - fy);
        const p = img.pix[(py * img.w + px) * 4 ..][0..4];
        for (0..4) |k| out[k] += wgt * @as(f32, @floatFromInt(p[k])) / 255.0;
    };
    return out;
}

fn wrap(i: i64, n: u32) usize {
    return @intCast(@mod(i, @as(i64, n)));
}

// ── nearest triangle ──────────────────────────────────────────────────────────

pub const Hit = struct { tri: u32, bary: [3]f32 };

/// Triangles bucketed into a uniform grid over their box; a query widens its ring of cells until the nearest found
/// triangle is closer than any cell left unvisited.
pub const Grid = struct {
    g: usize,
    origin: [3]f32,
    cell: f32,
    start: []u32,
    tris: []u32,

    pub fn init(gpa: std.mem.Allocator, pos: []const f32, idx: []const u32) !Grid {
        const nt = idx.len / 3;
        var lo: [3]f32 = @splat(std.math.inf(f32));
        var hi: [3]f32 = @splat(-std.math.inf(f32));
        for (idx) |v| for (0..3) |a| {
            lo[a] = @min(lo[a], pos[v * 3 + a]);
            hi[a] = @max(hi[a], pos[v * 3 + a]);
        };
        if (nt == 0) lo = @splat(0);
        const extent = if (nt == 0) 1 else @max(hi[0] - lo[0], @max(hi[1] - lo[1], hi[2] - lo[2]));
        const g: usize = std.math.clamp(@as(usize, @intFromFloat(std.math.cbrt(@as(f32, @floatFromInt(nt))))), 4, 192);
        const cell = @max(extent, 1e-6) / @as(f32, @floatFromInt(g));
        var self = Grid{ .g = g, .origin = lo, .cell = cell, .start = undefined, .tris = undefined };
        self.start = try gpa.alloc(u32, g * g * g + 1);
        errdefer gpa.free(self.start);
        @memset(self.start, 0);
        for (0..nt) |t| {
            const b = self.box(pos, idx, t);
            for (b[0][0]..b[1][0] + 1) |x| for (b[0][1]..b[1][1] + 1) |y| for (b[0][2]..b[1][2] + 1) |z| {
                self.start[(x * g + y) * g + z + 1] += 1;
            };
        }
        for (1..self.start.len) |i| self.start[i] += self.start[i - 1];
        self.tris = try gpa.alloc(u32, self.start[g * g * g]);
        const fill = try gpa.dupe(u32, self.start[0 .. g * g * g]);
        defer gpa.free(fill);
        for (0..nt) |t| {
            const b = self.box(pos, idx, t);
            for (b[0][0]..b[1][0] + 1) |x| for (b[0][1]..b[1][1] + 1) |y| for (b[0][2]..b[1][2] + 1) |z| {
                const ci = (x * g + y) * g + z;
                self.tris[fill[ci]] = @intCast(t);
                fill[ci] += 1;
            };
        }
        return self;
    }

    pub fn deinit(self: *Grid, gpa: std.mem.Allocator) void {
        gpa.free(self.start);
        gpa.free(self.tris);
    }

    fn cellOf(self: *const Grid, v: f32, a: usize) usize {
        const c = @floor((v - self.origin[a]) / self.cell);
        return @intFromFloat(std.math.clamp(c, 0, @as(f32, @floatFromInt(self.g - 1))));
    }

    fn box(self: *const Grid, pos: []const f32, idx: []const u32, t: usize) [2][3]usize {
        var b: [2][3]usize = undefined;
        for (0..3) |a| {
            const p0 = pos[idx[t * 3] * 3 + a];
            const p1 = pos[idx[t * 3 + 1] * 3 + a];
            const p2 = pos[idx[t * 3 + 2] * 3 + a];
            b[0][a] = self.cellOf(@min(p0, @min(p1, p2)), a);
            b[1][a] = self.cellOf(@max(p0, @max(p1, p2)), a);
        }
        return b;
    }

    pub fn nearest(self: *const Grid, pos: []const f32, idx: []const u32, p: [3]f32) ?Hit {
        var c: [3]usize = undefined;
        for (0..3) |a| c[a] = self.cellOf(p[a], a);
        var best = std.math.inf(f32);
        var hit: ?Hit = null;
        var ring: usize = 0;
        while (ring < self.g) : (ring += 1) {
            for (c[0] -| ring..@min(self.g, c[0] + ring + 1)) |x| for (c[1] -| ring..@min(self.g, c[1] + ring + 1)) |y| for (c[2] -| ring..@min(self.g, c[2] + ring + 1)) |z| {
                // Only the shell of this ring; the inside was searched by the smaller rings.
                if (ring > 0 and @max(absDiff(x, c[0]), @max(absDiff(y, c[1]), absDiff(z, c[2]))) != ring) continue;
                const ci = (x * self.g + y) * self.g + z;
                for (self.tris[self.start[ci]..self.start[ci + 1]]) |t| {
                    var tri: [3][3]f32 = undefined;
                    for (0..3) |k| tri[k] = pos[idx[t * 3 + k] * 3 ..][0..3].*;
                    const q = closest(p, tri);
                    var d: f32 = 0;
                    for (0..3) |a| {
                        const e = q.point[a] - p[a];
                        d += e * e;
                    }
                    if (d < best) {
                        best = d;
                        hit = .{ .tri = t, .bary = q.bary };
                    }
                }
            };
            // Any triangle not yet seen lies at least `ring` whole cells away.
            const reach = @as(f32, @floatFromInt(ring)) * self.cell;
            if (hit != null and best <= reach * reach) break;
        }
        return hit;
    }
};

fn absDiff(a: usize, b: usize) usize {
    return if (a > b) a - b else b - a;
}

fn sub(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: [3]f32, b: [3]f32) f32 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// The point of triangle `t` nearest to `p` and its barycentric weights (Ericson, Real-Time Collision Detection
/// 5.1.5).
fn closest(p: [3]f32, t: [3][3]f32) struct { point: [3]f32, bary: [3]f32 } {
    const a = t[0];
    const b = t[1];
    const c = t[2];
    const ab = sub(b, a);
    const ac = sub(c, a);
    const ap = sub(p, a);
    const d1 = dot(ab, ap);
    const d2 = dot(ac, ap);
    if (d1 <= 0 and d2 <= 0) return .{ .point = a, .bary = .{ 1, 0, 0 } };
    const bp = sub(p, b);
    const d3 = dot(ab, bp);
    const d4 = dot(ac, bp);
    if (d3 >= 0 and d4 <= d3) return .{ .point = b, .bary = .{ 0, 1, 0 } };
    const vc = d1 * d4 - d3 * d2;
    if (vc <= 0 and d1 >= 0 and d3 <= 0) {
        const v = d1 / (d1 - d3);
        return .{ .point = .{ a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2] }, .bary = .{ 1 - v, v, 0 } };
    }
    const cp = sub(p, c);
    const d5 = dot(ab, cp);
    const d6 = dot(ac, cp);
    if (d6 >= 0 and d5 <= d6) return .{ .point = c, .bary = .{ 0, 0, 1 } };
    const vb = d5 * d2 - d1 * d6;
    if (vb <= 0 and d2 >= 0 and d6 <= 0) {
        const w = d2 / (d2 - d6);
        return .{ .point = .{ a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2] }, .bary = .{ 1 - w, 0, w } };
    }
    const va = d3 * d6 - d5 * d4;
    if (va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0) {
        const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return .{ .point = .{ b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2]) }, .bary = .{ 0, 1 - w, w } };
    }
    const denom = 1 / (va + vb + vc);
    const v = vb * denom;
    const w = vc * denom;
    return .{ .point = .{ a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w }, .bary = .{ 1 - v - w, v, w } };
}

// ── tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "direct3d transfer: the nearest triangle and its weights, found across cells" {
    const gpa = testing.allocator;
    // Two triangles far apart: a unit right triangle at z = 0 and its copy at z = 5.
    const pos = [_]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 5, 1, 0, 5, 0, 1, 5 };
    const idx = [_]u32{ 0, 1, 2, 3, 4, 5 };
    var g = try Grid.init(gpa, &pos, &idx);
    defer g.deinit(gpa);
    const h = g.nearest(&pos, &idx, .{ 0.25, 0.25, 0.4 }).?;
    try testing.expectEqual(@as(u32, 0), h.tri);
    try testing.expectApproxEqAbs(@as(f32, 0.5), h.bary[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.25), h.bary[1], 1e-6);
    const far = g.nearest(&pos, &idx, .{ 2, 2, 4.0 }).?;
    try testing.expectEqual(@as(u32, 1), far.tri);
    try testing.expectApproxEqAbs(@as(f32, 0.5), far.bary[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.5), far.bary[2], 1e-6);
}

test "direct3d transfer: a texel takes the colour under its nearest point" {
    const gpa = testing.allocator;
    // A 2x1 texture, red left and blue right, on a quad whose u runs along x.
    var scene = glb.Scene{
        .positions = try gpa.dupe(f32, &.{ 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0 }),
        .uvs = try gpa.dupe(f32, &.{ 0, 0, 1, 0, 1, 1, 0, 1 }),
        .indices = try gpa.dupe(u32, &.{ 0, 1, 2, 0, 2, 3 }),
        .tri_material = try gpa.dupe(u32, &.{ 0, 0 }),
        .materials = try gpa.dupe(glb.ReadMaterial, &.{.{}}),
    };
    defer scene.deinit(gpa);
    var src = try Source.init(gpa, &scene);
    defer src.deinit(gpa);
    src.materials[0].base = .{ .pix = try gpa.dupe(u8, &.{ 255, 0, 0, 255, 0, 0, 255, 255 }), .w = 2, .h = 1 };
    var pos = [_]f32{ 0.25, 0.5, 0.2, 0.75, 0.5, -0.2, 0, 0, 0 };
    var mask = [_]u8{ 1, 1, 0 };
    const texels = atlas.Texels{ .pos = &pos, .mask = &mask };
    var b = try bake(gpa, &src, &texels);
    defer b.deinit(gpa);
    try testing.expectApproxEqAbs(@as(f32, 1), b.albedo[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1), b.albedo[5], 1e-6);
    try testing.expectEqual(@as(f32, 0), b.albedo[6]);
    try testing.expectApproxEqAbs(@as(f32, 1), b.mr[1], 1e-6); // no texture: the factors, roughness 1
}
