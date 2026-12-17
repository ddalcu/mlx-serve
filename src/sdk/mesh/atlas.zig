//! A mesh's UV atlas on the CPU: the surface point under each texel, and area-weighted vertex normals.

const std = @import("std");
const rasterize = @import("rasterize.zig");

/// Area-weighted vertex normals (unit; zero for an unused vertex).
pub fn vertexNormals(gpa: std.mem.Allocator, verts: []const f32, tris: []const u32) ![]f32 {
    const n = try gpa.alloc(f32, verts.len);
    @memset(n, 0);
    var f: usize = 0;
    while (f < tris.len) : (f += 3) {
        const a = verts[tris[f] * 3 ..][0..3];
        const b = verts[tris[f + 1] * 3 ..][0..3];
        const c = verts[tris[f + 2] * 3 ..][0..3];
        const e1 = [3]f32{ b[0] - a[0], b[1] - a[1], b[2] - a[2] };
        const e2 = [3]f32{ c[0] - a[0], c[1] - a[1], c[2] - a[2] };
        const fn_ = [3]f32{ e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0] };
        for (0..3) |k| for (0..3) |j| {
            n[tris[f + k] * 3 + j] += fn_[j];
        };
    }
    var i: usize = 0;
    while (i < n.len) : (i += 3) {
        const len = @sqrt(n[i] * n[i] + n[i + 1] * n[i + 1] + n[i + 2] * n[i + 2]);
        if (len > 0) for (0..3) |k| {
            n[i + k] /= len;
        };
    }
    return n;
}

pub const Texels = struct {
    /// `[tex * tex, 3]` surface point under each texel (row 0 on top); 0 where no triangle covers it.
    pos: []f32,
    /// 1 where a triangle covers the texel.
    mask: []u8,

    pub fn deinit(self: *Texels, gpa: std.mem.Allocator) void {
        gpa.free(self.pos);
        gpa.free(self.mask);
    }
};

/// Rasterizes the UV layout (`uvs` xatlas-style, v up) into a `tex` x `tex` image: row r, column c holds the 3D
/// point at u = c / (tex - 1), v = 1 - r / (tex - 1), the rasterizer's own texel-centre convention.
pub fn texelPositions(gpa: std.mem.Allocator, positions: []const f32, uvs: []const f32, indices: []const u32, tex: u32) !Texels {
    const nv = positions.len / 3;
    const clip = try gpa.alloc(f32, nv * 4);
    defer gpa.free(clip);
    for (0..nv) |i| {
        clip[i * 4] = uvs[i * 2] * 2 - 1;
        clip[i * 4 + 1] = 1 - uvs[i * 2 + 1] * 2; // the rasterizer's row 0 is clip y = -1
        clip[i * 4 + 2] = 0;
        clip[i * 4 + 3] = 1;
    }
    var raster = try rasterize.rasterize(gpa, clip, indices, tex, tex);
    defer raster.deinit();
    const pos = try rasterize.interpolate(gpa, positions, 3, &raster, indices, 0);
    errdefer gpa.free(pos);
    const mask = try gpa.alloc(u8, @as(usize, tex) * tex);
    for (mask, raster.face_id) |*m, id| m.* = @intFromBool(id != 0);
    return .{ .pos = pos, .mask = mask };
}
