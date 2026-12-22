//! Pure-Zig CPU FlexiCubes dual contouring, smooth area-weighted vertex normals,
//! 64³ spatial-hash k-nearest Gaussian vertex coloring, and Z-up -> Y-up rotation.
//! Ported from ml-flito `cube2mesh_box.py` / `sdf_mesh.py` and NVIDIA FlexiCubes (Apache-2.0).

const std = @import("std");
const tables = @import("flexicubes_tables.zig");

pub const CROP_MARGIN: i32 = 2;
pub const DEFAULT_WEIGHT_SCALE: f32 = 0.99;
pub const DEFAULT_FULL_WIDTH: f32 = 2.0;
pub const MIN_FEAT_STRIDE: usize = 53; // 8 sdf + 24 deform + 12 beta + 8 alpha + 1 gamma_f
pub const NUM_COLOUR_NEIGHBOURS: usize = 8;

pub const CUBE_CORNERS = [8][3]i32{
    .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 1, 1, 0 },
    .{ 0, 0, 1 }, .{ 1, 0, 1 }, .{ 0, 1, 1 }, .{ 1, 1, 1 },
};

pub const CUBE_EDGES = [12][2]u8{
    .{ 0, 1 }, .{ 1, 5 }, .{ 4, 5 }, .{ 0, 4 },
    .{ 2, 3 }, .{ 3, 7 }, .{ 6, 7 }, .{ 2, 6 },
    .{ 2, 0 }, .{ 3, 1 }, .{ 7, 5 }, .{ 6, 4 },
};

const QUAD_SPLIT_1 = [6]usize{ 0, 1, 2, 0, 2, 3 };
const QUAD_SPLIT_2 = [6]usize{ 0, 1, 3, 3, 1, 2 };

pub const Mesh = struct {
    /// Flattened `(num_verts * 3)` vertex positions.
    vertices: []f32,
    /// Flattened `(num_faces * 3)` triangle indices.
    faces: []u32,

    pub fn numVerts(self: *const Mesh) usize {
        return self.vertices.len / 3;
    }

    pub fn numFaces(self: *const Mesh) usize {
        return self.faces.len / 3;
    }

    pub fn deinit(self: *Mesh, gpa: std.mem.Allocator) void {
        gpa.free(self.vertices);
        gpa.free(self.faces);
        self.* = undefined;
    }
};

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn tanhF32(x: f32) f32 {
    return std.math.tanh(x);
}

inline fn vertIndex(i: usize, j: usize, k: usize, sy: usize, sz: usize) usize {
    return (i * sy + j) * sz + k;
}

inline fn cubeIndex(i: usize, j: usize, k: usize, sy: usize, sz: usize) usize {
    return (i * sy + j) * sz + k;
}

inline fn linearInterp(s0: f32, s1: f32, x0: [3]f32, x1: [3]f32) [3]f32 {
    const w0 = s1;
    const w1 = -s0;
    const denom = w0 + w1;
    if (@abs(denom) < 1e-12) return .{
        0.5 * (x0[0] + x1[0]),
        0.5 * (x0[1] + x1[1]),
        0.5 * (x0[2] + x1[2]),
    };
    const inv = 1.0 / denom;
    return .{
        (x0[0] * w0 + x1[0] * w1) * inv,
        (x0[1] * w0 + x1[1] * w1) * inv,
        (x0[2] * w0 + x1[2] * w1) * inv,
    };
}

inline fn deformedVert(
    gi: i32,
    gj: i32,
    gk: i32,
    deform: [3]f32,
    res_f: f32,
    full_width: f32,
) [3]f32 {
    const scale = (1.0 - 1e-8) / (res_f * 2.0);
    return .{
        (@as(f32, @floatFromInt(gi)) / res_f - 0.5 + scale * tanhF32(deform[0])) * full_width,
        (@as(f32, @floatFromInt(gj)) / res_f - 0.5 + scale * tanhF32(deform[1])) * full_width,
        (@as(f32, @floatFromInt(gk)) / res_f - 0.5 + scale * tanhF32(deform[2])) * full_width,
    };
}

/// Canonical edge key `(min(u, v) << 32) | max(u, v)` — matches `unique_rows` order when sorted.
inline fn edgeKey(u: u32, v: u32) u64 {
    return if (u < v) (@as(u64, u) << 32) | v else (@as(u64, v) << 32) | u;
}

const SurfEdgeInfo = struct {
    /// Index into `surf_edges` array if crossing (else -1).
    surf_idx: i32,
    /// Number of surface cubes referencing this edge.
    count: u8,
};

const SurfEdge = struct {
    u: u32,
    v: u32,
    s0: f32,
    s1: f32,
    is_y: bool,
    x0: [3]f32,
    x1: [3]f32,
    vd_idx: [4]u32,
    vd_count: u8,
};

const SurfCube = struct {
    ci: u16,
    cj: u16,
    ck: u16,
    occ_idx: i32, // index into input `coords`/`feats`, or -1 if outside occupied set
    case_id: u8,
    corner_vid: [8]u32,
    surf_edge_idx: [12]i32,
    vd_base: u32,
};

/// Extract a triangle mesh from sparse FlexiCubes voxel features on the CPU.
/// `coords`: `(n * 3)` integer coordinates in `[0, res)`.
/// `feats`: `(n * feat_stride)` float32 features; first 53 channels are `sdf[8], deform[24], beta[12], alpha[8], gamma_f[1]`.
pub fn extractMesh(
    gpa: std.mem.Allocator,
    coords: []const i32,
    feats: []const f32,
    feat_stride: usize,
    res: u32,
    full_width: f32,
) !Mesh {
    const n = coords.len / 3;
    if (n == 0 or res == 0) {
        return .{ .vertices = try gpa.alloc(f32, 0), .faces = try gpa.alloc(u32, 0) };
    }
    if (feat_stride < MIN_FEAT_STRIDE) return error.InvalidFeatureStride;
    if (feats.len < n * feat_stride) return error.InvalidFeatureLength;

    const res_i: i32 = @intCast(res);
    const res_f: f32 = @floatFromInt(res);
    const sdf_bias: f32 = -1.0 / res_f;

    // 1. Active bounding box with CROP_MARGIN = 2 (matches cube2mesh_box.py).
    var lo = [3]i32{ res_i, res_i, res_i };
    var hi = [3]i32{ -1, -1, -1 };
    for (0..n) |idx| {
        const ci = coords[idx * 3];
        const cj = coords[idx * 3 + 1];
        const ck = coords[idx * 3 + 2];
        if (ci < 0 or ci >= res_i or cj < 0 or cj >= res_i or ck < 0 or ck >= res_i) continue;
        if (ci < lo[0]) lo[0] = ci;
        if (cj < lo[1]) lo[1] = cj;
        if (ck < lo[2]) lo[2] = ck;
        if (ci > hi[0]) hi[0] = ci;
        if (cj > hi[1]) hi[1] = cj;
        if (ck > hi[2]) hi[2] = ck;
    }
    if (hi[0] < lo[0]) {
        return .{ .vertices = try gpa.alloc(f32, 0), .faces = try gpa.alloc(u32, 0) };
    }
    for (0..3) |a| {
        lo[a] = @max(0, lo[a] - CROP_MARGIN);
        hi[a] = @min(res_i - 1, hi[a] + CROP_MARGIN);
    }

    const csx: usize = @intCast(hi[0] - lo[0] + 1);
    const csy: usize = @intCast(hi[1] - lo[1] + 1);
    const csz: usize = @intCast(hi[2] - lo[2] + 1);
    const vsx = csx + 1;
    const vsy = csy + 1;
    const vsz = csz + 1;
    const nc_box = csx * csy * csz;
    const nv_box = vsx * vsy * vsz;

    // 2. Average corner SDF & deform over occupied voxels inside the cropped box.
    const v_sdf = try gpa.alloc(f32, nv_box);
    defer gpa.free(v_sdf);
    @memset(v_sdf, 1.0); // default SDF outside active voxels

    const v_deform = try gpa.alloc([3]f32, nv_box);
    defer gpa.free(v_deform);
    @memset(v_deform, .{ 0, 0, 0 });

    const v_cnt = try gpa.alloc(u8, nv_box);
    defer gpa.free(v_cnt);
    @memset(v_cnt, 0);

    // Map box cube index -> input voxel index (or -1 if not occupied).
    const cube_occ = try gpa.alloc(i32, nc_box);
    defer gpa.free(cube_occ);
    @memset(cube_occ, -1);

    for (0..n) |idx| {
        const ci = coords[idx * 3];
        const cj = coords[idx * 3 + 1];
        const ck = coords[idx * 3 + 2];
        if (ci < 0 or ci >= res_i or cj < 0 or cj >= res_i or ck < 0 or ck >= res_i) continue;
        const li: usize = @intCast(ci - lo[0]);
        const lj: usize = @intCast(cj - lo[1]);
        const lk: usize = @intCast(ck - lo[2]);
        cube_occ[cubeIndex(li, lj, lk, csy, csz)] = @intCast(idx);

        const base = feats[idx * feat_stride ..];
        for (CUBE_CORNERS, 0..) |off, c| {
            const vi = vertIndex(li + @as(usize, @intCast(off[0])), lj + @as(usize, @intCast(off[1])), lk + @as(usize, @intCast(off[2])), vsy, vsz);
            const s = base[c] + sdf_bias;
            const d0 = base[8 + c * 3 + 0];
            const d1 = base[8 + c * 3 + 1];
            const d2 = base[8 + c * 3 + 2];
            if (v_cnt[vi] == 0) {
                v_sdf[vi] = s;
                v_deform[vi] = .{ d0, d1, d2 };
            } else {
                v_sdf[vi] += s;
                v_deform[vi][0] += d0;
                v_deform[vi][1] += d1;
                v_deform[vi][2] += d2;
            }
            v_cnt[vi] += 1;
        }
    }

    for (0..nv_box) |vi| {
        const cnt = v_cnt[vi];
        if (cnt > 1) {
            const inv = 1.0 / @as(f32, @floatFromInt(cnt));
            v_sdf[vi] *= inv;
            v_deform[vi][0] *= inv;
            v_deform[vi][1] *= inv;
            v_deform[vi][2] *= inv;
        }
    }

    // 3. Identify surface cubes in lexicographic (i, j, k) order.
    var surf_cubes: std.ArrayList(SurfCube) = .empty;
    defer surf_cubes.deinit(gpa);

    // Track surf cube index per box cube for O(1) ambiguity resolution (C16/C19).
    const box_to_surf = try gpa.alloc(i32, nc_box);
    defer gpa.free(box_to_surf);
    @memset(box_to_surf, -1);

    for (0..csx) |i| {
        for (0..csy) |j| {
            for (0..csz) |k| {
                var occ_mask: u8 = 0;
                var occ_sum: u8 = 0;
                var cvids: [8]u32 = undefined;
                for (CUBE_CORNERS, 0..) |off, c| {
                    const vi = vertIndex(i + @as(usize, @intCast(off[0])), j + @as(usize, @intCast(off[1])), k + @as(usize, @intCast(off[2])), vsy, vsz);
                    cvids[c] = @intCast(vi);
                    if (v_sdf[vi] < 0.0) {
                        occ_mask |= @as(u8, 1) << @intCast(c);
                        occ_sum += 1;
                    }
                }
                if (occ_sum == 0 or occ_sum == 8) continue;
                const cidx = cubeIndex(i, j, k, csy, csz);
                box_to_surf[cidx] = @intCast(surf_cubes.items.len);
                try surf_cubes.append(gpa, .{
                    .ci = @intCast(i),
                    .cj = @intCast(j),
                    .ck = @intCast(k),
                    .occ_idx = cube_occ[cidx],
                    .case_id = occ_mask,
                    .corner_vid = cvids,
                    .surf_edge_idx = @splat(-1),
                    .vd_base = 0,
                });
            }
        }
    }

    if (surf_cubes.items.len == 0) {
        return .{ .vertices = try gpa.alloc(f32, 0), .faces = try gpa.alloc(u32, 0) };
    }

    // 4. Resolve C16/C19 ambiguous adjacent faces using CHECK_TABLE (two-pass, exact match to flexicubes.py).
    const orig_problem = try gpa.alloc(bool, surf_cubes.items.len);
    defer gpa.free(orig_problem);
    for (surf_cubes.items, 0..) |sc, si| orig_problem[si] = tables.CHECK_TABLE[sc.case_id][0] == 1;
    for (surf_cubes.items, 0..) |*sc, si| {
        if (!orig_problem[si]) continue;
        const chk = tables.CHECK_TABLE[sc.case_id];
        const ni = @as(i32, sc.ci) + chk[1];
        const nj = @as(i32, sc.cj) + chk[2];
        const nk = @as(i32, sc.ck) + chk[3];
        if (ni < 0 or ni >= @as(i32, @intCast(csx)) or
            nj < 0 or nj >= @as(i32, @intCast(csy)) or
            nk < 0 or nk >= @as(i32, @intCast(csz))) continue;
        const adj_si = box_to_surf[cubeIndex(@intCast(ni), @intCast(nj), @intCast(nk), csy, csz)];
        if (adj_si >= 0 and orig_problem[@intCast(adj_si)]) {
            sc.case_id = @intCast(chk[4]);
        }
    }

    // 5. Identify unique surface edges and count referencing surface cubes.
    var edge_map: std.AutoHashMapUnmanaged(u64, SurfEdgeInfo) = .empty;
    defer edge_map.deinit(gpa);
    try edge_map.ensureTotalCapacity(gpa, @intCast(surf_cubes.items.len * 4));

    var surf_edges: std.ArrayList(SurfEdge) = .empty;
    defer surf_edges.deinit(gpa);

    for (surf_cubes.items) |*sc| {
        for (CUBE_EDGES, 0..) |pair, e| {
            const v0 = sc.corner_vid[pair[0]];
            const v1 = sc.corner_vid[pair[1]];
            const u = @min(v0, v1);
            const v = @max(v0, v1);
            const key = edgeKey(u, v);
            const gop = try edge_map.getOrPut(gpa, key);
            if (!gop.found_existing) {
                const s0 = v_sdf[u];
                const s1 = v_sdf[v];
                const crosses = (s0 < 0.0) != (s1 < 0.0);
                var sidx: i32 = -1;
                if (crosses) {
                    sidx = @intCast(surf_edges.items.len);
                    const ui = @as(i32, @intCast(u / (vsy * vsz))) + lo[0];
                    const uj = @as(i32, @intCast((u / vsz) % vsy)) + lo[1];
                    const uk = @as(i32, @intCast(u % vsz)) + lo[2];
                    const vi = @as(i32, @intCast(v / (vsy * vsz))) + lo[0];
                    const vj = @as(i32, @intCast((v / vsz) % vsy)) + lo[1];
                    const vk = @as(i32, @intCast(v % vsz)) + lo[2];
                    try surf_edges.append(gpa, .{
                        .u = u,
                        .v = v,
                        .s0 = s0,
                        .s1 = s1,
                        .is_y = (uj != vj),
                        .x0 = deformedVert(ui, uj, uk, v_deform[u], res_f, full_width),
                        .x1 = deformedVert(vi, vj, vk, v_deform[v], res_f, full_width),
                        .vd_idx = @splat(0),
                        .vd_count = 0,
                    });
                }
                gop.value_ptr.* = .{ .surf_idx = sidx, .count = 1 };
            } else {
                gop.value_ptr.count +|= 1;
            }
            sc.surf_edge_idx[e] = gop.value_ptr.surf_idx;
        }
    }

    // 6. Compute dual vertices (`vd`) and per-dual-vertex gamma_f.
    var vd: std.ArrayList(f32) = .empty;
    errdefer vd.deinit(gpa);
    var vd_gamma: std.ArrayList(f32) = .empty;
    defer vd_gamma.deinit(gpa);

    for (surf_cubes.items) |*sc| {
        const num_vd = tables.NUM_VD_TABLE[sc.case_id];
        sc.vd_base = @intCast(vd_gamma.items.len);

        var beta: [12]f32 = @splat(1.0);
        var alpha: [8]f32 = @splat(1.0);
        var gamma_f: f32 = sigmoid(0.0) * DEFAULT_WEIGHT_SCALE + (1.0 - DEFAULT_WEIGHT_SCALE) * 0.5;
        if (sc.occ_idx >= 0) {
            const base = feats[@as(usize, @intCast(sc.occ_idx)) * feat_stride ..];
            for (0..12) |e| beta[e] = tanhF32(base[32 + e]) * DEFAULT_WEIGHT_SCALE + 1.0;
            for (0..8) |c| alpha[c] = tanhF32(base[44 + c]) * DEFAULT_WEIGHT_SCALE + 1.0;
            gamma_f = sigmoid(base[52]) * DEFAULT_WEIGHT_SCALE + (1.0 - DEFAULT_WEIGHT_SCALE) * 0.5;
        }

        for (0..num_vd) |dv| {
            const cur_vd_idx: u32 = @intCast(vd_gamma.items.len);
            var sum_pos = [3]f32{ 0, 0, 0 };
            var sum_beta: f32 = 0.0;
            const grp = tables.DMC_TABLE[sc.case_id][dv];
            for (grp) |edge_i8| {
                if (edge_i8 < 0) continue;
                const e: usize = @intCast(edge_i8);
                const sidx = sc.surf_edge_idx[e];
                if (sidx < 0) continue;
                const se = &surf_edges.items[@intCast(sidx)];
                // Map corner alphas to canonical (u, v) order matching surf_edges.
                const c0 = CUBE_EDGES[e][0];
                const c1 = CUBE_EDGES[e][1];
                const v0 = sc.corner_vid[c0];
                const a0 = if (v0 == se.u) alpha[c0] else alpha[c1];
                const a1 = if (v0 == se.u) alpha[c1] else alpha[c0];
                const ue = linearInterp(se.s0 * a0, se.s1 * a1, se.x0, se.x1);
                const b = beta[e];
                sum_pos[0] += ue[0] * b;
                sum_pos[1] += ue[1] * b;
                sum_pos[2] += ue[2] * b;
                sum_beta += b;

                if (se.vd_count < 4) {
                    se.vd_idx[se.vd_count] = cur_vd_idx;
                    se.vd_count += 1;
                }
            }
            const inv_b = if (sum_beta > 1e-12) 1.0 / sum_beta else 0.0;
            try vd.appendSlice(gpa, &.{ sum_pos[0] * inv_b, sum_pos[1] * inv_b, sum_pos[2] * inv_b });
            try vd_gamma.append(gpa, gamma_f);
        }
    }

    // 7. Triangulate every surface edge shared by exactly 4 surface cubes.
    var faces: std.ArrayList(u32) = .empty;
    errdefer faces.deinit(gpa);
    for (surf_edges.items) |se| {
        if (se.vd_count != 4) continue;
        const raw = se.vd_idx;
        // flexicubes.py's cube_edges lists X/Z edges as (lo, hi) and Y edges as (hi, lo);
        // match its winding sign so every face points toward positive SDF.
        const first_s = if (se.is_y) se.s1 else se.s0;
        const quad = if (first_s > 0.0)
            [4]u32{ raw[0], raw[1], raw[3], raw[2] }
        else
            [4]u32{ raw[2], raw[3], raw[1], raw[0] };
        const g02 = vd_gamma.items[quad[0]] * vd_gamma.items[quad[2]];
        const g13 = vd_gamma.items[quad[1]] * vd_gamma.items[quad[3]];
        const split = if (g02 > g13) QUAD_SPLIT_1 else QUAD_SPLIT_2;
        try faces.appendSlice(gpa, &.{
            quad[split[0]], quad[split[1]], quad[split[2]],
            quad[split[3]], quad[split[4]], quad[split[5]],
        });
    }

    return .{
        .vertices = try vd.toOwnedSlice(gpa),
        .faces = try faces.toOwnedSlice(gpa),
    };
}

/// Area-weighted smooth vertex normals; zero-area vertices fall back to `(0, 0, 1)`.
pub fn computeVertexNormals(gpa: std.mem.Allocator, verts: []const f32, faces: []const u32) ![]f32 {
    const nv = verts.len / 3;
    const normals = try gpa.alloc(f32, nv * 3);
    @memset(normals, 0.0);

    const nf = faces.len / 3;
    for (0..nf) |fi| {
        const f0 = faces[fi * 3 + 0];
        const f1 = faces[fi * 3 + 1];
        const f2 = faces[fi * 3 + 2];
        const v0 = verts[f0 * 3 ..][0..3];
        const v1 = verts[f1 * 3 ..][0..3];
        const v2 = verts[f2 * 3 ..][0..3];
        const e1 = [3]f32{ v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2] };
        const e2 = [3]f32{ v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2] };
        const nx = e1[1] * e2[2] - e1[2] * e2[1];
        const ny = e1[2] * e2[0] - e1[0] * e2[2];
        const nz = e1[0] * e2[1] - e1[1] * e2[0];
        for ([_]u32{ f0, f1, f2 }) |vi| {
            normals[vi * 3 + 0] += nx;
            normals[vi * 3 + 1] += ny;
            normals[vi * 3 + 2] += nz;
        }
    }

    for (0..nv) |vi| {
        const nx = normals[vi * 3 + 0];
        const ny = normals[vi * 3 + 1];
        const nz = normals[vi * 3 + 2];
        const len = @sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 0.0) {
            const inv = 1.0 / len;
            normals[vi * 3 + 0] = nx * inv;
            normals[vi * 3 + 1] = ny * inv;
            normals[vi * 3 + 2] = nz * inv;
        } else {
            normals[vi * 3 + 0] = 0.0;
            normals[vi * 3 + 1] = 0.0;
            normals[vi * 3 + 2] = 1.0;
        }
    }
    return normals;
}

/// IEC 61966-2-1 sRGB -> linear transfer function, clamped to `[0, 1]`.
pub fn srgbToLinear(x: f32) f32 {
    const c = std.math.clamp(x, 0.0, 1.0);
    if (c <= 0.04045) return c / 12.92;
    return std.math.pow(f32, (c + 0.055) / 1.055, 2.4);
}

/// Rotate Z-up coordinates (and optional normals) to glTF Y-up via `Rx(-pi/2)`: `(x, y, z) -> (x, z, -y)`.
pub fn rotateZUpToYUp(verts: []f32, normals: ?[]f32) void {
    const nv = verts.len / 3;
    for (0..nv) |i| {
        const y = verts[i * 3 + 1];
        const z = verts[i * 3 + 2];
        verts[i * 3 + 1] = z;
        verts[i * 3 + 2] = -y;
    }
    if (normals) |ns| {
        for (0..ns.len / 3) |i| {
            const y = ns[i * 3 + 1];
            const z = ns[i * 3 + 2];
            ns[i * 3 + 1] = z;
            ns[i * 3 + 2] = -y;
        }
    }
}

const HASH_RES: usize = 64;
const HASH_CELLS: usize = HASH_RES * HASH_RES * HASH_RES;
const HASH_MIN: f32 = -1.0;
const HASH_CELL_SIZE: f32 = 2.0 / @as(f32, @floatFromInt(HASH_RES));

inline fn hashCoord(v: f32) usize {
    const c = @floor((v - HASH_MIN) / HASH_CELL_SIZE);
    if (c <= 0.0) return 0;
    if (c >= @as(f32, @floatFromInt(HASH_RES - 1))) return HASH_RES - 1;
    return @intFromFloat(c);
}

inline fn hashBucket(cx: usize, cy: usize, cz: usize) usize {
    return (cx * HASH_RES + cy) * HASH_RES + cz;
}

/// Color each mesh vertex as the `opacity / (dist + 1e-3)` weighted mean of its `k` nearest Gaussians
/// using a 64³ spatial hash grid. Returns `(num_verts * 3)` sRGB floats in `[0, 1]`.
pub fn bakeVertexRgb(
    gpa: std.mem.Allocator,
    verts: []const f32,
    gs_xyz: []const f32,
    gs_rgb: []const f32,
    gs_opacity: []const f32,
    num_neighbors: usize,
) ![]f32 {
    const nv = verts.len / 3;
    const ng = gs_opacity.len;
    const out = try gpa.alloc(f32, nv * 3);
    errdefer gpa.free(out);
    if (nv == 0 or ng == 0 or num_neighbors == 0) {
        @memset(out, 0.72);
        return out;
    }

    const k = @min(num_neighbors, @min(ng, 16));

    // Build CSR spatial hash grid over the 64³ domain [-1, 1]³.
    const counts = try gpa.alloc(u32, HASH_CELLS);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (0..ng) |g| {
        const b = hashBucket(hashCoord(gs_xyz[g * 3]), hashCoord(gs_xyz[g * 3 + 1]), hashCoord(gs_xyz[g * 3 + 2]));
        counts[b] += 1;
    }

    const offsets = try gpa.alloc(u32, HASH_CELLS + 1);
    defer gpa.free(offsets);
    offsets[0] = 0;
    for (0..HASH_CELLS) |b| offsets[b + 1] = offsets[b] + counts[b];

    const cursor = try gpa.alloc(u32, HASH_CELLS);
    defer gpa.free(cursor);
    @memcpy(cursor, offsets[0..HASH_CELLS]);

    const sorted_idx = try gpa.alloc(u32, ng);
    defer gpa.free(sorted_idx);
    for (0..ng) |g| {
        const b = hashBucket(hashCoord(gs_xyz[g * 3]), hashCoord(gs_xyz[g * 3 + 1]), hashCoord(gs_xyz[g * 3 + 2]));
        sorted_idx[cursor[b]] = @intCast(g);
        cursor[b] += 1;
    }

    var best_d2: [16]f32 = undefined;
    var best_g: [16]u32 = undefined;

    for (0..nv) |vi| {
        const vx = verts[vi * 3 + 0];
        const vy = verts[vi * 3 + 1];
        const vz = verts[vi * 3 + 2];
        const cx0: i32 = @intCast(hashCoord(vx));
        const cy0: i32 = @intCast(hashCoord(vy));
        const cz0: i32 = @intCast(hashCoord(vz));

        var found: usize = 0;
        var radius: i32 = 0;
        const max_r: i32 = 3; // expands up to 7×7×7 neighborhood before exact fallback
        while (radius <= max_r) : (radius += 1) {
            const x0 = @max(0, cx0 - radius);
            const x1 = @min(@as(i32, HASH_RES - 1), cx0 + radius);
            const y0 = @max(0, cy0 - radius);
            const y1 = @min(@as(i32, HASH_RES - 1), cy0 + radius);
            const z0 = @max(0, cz0 - radius);
            const z1 = @min(@as(i32, HASH_RES - 1), cz0 + radius);

            var cx = x0;
            while (cx <= x1) : (cx += 1) {
                var cy = y0;
                while (cy <= y1) : (cy += 1) {
                    var cz = z0;
                    while (cz <= z1) : (cz += 1) {
                        // Visit only the newly exposed shell when radius > 0.
                        if (radius > 0 and
                            @abs(cx - cx0) < radius and
                            @abs(cy - cy0) < radius and
                            @abs(cz - cz0) < radius) continue;
                        const b = hashBucket(@intCast(cx), @intCast(cy), @intCast(cz));
                        const s = offsets[b];
                        const e = offsets[b + 1];
                        for (s..e) |p| {
                            const g = sorted_idx[p];
                            const dx = gs_xyz[g * 3 + 0] - vx;
                            const dy = gs_xyz[g * 3 + 1] - vy;
                            const dz = gs_xyz[g * 3 + 2] - vz;
                            const d2 = dx * dx + dy * dy + dz * dz;
                            if (found < k or d2 < best_d2[k - 1]) {
                                var pos = if (found < k) found else k - 1;
                                if (found < k) found += 1;
                                while (pos > 0 and d2 < best_d2[pos - 1]) : (pos -= 1) {
                                    best_d2[pos] = best_d2[pos - 1];
                                    best_g[pos] = best_g[pos - 1];
                                }
                                best_d2[pos] = d2;
                                best_g[pos] = g;
                            }
                        }
                    }
                }
            }
            // Stop once we have k neighbors strictly closer than the next shell's minimum distance.
            if (found == k) {
                const shell_min = @as(f32, @floatFromInt(radius)) * HASH_CELL_SIZE;
                if (best_d2[k - 1] <= shell_min * shell_min) break;
            }
        }

        // Exact fallback when fewer than k neighbors found or best kth may lie outside the cube.
        const max_dist = @as(f32, @floatFromInt(max_r)) * HASH_CELL_SIZE;
        if (found < k or best_d2[k - 1] > max_dist * max_dist) {
            found = 0;
            for (0..ng) |g| {
                const dx = gs_xyz[g * 3 + 0] - vx;
                const dy = gs_xyz[g * 3 + 1] - vy;
                const dz = gs_xyz[g * 3 + 2] - vz;
                const d2 = dx * dx + dy * dy + dz * dz;
                if (found < k or d2 < best_d2[k - 1]) {
                    var pos = if (found < k) found else k - 1;
                    if (found < k) found += 1;
                    while (pos > 0 and d2 < best_d2[pos - 1]) : (pos -= 1) {
                        best_d2[pos] = best_d2[pos - 1];
                        best_g[pos] = best_g[pos - 1];
                    }
                    best_d2[pos] = d2;
                    best_g[pos] = @intCast(g);
                }
            }
        }

        var r: f32 = 0;
        var g_c: f32 = 0;
        var b_c: f32 = 0;
        var wsum: f32 = 0;
        for (0..found) |j| {
            const gi = best_g[j];
            const dist = @sqrt(best_d2[j]);
            const w = gs_opacity[gi] / (dist + 1e-3);
            r += w * std.math.clamp(gs_rgb[gi * 3 + 0], 0.0, 1.0);
            g_c += w * std.math.clamp(gs_rgb[gi * 3 + 1], 0.0, 1.0);
            b_c += w * std.math.clamp(gs_rgb[gi * 3 + 2], 0.0, 1.0);
            wsum += w;
        }
        const inv_w = 1.0 / @max(wsum, 1e-8);
        out[vi * 3 + 0] = r * inv_w;
        out[vi * 3 + 1] = g_c * inv_w;
        out[vi * 3 + 2] = b_c * inv_w;
    }
    return out;
}

// ── Unit tests ───────────────────────────────────────────────────────────────

test "flexicubes extracts synthetic sphere SDF with outward normals" {
    const gpa = std.testing.allocator;
    const res: u32 = 16;
    const radius: f32 = 0.55;
    const sdf_bias: f32 = -1.0 / @as(f32, @floatFromInt(res));

    var coords: std.ArrayList(i32) = .empty;
    defer coords.deinit(gpa);
    var feats: std.ArrayList(f32) = .empty;
    defer feats.deinit(gpa);

    for (0..res) |i| {
        for (0..res) |j| {
            for (0..res) |k| {
                // Include narrow band around the sphere surface.
                const cx = (@as(f32, @floatFromInt(i)) + 0.5) / @as(f32, @floatFromInt(res)) - 0.5;
                const cy = (@as(f32, @floatFromInt(j)) + 0.5) / @as(f32, @floatFromInt(res)) - 0.5;
                const cz = (@as(f32, @floatFromInt(k)) + 0.5) / @as(f32, @floatFromInt(res)) - 0.5;
                const cd = @sqrt(cx * cx + cy * cy + cz * cz) * DEFAULT_FULL_WIDTH;
                if (cd > radius + 0.35) continue;

                try coords.appendSlice(gpa, &.{ @intCast(i), @intCast(j), @intCast(k) });
                var row: [MIN_FEAT_STRIDE]f32 = @splat(0.0);
                for (CUBE_CORNERS, 0..) |off, c| {
                    const vx = (@as(f32, @floatFromInt(i)) + @as(f32, @floatFromInt(off[0]))) / @as(f32, @floatFromInt(res)) - 0.5;
                    const vy = (@as(f32, @floatFromInt(j)) + @as(f32, @floatFromInt(off[1]))) / @as(f32, @floatFromInt(res)) - 0.5;
                    const vz = (@as(f32, @floatFromInt(k)) + @as(f32, @floatFromInt(off[2]))) / @as(f32, @floatFromInt(res)) - 0.5;
                    const d = @sqrt(vx * vx + vy * vy + vz * vz) * DEFAULT_FULL_WIDTH - radius;
                    row[c] = d - sdf_bias; // cancel extractMesh bias
                }
                try feats.appendSlice(gpa, &row);
            }
        }
    }

    var mesh = try extractMesh(gpa, coords.items, feats.items, MIN_FEAT_STRIDE, res, DEFAULT_FULL_WIDTH);
    defer mesh.deinit(gpa);

    try std.testing.expect(mesh.numVerts() > 50);
    try std.testing.expect(mesh.numFaces() > 50);

    for (mesh.faces) |idx| try std.testing.expect(idx < mesh.numVerts());

    // Every vertex should lie close to the sphere radius.
    for (0..mesh.numVerts()) |vi| {
        const x = mesh.vertices[vi * 3 + 0];
        const y = mesh.vertices[vi * 3 + 1];
        const z = mesh.vertices[vi * 3 + 2];
        const r = @sqrt(x * x + y * y + z * z);
        try std.testing.expectApproxEqAbs(radius, r, 0.08);
    }

    const normals = try computeVertexNormals(gpa, mesh.vertices, mesh.faces);
    defer gpa.free(normals);
    var outward: usize = 0;
    for (0..mesh.numVerts()) |vi| {
        const dot = mesh.vertices[vi * 3 + 0] * normals[vi * 3 + 0] +
            mesh.vertices[vi * 3 + 1] * normals[vi * 3 + 1] +
            mesh.vertices[vi * 3 + 2] * normals[vi * 3 + 2];
        if (dot > 0.0) outward += 1;
    }
    try std.testing.expect(outward * 100 >= mesh.numVerts() * 98);
}

test "flexicubes empty input returns empty mesh" {
    const gpa = std.testing.allocator;
    var mesh = try extractMesh(gpa, &.{}, &.{}, MIN_FEAT_STRIDE, 16, DEFAULT_FULL_WIDTH);
    defer mesh.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), mesh.numVerts());
    try std.testing.expectEqual(@as(usize, 0), mesh.numFaces());
}

test "bakeVertexRgb matches exact brute-force k-nearest" {
    const gpa = std.testing.allocator;
    const gs_xyz = [_]f32{
        0.0, 0.0, 0.0,
        0.02, 0.0, 0.0,
        0.5, 0.5, 0.5,
        -0.5, 0.0, 0.0,
    };
    const gs_rgb = [_]f32{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        1.0, 1.0, 0.0,
    };
    const gs_op = [_]f32{ 1.0, 0.5, 1.0, 1.0 };
    const verts = [_]f32{
        0.0, 0.0, 0.0,
        0.48, 0.5, 0.5,
    };
    const rgb = try bakeVertexRgb(gpa, &verts, &gs_xyz, &gs_rgb, &gs_op, 2);
    defer gpa.free(rgb);

    // Vertex 0 is at (0,0,0): nearest 2 are g0 (d=0, w=1000, red) and g1 (d=0.02, w=0.5/0.021, green).
    const w0: f32 = 1.0 / 1e-3;
    const w1: f32 = 0.5 / (0.02 + 1e-3);
    try std.testing.expectApproxEqAbs(w0 / (w0 + w1), rgb[0], 1e-4);
    try std.testing.expectApproxEqAbs(w1 / (w0 + w1), rgb[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), rgb[2], 1e-4);
}

test "srgbToLinear and rotateZUpToYUp" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), srgbToLinear(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), srgbToLinear(1.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.214041), srgbToLinear(0.5), 1e-4);

    var v = [_]f32{ 1.0, 2.0, 3.0 };
    var n = [_]f32{ 0.0, 0.0, 1.0 };
    rotateZUpToYUp(&v, &n);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, 3.0, -2.0 }, &v);
    try std.testing.expectEqualSlices(f32, &.{ 0.0, 1.0, 0.0 }, &n);
}
