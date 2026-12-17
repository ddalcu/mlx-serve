//! Direct3D-V3's host geometry (DreamTechAI/Direct3D-V3 `voxelization.py`, `sparse_mc.py`, `fill_holes.py`): the
//! patches a coarse mesh's surface touches, the marching cubes over the decoded per-patch SDF, and the hole filler
//! that closes the small boundary loops the sparse grid leaves. Vertices and faces come out in the reference's order.

const std = @import("std");
const parallel = @import("../../sdk/mesh/parallel.zig");
const tables = @import("../../sdk/mesh/marching_cubes.zig");

pub const PATCH = 8;
const VOX = PATCH * PATCH * PATCH;
const NONE = std.math.maxInt(u32);

/// A mesh, `verts` xyz interleaved, `faces` three indices each; owns both.
pub const Mesh = struct {
    verts: []f32,
    faces: []u32,

    pub fn deinit(self: *Mesh, gpa: std.mem.Allocator) void {
        gpa.free(self.verts);
        gpa.free(self.faces);
    }
};

/// What took a mesh into a stage's voxel cube `[-0.5, 0.5]^3`: `cube = (v - mid) * k`.
pub const Frame = struct {
    mid: [3]f32,
    k: f32,

    pub fn toMesh(self: Frame, verts: []f32) void {
        var i: usize = 0;
        while (i < verts.len) : (i += 3) for (0..3) |a| {
            verts[i + a] = verts[i + a] / self.k + self.mid[a];
        };
    }
};

pub const Patches = struct {
    /// `[N, 4]` (0, x, y, z) in patches, x-major.
    coords: []i32,
    frame: Frame,
};

// ── patches ───────────────────────────────────────────────────────────────────

/// `mesh_patches`: the mesh centred on its box and scaled to 1.9 / its longest side, the patches of a `res`^3 grid
/// that its voxels (each grown by one voxel toward +x, +y, +z) touch; shrunk by 1% until at most `max_tokens`.
pub fn meshPatches(gpa: std.mem.Allocator, verts: []const f32, faces: []const u32, res: u32, max_tokens: usize) !Patches {
    const nv = verts.len / 3;
    var lo: [3]f32 = @splat(std.math.inf(f32));
    var hi: [3]f32 = @splat(-std.math.inf(f32));
    for (0..nv) |i| for (0..3) |a| {
        lo[a] = @min(lo[a], verts[i * 3 + a]);
        hi[a] = @max(hi[a], verts[i * 3 + a]);
    };
    const extent = @max(hi[0] - lo[0], @max(hi[1] - lo[1], hi[2] - lo[2]));
    if (!(extent > 0)) return error.EmptyMesh;
    var mid: [3]f32 = undefined;
    for (0..3) |a| mid[a] = (lo[a] + hi[a]) / 2;
    // torch computes `1.9 / extent` as `extent.reciprocal() * 1.9`.
    const fit: f32 = (1.0 / extent) * 1.9;
    const centered = try gpa.alloc(f32, verts.len);
    defer gpa.free(centered);
    for (0..nv) |i| for (0..3) |a| {
        centered[i * 3 + a] = (verts[i * 3 + a] - mid[a]) * fit;
    };
    const scaled = try gpa.alloc(f32, verts.len);
    defer gpa.free(scaled);
    var scale: f64 = 1.0;
    while (true) {
        const s32: f32 = @floatCast(scale);
        for (centered, scaled) |c, *o| o.* = c * s32 * 0.5;
        const coords = try voxelPatches(gpa, scaled, faces, res);
        const n = coords.len / 4;
        if (n == 0) {
            gpa.free(coords);
            return error.EmptyMesh;
        }
        if (n <= max_tokens) return .{ .coords = coords, .frame = .{ .mid = mid, .k = fit * s32 * 0.5 } };
        gpa.free(coords);
        if (scale < 1.0 / @as(f64, @floatFromInt(res - 1))) return error.Direct3dTooManyTokens;
        scale *= 0.99;
    }
}

/// `voxelize`: every voxel cube (voxel `i` spans `[i/(res-1) - 0.5, +1/(res-1)]`) a triangle of `verts` (already
/// in the cube) touches, by the 13-axis separating-axis test in f32, each grown by one voxel toward +x, +y, +z
/// and gathered into the patches it covers. Returns the occupied patches `[N, 4]`, x-major.
pub fn voxelPatches(gpa: std.mem.Allocator, verts: []const f32, faces: []const u32, res: u32) ![]i32 {
    const g: usize = res / PATCH;
    const occ = try gpa.alloc(u8, g * g * g);
    defer gpa.free(occ);
    @memset(occ, 0);
    const Ctx = struct {
        verts: []const f32,
        faces: []const u32,
        occ: []u8,
        res: u32,
        g: usize,

        fn run(c: @This(), lo: usize, hi: usize) void {
            for (lo..hi) |f| c.triangle(f);
        }

        fn mark(c: @This(), v: [3]usize) void {
            var p: [2][3]usize = undefined;
            for (0..3) |a| {
                p[0][a] = v[a] / PATCH;
                p[1][a] = @min(v[a] + 1, c.res - 1) / PATCH;
            }
            for (0..8) |m| {
                const x = p[m >> 2][0];
                const y = p[(m >> 1) & 1][1];
                const z = p[m & 1][2];
                @atomicStore(u8, &c.occ[(x * c.g + y) * c.g + z], 1, .monotonic);
            }
        }

        fn triangle(c: @This(), f: usize) void {
            var t: [3][3]f32 = undefined;
            for (0..3) |k| for (0..3) |a| {
                t[k][a] = c.verts[c.faces[f * 3 + k] * 3 + a];
            };
            const d1: f32 = @floatFromInt(c.res - 1);
            const half: f32 = 0.5 / d1;
            var lo: [3]usize = undefined;
            var hi: [3]usize = undefined;
            for (0..3) |a| {
                const mn = @min(t[0][a], @min(t[1][a], t[2][a]));
                const mx = @max(t[0][a], @max(t[1][a], t[2][a]));
                lo[a] = clampIndex(@floor((mn + 0.5) * d1) - 1, c.res);
                hi[a] = clampIndex(@floor((mx + 0.5) * d1) + 1, c.res);
            }
            for (lo[0]..hi[0] + 1) |i| for (lo[1]..hi[1] + 1) |j| for (lo[2]..hi[2] + 1) |k| {
                const ijk = [3]usize{ i, j, k };
                var tv: [3][3]f32 = undefined;
                for (0..3) |a| {
                    const centre = (@as(f32, @floatFromInt(ijk[a])) / d1 - 0.5) + half;
                    for (0..3) |q| tv[q][a] = t[q][a] - centre;
                }
                if (touches(tv, half)) c.mark(ijk);
            };
        }
    };
    parallel.parallelRange(Ctx, .{ .verts = verts, .faces = faces, .occ = occ, .res = res, .g = g }, faces.len / 3, Ctx.run);
    var n: usize = 0;
    for (occ) |o| n += o;
    const coords = try gpa.alloc(i32, n * 4);
    var at: usize = 0;
    for (occ, 0..) |o, idx| if (o != 0) {
        coords[at * 4 ..][0..4].* = .{ 0, @intCast(idx / (g * g)), @intCast(idx / g % g), @intCast(idx % g) };
        at += 1;
    };
    return coords;
}

fn clampIndex(x: f32, res: u32) usize {
    return @intFromFloat(std.math.clamp(x, 0, @as(f32, @floatFromInt(res - 1))));
}

/// The separating-axis test of a triangle `tv` (relative to the cube's centre) against a cube of half side `half`.
fn touches(tv: [3][3]f32, half: f32) bool {
    const e = [3][3]f32{ sub(tv[1], tv[0]), sub(tv[2], tv[1]), sub(tv[0], tv[2]) };
    var axes: [13][3]f32 = undefined;
    axes[0] = .{ 1, 0, 0 };
    axes[1] = .{ 0, 1, 0 };
    axes[2] = .{ 0, 0, 1 };
    axes[3] = .{ e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2], e[0][0] * e[1][1] - e[0][1] * e[1][0] };
    for (0..3) |k| {
        axes[4 + k] = .{ 0, -e[k][2], e[k][1] };
        axes[7 + k] = .{ e[k][2], 0, -e[k][0] };
        axes[10 + k] = .{ -e[k][1], e[k][0], 0 };
    }
    for (axes) |ax| {
        if (ax[0] == 0 and ax[1] == 0 and ax[2] == 0) continue;
        var mn = std.math.inf(f32);
        var mx = -std.math.inf(f32);
        for (tv) |v| {
            const p = v[0] * ax[0] + v[1] * ax[1] + v[2] * ax[2];
            mn = @min(mn, p);
            mx = @max(mx, p);
        }
        const r = half * @abs(ax[0]) + half * @abs(ax[1]) + half * @abs(ax[2]);
        if (mn > r or mx < -r) return false;
    }
    return true;
}

fn sub(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

// ── sparse marching cubes ─────────────────────────────────────────────────────

/// Cell corner `c` sits at this (dx, dy, dz) from the cell's origin sample (the reference's key offsets).
const CORNER = [8][3]u8{ .{ 0, 0, 0 }, .{ 0, 0, 1 }, .{ 0, 1, 1 }, .{ 0, 1, 0 }, .{ 1, 0, 0 }, .{ 1, 0, 1 }, .{ 1, 1, 1 }, .{ 1, 1, 0 } };
/// Edge `e`'s lower corner and its axis (0 = z, 1 = y, 2 = x: the order its far end's key grows in).
const EDGE_LOW = [12]u8{ 0, 1, 3, 0, 4, 5, 7, 4, 0, 1, 2, 3 };
const EDGE_AXIS = [12]u3{ 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2 };

/// The samples of the patches as one sparse grid: sample `p * 512 + i` is patch `p`'s voxel
/// `(i / 64, i / 8 % 8, i % 8)`.
const Grid = struct {
    coords: []const i32,
    res: u32,
    g: usize,
    /// Patch index at each patch cell of the `g`^3 grid, or NONE.
    slot: []u32,

    fn init(gpa: std.mem.Allocator, coords: []const i32, res: u32) !Grid {
        const g: usize = res / PATCH;
        const slot = try gpa.alloc(u32, g * g * g);
        @memset(slot, NONE);
        for (0..coords.len / 4) |p| slot[cellOf(coords[p * 4 + 1 ..][0..3].*, g)] = @intCast(p);
        return .{ .coords = coords, .res = res, .g = g, .slot = slot };
    }

    fn cellOf(c: [3]i32, g: usize) usize {
        return (@as(usize, @intCast(c[0])) * g + @as(usize, @intCast(c[1]))) * g + @as(usize, @intCast(c[2]));
    }

    /// The sample at `+d` from sample `s`, or NONE when its patch is absent or it lies on the grid's last row.
    fn at(self: *const Grid, s: u32, d: [3]u8) u32 {
        const p = s / VOX;
        const l = [3]u32{ s % VOX / 64, s % 64 / 8, s % 8 };
        var pc: [3]i32 = self.coords[p * 4 + 1 ..][0..3].*;
        var nl: [3]u32 = undefined;
        var moved = false;
        for (0..3) |a| {
            nl[a] = l[a] + d[a];
            if (nl[a] == PATCH) {
                nl[a] = 0;
                pc[a] += 1;
                moved = true;
            }
            if (@as(u32, @intCast(pc[a])) * PATCH + nl[a] >= self.res - 1) return NONE;
        }
        var q = p;
        if (moved) {
            const g: i32 = @intCast(self.g);
            if (pc[0] >= g or pc[1] >= g or pc[2] >= g) return NONE;
            q = self.slot[cellOf(pc, self.g)];
            if (q == NONE) return NONE;
        }
        return q * VOX + nl[0] * 64 + nl[1] * 8 + nl[2];
    }

    fn position(self: *const Grid, s: u32) [3]f32 {
        const p = s / VOX;
        const l = [3]u32{ s % VOX / 64, s % 64 / 8, s % 8 };
        var o: [3]f32 = undefined;
        for (0..3) |a| o[a] = @floatFromInt(@as(u32, @intCast(self.coords[p * 4 + 1 + a])) * PATCH + l[a]);
        return o;
    }

    /// Every sample in ascending global key `x * res^2 + y * res + z`.
    fn byKey(self: *const Grid, gpa: std.mem.Allocator) ![]u32 {
        const n = self.coords.len / 4;
        const out = try gpa.alloc(u32, n * VOX);
        var r: usize = 0;
        var px_lo: usize = 0;
        var idx: usize = 0;
        // Patches in x-major order, grouped by x then y.
        const sorted = try gpa.alloc(u32, n);
        defer gpa.free(sorted);
        for (self.slot) |p| if (p != NONE) {
            sorted[idx] = p;
            idx += 1;
        };
        while (px_lo < n) {
            var px_hi = px_lo;
            while (px_hi < n and self.coords[sorted[px_hi] * 4 + 1] == self.coords[sorted[px_lo] * 4 + 1]) px_hi += 1;
            for (0..PATCH) |lx| {
                var py_lo = px_lo;
                while (py_lo < px_hi) {
                    var py_hi = py_lo;
                    while (py_hi < px_hi and self.coords[sorted[py_hi] * 4 + 2] == self.coords[sorted[py_lo] * 4 + 2]) py_hi += 1;
                    for (0..PATCH) |ly| for (sorted[py_lo..py_hi]) |p| for (0..PATCH) |lz| {
                        out[r] = p * VOX + @as(u32, @intCast(lx * 64 + ly * 8 + lz));
                        r += 1;
                    };
                    py_lo = py_hi;
                }
            }
            px_lo = px_hi;
        }
        return out;
    }

    fn deinit(self: *Grid, gpa: std.mem.Allocator) void {
        gpa.free(self.slot);
    }
};

/// `sparse_mc_infer` before its hole filling: the `threshold` level set of `sdf` (`[N, 512]`, row `p` = patch
/// `coords[p]`) on a `res`^3 grid, in the cube `[-0.5, 0.5]`. A cell needs all eight corner samples. Vertices are
/// ordered by the edge's lower sample in key order, then z, y, x edges; faces cell by cell in key order.
pub fn sparseMc(gpa: std.mem.Allocator, sdf_in: []const f32, coords: []const i32, res: u32, threshold: f32) !Mesh {
    var grid = try Grid.init(gpa, coords, res);
    defer grid.deinit(gpa);
    const order = try grid.byKey(gpa);
    defer gpa.free(order);
    const sdf = try gpa.alloc(f32, sdf_in.len);
    defer gpa.free(sdf);
    for (sdf_in, sdf) |v, *o| o.* = v - threshold;
    // Which of each sample's +z, +y, +x edges carry a vertex.
    const used = try gpa.alloc(u8, sdf.len);
    defer gpa.free(used);
    @memset(used, 0);
    var cells: std.ArrayList(struct { s: u32, case: u8 }) = .empty;
    defer cells.deinit(gpa);
    for (order) |s| {
        var corner: [8]u32 = undefined;
        const case = cellCase(&grid, sdf, s, &corner) orelse continue;
        try cells.append(gpa, .{ .s = s, .case = case });
        for (tables.TRI_TABLE[case]) |e| {
            if (e < 0) break;
            used[corner[EDGE_LOW[@intCast(e)]]] |= @as(u8, 1) << EDGE_AXIS[@intCast(e)];
        }
    }
    if (cells.items.len == 0) return error.Direct3dNoSurface;
    // Vertex id of a sample's first edge: the edges before it in key order.
    const base = try gpa.alloc(u32, sdf.len);
    defer gpa.free(base);
    var nv: u32 = 0;
    for (order) |s| {
        base[s] = nv;
        nv += @popCount(used[s]);
    }
    const verts = try gpa.alloc(f32, @as(usize, nv) * 3);
    errdefer gpa.free(verts);
    const d1: f32 = @floatFromInt(res - 1);
    for (order) |s| {
        var bits = used[s];
        var v = base[s];
        while (bits != 0) : (bits &= bits - 1) {
            const axis: usize = @ctz(bits);
            var d: [3]u8 = @splat(0);
            d[2 - axis] = 1;
            const b = grid.at(s, d);
            const t = sdf[s] / (sdf[s] - sdf[b]);
            var p = grid.position(s);
            // torch.lerp, toward the far end along the edge's axis.
            p[2 - axis] = if (t < 0.5) p[2 - axis] + t else (p[2 - axis] + 1) - (1 - t);
            for (0..3) |a| verts[v * 3 + a] = p[a] / d1 - 0.5;
            v += 1;
        }
    }
    var faces: std.ArrayList(u32) = .empty;
    errdefer faces.deinit(gpa);
    for (cells.items) |cell| {
        var corner: [8]u32 = undefined;
        _ = cellCase(&grid, sdf, cell.s, &corner);
        for (tables.TRI_TABLE[cell.case]) |e| {
            if (e < 0) break;
            const lo = corner[EDGE_LOW[@intCast(e)]];
            const ax = EDGE_AXIS[@intCast(e)];
            const below = used[lo] & ((@as(u8, 1) << ax) - 1);
            try faces.append(gpa, base[lo] + @popCount(below));
        }
    }
    return .{ .verts = verts, .faces = try faces.toOwnedSlice(gpa) };
}

/// The marching-cubes case of the cell at sample `s` (bit `c` set when corner `c` is below the level), its corner
/// samples in `corner`; null when a corner is missing or the cell does not cross the level.
fn cellCase(grid: *const Grid, sdf: []const f32, s: u32, corner: *[8]u32) ?u8 {
    var case: u8 = 0;
    for (CORNER, 0..) |d, c| {
        const q = grid.at(s, d);
        if (q == NONE) return null;
        corner[c] = q;
        if (sdf[q] < 0) case |= @as(u8, 1) << @intCast(c);
    }
    return if (case == 0 or case == 255) null else case;
}

// ── hole filling ──────────────────────────────────────────────────────────────

/// The mesh's undirected edges in ascending `min * nv + max`: how many faces share each and the first directed
/// edge (`side * F + face`, sides 01, 12, 20) that has it.
const EdgeGroups = struct {
    keys: []u64,
    counts: []u32,
    first: []u32,

    fn init(gpa: std.mem.Allocator, faces: []const u32, nv: usize) !EdgeGroups {
        const nf = faces.len / 3;
        const ne = nf * 3;
        const head = try gpa.alloc(u32, nv + 1);
        defer gpa.free(head);
        @memset(head, 0);
        for (0..ne) |j| head[edgeMin(faces, nf, j) + 1] += 1;
        for (1..head.len) |v| head[v] += head[v - 1];
        const fill = try gpa.alloc(u32, nv);
        defer gpa.free(fill);
        @memcpy(fill, head[0..nv]);
        const by_min = try gpa.alloc(u32, ne);
        defer gpa.free(by_min);
        for (0..ne) |j| {
            const m = edgeMin(faces, nf, j);
            by_min[fill[m]] = @intCast(j);
            fill[m] += 1;
        }
        var keys: std.ArrayList(u64) = .empty;
        errdefer keys.deinit(gpa);
        var counts: std.ArrayList(u32) = .empty;
        errdefer counts.deinit(gpa);
        var first: std.ArrayList(u32) = .empty;
        errdefer first.deinit(gpa);
        for (0..nv) |v| {
            const bucket = by_min[head[v]..head[v + 1]];
            // Stable by the far vertex, so each run starts at its lowest edge index.
            std.sort.insertion(u32, bucket, FarCtx{ .faces = faces, .nf = nf }, FarCtx.lt);
            var i: usize = 0;
            while (i < bucket.len) {
                var k = i + 1;
                const far = edgeMax(faces, nf, bucket[i]);
                while (k < bucket.len and edgeMax(faces, nf, bucket[k]) == far) k += 1;
                try keys.append(gpa, @as(u64, v) * nv + far);
                try counts.append(gpa, @intCast(k - i));
                try first.append(gpa, bucket[i]);
                i = k;
            }
        }
        return .{ .keys = try keys.toOwnedSlice(gpa), .counts = try counts.toOwnedSlice(gpa), .first = try first.toOwnedSlice(gpa) };
    }

    fn deinit(self: *EdgeGroups, gpa: std.mem.Allocator) void {
        gpa.free(self.keys);
        gpa.free(self.counts);
        gpa.free(self.first);
    }

    fn has(self: *const EdgeGroups, a: u32, b: u32, nv: usize) bool {
        const key = @as(u64, @min(a, b)) * nv + @max(a, b);
        return std.sort.binarySearch(u64, self.keys, key, struct {
            fn cmp(k: u64, x: u64) std.math.Order {
                return std.math.order(k, x);
            }
        }.cmp) != null;
    }
};

const FarCtx = struct {
    faces: []const u32,
    nf: usize,

    fn lt(c: FarCtx, a: u32, b: u32) bool {
        return edgeMax(c.faces, c.nf, a) < edgeMax(c.faces, c.nf, b);
    }
};

/// Directed edge `j` (`side * F + face`): its two vertices in the face's winding.
fn edgeEnds(faces: []const u32, nf: usize, j: usize) [2]u32 {
    const f = j % nf;
    const side = j / nf;
    return .{ faces[f * 3 + side], faces[f * 3 + (side + 1) % 3] };
}

fn edgeMin(faces: []const u32, nf: usize, j: usize) u32 {
    const e = edgeEnds(faces, nf, j);
    return @min(e[0], e[1]);
}

fn edgeMax(faces: []const u32, nf: usize, j: usize) u32 {
    const e = edgeEnds(faces, nf, j);
    return @max(e[0], e[1]);
}

/// `fill_holes_torch`: drops faces with exactly two open edges and the first face of every edge shared by three or
/// more, then closes each complete boundary loop whose edges and ear diagonals are all within `max_edge`. Takes
/// `faces`; returns the new face list.
pub fn fillHoles(gpa: std.mem.Allocator, verts: []const f32, faces_in: []u32, max_edge: f32) ![]u32 {
    const nv = verts.len / 3;
    var faces = faces_in;
    errdefer gpa.free(faces);
    var groups = try EdgeGroups.init(gpa, faces, nv);
    defer groups.deinit(gpa);
    {
        const nf = faces.len / 3;
        const open = try gpa.alloc(u8, nf);
        defer gpa.free(open);
        @memset(open, 0);
        for (groups.counts, groups.first) |c, j| if (c == 1) {
            open[j % nf] += 1;
        };
        const keep = try gpa.alloc(bool, nf);
        defer gpa.free(keep);
        for (open, keep) |o, *k| k.* = o != 2;
        for (groups.counts, groups.first) |c, j| if (c > 2) {
            keep[j % nf] = false;
        };
        var kept: usize = 0;
        for (keep) |k| kept += @intFromBool(k);
        if (kept != nf) {
            const next = try gpa.alloc(u32, kept * 3);
            var at: usize = 0;
            for (keep, 0..) |k, f| if (k) {
                @memcpy(next[at * 3 ..][0..3], faces[f * 3 ..][0..3]);
                at += 1;
            };
            gpa.free(faces);
            faces = next;
            if (kept == 0) return faces;
            groups.deinit(gpa);
            groups = try EdgeGroups.init(gpa, faces, nv);
        }
    }
    const nf = faces.len / 3;
    // Open edges, reversed, of faces with fewer than three open edges, in key order.
    const open = try gpa.alloc(u8, nf);
    defer gpa.free(open);
    @memset(open, 0);
    for (groups.counts, groups.first) |c, j| if (c == 1) {
        open[j % nf] += 1;
    };
    var boundary: std.ArrayList([2]u32) = .empty;
    defer boundary.deinit(gpa);
    for (groups.counts, groups.first) |c, j| if (c == 1 and open[j % nf] < 3) {
        const e = edgeEnds(faces, nf, j);
        try boundary.append(gpa, .{ e[1], e[0] });
    };
    if (boundary.items.len == 0) return faces;
    const filled = try earClip(gpa, verts, boundary.items, &groups, max_edge);
    defer gpa.free(filled);
    if (filled.len == 0) return faces;
    const out = try gpa.alloc(u32, faces.len + filled.len);
    @memcpy(out[0..faces.len], faces);
    @memcpy(out[faces.len..], filled);
    gpa.free(faces);
    return out;
}

/// fillhole.cpp: walks the boundary into loops (`build_boundary_loops1`, start vertices ascending) and ear-clips
/// each, the smallest interior angle first (+10 when its diagonal is already an edge). A loop is dropped whole when
/// one of its edges or a diagonal it needs is longer than `max_edge`.
fn earClip(gpa: std.mem.Allocator, verts: []const f32, boundary: []const [2]u32, groups: *const EdgeGroups, max_edge: f32) ![]u32 {
    const nv = verts.len / 3;
    const head = try gpa.alloc(u32, nv + 1);
    defer gpa.free(head);
    @memset(head, 0);
    for (boundary) |e| head[e[0] + 1] += 1;
    for (1..head.len) |v| head[v] += head[v - 1];
    const nbrs = try gpa.alloc(u32, boundary.len);
    defer gpa.free(nbrs);
    {
        const fill = try gpa.alloc(u32, nv);
        defer gpa.free(fill);
        @memcpy(fill, head[0..nv]);
        for (boundary) |e| {
            nbrs[fill[e[0]]] = e[1];
            fill[e[0]] += 1;
        }
    }
    const stat = try gpa.alloc(u32, nv);
    defer gpa.free(stat);
    @memset(stat, 0);
    const visited = try gpa.alloc(bool, nv);
    defer gpa.free(visited);
    @memset(visited, false);
    const stamp = try gpa.alloc(u32, nv);
    defer gpa.free(stamp);
    @memset(stamp, 0);
    var loop: std.ArrayList(u32) = .empty;
    defer loop.deinit(gpa);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var tris: std.ArrayList(u32) = .empty;
    defer tris.deinit(gpa);
    const lim: f64 = @as(f64, max_edge) * @as(f64, max_edge);
    var gen: u32 = 0;
    for (0..nv) |start_u| {
        const start: u32 = @intCast(start_u);
        if (head[start] == head[start + 1] or visited[start]) continue;
        gen += 1;
        loop.clearRetainingCapacity();
        try loop.append(gpa, start);
        stamp[start] = gen;
        visited[start] = true;
        var curr = start;
        var has_prev = false;
        var next = start;
        while (true) {
            const ns = nbrs[head[curr]..head[curr + 1]];
            if (ns.len == 0) break;
            next = if (ns.len == 1 or !has_prev) ns[0] else ns[stat[curr] % 2];
            if (stamp[next] == gen) break;
            try loop.append(gpa, next);
            stamp[next] = gen;
            has_prev = true;
            curr = next;
        }
        if (next != loop.items[0]) {
            stat[next] += 1;
            continue;
        }
        if (loop.items.len < 3) continue;
        for (loop.items) |v| {
            stat[v] += 1;
            visited[v] = true;
        }
        if (try clipLoop(gpa, verts, loop.items, groups, lim, &tris)) try out.appendSlice(gpa, tris.items);
    }
    return out.toOwnedSlice(gpa);
}

fn vec(verts: []const f32, v: u32) [3]f32 {
    return verts[v * 3 ..][0..3].*;
}

fn within(verts: []const f32, a: u32, b: u32, lim: f64) bool {
    var d2: f64 = 0;
    for (0..3) |k| {
        const d = @as(f64, verts[a * 3 + k]) - @as(f64, verts[b * 3 + k]);
        d2 += d * d;
    }
    return d2 <= lim;
}

fn cross(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn dot(a: [3]f32, b: [3]f32) f32 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// Ear-clips one loop into `tris`; false when the loop is dropped.
fn clipLoop(gpa: std.mem.Allocator, verts: []const f32, loop_in: []const u32, groups: *const EdgeGroups, lim: f64, tris: *std.ArrayList(u32)) !bool {
    tris.clearRetainingCapacity();
    const n = loop_in.len;
    const nv = verts.len / 3;
    for (0..n) |i| if (!within(verts, loop_in[i], loop_in[(i + 1) % n], lim)) return false;
    // The loop's orientation; only its sign against each corner's turn matters.
    var normal: [3]f32 = @splat(0);
    for (0..n) |i| {
        const c = cross(vec(verts, loop_in[i]), vec(verts, loop_in[(i + 1) % n]));
        for (0..3) |k| normal[k] += c[k];
    }
    var lp: std.ArrayList(u32) = .empty;
    defer lp.deinit(gpa);
    try lp.appendSlice(gpa, loop_in);
    while (lp.items.len > 2) {
        const m = lp.items.len;
        var best: f32 = 1e9;
        var best_i: ?usize = null;
        for (0..m) |i| {
            const a = lp.items[(i + m - 1) % m];
            const b = lp.items[i];
            const c = lp.items[(i + 1) % m];
            if (!within(verts, a, c, lim)) continue;
            const v1 = sub(vec(verts, b), vec(verts, a));
            const v2 = sub(vec(verts, c), vec(verts, b));
            const l1 = @sqrt(dot(v1, v1)) + 1e-8;
            const l2 = @sqrt(dot(v2, v2)) + 1e-8;
            var theta = std.math.acos(std.math.clamp(-dot(v1, v2) / (l1 * l2), -1, 1));
            if (dot(cross(v1, v2), normal) < 0) theta = @as(f32, 2.0 * std.math.pi) - theta;
            if (groups.has(a, c, nv)) theta += 10;
            if (theta < best) {
                best = theta;
                best_i = i;
            }
        }
        const i = best_i orelse return false;
        try tris.appendSlice(gpa, &.{ lp.items[(i + m - 1) % m], lp.items[i], lp.items[(i + 1) % m] });
        _ = lp.orderedRemove(i);
    }
    return true;
}

// ── tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "direct3d sparseMc: a sphere's level set closes with every vertex on an edge it crosses" {
    const gpa = testing.allocator;
    // Two by two by two patches of a 32 grid hold a sphere of radius 5 voxels around (8, 8, 8).
    const res: u32 = 32;
    var coords: [8 * 4]i32 = undefined;
    for (0..8) |p| coords[p * 4 ..][0..4].* = .{ 0, @intCast(p >> 2), @intCast((p >> 1) & 1), @intCast(p & 1) };
    const sdf = try gpa.alloc(f32, 8 * VOX);
    defer gpa.free(sdf);
    for (0..8) |p| for (0..VOX) |i| {
        const x: f32 = @floatFromInt(@as(usize, @intCast(coords[p * 4 + 1])) * 8 + i / 64);
        const y: f32 = @floatFromInt(@as(usize, @intCast(coords[p * 4 + 2])) * 8 + i / 8 % 8);
        const z: f32 = @floatFromInt(@as(usize, @intCast(coords[p * 4 + 3])) * 8 + i % 8);
        sdf[p * VOX + i] = @sqrt((x - 8) * (x - 8) + (y - 8) * (y - 8) + (z - 8) * (z - 8)) - 5;
    };
    var m = try sparseMc(gpa, sdf, &coords, res, 0);
    defer m.deinit(gpa);
    try testing.expect(m.faces.len > 0 and m.faces.len % 3 == 0);
    for (m.faces) |f| try testing.expect(f < m.verts.len / 3);
    for (0..m.verts.len / 3) |v| {
        var r2: f32 = 0;
        for (0..3) |a| {
            const g = (m.verts[v * 3 + a] + 0.5) * 31 - 8;
            r2 += g * g;
        }
        try testing.expectApproxEqAbs(@as(f32, 5), @sqrt(r2), 0.3);
    }
    // A closed surface: every undirected edge is shared by exactly two faces.
    var groups = try EdgeGroups.init(gpa, m.faces, m.verts.len / 3);
    defer groups.deinit(gpa);
    for (groups.counts) |c| try testing.expectEqual(@as(u32, 2), c);
}

test "direct3d fillHoles: a square hole is closed, an over-long one is left" {
    const gpa = testing.allocator;
    // A cube's surface without its top face (two triangles): one square boundary loop.
    const verts = [_]f32{ 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1 };
    const sides = [_]u32{ 0, 2, 1, 0, 3, 2, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7 };
    const faces = try gpa.dupe(u32, &sides);
    const closed = try fillHoles(gpa, &verts, faces, 2.0);
    defer gpa.free(closed);
    try testing.expectEqual(sides.len + 6, closed.len);
    var groups = try EdgeGroups.init(gpa, closed, 8);
    defer groups.deinit(gpa);
    for (groups.counts) |c| try testing.expectEqual(@as(u32, 2), c);
    const short = try fillHoles(gpa, &verts, try gpa.dupe(u32, &sides), 0.5);
    defer gpa.free(short);
    try testing.expectEqual(sides.len, short.len);
}

test "direct3d voxelPatches: one triangle's patches, grown toward +x/+y/+z" {
    const gpa = testing.allocator;
    // A small triangle near the cube's centre on a 32 grid: voxels around 15.5, patches 1 and 2 on each axis.
    const verts = [_]f32{ -0.01, -0.01, 0.0, 0.01, -0.01, 0.0, 0.0, 0.01, 0.0 };
    const faces = [_]u32{ 0, 1, 2 };
    const coords = try voxelPatches(gpa, &verts, &faces, 32);
    defer gpa.free(coords);
    try testing.expect(coords.len >= 4);
    for (0..coords.len / 4) |p| for (1..4) |a| {
        try testing.expect(coords[p * 4 + a] == 1 or coords[p * 4 + a] == 2);
    };
}

test "direct3d meshPatches: a mesh with no extent is refused as empty" {
    const verts = [_]f32{ 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3 };
    try testing.expectError(error.EmptyMesh, meshPatches(testing.allocator, &verts, &.{ 0, 1, 2 }, 512, 1000));
}
