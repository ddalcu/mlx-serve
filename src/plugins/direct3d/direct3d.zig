//! Direct3D-V3 (DreamTechAI/Direct3D-V3, MIT) on MLX: a photo plus a coarse mesh of the same object to a finer mesh.
//! The mesh's surface picks the 8^3 voxel patches the DiT predicts a signed distance for, conditioned on four
//! DINOv3 layers of the photo; marching cubes over the decoded patches gives the next stage's coarse mesh
//! (512, then 1024, then 1536). The result goes back into the input mesh's frame, decimated, and takes the
//! input's textures at its nearest surface point.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const scope_mod = @import("../../mlx/scope.zig");
const resident = @import("../../sdk/weights/resident.zig");
const dinov3 = @import("../../sdk/vision/dinov3.zig");
const qvis = @import("../../sdk/vision/qwen_vision.zig");
const glb = @import("../../sdk/mesh/glb.zig");
const atlas = @import("../../sdk/mesh/atlas.zig");
const uvwrap = @import("../../sdk/mesh/uvwrap.zig");
const texinpaint = @import("../../sdk/mesh/texinpaint.zig");
const mesh_simplify = @import("../../sdk/mesh/mesh_simplify.zig");
const mc = @import("../../sdk/mesh/marching_cubes.zig");
const png = @import("../../sdk/media/png.zig");
const sse = @import("../../sdk/media/progress.zig");
const log = @import("../../sdk/util/log.zig");
const config = @import("config.zig");
const dit = @import("dit.zig");
const geometry = @import("geometry.zig");
const transfer = @import("transfer.zig");

const S = mlx.mlx_stream;
const A = mlx.mlx_array;
const Scope = scope_mod.Scope;

pub const RESOLUTIONS = [_]u32{ 512, 1024, 1536 };
const DINO_LAYERS = [_]usize{ 4, 8, 16, 32 };
/// The reference's token budget: a mesh with more patches is shrunk 1% at a time until it fits.
/// Hole loops with a longer edge or diagonal stay open (the cube's units).
const MAX_HOLE_EDGE: f32 = 0.30;
/// The reference composites the cutout on this grey and resizes the padded square to this side.
const GREY: f64 = 127;
pub const PREPARED_SIDE: u32 = 1536;

pub const Opts = struct {
    resolution: u32 = 1024,
    /// Sampler steps per stage; 0 keeps each stage's published count.
    steps: u32 = 0,
    /// Classifier-free guidance per stage; null keeps each stage's published scale.
    guidance: ?f32 = null,
    seed: u64 = 2026,
    decimation_target: u32 = 2_000_000,
    texture_size: u32 = 2048,
};

/// One stage's `config.json`.
pub const Stage = struct {
    res: u32,
    image_size: u32,
    mc_threshold: f32,
    cfg: dit.Cfg,
    steps: u32,
    guidance: f32,
    cfg_interval: [2]f32,
    clamp: [2]f32,
    /// The stage's folder in the pack.
    folder: []const u8,

    const Raw = struct {
        resolution: u32,
        mc_threshold: f32,
        image_size: u32,
        denoiser: struct {
            in_channels: u32 = 1,
            hidden_size: u32,
            context_dim: u32,
            depth: u32,
            num_heads: u32,
            patch_size: u32,
            decoder_hidden_size: u32,
            num_decoder_blocks: u32,
            qk_norm: bool = true,
            qkv_bias: bool = false,
            window_size: u32,
            shift_window: u32,
            time_factor: f32 = 1000,
        },
        sampling: struct {
            steps: u32,
            guidance_scale: f32,
            cfg_interval: [2]f32 = .{ 0, 1 },
            clamp_range: [2]f32 = .{ -1, 1 },
        },
    };

    pub fn parse(a: std.mem.Allocator, bytes: []const u8, folder: []const u8) !Stage {
        const r = try std.json.parseFromSliceLeaky(Raw, a, bytes, .{ .ignore_unknown_fields = true });
        const d = r.denoiser;
        if (d.in_channels != 1 or d.patch_size != geometry.PATCH or !d.qk_norm or d.qkv_bias) return error.UnsupportedDirect3dConfig;
        return .{
            .res = r.resolution,
            .image_size = r.image_size,
            .mc_threshold = r.mc_threshold,
            .cfg = .{
                .hidden = d.hidden_size,
                .context = d.context_dim,
                .depth = d.depth,
                .heads = d.num_heads,
                .patch = d.patch_size,
                .dec_hidden = d.decoder_hidden_size,
                .dec_blocks = d.num_decoder_blocks,
                .window = d.window_size,
                .shift = d.shift_window,
                .time_factor = d.time_factor,
            },
            .steps = r.sampling.steps,
            .guidance = r.sampling.guidance_scale,
            .cfg_interval = r.sampling.cfg_interval,
            .clamp = r.sampling.clamp_range,
            .folder = folder,
        };
    }
};

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    dir: []const u8,
    s: S,
    act: mlx.mlx_dtype,
    /// The stages on disk, ascending.
    stages: []Stage,

    pub fn loadOn(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, s: S) !*Engine {
        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .io = io, .arena = .init(gpa), .dir = undefined, .s = s, .act = .bfloat16, .stages = &.{} };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.dir = try a.dupe(u8, dir);
        const index = try std.json.parseFromSliceLeaky(std.json.Value, a, try readFile(io, a, dir, "model_index.json"), .{});
        if (index != .object) return error.UnsupportedDirect3dConfig;
        if (index.object.get("inference_dtype")) |dt| if (dt == .string and std.mem.eql(u8, dt.string, "float16")) {
            self.act = .float16;
        };
        var stages: std.ArrayList(Stage) = .empty;
        for (RESOLUTIONS) |res| {
            var key_buf: [32]u8 = undefined;
            const key = try std.fmt.bufPrint(&key_buf, "shape_transformers_{d}", .{res});
            const folder = index.object.get(key) orelse continue;
            if (folder != .string) continue;
            const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{folder.string});
            const st = try Stage.parse(a, try readFile(io, a, dir, cfg_path), folder.string);
            if (st.res != res) return error.UnsupportedDirect3dConfig;
            try stages.append(a, st);
        }
        // The cascade starts at 512: a stage above it refines the one below.
        if (stages.items.len == 0 or stages.items[0].res != 512) return error.MissingDirect3dWeights;
        for (stages.items, 0..) |st, i| if (st.res != RESOLUTIONS[i]) return error.MissingDirect3dWeights;
        self.stages = stages.items;
        log.info("[mesh] Direct3D-V3 engine ready ({s}, up to {d})\n", .{ dir, self.stages[self.stages.len - 1].res });
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const gpa = self.gpa;
        self.arena.deinit();
        gpa.destroy(self);
    }

    pub fn serves(self: *const Engine, res: u32) bool {
        for (self.stages) |st| if (st.res == res) return true;
        return false;
    }

    /// The refined GLB of the cutout `rgba` (`w` x `h`) and the mesh `mesh_glb` it was made from.
    pub fn refine(self: *Engine, gpa: std.mem.Allocator, rgba: []const u8, w: u32, h: u32, mesh_glb: []const u8, opts: Opts, prog: ?sse.Progress) ![]u8 {
        const t0 = self.now();
        _ = mlx.mlx_reset_peak_memory();
        var scene = try glb.read(gpa, mesh_glb);
        defer scene.deinit(gpa);
        if (scene.indices.len == 0) return error.EmptyMesh;
        for (scene.positions) |v| if (!std.math.isFinite(v)) return error.EmptyMesh;
        const prepared = try sse.offload(prepareImage, .{ gpa, rgba, w, h });
        defer gpa.free(prepared);
        var n_stages: usize = 0;
        while (n_stages < self.stages.len and self.stages[n_stages].res <= opts.resolution) n_stages += 1;
        const stages = self.stages[0..n_stages];

        const conds = try self.conditions(gpa, prepared, stages);
        defer for (conds) |c| {
            _ = mlx.mlx_array_free(c);
        };
        var mesh = geometry.Mesh{ .verts = try gpa.dupe(f32, scene.positions), .faces = try gpa.dupe(u32, scene.indices) };
        defer mesh.deinit(gpa);
        var frames: [RESOLUTIONS.len]geometry.Frame = undefined;
        for (stages, 0..) |*st, i| {
            const next = try self.stage(gpa, st, conds[i], mesh, opts, &frames[i], prog);
            mesh.deinit(gpa);
            mesh = next;
        }
        var k = stages.len;
        while (k > 0) {
            k -= 1;
            frames[k].toMesh(mesh.verts);
        }
        const out = try self.finish(gpa, mesh, &scene, opts, prog);
        log.info("[direct3d] refined to {d} in {d:.1}s\n", .{ opts.resolution, self.secsSince(t0) });
        return out;
    }

    fn now(self: *const Engine) i96 {
        return std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
    }

    fn secsSince(self: *const Engine, t: i96) f64 {
        return @as(f64, @floatFromInt(self.now() - t)) / 1e9;
    }

    /// Every stage's conditioning `[1, L, 4 * hidden]`: DINOv3 is loaded for these and freed.
    fn conditions(self: *Engine, gpa: std.mem.Allocator, prepared: []const u8, stages: []const Stage) ![]A {
        const dino_dir = try std.fmt.allocPrint(gpa, "{s}/dinov3", .{self.dir});
        defer gpa.free(dino_dir);
        var enc = dinov3.Encoder.open(self.io, gpa, dino_dir, self.act) catch |e| {
            log.err("[direct3d] DINOv3 conditioner missing or unreadable in {s}: {s}\n", .{ dino_dir, @errorName(e) });
            return error.MissingDirect3dWeights;
        };
        defer enc.deinit();
        const out = try gpa.alloc(A, stages.len);
        var made: usize = 0;
        errdefer {
            for (out[0..made]) |c| _ = mlx.mlx_array_free(c);
            gpa.free(out);
        }
        for (stages, out) |st, *o| {
            const pix = try sse.offload(pixels, .{ gpa, prepared, st.image_size });
            defer gpa.free(pix);
            var sc = Scope.init(gpa, self.s);
            defer sc.deinit();
            const x = try sc.fromF32(pix, &.{ 1, @intCast(st.image_size), @intCast(st.image_size), 3 });
            const feats = try enc.forwardTaps(&sc, x, &DINO_LAYERS);
            try mlx.check(mlx.mlx_array_eval(feats));
            o.* = sc.out(feats);
            made += 1;
        }
        return out;
    }

    /// One stage: the patches `coarse` touches, sampled into an SDF and meshed. `frame` gets the cube the mesh was
    /// fitted to; the returned mesh is in it.
    fn stage(self: *Engine, gpa: std.mem.Allocator, st: *const Stage, cond: A, coarse: geometry.Mesh, opts: Opts, frame: *geometry.Frame, prog: ?sse.Progress) !geometry.Mesh {
        const t0 = self.now();
        const patches = try sse.offload(geometry.meshPatches, .{ gpa, coarse.verts, coarse.faces, st.res, config.maxTokens(st.res) });
        defer gpa.free(patches.coords);
        frame.* = patches.frame;
        const n = patches.coords.len / 4;
        log.info("[direct3d] {d}: {d} patches\n", .{ st.res, n });
        const sdf = try self.sample(gpa, st, cond, patches.coords, opts, prog);
        defer gpa.free(sdf);
        var mesh = try sse.offload(geometry.sparseMc, .{ gpa, sdf, patches.coords, st.res, st.mc_threshold });
        errdefer mesh.deinit(gpa);
        if (mesh.faces.len == 0) return error.Direct3dNoSurface;
        mesh.faces = try sse.offload(geometry.fillHoles, .{ gpa, mesh.verts, mesh.faces, MAX_HOLE_EDGE });
        var peak: usize = 0;
        _ = mlx.mlx_get_peak_memory(&peak);
        log.info("[direct3d] {d}: {d} vertices, {d} faces in {d:.1}s, GPU peak {d} MiB\n", .{ st.res, mesh.verts.len / 3, mesh.faces.len / 3, self.secsSince(t0), peak >> 20 });
        return mesh;
    }

    /// `sample_x0` at one stage: x0 predictions under classifier-free guidance (the unconditional pass only where
    /// the guidance interval applies), each step re-noised toward the next time. Returns the SDF `[N, 512]`.
    fn sample(self: *Engine, gpa: std.mem.Allocator, st: *const Stage, cond: A, coords: []const i32, opts: Opts, prog: ?sse.Progress) ![]f32 {
        const path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ self.dir, st.folder });
        defer gpa.free(path);
        var model = try dit.Dit.load(gpa, try resident.loadWeightsFile(gpa, path, "model.safetensors"), st.cfg, self.act);
        defer model.deinit();
        const kv = try model.crossKv(self.s, cond);
        defer dit.freeKv(gpa, kv);
        var plan = try dit.Plan.init(gpa, coords, st.cfg);
        defer plan.deinit(gpa);
        var noise = try Noise.seeded(opts.seed +% st.res);
        defer noise.deinit();
        var stage_buf: [24]u8 = undefined;
        const name = try std.fmt.bufPrint(&stage_buf, "direct3d-{d}", .{st.res});
        const sched = Schedule{ .steps = if (opts.steps != 0) opts.steps else st.steps, .guidance = opts.guidance orelse st.guidance, .interval = st.cfg_interval, .clamp = st.clamp };
        return sampleX0(gpa, self.s, &model, kv, &plan, sched, &noise, prog, name);
    }

    /// Decimates the refined mesh and writes it, textured from `scene` when the input carries a look.
    fn finish(self: *Engine, gpa: std.mem.Allocator, mesh: geometry.Mesh, scene: *const glb.Scene, opts: Opts, prog: ?sse.Progress) ![]u8 {
        _ = self;
        if (prog) |p| p.emit("direct3d-mesh", 0, 1);
        const normals = try atlas.vertexNormals(gpa, mesh.verts, mesh.faces);
        defer gpa.free(normals);
        const full = mc.Mesh{ .vertices = mesh.verts, .normals = normals, .indices = mesh.faces };
        var dec = try sse.offload(mesh_simplify.decimate, .{ gpa, &full, opts.decimation_target });
        defer dec.deinit(gpa);
        log.info("[direct3d] decimated: {d} vertices, {d} faces\n", .{ dec.vertices.len / 3, dec.indices.len / 3 });
        var src = try transfer.Source.init(gpa, scene);
        defer src.deinit(gpa);
        if (!src.textured()) return glb.writeGlb(gpa, &dec);
        if (prog) |p| {
            if (p.boundary()) return error.Cancelled;
            p.emit("direct3d-uv", 0, 1);
        }
        var uw = try sse.offload(uvwrap.parametrizeParallel, .{ gpa, dec.vertices, dec.indices });
        defer uw.deinit(gpa);
        const positions = try gpa.alloc(f32, uw.vmapping.len * 3);
        defer gpa.free(positions);
        const vnormals = try gpa.alloc(f32, positions.len);
        defer gpa.free(vnormals);
        for (uw.vmapping, 0..) |orig, i| {
            @memcpy(positions[i * 3 ..][0..3], dec.vertices[orig * 3 ..][0..3]);
            @memcpy(vnormals[i * 3 ..][0..3], dec.normals[orig * 3 ..][0..3]);
        }
        if (prog) |p| {
            if (p.boundary()) return error.Cancelled;
            p.emit("direct3d-bake", 0, 1);
        }
        const tex = opts.texture_size;
        var texels = try sse.offload(atlas.texelPositions, .{ gpa, positions, uw.uvs, uw.indices, tex });
        defer texels.deinit(gpa);
        var baked = try sse.offload(transfer.bake, .{ gpa, &src, &texels });
        defer baked.deinit(gpa);
        for ([_][]f32{ baked.albedo, baked.mr }) |img| try sse.offload(texinpaint.inpaintAtlas, .{ gpa, img, texels.mask, tex, tex, positions, uw.uvs, uw.indices });
        const albedo_png = try encodePng(gpa, baked.albedo, tex);
        defer gpa.free(albedo_png);
        const mr_png = try encodePng(gpa, baked.mr, tex);
        defer gpa.free(mr_png);
        const gltf_uvs = try gpa.alloc(f32, uw.uvs.len);
        defer gpa.free(gltf_uvs);
        for (0..uw.uvs.len / 2) |i| {
            gltf_uvs[i * 2] = uw.uvs[i * 2];
            gltf_uvs[i * 2 + 1] = 1 - uw.uvs[i * 2 + 1];
        }
        const tm = glb.TexturedMesh{ .positions = positions, .normals = vnormals, .uvs = gltf_uvs, .indices = uw.indices, .albedo_png = albedo_png, .mr_png = mr_png };
        return sse.offload(glb.writeGlbTextured, .{ gpa, &tm });
    }
};

/// The x0 sampler's settings at one stage.
pub const Schedule = struct {
    steps: u32,
    guidance: f32,
    interval: [2]f32,
    clamp: [2]f32,

    /// The guidance at time `t`: inside the interval, else 1 (the reference's `cfg_interval` mask).
    pub fn scaleAt(self: Schedule, t: f32) f32 {
        return if (t < self.interval[1] and (self.interval[0] == 0 or t > self.interval[0])) self.guidance else 1;
    }
};

/// The sampler's standard-normal draws: the initial latents, then one per step. Seeded draws split an MLX key;
/// `recorded` (`[steps + 1, N, 512]`) replays a reference's.
pub const Noise = struct {
    key: A = .{ .ctx = null },
    recorded: ?A = null,
    drawn: c_int = 0,

    pub fn seeded(seed: u64) !Noise {
        var key = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&key, seed));
        return .{ .key = key };
    }

    pub fn deinit(self: *Noise) void {
        if (self.key.ctx != null) _ = mlx.mlx_array_free(self.key);
    }

    /// The next `[n, vox]` f32 draw (caller frees).
    fn next(self: *Noise, gpa: std.mem.Allocator, s: S, n: c_int, vox: c_int) !A {
        var sc = Scope.init(gpa, s);
        defer sc.deinit();
        defer self.drawn += 1;
        if (self.recorded) |r| return sc.out(try sc.reshape(try sc.slice(r, 0, self.drawn, self.drawn + 1), &.{ n, vox }));
        var next_key = mlx.mlx_array_new();
        var use = mlx.mlx_array_new();
        if (mlx.mlx_random_split(&next_key, &use, self.key, s) != 0) {
            _ = mlx.mlx_array_free(next_key);
            _ = mlx.mlx_array_free(use);
            return error.MlxError;
        }
        _ = try sc.keep(use);
        _ = mlx.mlx_array_free(self.key);
        self.key = next_key;
        var o = mlx.mlx_array_new();
        const shape = [_]c_int{ n, vox };
        const x = try sc.res(mlx.mlx_random_normal(&o, &shape, 2, .float32, 0.0, 1.0, use, s), &o);
        try mlx.check(mlx.mlx_array_eval(x));
        return sc.out(x);
    }
};

/// `sample_x0`: `steps` x0 predictions on `t = i / steps`, guided by `scaleAt(t)` (no unconditional pass where it is
/// 1), clamped, and re-noised to `t_next`. Returns the last latents `[N, 512]` f32 on the host (caller frees).
pub fn sampleX0(gpa: std.mem.Allocator, s: S, model: *const dit.Dit, kv: []const dit.CrossKv, plan: *const dit.Plan, sched: Schedule, noise: *Noise, prog: ?sse.Progress, name: []const u8) ![]f32 {
    const n: c_int = @intCast(plan.n);
    const vox: c_int = @intCast(model.cfg.voxels());
    var latents = try noise.next(gpa, s, n, vox);
    defer _ = mlx.mlx_array_free(latents);
    if (prog) |p| p.emit(name, 0, sched.steps);
    const steps: f32 = @floatFromInt(sched.steps);
    for (0..sched.steps) |i| {
        const t = @as(f32, @floatFromInt(i)) / steps;
        const t_next = @as(f32, @floatFromInt(i + 1)) / steps;
        const scale = sched.scaleAt(t);
        var sc = Scope.init(gpa, s);
        defer sc.deinit();
        var out = try sc.keep(try model.forward(s, latents, t, kv, plan, null));
        if (sched.guidance > 1 and scale != 1) {
            const unc = try sc.keep(try model.forward(s, latents, t, null, plan, null));
            out = try sc.add(unc, try sc.mulLike(try sc.sub(out, unc), scale));
            var o = mlx.mlx_array_new();
            out = try sc.res(mlx.mlx_clip(&o, out, try sc.scalarLike(out, sched.clamp[0]), try sc.scalarLike(out, sched.clamp[1]), s), &o);
        }
        const eps = try sc.keep(try noise.next(gpa, s, n, vox));
        const next = try sc.add(try sc.mulLike(out, t_next), try sc.mulLike(eps, 1 - t_next));
        try mlx.check(mlx.mlx_array_eval(next));
        _ = mlx.mlx_array_free(latents);
        latents = sc.out(next);
        if (prog) |p| {
            if (p.boundary()) return error.Cancelled;
            p.emit(name, @intCast(i + 1), sched.steps);
        }
    }
    const out = try gpa.alloc(f32, @intCast(n * vox));
    const data = mlx.mlx_array_data_float32(latents) orelse return error.MlxError;
    @memcpy(out, data[0..out.len]);
    return out;
}

fn encodePng(gpa: std.mem.Allocator, img: []const f32, tex: u32) ![]u8 {
    const bytes = try gpa.alloc(u8, img.len);
    defer gpa.free(bytes);
    for (img, bytes) |v, *b| b.* = @intFromFloat(@round(std.math.clamp(v, 0.0, 1.0) * 255.0));
    return png.encodeRgb(gpa, bytes, tex, tex);
}

fn readFile(io: std.Io, a: std.mem.Allocator, dir: []const u8, rel: []const u8) ![]u8 {
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, rel });
    defer a.free(path);
    var f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var rb: [4096]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(a, .limited(1 << 20));
}

// ── the photo ─────────────────────────────────────────────────────────────────

/// `prepare_image`: the box of the cutout's alpha (when at least 0.1% of it is set), composited on grey 127 and
/// truncated to u8, its channels reversed (the reference conditions on BGR), padded square with white and
/// PIL-bilinear resized to 1536. Returns `[1536, 1536, 3]` u8.
pub fn prepareImage(gpa: std.mem.Allocator, rgba: []const u8, w: u32, h: u32) ![]u8 {
    var x0: u32 = w;
    var y0: u32 = h;
    var x1: u32 = 0;
    var y1: u32 = 0;
    var fg: usize = 0;
    for (0..h) |y| for (0..w) |x| if (rgba[(y * w + x) * 4 + 3] > 0) {
        fg += 1;
        x0 = @min(x0, @as(u32, @intCast(x)));
        y0 = @min(y0, @as(u32, @intCast(y)));
        x1 = @max(x1, @as(u32, @intCast(x)));
        y1 = @max(y1, @as(u32, @intCast(y)));
    };
    // `foreground.mean() >= 0.001`
    if (@as(f64, @floatFromInt(fg)) / @as(f64, @floatFromInt(@as(usize, w) * h)) < 0.001) {
        x0 = 0;
        y0 = 0;
        x1 = w - 1;
        y1 = h - 1;
    }
    const cw = x1 - x0 + 1;
    const ch = y1 - y0 + 1;
    const side = @max(cw, ch);
    const left = (side - cw) / 2;
    const top = (side - ch) / 2;
    const square = try gpa.alloc(u8, @as(usize, side) * side * 3);
    defer gpa.free(square);
    @memset(square, 255);
    for (0..ch) |y| for (0..cw) |x| {
        const p = rgba[((y0 + y) * w + x0 + x) * 4 ..][0..4];
        const a = @as(f64, @floatFromInt(p[3])) / 255.0;
        const o = square[((top + y) * side + left + x) * 3 ..][0..3];
        for (0..3) |k| o[k] = @intFromFloat(GREY * (1 - a) + @as(f64, @floatFromInt(p[2 - k])) * a);
    };
    if (side == PREPARED_SIDE) return gpa.dupe(u8, square);
    return qvis.resizeInterleavedPil(gpa, square, side, side, PREPARED_SIDE, PREPARED_SIDE, 3, .bilinear);
}

/// The encoder's input at `size`: the prepared image in [0, 1], antialiased-bicubic resized (torch's, in f32)
/// unless it is already that size, ImageNet-normalized. Returns `[size, size, 3]` f32.
pub fn pixels(gpa: std.mem.Allocator, prepared: []const u8, size: u32) ![]f32 {
    const n = @as(usize, size) * size;
    const out = try gpa.alloc(f32, n * 3);
    errdefer gpa.free(out);
    if (size == PREPARED_SIDE) {
        for (out, prepared, 0..) |*o, v, i| o.* = (@as(f32, @floatFromInt(v)) / 255.0 - dinov3.IMAGENET_MEAN[i % 3]) / dinov3.IMAGENET_STD[i % 3];
        return out;
    }
    const chw = try gpa.alloc(f32, n * 3);
    defer gpa.free(chw);
    try qvis.resizeRgbBicubicFloatChw(gpa, chw, prepared, PREPARED_SIDE, PREPARED_SIDE, size, size);
    for (0..n) |i| for (0..3) |c| {
        out[i * 3 + c] = (chw[c * n + i] / 255.0 - dinov3.IMAGENET_MEAN[c]) / dinov3.IMAGENET_STD[c];
    };
    return out;
}

// ── tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "direct3d prepareImage: the subject's box on grey, channels reversed, padded with white" {
    const gpa = testing.allocator;
    // A 6x4 image: a 2x1 opaque red-green pair at (2, 1) and one half-transparent blue pixel at (2, 2).
    var rgba: [6 * 4 * 4]u8 = @splat(0);
    rgba[(1 * 6 + 2) * 4 ..][0..4].* = .{ 200, 0, 0, 255 };
    rgba[(1 * 6 + 3) * 4 ..][0..4].* = .{ 0, 100, 0, 255 };
    rgba[(2 * 6 + 2) * 4 ..][0..4].* = .{ 0, 0, 255, 128 };
    const out = try prepareImage(gpa, &rgba, 6, 4);
    defer gpa.free(out);
    try testing.expectEqual(@as(usize, 1536 * 1536 * 3), out.len);
    // The 2x2 box fills the square; its top-left quadrant is the red pixel, stored B, G, R.
    try testing.expectEqualSlices(u8, &.{ 0, 0, 200 }, out[0..3]);
    // The bottom-right pixel was transparent: grey 127.
    try testing.expectEqualSlices(u8, &.{ 127, 127, 127 }, out[out.len - 3 ..]);
    // The half-transparent blue: 127 * (1 - a) + 255 * a in B, truncated.
    const a: f64 = 128.0 / 255.0;
    const want_b: u8 = @intFromFloat(127 * (1 - a) + 255 * a);
    try testing.expectEqual(want_b, out[(1535 * 1536) * 3]);
}

test "direct3d pixels: a flat image keeps its value through the resize and is normalized per channel" {
    const gpa = testing.allocator;
    const img = try gpa.alloc(u8, 1536 * 1536 * 3);
    defer gpa.free(img);
    for (img, 0..) |*v, i| v.* = @intCast(40 + 50 * (i % 3));
    const p = try pixels(gpa, img, 512);
    defer gpa.free(p);
    for (0..3) |c| try testing.expectApproxEqAbs((@as(f32, @floatFromInt(40 + 50 * c)) / 255.0 - dinov3.IMAGENET_MEAN[c]) / dinov3.IMAGENET_STD[c], p[1000 * 3 + c], 1e-4);
}

// ── oracles (tests/dump_direct3d_fixtures.py; the voxelizer and hole filler are the script's transcriptions) ──

const env = @import("../../env.zig");

const Oracle = struct { weights: []const u8, fixtures: []const u8 };

fn oracle() !Oracle {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const f = env.get(.D3V3_FIXTURES) orelse return error.SkipZigTest;
    const w = env.get(.D3V3_WEIGHTS) orelse return error.SkipZigTest;
    return .{ .weights = std.mem.span(w), .fixtures = std.mem.span(f) };
}

/// `a` as host f32 (caller frees).
fn hostF32(gpa: std.mem.Allocator, a: A) ![]f32 {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    var c = mlx.mlx_array_new();
    const flat = try sc.res(mlx.mlx_contiguous(&c, try sc.astype(a, .float32), false, s), &c);
    try mlx.check(mlx.mlx_array_eval(flat));
    return gpa.dupe(f32, (mlx.mlx_array_data_float32(flat) orelse return error.MlxError)[0..mlx.mlx_array_size(flat)]);
}

fn hostI32(gpa: std.mem.Allocator, a: A) ![]i32 {
    const f = try hostF32(gpa, a);
    defer gpa.free(f);
    const out = try gpa.alloc(i32, f.len);
    for (f, out) |v, *o| o.* = @intFromFloat(v);
    return out;
}

fn fixture(w: *const resident.Weights, name: []const u8) !A {
    return w.get(name) orelse error.MissingFixture;
}

/// Cosine and rms ratio of `got` against `want`.
fn expectClose(label: []const u8, got: []const f32, want: []const f32, min_cos: f64) !void {
    try testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var gg: f64 = 0;
    var ww: f64 = 0;
    var worst: f64 = 0;
    for (got, want) |a, b| {
        try testing.expect(std.math.isFinite(a));
        dot += @as(f64, a) * b;
        gg += @as(f64, a) * a;
        ww += @as(f64, b) * b;
        worst = @max(worst, @abs(@as(f64, a) - b));
    }
    const cos = dot / @sqrt(gg * ww);
    std.debug.print("{s}: cos {d:.7} rms ratio {d:.6} max err {e:.2}\n", .{ label, cos, @sqrt(gg / ww), worst });
    try testing.expect(cos > min_cos);
    try testing.expect(@abs(@sqrt(gg / ww) - 1) < 1 - min_cos + 1e-3);
}

test "direct3d oracle: the cutout's prepared image and its bicubic stage sizes (D3V3_FIXTURES)" {
    const o = try oracle();
    const gpa = testing.allocator;
    var fx = try resident.loadWeightsFile(gpa, o.fixtures, "prepare.safetensors");
    defer fx.deinit();
    const rgba_f = try hostF32(gpa, try fixture(&fx, "rgba"));
    defer gpa.free(rgba_f);
    const rgba = try gpa.alloc(u8, rgba_f.len);
    defer gpa.free(rgba);
    for (rgba_f, rgba) |v, *b| b.* = @intFromFloat(v);
    const ours = try prepareImage(gpa, rgba, 260, 180);
    defer gpa.free(ours);
    const want = try hostF32(gpa, try fixture(&fx, "pixels"));
    defer gpa.free(want);
    const n = @as(usize, PREPARED_SIDE) * PREPARED_SIDE;
    var off: usize = 0;
    for (0..n) |i| for (0..3) |c| {
        const w: u8 = @intFromFloat(@round(want[c * n + i] * 255));
        off += @intFromBool(w != ours[i * 3 + c]);
    };
    std.debug.print("prepare: {d} of {d} bytes differ\n", .{ off, n * 3 });
    try testing.expectEqual(@as(usize, 0), off);
    const s512 = try hostF32(gpa, try fixture(&fx, "s512"));
    defer gpa.free(s512);
    const p = try pixels(gpa, ours, 512);
    defer gpa.free(p);
    const m = 512 * 512;
    const norm = try gpa.alloc(f32, p.len);
    defer gpa.free(norm);
    for (0..m) |i| for (0..3) |c| {
        norm[i * 3 + c] = (s512[c * m + i] - dinov3.IMAGENET_MEAN[c]) / dinov3.IMAGENET_STD[c];
    };
    try testing.expect(@import("../../sdk/testing/parity.zig").maxAbsDiff(p, norm) < 1e-4);
}

test "direct3d oracle: DINOv3's four normed taps at 512 (D3V3_WEIGHTS with dinov3/, D3V3_FIXTURES)" {
    const o = try oracle();
    const gpa = testing.allocator;
    var fx = try resident.loadWeightsFile(gpa, o.fixtures, "dino.safetensors");
    defer fx.deinit();
    const px = try hostF32(gpa, try fixture(&fx, "pixels"));
    defer gpa.free(px);
    const n = @as(usize, PREPARED_SIDE) * PREPARED_SIDE;
    const prepared = try gpa.alloc(u8, n * 3);
    defer gpa.free(prepared);
    for (0..n) |i| for (0..3) |c| {
        prepared[i * 3 + c] = @intFromFloat(@round(px[c * n + i] * 255));
    };
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try std.fmt.allocPrint(gpa, "{s}/dinov3", .{o.weights});
    defer gpa.free(dir);
    var enc = try dinov3.Encoder.open(io, gpa, dir, .float32);
    defer enc.deinit();
    const pix = try pixels(gpa, prepared, 512);
    defer gpa.free(pix);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    const feats = try enc.forwardTaps(&sc, try sc.fromF32(pix, &.{ 1, 512, 512, 3 }), &DINO_LAYERS);
    const got = try hostF32(gpa, feats);
    defer gpa.free(got);
    const want = try hostF32(gpa, try fixture(&fx, "features"));
    defer gpa.free(want);
    try expectClose("dino taps", got, want, 0.9999);
}

test "direct3d oracle: the coarse mesh's patches and both window grids (D3V3_FIXTURES)" {
    const o = try oracle();
    const gpa = testing.allocator;
    var fx = try resident.loadWeightsFile(gpa, o.fixtures, "voxel.safetensors");
    defer fx.deinit();
    const verts = try hostF32(gpa, try fixture(&fx, "vertices"));
    defer gpa.free(verts);
    const faces_i = try hostI32(gpa, try fixture(&fx, "faces"));
    defer gpa.free(faces_i);
    const faces: []const u32 = @ptrCast(faces_i);
    var coords512: []i32 = &.{};
    defer gpa.free(coords512);
    for ([_]u32{ 512, 1024 }, [_][]const u8{ "coords512", "coords1024" }) |res, name| {
        const p = try geometry.meshPatches(gpa, verts, faces, res, config.maxTokens(res));
        const want = try hostI32(gpa, try fixture(&fx, name));
        defer gpa.free(want);
        std.debug.print("patches {d}: {d} ours, {d} reference\n", .{ res, p.coords.len / 4, want.len / 4 });
        try testing.expectEqualSlices(i32, want, p.coords);
        if (res == 512) coords512 = p.coords else gpa.free(p.coords);
    }
    var pf = try resident.loadWeightsFile(gpa, o.fixtures, "partition.safetensors");
    defer pf.deinit();
    for ([_]u32{ 0, 16 }, [_][]const u8{ "w0", "w1" }) |shift, name| {
        var part = try dit.Partition.init(gpa, coords512, 32, shift);
        defer part.deinit(gpa);
        var buf: [16]u8 = undefined;
        const lens = try hostI32(gpa, try fixture(&pf, try std.fmt.bufPrint(&buf, "{s}_lens", .{name})));
        defer gpa.free(lens);
        const fwd = try hostI32(gpa, try fixture(&pf, try std.fmt.bufPrint(&buf, "{s}_fwd", .{name})));
        defer gpa.free(fwd);
        try testing.expectEqual(lens.len, part.lens.len);
        var at: usize = 0;
        for (lens, part.lens) |l, ours| {
            try testing.expectEqual(@as(u32, @intCast(l)), ours);
            // Inside a window the order is free: the same tokens, sorted.
            const a = try gpa.dupe(i32, fwd[at..][0..ours]);
            defer gpa.free(a);
            const b = try gpa.dupe(i32, part.order[at..][0..ours]);
            defer gpa.free(b);
            std.mem.sort(i32, a, {}, std.sort.asc(i32));
            std.mem.sort(i32, b, {}, std.sort.asc(i32));
            try testing.expectEqualSlices(i32, a, b);
            at += ours;
        }
    }
}

test "direct3d oracle: sparse marching cubes and the hole filler on the sampled SDF (D3V3_FIXTURES)" {
    const o = try oracle();
    const gpa = testing.allocator;
    var sf = try resident.loadWeightsFile(gpa, o.fixtures, "sampler.safetensors");
    defer sf.deinit();
    var mf = try resident.loadWeightsFile(gpa, o.fixtures, "mc.safetensors");
    defer mf.deinit();
    const sdf = try hostF32(gpa, try fixture(&sf, "out"));
    defer gpa.free(sdf);
    const coords = try hostI32(gpa, try fixture(&sf, "coords"));
    defer gpa.free(coords);
    var m = try geometry.sparseMc(gpa, sdf, coords, 512, 0.1);
    defer m.deinit(gpa);
    const raw_v = try hostF32(gpa, try fixture(&mf, "raw_vertices"));
    defer gpa.free(raw_v);
    const raw_f = try hostI32(gpa, try fixture(&mf, "raw_faces"));
    defer gpa.free(raw_f);
    std.debug.print("mc: {d} / {d} vertices, {d} / {d} faces\n", .{ m.verts.len / 3, raw_v.len / 3, m.faces.len / 3, raw_f.len / 3 });
    try testing.expectEqual(raw_v.len, m.verts.len);
    try testing.expect(@import("../../sdk/testing/parity.zig").maxAbsDiff(m.verts, raw_v) < 1e-6);
    try testing.expectEqualSlices(u32, @ptrCast(raw_f), m.faces);
    m.faces = try geometry.fillHoles(gpa, m.verts, m.faces, MAX_HOLE_EDGE);
    const want_i = try hostI32(gpa, try fixture(&mf, "faces"));
    defer gpa.free(want_i);
    const want: []const u32 = @ptrCast(want_i);
    try testing.expectEqual(want.len, m.faces.len);
    // The faces MC made and the filler kept are exact; the fills triangulate the same loops, and an ear's angle tie
    // may break the other way under another float library (the reference's own is CUDA's).
    var raw = std.AutoHashMap([3]u32, void).init(gpa);
    defer raw.deinit();
    const raw_u: []const u32 = @ptrCast(raw_f);
    for (0..raw_u.len / 3) |f| try raw.put(raw_u[f * 3 ..][0..3].*, {});
    const kept = keptRun(&raw, want);
    try testing.expectEqual(kept, keptRun(&raw, m.faces));
    try testing.expectEqualSlices(u32, want[0 .. kept * 3], m.faces[0 .. kept * 3]);
    var fills_want = std.AutoHashMap([3]u32, void).init(gpa);
    defer fills_want.deinit();
    var loops_want = std.AutoHashMap(u32, void).init(gpa);
    defer loops_want.deinit();
    var loops_got = std.AutoHashMap(u32, void).init(gpa);
    defer loops_got.deinit();
    const fills = want.len / 3 - kept;
    var same: usize = 0;
    for (0..2) |pass| for (0..fills) |f| {
        var t = (if (pass == 0) want else m.faces)[(kept + f) * 3 ..][0..3].*;
        std.mem.sort(u32, &t, {}, std.sort.asc(u32));
        if (pass == 0) try fills_want.put(t, {}) else same += @intFromBool(fills_want.contains(t));
        for (t) |v| try (if (pass == 0) &loops_want else &loops_got).put(v, {});
    };
    std.debug.print("holes: {d} kept + {d} fills, {d} the same triangles\n", .{ kept, fills, same });
    try testing.expectEqual(loops_want.count(), loops_got.count());
    var it = loops_want.keyIterator();
    while (it.next()) |v| try testing.expect(loops_got.contains(v.*));
    try testing.expect(same * 100 >= fills * 99);
}

/// The leading run of `faces` that are marching-cubes faces.
fn keptRun(raw: *const std.AutoHashMap([3]u32, void), faces: []const u32) usize {
    var n: usize = 0;
    while (n < faces.len / 3 and raw.contains(faces[n * 3 ..][0..3].*)) n += 1;
    return n;
}

/// The 512 stage's config and f32 DiT.
fn stage512(gpa: std.mem.Allocator, arena: std.mem.Allocator, o: Oracle) !struct { st: Stage, model: dit.Dit } {
    const io = std.Io.Threaded.global_single_threaded.io();
    const st = try Stage.parse(arena, try readFile(io, arena, o.weights, "shape_transformers_512/config.json"), "shape_transformers_512");
    const dir = try std.fmt.allocPrint(arena, "{s}/shape_transformers_512", .{o.weights});
    return .{ .st = st, .model = try dit.Dit.load(gpa, try resident.loadWeightsFile(gpa, dir, "model.safetensors"), st.cfg, .float32) };
}

test "direct3d oracle: one f32 denoiser forward and its taps, conditioned and not (D3V3_WEIGHTS, D3V3_FIXTURES)" {
    const o = try oracle();
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var fx = try resident.loadWeightsFile(gpa, o.fixtures, "denoiser.safetensors");
    defer fx.deinit();
    var m = try stage512(gpa, arena.allocator(), o);
    defer m.model.deinit();
    // The CPU: the GPU's f32 matmul rounds like TF32 on NAX Macs, which hides a port error in its noise.
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const coords = try hostI32(gpa, try fixture(&fx, "coords"));
    defer gpa.free(coords);
    var plan = try dit.Plan.init(gpa, coords, m.st.cfg);
    defer plan.deinit(gpa);
    const kv = try m.model.crossKv(s, try fixture(&fx, "cond"));
    defer dit.freeKv(gpa, kv);
    const t = (try hostF32(gpa, try fixture(&fx, "t")));
    defer gpa.free(t);
    var taps: dit.Taps = .{};
    defer taps.deinit();
    const out = try m.model.forward(s, try fixture(&fx, "latents"), t[0], kv, &plan, &taps);
    defer _ = mlx.mlx_array_free(out);
    inline for (.{ "temb", "xemb", "blk0", "blk_last", "dec0" }) |name| {
        const got = try hostF32(gpa, @field(taps, name).?);
        defer gpa.free(got);
        const want = try hostF32(gpa, try fixture(&fx, name));
        defer gpa.free(want);
        try expectClose(name, got, want, 0.99999);
    }
    const got = try hostF32(gpa, out);
    defer gpa.free(got);
    const want = try hostF32(gpa, try fixture(&fx, "out"));
    defer gpa.free(want);
    try expectClose("out", got, want, 0.99999);
    const unc = try m.model.forward(s, try fixture(&fx, "latents"), t[0], null, &plan, null);
    defer _ = mlx.mlx_array_free(unc);
    const got_u = try hostF32(gpa, unc);
    defer gpa.free(got_u);
    const want_u = try hostF32(gpa, try fixture(&fx, "out_uncond"));
    defer gpa.free(want_u);
    try expectClose("out_uncond", got_u, want_u, 0.99999);
}

test "direct3d oracle: three guided x0 steps on the reference's own noise (D3V3_WEIGHTS, D3V3_FIXTURES)" {
    const o = try oracle();
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var fx = try resident.loadWeightsFile(gpa, o.fixtures, "sampler.safetensors");
    defer fx.deinit();
    var df = try resident.loadWeightsFile(gpa, o.fixtures, "denoiser.safetensors");
    defer df.deinit();
    var m = try stage512(gpa, arena.allocator(), o);
    defer m.model.deinit();
    // The CPU: the GPU's f32 matmul rounds like TF32 on NAX Macs, which hides a port error in its noise.
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const coords = try hostI32(gpa, try fixture(&fx, "coords"));
    defer gpa.free(coords);
    var plan = try dit.Plan.init(gpa, coords, m.st.cfg);
    defer plan.deinit(gpa);
    const kv = try m.model.crossKv(s, try fixture(&df, "cond"));
    defer dit.freeKv(gpa, kv);
    var noise: Noise = .{ .recorded = try fixture(&fx, "noise") };
    const sched = Schedule{ .steps = 3, .guidance = m.st.guidance, .interval = m.st.cfg_interval, .clamp = m.st.clamp };
    const got = try sampleX0(gpa, s, &m.model, kv, &plan, sched, &noise, null, "oracle");
    defer gpa.free(got);
    const want = try hostF32(gpa, try fixture(&fx, "out"));
    defer gpa.free(want);
    try expectClose("sampler", got, want, 0.9999);
}
